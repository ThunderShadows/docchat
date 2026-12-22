"""Read-only check of the hosted database (Neon): TLS, pgvector, tables, HNSW index.

Run from backend/:  .venv/bin/python -m scripts.check_db

Reads NEON_DATABASE_URL from the environment or the repo-root .env (ADR 0026). It only
reads: every statement runs in a READ ONLY transaction. It never prints the connection
string or the password.
"""

import os
import sys
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import NamedTuple

import psycopg
from dotenv import dotenv_values
from psycopg import sql
from psycopg.conninfo import conninfo_to_dict

REPO_ROOT = Path(__file__).resolve().parents[2]
ENV_VAR = "NEON_DATABASE_URL"
SECURE_MODES = {"require", "verify-ca", "verify-full"}
LOCAL_HOSTS = {"", "localhost", "127.0.0.1", "::1"}
EXPECTED_TABLES = ("chunks", "documents", "queries")
INDEX_NAME = "chunks_embedding_hnsw_idx"


class CheckError(Exception):
    """A problem with the setup or the connection. The message never holds the password."""


class Result(NamedTuple):
    name: str
    ok: bool
    detail: str


def load_url(environ: Mapping[str, str], dotenv_path: Path = REPO_ROOT / ".env") -> str:
    """The environment wins over the .env file."""
    url = (
        environ.get(ENV_VAR) or dotenv_values(dotenv_path).get(ENV_VAR) or ""
    ).strip()
    if not url:
        raise CheckError(
            f"{ENV_VAR} is not set (put it in the git-ignored .env or the environment)"
        )
    return url


def validate_url(url: str) -> dict[str, str]:
    """Refuse anything that is not a hosted database reached with an encrypted connection."""
    try:
        info = conninfo_to_dict(url)
    except psycopg.Error:
        raise CheckError(
            f"{ENV_VAR} is not a valid Postgres connection string"
        ) from None
    if info.get("host", "") in LOCAL_HOSTS:
        raise CheckError(
            "this check is for a hosted database; the host is missing or local"
        )
    if info.get("sslmode") not in SECURE_MODES:
        raise CheckError(
            "the connection string must include sslmode=require (or verify-ca / verify-full)"
        )
    return info


def describe(info: Mapping[str, str]) -> str:
    """Which kind of endpoint this is, without the endpoint id or any secret."""
    first, _, domain = info["host"].partition(".")
    kind = "pooled" if first.endswith("-pooler") else "direct"
    return (
        f"{kind} endpoint on {domain or '?'}, database {info.get('dbname', '?')}, "
        f"role {info.get('user', '?')}, sslmode={info['sslmode']}"
    )


def scrub(text: str, url: str) -> str:
    """Remove the connection string and the password from a message before it is shown."""
    secrets = [url]
    try:
        password = conninfo_to_dict(url).get("password")
    except psycopg.Error:
        password = None
    if password:
        secrets.append(str(password))
    for secret in secrets:
        text = text.replace(secret, "***")
    return text


def connect_readonly(
    url: str,
    *,
    attempts: int = 2,
    wait: float = 3.0,
    timeout: int = 30,
    connect: Callable[..., psycopg.Connection] = psycopg.connect,
    sleep: Callable[[float], None] = time.sleep,
    log: Callable[[str], None] = print,
) -> tuple[psycopg.Connection, float, int]:
    """Connect (one more try if the compute is still waking up) and make it read-only.

    Returns the connection, the seconds the successful connect took and the attempt number.
    """
    for attempt in range(1, attempts + 1):
        began = time.perf_counter()
        try:
            conn = connect(url, connect_timeout=timeout)
        except psycopg.OperationalError as exc:
            reason = scrub(str(exc), url)
            if attempt == attempts:
                raise CheckError(
                    f"could not connect after {attempt} attempt(s): {reason}"
                ) from None
            first_line = (reason.splitlines() or [""])[0]
            log(
                f"attempt {attempt} failed ({first_line}); the compute may be waking up, "
                f"trying again in {wait:g} s"
            )
            sleep(wait)
            continue
        conn.read_only = True
        return conn, time.perf_counter() - began, attempt
    raise AssertionError("attempts must be at least 1")


def client_ssl_in_use(conn: psycopg.Connection) -> bool:
    """What libpq says about this connection (PQsslInUse), seen from the client side."""
    return bool(conn.pgconn.ssl_in_use)


def tls_result(in_use: bool, required: bool) -> Result:
    """`in_use` is what libpq says about this client connection (PQsslInUse)."""
    if in_use:
        return Result("TLS", True, "the connection is encrypted (libpq, client side)")
    return Result("TLS", not required, "the connection is NOT encrypted")


def run_checks(conn: psycopg.Connection, *, require_tls: bool = True) -> list[Result]:
    """Run every check on a read-only connection. One failing check never stops the others."""

    def server() -> Result:
        (version,) = conn.execute("SHOW server_version").fetchone()  # type: ignore[misc]
        return Result("server", True, f"PostgreSQL {version}")

    def tls() -> Result:
        # Asked on the client side on purpose. Neon's proxy ends the TLS connection, so the
        # server-side view (pg_stat_ssl) reports "off" even when the client link is encrypted.
        return tls_result(client_ssl_in_use(conn), require_tls)

    def pgvector() -> Result:
        row = conn.execute(
            "SELECT extversion FROM pg_extension WHERE extname = 'vector'"
        ).fetchone()
        if row is None:
            return Result("pgvector", False, "extension 'vector' is not installed")
        return Result("pgvector", True, f"version {row[0]}")

    def tables() -> Result:
        found = {
            name
            for (name,) in conn.execute(
                "SELECT table_name FROM information_schema.tables "
                "WHERE table_schema = 'public'"
            )
        }
        missing = [name for name in EXPECTED_TABLES if name not in found]
        if missing:
            return Result("tables", False, f"missing {missing} (run the migration)")
        counts = []
        for name in EXPECTED_TABLES:
            query = sql.SQL("SELECT count(*) FROM {}").format(sql.Identifier(name))
            counts.append(f"{name}={conn.execute(query).fetchone()[0]}")  # type: ignore[index]
        return Result("tables", True, ", ".join(counts))

    def hnsw() -> Result:
        row = conn.execute(
            "SELECT indexdef FROM pg_indexes WHERE schemaname = 'public' AND indexname = %s",
            (INDEX_NAME,),
        ).fetchone()
        ok = row is not None and "hnsw" in row[0] and "vector_cosine_ops" in row[0]
        return Result("HNSW index", ok, INDEX_NAME if ok else f"{INDEX_NAME} not found")

    def vector_query() -> Result:
        (distance,) = conn.execute(
            "SELECT '[1,2,3]'::vector <=> '[1,2,4]'::vector"
        ).fetchone()  # type: ignore[misc]
        ok = 0 < distance < 0.02
        return Result(
            "vector query", ok, f"cosine distance {distance:.5f} (about 0.0085)"
        )

    results = []
    for name, check in [
        ("server", server),
        ("TLS", tls),
        ("pgvector", pgvector),
        ("tables", tables),
        ("HNSW index", hnsw),
        ("vector query", vector_query),
    ]:
        try:
            with conn.transaction():
                results.append(check())
        except psycopg.Error as exc:
            first_line = (str(exc).splitlines() or [""])[0]
            results.append(Result(name, False, f"{type(exc).__name__}: {first_line}"))
    return results


def main(
    *,
    environ: Mapping[str, str] = os.environ,
    dotenv_path: Path = REPO_ROOT / ".env",
    connect: Callable[..., psycopg.Connection] = psycopg.connect,
    sleep: Callable[[float], None] = time.sleep,
    out: Callable[[str], None] = print,
) -> int:
    """Exit codes: 0 all checks passed, 1 a check failed, 2 refused or could not connect."""
    try:
        url = load_url(environ, dotenv_path)
        info = validate_url(url)
        out(f"Checking a {describe(info)}")
        conn, seconds, attempts = connect_readonly(
            url, connect=connect, sleep=sleep, log=out
        )
    except CheckError as exc:
        print(f"FAILED: {exc}", file=sys.stderr)
        return 2
    try:
        out(
            f"connected in {seconds:.2f} s (attempt {attempts}); "
            "a slow first connect is the compute waking up"
        )
        results = run_checks(conn)
    finally:
        conn.rollback()
        conn.close()
    for result in results:
        out(f"{'PASS' if result.ok else 'FAIL'}  {result.name}: {result.detail}")
    failed = [result.name for result in results if not result.ok]
    out("All checks passed." if not failed else f"Failed: {', '.join(failed)}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
