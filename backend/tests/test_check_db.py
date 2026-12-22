"""Tests for scripts/check_db.py (the read-only check of the hosted database, ADR 0026).

No network: the only database used is the local throwaway one from conftest.
"""

from pathlib import Path
from typing import Any

import psycopg
import pytest
from psycopg.conninfo import make_conninfo

from scripts import check_db

PASSWORD = "s3cret-pw-not-real"
NEON_URL = (
    f"postgresql://owner:{PASSWORD}@ep-quiet-sky-123456-pooler.ap-southeast-1.aws.neon.tech"
    "/docchat?sslmode=require&channel_binding=require"
)
DIRECT_URL = NEON_URL.replace("-pooler", "")


# --- the connection string ------------------------------------------------------------


def test_a_hosted_url_with_sslmode_require_is_accepted() -> None:
    info = check_db.validate_url(NEON_URL)
    assert info["host"].endswith(".neon.tech") and info["sslmode"] == "require"
    for mode in ("verify-ca", "verify-full"):
        assert check_db.validate_url(
            NEON_URL.replace("sslmode=require", f"sslmode={mode}")
        )


@pytest.mark.parametrize("mode", ["disable", "allow", "prefer"])
def test_a_weak_sslmode_is_refused(mode: str) -> None:
    with pytest.raises(check_db.CheckError, match="sslmode=require"):
        check_db.validate_url(NEON_URL.replace("sslmode=require", f"sslmode={mode}"))


def test_a_missing_sslmode_is_refused() -> None:
    with pytest.raises(check_db.CheckError, match="sslmode=require"):
        check_db.validate_url(f"postgresql://owner:{PASSWORD}@ep-x.neon.tech/docchat")


@pytest.mark.parametrize("host", ["localhost", "127.0.0.1", "[::1]"])
def test_a_local_host_is_refused(host: str) -> None:
    url = f"postgresql://owner:{PASSWORD}@{host}:5433/docchat?sslmode=require"
    with pytest.raises(check_db.CheckError, match="hosted database"):
        check_db.validate_url(url)


def test_a_missing_host_is_refused() -> None:
    with pytest.raises(check_db.CheckError, match="hosted database"):
        check_db.validate_url("postgresql:///docchat?sslmode=require")


def test_an_invalid_string_is_refused_without_echoing_it() -> None:
    with pytest.raises(check_db.CheckError) as caught:
        check_db.validate_url(
            f"postgresql://owner:{PASSWORD}@h/db?bogus_option=1&sslmode=require"
        )
    assert PASSWORD not in str(caught.value) and caught.value.__cause__ is None


def test_describe_tells_pooled_from_direct_and_hides_the_secrets() -> None:
    pooled = check_db.describe(check_db.validate_url(NEON_URL))
    direct = check_db.describe(check_db.validate_url(DIRECT_URL))
    assert pooled.startswith("pooled endpoint on ap-southeast-1.aws.neon.tech")
    assert direct.startswith("direct endpoint on ap-southeast-1.aws.neon.tech")
    assert "database docchat" in pooled and "role owner" in pooled
    for text in (pooled, direct):
        assert PASSWORD not in text and "ep-quiet-sky" not in text


def test_scrub_removes_the_url_and_the_password() -> None:
    text = f"connection to {NEON_URL} failed: password {PASSWORD} rejected"
    cleaned = check_db.scrub(text, NEON_URL)
    assert PASSWORD not in cleaned and "neon.tech" not in cleaned and "***" in cleaned


# --- where the string comes from ------------------------------------------------------


def test_the_environment_wins_over_the_env_file(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(f"{check_db.ENV_VAR}=from-the-file\n", encoding="utf-8")
    assert check_db.load_url({check_db.ENV_VAR: " from-env "}, env_file) == "from-env"
    assert check_db.load_url({}, env_file) == "from-the-file"


def test_a_missing_string_says_which_variable_to_set(tmp_path: Path) -> None:
    with pytest.raises(check_db.CheckError, match="NEON_DATABASE_URL is not set"):
        check_db.load_url({}, tmp_path / "missing.env")
    (tmp_path / "empty.env").write_text("NEON_DATABASE_URL=\n", encoding="utf-8")
    with pytest.raises(check_db.CheckError, match="not set"):
        check_db.load_url({}, tmp_path / "empty.env")


def test_the_app_database_url_is_never_used(tmp_path: Path) -> None:
    """A mix-up with the local DATABASE_URL must not point the check at the wrong place."""
    env = {"DATABASE_URL": "postgresql://docchat:docchat@localhost:5433/docchat"}
    with pytest.raises(check_db.CheckError, match="NEON_DATABASE_URL is not set"):
        check_db.load_url(env, tmp_path / "missing.env")


# --- connecting ------------------------------------------------------------------------


def test_the_connection_is_read_only(test_db_url: str) -> None:
    conn, seconds, attempt = check_db.connect_readonly(test_db_url)
    try:
        assert attempt == 1 and seconds >= 0
        with pytest.raises(psycopg.errors.ReadOnlySqlTransaction):
            conn.execute("CREATE TABLE should_not_exist (i int)")
    finally:
        conn.rollback()
        conn.close()


def failing_connect(failures: int, real_url: str) -> Any:
    calls: list[str] = []

    def connect(url: str, **kwargs: Any) -> psycopg.Connection:
        calls.append(url)
        if len(calls) <= failures:
            raise psycopg.OperationalError(
                f"connection to {url} failed: password {PASSWORD}"
            )
        return psycopg.connect(real_url, **kwargs)

    connect.calls = calls  # type: ignore[attr-defined]
    return connect


def test_a_first_failed_attempt_is_retried_once_after_a_pause(test_db_url: str) -> None:
    sleeps: list[float] = []
    logs: list[str] = []
    connect = failing_connect(1, test_db_url)
    conn, _, attempt = check_db.connect_readonly(
        NEON_URL, connect=connect, sleep=sleeps.append, log=logs.append
    )
    conn.close()
    assert attempt == 2 and sleeps == [3.0] and len(connect.calls) == 2
    assert len(logs) == 1 and "waking up" in logs[0]
    assert PASSWORD not in logs[0] and "neon.tech" not in logs[0]


def test_connect_gives_up_after_the_attempts_and_hides_the_secrets(
    test_db_url: str,
) -> None:
    sleeps: list[float] = []
    connect = failing_connect(5, test_db_url)
    with pytest.raises(check_db.CheckError) as caught:
        check_db.connect_readonly(
            NEON_URL,
            attempts=3,
            connect=connect,
            sleep=sleeps.append,
            log=lambda line: None,
        )
    assert len(connect.calls) == 3 and sleeps == [3.0, 3.0]
    assert "3 attempt(s)" in str(caught.value)
    assert PASSWORD not in str(caught.value) and "neon.tech" not in str(caught.value)
    assert caught.value.__cause__ is None


def test_connect_passes_a_timeout(test_db_url: str) -> None:
    seen: list[dict[str, Any]] = []

    def connect(url: str, **kwargs: Any) -> psycopg.Connection:
        seen.append(kwargs)
        return psycopg.connect(test_db_url, **kwargs)

    conn, _, _ = check_db.connect_readonly(NEON_URL, timeout=7, connect=connect)
    conn.close()
    assert seen == [{"connect_timeout": 7}]


# --- the checks -------------------------------------------------------------------------


def test_tls_result_follows_what_libpq_reports() -> None:
    on = check_db.tls_result(True, True)
    assert on.ok is True and on.detail.startswith("the connection is encrypted")
    off = check_db.tls_result(False, True)
    assert off.ok is False and "NOT encrypted" in off.detail
    assert check_db.tls_result(False, False).ok is True  # local runs only


def test_tls_is_judged_on_the_client_side_not_by_pg_stat_ssl(
    test_db_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On Neon libpq says "encrypted" while the server-side view (pg_stat_ssl) says "off",
    because Neon's proxy ends the TLS link. The check must follow libpq."""
    monkeypatch.setattr(check_db, "client_ssl_in_use", lambda conn: True)
    conn, _, _ = check_db.connect_readonly(test_db_url)
    try:
        server_view = conn.execute(
            "SELECT ssl FROM pg_stat_ssl WHERE pid = pg_backend_pid()"
        ).fetchone()[0]  # type: ignore[index]
        results = {r.name: r for r in check_db.run_checks(conn)}
    finally:
        conn.rollback()
        conn.close()
    assert server_view is False  # the server side really says "off" here
    assert results["TLS"].ok is True  # and the check still passes, as it must on Neon


def test_every_check_passes_on_the_migrated_database(test_db_url: str) -> None:
    conn, _, _ = check_db.connect_readonly(test_db_url)
    try:
        results = check_db.run_checks(conn, require_tls=False)
    finally:
        conn.rollback()
        conn.close()
    assert [r.name for r in results] == [
        "server", "TLS", "pgvector", "tables", "HNSW index", "vector query",
    ]  # fmt: skip
    assert all(r.ok for r in results), results
    by_name = {r.name: r.detail for r in results}
    assert by_name["tables"] == "chunks=0, documents=0, queries=0"
    assert by_name["HNSW index"] == "chunks_embedding_hnsw_idx"
    assert by_name["pgvector"].startswith("version 0.")
    assert "cosine distance 0.0085" in by_name["vector query"]


def test_tls_is_required_by_default(test_db_url: str) -> None:
    """The local server has no TLS, so the required TLS check must fail there."""
    conn, _, _ = check_db.connect_readonly(test_db_url)
    try:
        encrypted = conn.pgconn.ssl_in_use
        results = {r.name: r for r in check_db.run_checks(conn)}
    finally:
        conn.rollback()
        conn.close()
    assert results["TLS"].ok is encrypted


def test_an_unmigrated_database_fails_the_right_checks_and_keeps_going(
    test_db_url: str,
) -> None:
    empty_url = make_conninfo(test_db_url, dbname="postgres")  # no vector, no tables
    conn, _, _ = check_db.connect_readonly(empty_url)
    try:
        results = {r.name: r for r in check_db.run_checks(conn, require_tls=False)}
    finally:
        conn.rollback()
        conn.close()
    assert len(results) == 6  # one failure did not stop the later checks
    assert results["server"].ok and results["TLS"].ok
    assert not results["pgvector"].ok and "not installed" in results["pgvector"].detail
    assert not results["tables"].ok and "run the migration" in results["tables"].detail
    assert not results["HNSW index"].ok and "not found" in results["HNSW index"].detail
    assert not results["vector query"].ok  # the vector type does not exist here
    assert 'type "vector" does not exist' in results["vector query"].detail


def test_a_missing_table_is_named(test_db_url: str) -> None:
    conn = psycopg.connect(test_db_url, autocommit=True)
    try:
        conn.execute("ALTER TABLE queries RENAME TO queries_hidden")
        reader, _, _ = check_db.connect_readonly(test_db_url)
        try:
            tables = {
                r.name: r for r in check_db.run_checks(reader, require_tls=False)
            }["tables"]
        finally:
            reader.rollback()
            reader.close()
        assert not tables.ok and "queries" in tables.detail
    finally:
        conn.execute("ALTER TABLE queries_hidden RENAME TO queries")
        conn.close()


# --- the whole command -------------------------------------------------------------------


def run_main(
    environ: dict[str, str], tmp_path: Path, **parts: Any
) -> tuple[int, list[str]]:
    lines: list[str] = []
    code = check_db.main(
        environ=environ, dotenv_path=tmp_path / "none.env", out=lines.append, **parts
    )
    return code, lines


def test_main_refuses_without_a_string(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, lines = run_main({}, tmp_path)
    assert code == 2 and lines == []
    assert "NEON_DATABASE_URL is not set" in capsys.readouterr().err


def test_main_refuses_a_weak_sslmode_before_connecting(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def never(url: str, **kwargs: Any) -> None:
        raise AssertionError("must not connect")

    weak = NEON_URL.replace("sslmode=require", "sslmode=prefer")
    code, _ = run_main({check_db.ENV_VAR: weak}, tmp_path, connect=never)
    err = capsys.readouterr().err
    assert code == 2 and "sslmode=require" in err and PASSWORD not in err


def test_main_reports_a_connection_failure_without_secrets(
    tmp_path: Path, test_db_url: str, capsys: pytest.CaptureFixture[str]
) -> None:
    code, lines = run_main(
        {check_db.ENV_VAR: NEON_URL}, tmp_path, connect=failing_connect(9, test_db_url),
        sleep=lambda seconds: None,
    )  # fmt: skip
    err = capsys.readouterr().err
    assert code == 2 and err.startswith("FAILED: could not connect")
    assert PASSWORD not in err and PASSWORD not in "\n".join(lines)
    assert "neon.tech" not in err


def test_main_runs_the_checks_and_prints_no_secret(
    tmp_path: Path, test_db_url: str
) -> None:
    def connect(url: str, **kwargs: Any) -> psycopg.Connection:
        assert url == NEON_URL  # the string from the environment is what gets used
        return psycopg.connect(test_db_url, **kwargs)

    with psycopg.connect(test_db_url) as probe:
        encrypted = probe.pgconn.ssl_in_use
    code, lines = run_main({check_db.ENV_VAR: NEON_URL}, tmp_path, connect=connect)
    text = "\n".join(lines)
    assert code == (
        0 if encrypted else 1
    )  # only the TLS line can fail on the local server
    assert lines[0] == (
        "Checking a pooled endpoint on ap-southeast-1.aws.neon.tech, database docchat, "
        "role owner, sslmode=require"
    )
    for name in ("server", "pgvector", "tables", "HNSW index", "vector query"):
        assert any(line.startswith(f"PASS  {name}:") for line in lines), text
    assert any(line.startswith("connected in ") for line in lines)
    assert PASSWORD not in text and "ep-quiet-sky" not in text and NEON_URL not in text
    assert lines[-1] == ("All checks passed." if encrypted else "Failed: TLS")


def test_main_closes_the_connection(tmp_path: Path, test_db_url: str) -> None:
    opened: list[psycopg.Connection] = []

    def connect(url: str, **kwargs: Any) -> psycopg.Connection:
        opened.append(psycopg.connect(test_db_url, **kwargs))
        return opened[-1]

    run_main({check_db.ENV_VAR: DIRECT_URL}, tmp_path, connect=connect)
    assert len(opened) == 1 and opened[0].closed


def test_client_ssl_in_use_reads_the_libpq_flag(test_db_url: str) -> None:
    conn, _, _ = check_db.connect_readonly(test_db_url)
    try:
        assert check_db.client_ssl_in_use(conn) is conn.pgconn.ssl_in_use
    finally:
        conn.rollback()
        conn.close()
