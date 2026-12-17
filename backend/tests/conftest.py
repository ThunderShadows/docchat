import os
from collections.abc import Iterator
from pathlib import Path

# Tests never call the network (ADR 0008). These run before any test module
# reads settings, and environment variables override the repo-root .env file.
os.environ["EMBEDDER"] = "fake"
os.environ["LLM"] = "fake"  # chat model too (ADR 0014)
os.environ["ALLOWED_ORIGIN"] = "http://localhost:5173"  # CORS is set at import time
os.environ.setdefault(
    "DATABASE_URL", "postgresql://docchat:docchat@localhost:5433/docchat"
)

import psycopg
import pytest
from fastapi.testclient import TestClient
from pgvector.psycopg import register_vector
from psycopg import sql
from psycopg.conninfo import make_conninfo

from app.config import get_settings
from app.main import app

TEST_API_KEY = "test-api-key-not-a-secret"
TEST_DB_NAME = "docchat_test"
MIGRATION = Path(__file__).resolve().parents[1] / "migrations" / "001_init.sql"


@pytest.fixture(scope="session")
def test_db_url() -> Iterator[str]:
    """A throwaway `docchat_test` database next to the dev one (same server).

    Created fresh for the test session with the real migration applied, and
    dropped afterwards. The dev database is never touched.
    """
    base_url = os.environ["DATABASE_URL"]
    admin_url = make_conninfo(base_url, dbname="postgres")
    test_url = make_conninfo(base_url, dbname=TEST_DB_NAME)
    name = sql.Identifier(TEST_DB_NAME)

    with psycopg.connect(admin_url, autocommit=True) as admin:
        admin.execute(sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(name))
        admin.execute(sql.SQL("CREATE DATABASE {}").format(name))
    with psycopg.connect(test_url, autocommit=True) as conn:
        conn.execute(MIGRATION.read_text())
    try:
        yield test_url
    finally:
        with psycopg.connect(admin_url, autocommit=True) as admin:
            admin.execute(
                sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(name)
            )


@pytest.fixture
def db(test_db_url: str) -> Iterator[psycopg.Connection]:
    """A connection to the test database with all tables emptied for this test."""
    with psycopg.connect(test_db_url, autocommit=True) as conn:
        register_vector(conn)
        conn.execute("TRUNCATE documents, chunks, queries RESTART IDENTITY CASCADE")
        yield conn


@pytest.fixture
def anon_client(
    db: psycopg.Connection, test_db_url: str, monkeypatch: pytest.MonkeyPatch
) -> Iterator[TestClient]:
    """API client on the test database that sends NO API key (auth on, key set).

    Env vars beat the repo-root .env, so a developer's own API_KEY or
    AUTH_DISABLED never changes what the tests see.
    """
    monkeypatch.setenv("DATABASE_URL", test_db_url)
    monkeypatch.setenv("API_KEY", TEST_API_KEY)
    monkeypatch.setenv("AUTH_DISABLED", "false")
    get_settings.cache_clear()
    with TestClient(app) as test_client:
        yield test_client
    get_settings.cache_clear()


@pytest.fixture
def client(anon_client: TestClient) -> TestClient:
    """The same client, sending the valid test key with every request."""
    anon_client.headers["X-API-Key"] = TEST_API_KEY
    return anon_client
