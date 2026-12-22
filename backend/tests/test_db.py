"""Tests for the database connection helper (ADR 0027). No network, no real sleeping."""

import logging
from typing import Any

import psycopg
import pytest

from app import db
from app.config import get_settings

SECRET_URL = (
    "postgresql://owner:s3cret-pw-not-real@ep-x.neon.tech/docchat?sslmode=require"
)


class FakeConnect:
    """Stands in for psycopg.connect: fails `failures` times, then returns `result`."""

    def __init__(
        self, failures: int, result: Any = "connection", error: Exception | None = None
    ):
        self.failures = failures
        self.result = result
        self.error = error or psycopg.OperationalError(
            f"could not connect to {SECRET_URL}"
        )
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def __call__(self, url: str, **kwargs: Any) -> Any:
        self.calls.append((url, kwargs))
        if len(self.calls) <= self.failures:
            raise self.error
        return self.result


def test_a_working_connection_is_opened_once_with_a_timeout_and_no_pause() -> None:
    connect, sleeps = FakeConnect(0), []
    result = db.connect_with_retry(SECRET_URL, connect=connect, sleep=sleeps.append)
    assert result == "connection" and sleeps == []
    assert connect.calls == [(SECRET_URL, {"autocommit": True, "connect_timeout": 10})]


def test_a_failed_first_attempt_waits_about_two_seconds_and_tries_again() -> None:
    connect, sleeps = FakeConnect(1), []
    result = db.connect_with_retry(SECRET_URL, connect=connect, sleep=sleeps.append)
    assert result == "connection"
    assert len(connect.calls) == 2 and sleeps == [2.0]


def test_a_second_failure_is_raised_after_exactly_two_attempts() -> None:
    connect, sleeps = FakeConnect(5), []
    with pytest.raises(psycopg.OperationalError):
        db.connect_with_retry(SECRET_URL, connect=connect, sleep=sleeps.append)
    assert len(connect.calls) == 2 and sleeps == [2.0]


def test_other_errors_are_not_retried() -> None:
    connect, sleeps = FakeConnect(5, error=psycopg.ProgrammingError("bad option")), []
    with pytest.raises(psycopg.ProgrammingError):
        db.connect_with_retry(SECRET_URL, connect=connect, sleep=sleeps.append)
    assert len(connect.calls) == 1 and sleeps == []


def test_the_retry_log_line_does_not_contain_the_url_or_password(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING, logger="app.db"):
        db.connect_with_retry(SECRET_URL, connect=FakeConnect(1), sleep=lambda s: None)
    assert "retrying once" in caplog.text
    assert "s3cret" not in caplog.text and "neon.tech" not in caplog.text


def test_the_wait_and_timeout_can_be_changed() -> None:
    connect, sleeps = FakeConnect(1), []
    db.connect_with_retry(
        SECRET_URL, connect=connect, sleep=sleeps.append, timeout=3, wait=0.5
    )
    assert sleeps == [0.5] and connect.calls[0][1]["connect_timeout"] == 3


def test_a_real_connection_accepts_the_options(test_db_url: str) -> None:
    conn = db.connect_with_retry(test_db_url)
    try:
        assert conn.autocommit is True
        assert conn.execute("SELECT 1").fetchone() == (1,)
    finally:
        conn.close()


def test_an_unreachable_server_fails_fast_after_one_retry() -> None:
    """Nothing listens on this port: both attempts are refused at once."""
    sleeps: list[float] = []
    with pytest.raises(psycopg.OperationalError):
        db.connect_with_retry(
            "postgresql://u:p@127.0.0.1:1/none", sleep=sleeps.append, timeout=2
        )
    assert sleeps == [2.0]


def test_get_conn_opens_through_the_retrying_helper_and_closes_after(
    test_db_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DATABASE_URL", test_db_url)
    get_settings.cache_clear()
    seen: list[str] = []

    def fake(url: str) -> psycopg.Connection:
        seen.append(url)
        return psycopg.connect(url, autocommit=True)

    monkeypatch.setattr(db, "connect_with_retry", fake)
    gen = db.get_conn()
    conn = next(gen)
    try:
        assert seen == [test_db_url] and conn.execute("SELECT 1").fetchone() == (1,)
    finally:
        gen.close()
        get_settings.cache_clear()
    assert conn.closed
