"""Database access: one connection per request (ADR 0011)."""

import logging
import time
from collections.abc import Callable, Iterator

import psycopg
from pgvector.psycopg import register_vector

from app.config import get_settings

logger = logging.getLogger(__name__)

# A sleeping hosted database (Neon scales to zero) can refuse or stall the first
# connection after an idle period: wait at most this long, then retry once (ADR 0027).
CONNECT_TIMEOUT_SECONDS = 10
CONNECT_RETRY_WAIT_SECONDS = 2.0


def connect_with_retry(
    url: str,
    *,
    connect: Callable[..., psycopg.Connection] = psycopg.connect,
    sleep: Callable[[float], None] = time.sleep,
    timeout: int = CONNECT_TIMEOUT_SECONDS,
    wait: float = CONNECT_RETRY_WAIT_SECONDS,
) -> psycopg.Connection:
    """Open an autocommit connection; if the first attempt fails, wait and try once more.

    Only connection failures (`OperationalError`) are retried. The second failure is
    raised as is. The log line never contains the URL (it holds the password).
    """
    try:
        return connect(url, autocommit=True, connect_timeout=timeout)
    except psycopg.OperationalError:
        logger.warning("database connection failed; retrying once in %.1f s", wait)
        sleep(wait)
        return connect(url, autocommit=True, connect_timeout=timeout)


def get_conn() -> Iterator[psycopg.Connection]:
    """FastAPI dependency. Opens a connection, closes it when the request ends.

    autocommit=True means each statement commits by itself and an explicit
    `with conn.transaction():` is a real BEGIN/COMMIT (not a savepoint inside
    a hidden transaction). Code that needs all-or-nothing writes must use it.
    """
    with connect_with_retry(get_settings().database_url) as conn:
        register_vector(conn)
        yield conn
