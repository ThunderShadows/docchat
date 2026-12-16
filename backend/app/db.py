"""Database access: one connection per request (ADR 0011)."""

from collections.abc import Iterator

import psycopg
from pgvector.psycopg import register_vector

from app.config import get_settings


def get_conn() -> Iterator[psycopg.Connection]:
    """FastAPI dependency. Opens a connection, closes it when the request ends.

    autocommit=True means each statement commits by itself and an explicit
    `with conn.transaction():` is a real BEGIN/COMMIT (not a savepoint inside
    a hidden transaction). Code that needs all-or-nothing writes must use it.
    """
    with psycopg.connect(get_settings().database_url, autocommit=True) as conn:
        register_vector(conn)
        yield conn
