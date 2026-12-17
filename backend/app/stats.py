"""Feedback and stats queries on the `queries` table (ADR 0018)."""

import psycopg


def set_thumbs(conn: psycopg.Connection, query_id: int, thumbs: int) -> bool:
    """Set (or overwrite) the vote on a query. False if no such query."""
    row = conn.execute(
        "UPDATE queries SET thumbs = %s WHERE id = %s RETURNING id",
        (thumbs, query_id),
    ).fetchone()
    return row is not None


def _rounded(value: float | None, digits: int) -> float | None:
    return None if value is None else round(value, digits)


def get_stats(conn: psycopg.Connection) -> dict:
    """Summary of every recorded question.

    `count` covers every row. The median and the averages skip NULLs (a stream
    that never finished has no latency; a question filtered to "I don't know"
    has no top score). The thumbs-up rate is over rows that have a vote.
    """
    count, median_latency, avg_top_score, thumbs_up_rate = conn.execute(
        """
        SELECT count(*),
               percentile_cont(0.5) WITHIN GROUP (ORDER BY latency_ms),
               avg(top_score)::float8,
               (avg((thumbs = 1)::int) FILTER (WHERE thumbs IS NOT NULL))::float8
        FROM queries
        """
    ).fetchone()
    return {
        "count": count,
        "median_latency_ms": _rounded(median_latency, 1),
        "avg_top_score": _rounded(avg_top_score, 4),
        "thumbs_up_rate": _rounded(thumbs_up_rate, 4),
    }
