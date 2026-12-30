"""Feedback and stats queries on the `queries` table (ADR 0018, 0040)."""

import psycopg
from psycopg import sql

MIN_SAMPLES = 20

LATENCY_COLUMNS = {
    "latency": "latency_ms",
    "ttft": "ttft_ms",
    "embed": "embed_ms",
    "retrieve": "retrieve_ms",
    "rerank": "rerank_ms",
    "llm": "llm_ms",
}


def set_thumbs(conn: psycopg.Connection, query_id: int, thumbs: int) -> bool:
    """Set (or overwrite) the vote on a query. False if no such query."""
    row = conn.execute(
        "UPDATE queries SET thumbs = %s WHERE id = %s RETURNING id",
        (thumbs, query_id),
    ).fetchone()
    return row is not None


def _rounded(value: float | None, digits: int) -> float | None:
    return None if value is None else round(value, digits)


def _distributions(conn: psycopg.Connection) -> dict[str, dict]:
    """n, p50, p95 and max for every timing column, in one pass over the table.

    A row with no value for a column (an old row, or a stage that did not run) is not
    counted for it. Below `MIN_SAMPLES` the p95 is withheld and `too_small` is true: a
    p95 over a dozen questions is not a p95. The max is always shown, because the slow
    outliers are the point (ADR 0040).
    """
    selects = []
    for column in LATENCY_COLUMNS.values():
        name = sql.Identifier(column)
        selects.append(
            sql.SQL(
                "count({c}), percentile_cont(0.5) WITHIN GROUP (ORDER BY {c}),"
                " percentile_cont(0.95) WITHIN GROUP (ORDER BY {c}), max({c})"
            ).format(c=name)
        )
    row = conn.execute(
        sql.SQL("SELECT {} FROM queries").format(sql.SQL(", ").join(selects))
    ).fetchone()
    result: dict[str, dict] = {}
    for index, key in enumerate(LATENCY_COLUMNS):
        n, p50, p95, largest = row[index * 4 : index * 4 + 4]
        too_small = n < MIN_SAMPLES
        result[key] = {
            "n": n,
            "p50_ms": _rounded(p50, 1),
            "p95_ms": None if too_small else _rounded(p95, 1),
            "max_ms": largest,
            "too_small": too_small,
        }
    return result


def _providers(conn: psycopg.Connection) -> dict:
    """Which provider answered, and how often a question retried or fell back."""
    answered = conn.execute(
        "SELECT provider, count(*) FROM queries WHERE provider IS NOT NULL"
        " GROUP BY provider ORDER BY count(*) DESC, provider"
    ).fetchall()
    n, retried, fell_back = conn.execute(
        """
        SELECT count(llm_attempts),
               count(*) FILTER (WHERE llm_attempts > 1),
               count(*) FILTER (WHERE llm_fallback)
        FROM queries
        """
    ).fetchone()
    return {
        "n": n,
        "answered_by": {provider: count for provider, count in answered},
        "retried": retried,
        "fell_back": fell_back,
    }


def get_stats(conn: psycopg.Connection) -> dict:
    """Summary of every recorded question.

    `count` covers every row. The median and the averages skip NULLs (a stream
    that never finished has no latency; a question filtered to "I don't know"
    has no top score). The thumbs-up rate is over rows that have a vote. The older
    keys are unchanged; `timings` and `llm` are added by ADR 0040.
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
        "min_samples": MIN_SAMPLES,
        "timings": _distributions(conn),
        "llm": _providers(conn),
    }
