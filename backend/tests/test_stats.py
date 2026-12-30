"""Feedback and stats endpoint tests (ADR 0018). Offline, test database."""

import psycopg
import pytest
from conftest import TEST_API_KEY
from fastapi.testclient import TestClient
from test_ask import parse_sse

EMPTY_STATS = {
    "count": 0,
    "median_latency_ms": None,
    "avg_top_score": None,
    "thumbs_up_rate": None,
}


def old_keys(stats: dict) -> dict:
    """The four keys that existed before ADR 0040; they must keep their meaning."""
    return {key: stats[key] for key in EMPTY_STATS}


def add_query(
    db: psycopg.Connection,
    latency_ms: int | None = None,
    top_score: float | None = None,
    thumbs: int | None = None,
) -> int:
    return db.execute(
        "INSERT INTO queries (question, latency_ms, top_score, thumbs) "
        "VALUES ('q', %s, %s, %s) RETURNING id",
        (latency_ms, top_score, thumbs),
    ).fetchone()[0]


def thumbs_of(db: psycopg.Connection, query_id: int) -> int | None:
    row = db.execute("SELECT thumbs FROM queries WHERE id = %s", (query_id,))
    return row.fetchone()[0]


def feedback(client: TestClient, query_id: int | str, body: dict):
    return client.post(f"/api/queries/{query_id}/feedback", json=body)


@pytest.mark.parametrize("vote", [1, -1])
def test_feedback_sets_thumbs(
    client: TestClient, db: psycopg.Connection, vote: int
) -> None:
    query_id = add_query(db)

    response = feedback(client, query_id, {"thumbs": vote})

    assert response.status_code == 200
    assert response.json() == {"id": query_id, "thumbs": vote}
    assert thumbs_of(db, query_id) == vote


def test_the_last_vote_wins(client: TestClient, db: psycopg.Connection) -> None:
    query_id = add_query(db)
    other_id = add_query(db)

    feedback(client, query_id, {"thumbs": 1})
    assert thumbs_of(db, query_id) == 1
    feedback(client, query_id, {"thumbs": -1})
    assert thumbs_of(db, query_id) == -1
    assert feedback(client, query_id, {"thumbs": -1}).status_code == 200
    assert thumbs_of(db, query_id) == -1
    assert thumbs_of(db, other_id) is None


def test_feedback_for_an_unknown_id_is_404_and_changes_nothing(
    client: TestClient, db: psycopg.Connection
) -> None:
    existing_id = add_query(db)

    response = feedback(client, existing_id + 1000, {"thumbs": 1})

    assert response.status_code == 404
    assert response.json() == {"detail": "Query not found."}
    assert db.execute("SELECT count(*) FROM queries").fetchone()[0] == 1
    assert thumbs_of(db, existing_id) is None


@pytest.mark.parametrize(
    "body",
    [
        {"thumbs": 0},
        {"thumbs": 2},
        {"thumbs": -2},
        {"thumbs": "1"},
        {"thumbs": True},
        {"thumbs": False},
        {"thumbs": 1.0},
        {"thumbs": 1.5},
        {"thumbs": None},
        {"thumbs": [1]},
        {},
        {"vote": 1},
    ],
)
def test_an_invalid_body_is_422_and_changes_nothing(
    client: TestClient, db: psycopg.Connection, body: dict
) -> None:
    query_id = add_query(db, thumbs=-1)

    response = feedback(client, query_id, body)

    assert response.status_code == 422
    assert thumbs_of(db, query_id) == -1


def test_a_body_that_is_not_json_is_422(
    client: TestClient, db: psycopg.Connection
) -> None:
    query_id = add_query(db)

    response = client.post(f"/api/queries/{query_id}/feedback", content=b"not json")

    assert response.status_code == 422
    assert thumbs_of(db, query_id) is None


@pytest.mark.parametrize("bad_id", ["0", "-1", "abc", "1.5", str(2**63)])
def test_an_invalid_id_is_422_not_a_server_error(
    client: TestClient, bad_id: str
) -> None:
    assert feedback(client, bad_id, {"thumbs": 1}).status_code == 422


def test_stats_on_an_empty_database(client: TestClient) -> None:
    response = client.get("/api/stats")

    assert response.status_code == 200
    assert old_keys(response.json()) == EMPTY_STATS


def test_stats_with_mixed_null_rows(client: TestClient, db: psycopg.Connection) -> None:
    add_query(db, latency_ms=100, top_score=0.8, thumbs=1)
    add_query(db, latency_ms=200, top_score=0.6, thumbs=-1)
    add_query(db, latency_ms=400, top_score=None, thumbs=None)
    add_query(db, latency_ms=None, top_score=0.7, thumbs=1)
    add_query(db, latency_ms=300, top_score=None, thumbs=None)
    add_query(db)

    stats = client.get("/api/stats").json()

    assert stats["count"] == 6
    assert stats["median_latency_ms"] == 250.0
    assert stats["avg_top_score"] == pytest.approx(0.7, abs=1e-4)
    assert stats["thumbs_up_rate"] == pytest.approx(2 / 3, abs=1e-4)


def test_the_median_of_an_odd_number_of_latencies_is_the_middle_value(
    client: TestClient, db: psycopg.Connection
) -> None:
    for latency in (900, 100, 300):
        add_query(db, latency_ms=latency)

    assert client.get("/api/stats").json()["median_latency_ms"] == 300.0


def test_no_votes_means_a_null_rate_but_all_down_votes_mean_zero(
    client: TestClient, db: psycopg.Connection
) -> None:
    add_query(db, latency_ms=10, top_score=0.9)

    unvoted = client.get("/api/stats").json()
    assert unvoted["count"] == 1
    assert unvoted["thumbs_up_rate"] is None

    add_query(db, thumbs=-1)
    assert client.get("/api/stats").json()["thumbs_up_rate"] == 0.0


def test_rows_with_only_nulls_leave_the_averages_null(
    client: TestClient, db: psycopg.Connection
) -> None:
    add_query(db)

    assert old_keys(client.get("/api/stats").json()) == {**EMPTY_STATS, "count": 1}


def test_feedback_shows_up_in_stats_after_a_real_ask(client: TestClient) -> None:
    ask = client.post("/api/ask", json={"question": "Anything?"})
    query_id = parse_sse(ask.text)[-1][1]["query_id"]

    assert feedback(client, query_id, {"thumbs": 1}).status_code == 200

    stats = client.get("/api/stats").json()
    assert stats["count"] == 1
    assert stats["thumbs_up_rate"] == 1.0
    assert stats["avg_top_score"] is None
    assert stats["median_latency_ms"] is not None


@pytest.mark.parametrize("headers", [{}, {"X-API-Key": "wrong"}])
def test_stats_needs_the_key(anon_client: TestClient, headers: dict) -> None:
    response = anon_client.get("/api/stats", headers=headers)

    assert response.status_code == 401
    assert "count" not in response.json()


@pytest.mark.parametrize("headers", [{}, {"X-API-Key": "wrong"}])
def test_feedback_needs_the_key_and_changes_nothing_without_it(
    anon_client: TestClient, db: psycopg.Connection, headers: dict
) -> None:
    query_id = add_query(db)

    response = anon_client.post(
        f"/api/queries/{query_id}/feedback", json={"thumbs": 1}, headers=headers
    )

    assert response.status_code == 401
    assert thumbs_of(db, query_id) is None


def test_both_endpoints_work_with_the_right_key(
    anon_client: TestClient, db: psycopg.Connection
) -> None:
    query_id = add_query(db)
    headers = {"X-API-Key": TEST_API_KEY}

    voted = anon_client.post(
        f"/api/queries/{query_id}/feedback", json={"thumbs": 1}, headers=headers
    )
    stats = anon_client.get("/api/stats", headers=headers)

    assert voted.status_code == 200
    assert stats.status_code == 200
    assert stats.json()["thumbs_up_rate"] == 1.0


def add_timed(
    db: psycopg.Connection,
    ttft_ms: int | None,
    provider: str | None = None,
    attempts: int | None = None,
    fell_back: bool | None = None,
) -> None:
    db.execute(
        "INSERT INTO queries (question, latency_ms, ttft_ms, provider, llm_attempts,"
        " llm_fallback) VALUES ('q', 1000, %s, %s, %s, %s)",
        (ttft_ms, provider, attempts, fell_back),
    )


def test_below_twenty_samples_the_p95_is_withheld_and_marked_too_small(
    client: TestClient, db: psycopg.Connection
) -> None:
    for value in range(100, 1300, 100):
        add_timed(db, value)

    stats = client.get("/api/stats").json()

    assert stats["min_samples"] == 20
    assert stats["timings"]["ttft"] == {
        "n": 12,
        "p50_ms": 650.0,
        "p95_ms": None,
        "max_ms": 1200,
        "too_small": True,
    }


def test_from_twenty_samples_the_p95_is_shown(
    client: TestClient, db: psycopg.Connection
) -> None:
    for value in range(100, 2100, 100):
        add_timed(db, value)

    ttft = client.get("/api/stats").json()["timings"]["ttft"]

    assert ttft == {
        "n": 20,
        "p50_ms": 1050.0,
        "p95_ms": 1905.0,
        "max_ms": 2000,
        "too_small": False,
    }


def test_rows_without_a_stage_are_not_counted_for_it(
    client: TestClient, db: psycopg.Connection
) -> None:
    add_timed(db, 400)
    add_timed(db, None)
    add_query(db)

    timings = client.get("/api/stats").json()["timings"]

    assert timings["ttft"]["n"] == 1
    assert timings["latency"]["n"] == 2
    assert timings["rerank"] == {
        "n": 0,
        "p50_ms": None,
        "p95_ms": None,
        "max_ms": None,
        "too_small": True,
    }


def test_the_stats_count_providers_retries_and_fallbacks(
    client: TestClient, db: psycopg.Connection
) -> None:
    add_timed(db, 100, "grok", 1, False)
    add_timed(db, 100, "grok", 2, False)
    add_timed(db, 100, "gemini", 3, True)
    add_timed(db, None)

    llm = client.get("/api/stats").json()["llm"]

    assert llm == {
        "n": 3,
        "answered_by": {"grok": 2, "gemini": 1},
        "retried": 2,
        "fell_back": 1,
    }
