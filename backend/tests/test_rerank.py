"""Reranker tests (ADR 0039). Offline: a mock HTTP transport, hand-made vectors, the test database."""

import json
import logging
import math

import httpx
import psycopg
import pytest
from pgvector import Vector
from pydantic import ValidationError

from app.ask import start_ask
from app.config import Settings
from app.llm import FakeLlm
from app.rerank import (
    COHERE_RERANK_URL,
    JINA_RERANK_URL,
    CohereReranker,
    JinaReranker,
    RerankError,
    get_reranker,
    rerank_hits,
    retrieve_reranked,
)
from app.retrieval import Hit

DIM = 768
KEY = "test-key-not-a-secret-1234"


def unit(index: int) -> list[float]:
    vector = [0.0] * DIM
    vector[index] = 1.0
    return vector


def at_cosine(value: float) -> list[float]:
    vector = [0.0] * DIM
    vector[0], vector[1] = value, math.sqrt(1 - value * value)
    return vector


class FixedEmbedder:
    def __init__(self, vector: list[float]) -> None:
        self.vector = vector

    def embed_query(self, text: str) -> list[float]:
        return self.vector


class ScriptedReranker:
    def __init__(self, scores: list[float] | None = None, error: str | None = None):
        self.scores = scores
        self.error = error
        self.calls: list[tuple[str, list[str]]] = []

    def score(self, query: str, documents: list[str]) -> list[float]:
        self.calls.append((query, documents))
        if self.error:
            raise RerankError(self.error)
        if self.scores is not None:
            return self.scores
        return [float(len(documents) - i) for i in range(len(documents))]


def make_hit(number: int, score: float) -> Hit:
    return Hit(number, 1, "t.txt", 1, f"chunk {number}", score)


def jina(handler, timeout: float = 3.0) -> JinaReranker:
    client = httpx.Client(transport=httpx.MockTransport(handler))
    return JinaReranker(KEY, "jina-reranker-v3.5", timeout, client=client)


def ok(results: list[dict]):
    return lambda request: httpx.Response(200, json={"results": results})


def test_jina_sends_the_documented_request_and_returns_scores_in_document_order() -> (
    None
):
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(
            200,
            json={
                "results": [
                    {"index": 2, "relevance_score": 0.9},
                    {"index": 0, "relevance_score": 0.1},
                    {"index": 1, "relevance_score": 0.5},
                ]
            },
        )

    scores = jina(handler).score("a question", ["x", "y", "z"])

    assert scores == [0.1, 0.5, 0.9]
    request = seen[0]
    assert request.method == "POST"
    assert str(request.url) == JINA_RERANK_URL
    assert request.headers["Authorization"] == f"Bearer {KEY}"
    assert json.loads(request.content) == {
        "model": "jina-reranker-v3.5",
        "query": "a question",
        "documents": ["x", "y", "z"],
        "top_n": 3,
        "return_documents": False,
    }


@pytest.mark.parametrize(
    ("status", "reason"),
    [
        (429, "rate_limited"),
        (500, "server_error"),
        (503, "server_error"),
        (401, "http_error"),
        (422, "http_error"),
    ],
)
def test_http_errors_become_labelled_rerank_errors(status: int, reason: str) -> None:
    reranker = jina(lambda request: httpx.Response(status, json={"detail": "no"}))
    with pytest.raises(RerankError) as caught:
        reranker.score("q", ["x", "y"])
    assert caught.value.reason == reason


def test_a_timeout_and_a_network_failure_are_labelled() -> None:
    def slow(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("too slow", request=request)

    def down(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("no route", request=request)

    with pytest.raises(RerankError) as timed_out:
        jina(slow).score("q", ["x", "y"])
    with pytest.raises(RerankError) as unreachable:
        jina(down).score("q", ["x", "y"])
    assert timed_out.value.reason == "timeout"
    assert unreachable.value.reason == "network"


@pytest.mark.parametrize(
    "handler",
    [
        lambda request: httpx.Response(200, text="not json"),
        lambda request: httpx.Response(200, json={}),
        lambda request: httpx.Response(200, json={"results": "no"}),
        ok([{"index": 0}, {"index": 1, "relevance_score": 0.2}]),
        ok([{"index": 0, "relevance_score": 0.1}]),
        ok(
            [
                {"index": 0, "relevance_score": 0.1},
                {"index": 0, "relevance_score": 0.2},
            ]
        ),
        ok(
            [
                {"index": 0, "relevance_score": 0.1},
                {"index": 5, "relevance_score": 0.2},
            ]
        ),
        ok(
            [
                {"index": True, "relevance_score": 0.1},
                {"index": 1, "relevance_score": 0.2},
            ]
        ),
        ok(
            [
                {"index": 0, "relevance_score": "high"},
                {"index": 1, "relevance_score": 0.2},
            ]
        ),
        lambda request: httpx.Response(
            200,
            content=b'{"results":[{"index":0,"relevance_score":NaN},'
            b'{"index":1,"relevance_score":0.2}]}',
        ),
    ],
)
def test_a_response_that_is_not_one_score_per_document_is_a_bad_response(
    handler,
) -> None:
    with pytest.raises(RerankError) as caught:
        jina(handler).score("q", ["x", "y"])
    assert caught.value.reason == "bad_response"


def test_a_missing_key_is_refused_up_front() -> None:
    with pytest.raises(ValueError, match="key"):
        JinaReranker("", "m", 3.0)


def test_rerank_orders_by_rerank_score_keeps_cosine_and_cuts_to_k() -> None:
    hits = [make_hit(i, 0.9 - i * 0.05) for i in range(6)]
    reranker = ScriptedReranker([0.1, 0.2, 0.9, 0.3, 0.8, 0.0])

    outcome = rerank_hits(hits, "q", reranker, k=3)

    assert [h.chunk_id for h in outcome.hits] == [2, 4, 3]
    assert [h.rerank_score for h in outcome.hits] == [0.9, 0.8, 0.3]
    assert [h.score for h in outcome.hits] == [
        hits[2].score,
        hits[4].score,
        hits[3].score,
    ]
    assert outcome.called and outcome.fallback is None
    assert reranker.calls == [("q", [h.text for h in hits])]


def test_equal_rerank_scores_keep_the_cosine_order() -> None:
    hits = [make_hit(i, 0.9 - i * 0.05) for i in range(4)]
    outcome = rerank_hits(hits, "q", ScriptedReranker([0.5] * 4), k=4)
    assert [h.chunk_id for h in outcome.hits] == [0, 1, 2, 3]


@pytest.mark.parametrize(
    "reason", ["timeout", "rate_limited", "server_error", "bad_response"]
)
def test_any_failure_keeps_the_cosine_order_and_says_why(
    reason: str, caplog: pytest.LogCaptureFixture
) -> None:
    hits = [make_hit(i, 0.9 - i * 0.05) for i in range(6)]
    with caplog.at_level(logging.WARNING, logger="app.rerank"):
        outcome = rerank_hits(hits, "q", ScriptedReranker(error=reason), k=5)

    assert [h.chunk_id for h in outcome.hits] == [0, 1, 2, 3, 4]
    assert all(h.rerank_score is None for h in outcome.hits)
    assert outcome.called and outcome.fallback == reason
    assert reason in caplog.text


def test_the_wrong_number_of_scores_falls_back() -> None:
    hits = [make_hit(i, 0.9 - i * 0.05) for i in range(3)]
    outcome = rerank_hits(hits, "q", ScriptedReranker([0.1, 0.2]), k=3)
    assert outcome.fallback == "bad_response"
    assert [h.chunk_id for h in outcome.hits] == [0, 1, 2]


def test_a_failed_http_call_never_logs_the_key(
    caplog: pytest.LogCaptureFixture,
) -> None:
    reranker = jina(lambda request: httpx.Response(401, json={"detail": KEY}))
    hits = [make_hit(i, 0.9 - i * 0.05) for i in range(3)]
    with caplog.at_level(logging.DEBUG):
        outcome = rerank_hits(hits, "q", reranker, k=3)
    assert outcome.fallback == "http_error"
    assert KEY not in caplog.text


def test_fewer_than_two_hits_make_no_call() -> None:
    reranker = ScriptedReranker()
    assert rerank_hits([], "q", reranker, k=5).hits == []
    one = rerank_hits([make_hit(1, 0.8)], "q", reranker, k=5)
    assert [h.chunk_id for h in one.hits] == [1]
    assert not one.called
    assert reranker.calls == []


COSINES = [0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6, 0.5, 0.4]


@pytest.fixture
def ranked_chunks(db: psycopg.Connection) -> list[int]:
    """Ten chunks whose cosine to e0 falls from 0.95 to 0.4; chunk 7 sits at 0.60."""
    document_id = db.execute(
        "INSERT INTO documents (filename, file_type, page_count, sha256) "
        "VALUES ('t.txt', 'txt', 1, %s) RETURNING id",
        ("b" * 64,),
    ).fetchone()[0]
    ids = []
    for index, cosine in enumerate(COSINES):
        ids.append(
            db.execute(
                "INSERT INTO chunks (document_id, page, chunk_index, content, embedding) "
                "VALUES (%s, 1, %s, %s, %s) RETURNING id",
                (document_id, index, f"chunk text {index}", Vector(at_cosine(cosine))),
            ).fetchone()[0]
        )
    return ids


def test_the_gate_runs_on_cosine_before_the_reranker_sees_anything(
    db: psycopg.Connection, ranked_chunks: list[int]
) -> None:
    reranker = ScriptedReranker()

    outcome = retrieve_reranked(
        db, FixedEmbedder(unit(0)), "q", reranker, k=5, min_score=0.55, candidates=20
    )

    sent = reranker.calls[0][1]
    assert sent == [f"chunk text {i}" for i in range(8)]
    assert all(h.score >= 0.55 for h in outcome.hits)


def test_a_reranker_can_bring_a_lower_ranked_chunk_into_the_top_five(
    db: psycopg.Connection, ranked_chunks: list[int]
) -> None:
    scores = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.99]
    outcome = retrieve_reranked(
        db,
        FixedEmbedder(unit(0)),
        "q",
        ScriptedReranker(scores),
        k=5,
        min_score=0.55,
        candidates=20,
    )

    assert outcome.hits[0].chunk_id == ranked_chunks[7]
    assert outcome.hits[0].score == pytest.approx(0.6)
    assert outcome.hits[0].rerank_score == 0.99
    assert len(outcome.hits) == 5


def test_nothing_above_the_minimum_means_no_hits_and_no_rerank_call(
    db: psycopg.Connection, ranked_chunks: list[int]
) -> None:
    reranker = ScriptedReranker()
    outcome = retrieve_reranked(
        db, FixedEmbedder(unit(5)), "q", reranker, k=5, min_score=0.55, candidates=20
    )
    assert outcome.hits == []
    assert not outcome.called
    assert reranker.calls == []


def test_the_candidate_count_limits_how_many_are_sent(
    db: psycopg.Connection, ranked_chunks: list[int]
) -> None:
    reranker = ScriptedReranker()
    retrieve_reranked(
        db, FixedEmbedder(unit(0)), "q", reranker, k=2, min_score=0.55, candidates=4
    )
    assert len(reranker.calls[0][1]) == 4


def test_start_ask_stores_the_best_cosine_of_the_sources_shown_not_of_the_first_one(
    db: psycopg.Connection, ranked_chunks: list[int]
) -> None:
    scores = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.99]
    stream = start_ask(
        db,
        FixedEmbedder(unit(0)),
        FakeLlm(),
        "q",
        5,
        0.55,
        reranker=ScriptedReranker(scores),
        rerank_candidates=20,
    )
    events = "".join(stream.events())

    assert "chunk text 7" in events
    row = db.execute("SELECT top_score FROM queries ORDER BY id DESC").fetchone()
    assert row[0] == pytest.approx(0.8)


def make_settings(**overrides: object) -> Settings:
    return Settings(
        _env_file=None,
        database_url="postgresql://x",
        embedder="fake",
        llm="fake",
        **overrides,
    )


def test_the_reranker_is_off_by_default_and_builds_nothing() -> None:
    settings = make_settings()
    assert settings.reranker == "none"
    assert get_reranker(settings) is None


def test_jina_needs_a_key_vector_retrieval_and_enough_candidates() -> None:
    with pytest.raises(ValidationError, match="JINA_API_KEY"):
        make_settings(reranker="jina")
    with pytest.raises(ValidationError, match="RETRIEVAL_MODE"):
        make_settings(reranker="jina", jina_api_key=KEY, retrieval_mode="hybrid")
    with pytest.raises(ValidationError, match="RERANK_CANDIDATES"):
        make_settings(reranker="jina", jina_api_key=KEY, rerank_candidates=3)
    assert isinstance(
        get_reranker(make_settings(reranker="jina", jina_api_key=KEY)), JinaReranker
    )


def cohere(handler, timeout: float = 3.0) -> CohereReranker:
    client = httpx.Client(transport=httpx.MockTransport(handler))
    return CohereReranker(KEY, "rerank-v3.5", timeout, client=client)


def test_cohere_sends_the_v2_request_and_returns_scores_in_document_order() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(
            200,
            json={
                "id": "abc",
                "results": [
                    {"index": 1, "relevance_score": 0.7},
                    {"index": 0, "relevance_score": 0.2},
                ],
                "meta": {"api_version": {"version": "2"}},
            },
        )

    scores = cohere(handler).score("a question", ["x", "y"])

    assert scores == [0.2, 0.7]
    request = seen[0]
    assert request.method == "POST"
    assert str(request.url) == COHERE_RERANK_URL
    assert request.headers["Authorization"] == f"Bearer {KEY}"
    assert json.loads(request.content) == {
        "model": "rerank-v3.5",
        "query": "a question",
        "documents": ["x", "y"],
        "top_n": 2,
    }


@pytest.mark.parametrize(
    ("status", "reason"),
    [
        (429, "rate_limited"),
        (500, "server_error"),
        (401, "http_error"),
        (400, "http_error"),
    ],
)
def test_cohere_http_errors_use_the_same_labels(status: int, reason: str) -> None:
    reranker = cohere(lambda request: httpx.Response(status, json={"message": "no"}))
    with pytest.raises(RerankError) as caught:
        reranker.score("q", ["x", "y"])
    assert caught.value.reason == reason


def test_cohere_timeouts_and_bad_bodies_are_labelled() -> None:
    def slow(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("too slow", request=request)

    with pytest.raises(RerankError) as timed_out:
        cohere(slow).score("q", ["x", "y"])
    with pytest.raises(RerankError) as bad:
        cohere(
            lambda request: httpx.Response(200, json={"results": [{"index": 0}]})
        ).score("q", ["x", "y"])
    assert timed_out.value.reason == "timeout"
    assert bad.value.reason == "bad_response"


def test_cohere_needs_a_key_and_the_settings_check_it() -> None:
    with pytest.raises(ValueError, match="key"):
        CohereReranker("", "m", 3.0)
    with pytest.raises(ValidationError, match="COHERE_API_KEY"):
        make_settings(reranker="cohere", jina_api_key=KEY)
    with pytest.raises(ValidationError, match="RETRIEVAL_MODE"):
        make_settings(reranker="cohere", cohere_api_key=KEY, retrieval_mode="hybrid")
    built = get_reranker(make_settings(reranker="cohere", cohere_api_key=KEY))
    assert isinstance(built, CohereReranker)
