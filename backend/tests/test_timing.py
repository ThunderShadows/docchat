"""Per-query timings, provider and attempts, and the log line (ADR 0040). Offline."""

import json
import logging
from collections.abc import Iterator

import psycopg
import pytest
from test_ask import PARAGRAPHS, parse_sse
from test_llm import Scripted, chain

from app.ask import start_ask
from app.embeddings import FakeEmbedder
from app.ingestion import ingest_document
from app.llm import FakeLlm, LlmUnavailableError, ProviderError, stream_traced
from app.timing import QueryTiming, TimedEmbedder, timing_log

QUESTION = PARAGRAPHS[0]
TIMING_COLUMNS = (
    "embed_ms, retrieve_ms, rerank_ms, ttft_ms, llm_ms, provider, llm_attempts,"
    " llm_fallback, latency_ms"
)
EVENT_KEYS = {
    "embed_ms",
    "retrieve_ms",
    "rerank_ms",
    "ttft_ms",
    "llm_ms",
    "total_ms",
    "provider",
    "llm_attempts",
    "llm_fallback",
}


@pytest.fixture
def animals(db: psycopg.Connection) -> None:
    ingest_document(
        db,
        FakeEmbedder(),
        "animals.txt",
        "\n\n".join(PARAGRAPHS).encode(),
        chunk_size=120,
        chunk_overlap=0,
    )


class SecondFirst:
    """A reranker that puts the second candidate first."""

    def score(self, query: str, documents: list[str]) -> list[float]:
        return [1.0 if i == 1 else 0.0 for i in range(len(documents))]


class BreaksAfterOnePiece:
    def stream(self, system: str, user: str) -> Iterator[str]:
        yield "Hi "
        raise RuntimeError("boom")


class Lines(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.lines: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.lines.append(record.getMessage())


@pytest.fixture
def lines() -> Iterator[list[str]]:
    handler = Lines()
    old_level = timing_log.level
    timing_log.addHandler(handler)
    timing_log.setLevel(logging.INFO)
    yield handler.lines
    timing_log.removeHandler(handler)
    timing_log.setLevel(old_level)


def run(db: psycopg.Connection, llm, question: str = QUESTION, **options):
    options.setdefault("min_score", 0.55)
    stream = start_ask(db, FakeEmbedder(), llm, question, 5, **options)
    return parse_sse("".join(stream.events()))


def row(db: psycopg.Connection) -> tuple:
    return db.execute(f"SELECT {TIMING_COLUMNS} FROM queries").fetchone()


def test_a_finished_answer_stores_every_stage(
    db: psycopg.Connection, animals: None
) -> None:
    events = run(db, FakeLlm("Cats sleep a lot [1]."))

    embed, retrieve, rerank, ttft, llm_ms, provider, attempts, fallback, total = row(db)
    assert embed >= 0
    assert retrieve >= 0
    assert rerank is None
    assert 0 <= ttft <= total
    assert 0 <= llm_ms <= total
    assert (provider, attempts, fallback) == (None, None, None)
    done = events[-1][1]
    assert set(done["timings"]) == EVENT_KEYS
    assert done["timings"]["total_ms"] == done["latency_ms"] == total
    assert done["timings"]["ttft_ms"] == ttft


def test_a_question_with_no_hits_has_no_model_timings(
    db: psycopg.Connection, animals: None
) -> None:
    llm = FakeLlm()

    events = run(db, llm, min_score=1.01)

    assert llm.calls == []
    embed, retrieve, rerank, ttft, llm_ms, provider, attempts, fallback, _ = row(db)
    assert embed is not None
    assert retrieve is not None
    assert (rerank, ttft, llm_ms, provider, attempts, fallback) == (None,) * 6
    assert events[-1][1]["timings"]["ttft_ms"] is None


def test_the_rerank_stage_is_timed_only_when_it_ran(
    db: psycopg.Connection, animals: None
) -> None:
    run(db, FakeLlm("ok"), min_score=None, reranker=SecondFirst())

    assert row(db)[2] is not None


def test_the_answering_provider_and_one_attempt_are_recorded(
    db: psycopg.Connection, animals: None
) -> None:
    llm, _ = chain(Scripted(["Hel", "lo"]), Scripted(["unused"]))

    run(db, llm)

    _, _, _, _, _, provider, attempts, fallback, _ = row(db)
    assert (provider, attempts, fallback) == ("p0", 1, False)


def test_a_retry_on_the_same_provider_counts_as_a_second_attempt(
    db: psycopg.Connection, animals: None
) -> None:
    failure = ProviderError("p0", "HTTP 503", status=503, retryable=True)
    llm, _ = chain(Scripted(failure, ["Hi"]))

    run(db, llm)

    _, _, _, _, _, provider, attempts, fallback, _ = row(db)
    assert (provider, attempts, fallback) == ("p0", 2, False)


def test_a_fallback_to_the_second_provider_is_visible(
    db: psycopg.Connection, animals: None
) -> None:
    failure = ProviderError("p0", "HTTP 503", status=503, retryable=True)
    llm, _ = chain(Scripted(failure, failure), Scripted(["Hi"]))

    events = run(db, llm)

    _, _, _, ttft, _, provider, attempts, fallback, _ = row(db)
    assert (provider, attempts, fallback) == ("p1", 3, True)
    assert ttft is not None
    assert events[-1][1]["timings"]["llm_fallback"] is True


def test_when_every_provider_fails_the_attempts_are_still_stored(
    db: psycopg.Connection, animals: None
) -> None:
    failure = ProviderError("p", "HTTP 400", status=400, retryable=False)
    llm, _ = chain(Scripted(failure), Scripted(failure))

    with pytest.raises(LlmUnavailableError):
        run(db, llm)

    _, _, _, ttft, llm_ms, provider, attempts, fallback, _ = row(db)
    assert (ttft, provider, fallback) == (None, None, None)
    assert attempts == 2
    assert llm_ms is not None


def test_stream_traced_on_a_plain_model_reports_no_attempts() -> None:
    pieces, trace = stream_traced(FakeLlm("a b"), "s", "u")

    assert "".join(pieces) == "a b"
    assert (trace.provider, trace.attempts, trace.fell_back) == (None, 0, False)


def test_one_log_line_per_question_without_the_question_or_a_key(
    db: psycopg.Connection, animals: None, lines: list[str]
) -> None:
    run(db, FakeLlm("Cats sleep a lot [1]."))

    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["event"] == "ask"
    assert record["outcome"] == "ok"
    assert record["hits"] == 1
    assert set(record) == {"event", "query_id", "hits", "outcome", *EVENT_KEYS}
    assert QUESTION not in lines[0]
    assert "question" not in record


def test_a_failure_after_the_first_token_logs_one_error_line(
    db: psycopg.Connection, animals: None, lines: list[str]
) -> None:
    events = run(db, BreaksAfterOnePiece())

    assert events[-1][0] == "error"
    assert len(lines) == 1
    assert json.loads(lines[0])["outcome"] == "error"


def test_an_unavailable_model_logs_one_line_and_stores_the_row(
    db: psycopg.Connection, animals: None, lines: list[str]
) -> None:
    failure = ProviderError("p", "HTTP 400", status=400, retryable=False)
    llm, _ = chain(Scripted(failure))

    with pytest.raises(LlmUnavailableError):
        run(db, llm)

    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["outcome"] == "unavailable"
    assert record["llm_attempts"] == 1


def test_the_timed_embedder_adds_up_query_time_and_passes_documents_through() -> None:
    timed = TimedEmbedder(FakeEmbedder())

    assert timed.embed_documents(["a"]) == FakeEmbedder().embed_documents(["a"])
    assert timed.seconds == 0.0
    timed.embed_query("a")
    timed.embed_query("b")
    assert timed.seconds > 0.0


def test_the_event_payload_has_exactly_the_agreed_keys() -> None:
    assert set(QueryTiming(query_id=1).event_payload()) == EVENT_KEYS
