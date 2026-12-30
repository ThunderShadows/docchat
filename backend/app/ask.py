"""The ask flow: retrieve, prompt, stream the answer, record the query (ADR 0015, 0040)."""

import json
import logging
import time
from collections.abc import Iterator

import psycopg

from app.embeddings import Embedder
from app.llm import CallTrace, Llm, LlmUnavailableError, stream_traced
from app.prompts import NO_ANSWER_MESSAGE, build_prompt
from app.rerank import Reranker, retrieve_reranked
from app.retrieval import Hit, RetrievalMode, retrieve
from app.timing import QueryTiming, TimedEmbedder, milliseconds

logger = logging.getLogger(__name__)

GENERIC_ERROR_MESSAGE = "Something went wrong while answering. Please try again."


def sse(event: str, data: dict) -> str:
    """One server-sent event. json.dumps escapes newlines, so `data:` is one line."""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def is_no_answer(parts: list[str]) -> bool:
    """True when the finished answer is exactly `NO_ANSWER_MESSAGE` (ADR 0037).

    Leading and trailing whitespace is ignored; extra words or a changed wording are not
    a match, so a refusal in the model's own words stays an ordinary answer.
    """
    return "".join(parts).strip() == NO_ANSWER_MESSAGE


def _sources_payload(hits: list[Hit]) -> dict:
    return {
        "sources": [
            {
                "id": number,
                "filename": hit.filename,
                "page": hit.page,
                "text": hit.text,
                "score": round(hit.score, 4),
            }
            for number, hit in enumerate(hits, start=1)
        ]
    }


class AskStream:
    """A prepared answer. `events()` yields the SSE text and records the outcome."""

    def __init__(
        self,
        conn: psycopg.Connection,
        query_id: int,
        started: float,
        hits: list[Hit],
        first: str | None,
        rest: Iterator[str] | None,
        timing: QueryTiming | None = None,
        llm_started: float | None = None,
        trace: CallTrace | None = None,
    ) -> None:
        self._conn = conn
        self._query_id = query_id
        self._started = started
        self._hits = hits
        self._first = first
        self._rest = rest
        self._top_score = _best_score(hits)
        self._timing = timing or QueryTiming(query_id=query_id, hits=len(hits))
        self._llm_started = llm_started
        self._trace = trace or CallTrace()

    def _finish(self, parts: list[str], outcome: str = "ok") -> int:
        """Write the answer so far, the timings and the best score to the row."""
        timing = self._timing
        timing.outcome = outcome
        timing.total_ms = _elapsed_ms(self._started)
        if self._llm_started is not None:
            timing.llm_ms = _elapsed_ms(self._llm_started)
        _apply_trace(timing, self._trace)
        _update_row(
            self._conn,
            self._query_id,
            "".join(parts) if parts else None,
            timing.total_ms,
            self._top_score,
            timing,
        )
        timing.log()
        return timing.total_ms

    def _pieces(self) -> Iterator[str]:
        if not self._hits:
            yield NO_ANSWER_MESSAGE
            return
        if self._first is not None:
            yield self._first
        if self._rest is not None:
            yield from self._rest

    def events(self) -> Iterator[str]:
        yield sse("sources", _sources_payload(self._hits))
        parts: list[str] = []
        try:
            for piece in self._pieces():
                parts.append(piece)
                yield sse("token", {"token": piece})
        except LlmUnavailableError as exc:
            self._finish(parts, "error")
            yield sse("error", {"message": str(exc)})
            return
        except Exception:
            logger.exception("ask stream failed (query %s)", self._query_id)
            self._finish(parts, "error")
            yield sse("error", {"message": GENERIC_ERROR_MESSAGE})
            return
        latency_ms = self._finish(parts)
        yield sse(
            "done",
            {
                "query_id": self._query_id,
                "latency_ms": latency_ms,
                "top_score": None
                if self._top_score is None
                else round(self._top_score, 4),
                "no_answer": is_no_answer(parts),
                "timings": self._timing.event_payload(),
            },
        )


def _best_score(hits: list[Hit]) -> float | None:
    """The highest raw cosine among the hits; a reranker can put another chunk first."""
    return max((hit.score for hit in hits), default=None)


def _elapsed_ms(started: float) -> int:
    return milliseconds(time.perf_counter() - started)


def _apply_trace(timing: QueryTiming, trace: CallTrace) -> None:
    """Copy which provider answered and how many attempts it took; untraced models stay NULL."""
    timing.provider = trace.provider
    timing.llm_attempts = trace.attempts or None
    timing.llm_fallback = trace.fell_back if trace.provider else None


def _update_row(
    conn: psycopg.Connection,
    query_id: int,
    answer: str | None,
    latency_ms: int,
    top_score: float | None,
    timing: QueryTiming,
) -> None:
    conn.execute(
        """
        UPDATE queries
        SET answer = %s, latency_ms = %s, top_score = %s,
            embed_ms = %s, retrieve_ms = %s, rerank_ms = %s, ttft_ms = %s, llm_ms = %s,
            provider = %s, llm_attempts = %s, llm_fallback = %s
        WHERE id = %s
        """,
        (
            answer,
            latency_ms,
            top_score,
            timing.embed_ms,
            timing.retrieve_ms,
            timing.rerank_ms,
            timing.ttft_ms,
            timing.llm_ms,
            timing.provider,
            timing.llm_attempts,
            timing.llm_fallback,
            query_id,
        ),
    )


def start_ask(
    conn: psycopg.Connection,
    embedder: Embedder,
    llm: Llm,
    question: str,
    k: int,
    min_score: float | None,
    *,
    mode: RetrievalMode = "vector",
    candidates: int = 20,
    rrf_k: int = 60,
    reranker: Reranker | None = None,
    rerank_candidates: int = 20,
) -> AskStream:
    """Do everything that can fail before the first byte is sent.

    Raises `EmbeddingRateLimitError` (embedding the question) or
    `LlmUnavailableError` (no model produced a first token); the caller turns
    those into HTTP errors. Once this returns, failures become `error` events.
    Time to first token is the time from here until the first token is pulled.
    """
    started = time.perf_counter()
    timed = TimedEmbedder(embedder)
    reranked = None
    if reranker is None:
        hits = retrieve(
            conn,
            timed,
            question,
            k=k,
            min_score=min_score,
            mode=mode,
            candidates=candidates,
            rrf_k=rrf_k,
        )
    else:
        reranked = retrieve_reranked(
            conn,
            timed,
            question,
            reranker,
            k=k,
            min_score=min_score,
            candidates=rerank_candidates,
        )
        hits = reranked.hits
    retrieval_seconds = time.perf_counter() - started
    rerank_seconds = (
        reranked.seconds if reranked is not None and reranked.called else None
    )

    row = conn.execute(
        "INSERT INTO queries (question) VALUES (%s) RETURNING id", (question,)
    ).fetchone()
    query_id = row[0]

    timing = QueryTiming(
        query_id=query_id,
        embed_ms=milliseconds(timed.seconds),
        rerank_ms=None if rerank_seconds is None else milliseconds(rerank_seconds),
        retrieve_ms=milliseconds(
            max(0.0, retrieval_seconds - timed.seconds - (rerank_seconds or 0.0))
        ),
        hits=len(hits),
    )

    first: str | None = None
    rest: Iterator[str] | None = None
    trace = CallTrace()
    llm_started: float | None = None
    if hits:
        system, user = build_prompt(question, hits)
        llm_started = time.perf_counter()
        try:
            rest, trace = stream_traced(llm, system, user)
            first = next(rest, None)
        except LlmUnavailableError:
            timing.outcome = "unavailable"
            timing.total_ms = _elapsed_ms(started)
            timing.llm_ms = _elapsed_ms(llm_started)
            _apply_trace(timing, trace)
            _update_row(
                conn, query_id, None, timing.total_ms, _best_score(hits), timing
            )
            timing.log()
            raise
        if first is not None:
            timing.ttft_ms = _elapsed_ms(started)
    return AskStream(
        conn, query_id, started, hits, first, rest, timing, llm_started, trace
    )
