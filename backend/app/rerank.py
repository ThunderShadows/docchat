"""Optional reranking of retrieved chunks (ADR 0039).

The vector search returns the closest chunks. A reranker scores each of them against the
question with a second model and the best five are kept in that order. It is off by
default (`RERANKER=none`), and it is fail-open: when the provider is slow, rate limited,
broken or answers nonsense, the chunks stay in their cosine order and the answer goes on.

`Hit.score` is always the raw cosine similarity. `Hit.rerank_score` is the provider's
number, used only to order the chunks; it is never compared with the minimum score.
"""

import logging
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Protocol

import httpx
import psycopg

from app.config import Settings
from app.embeddings import Embedder
from app.retrieval import Hit, retrieve

logger = logging.getLogger(__name__)

JINA_RERANK_URL = "https://api.jina.ai/v1/rerank"
COHERE_RERANK_URL = "https://api.cohere.com/v2/rerank"


class RerankError(Exception):
    """A rerank call that failed. `reason` is a short, key-free label."""

    def __init__(self, reason: str, detail: str = "") -> None:
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason


class Reranker(Protocol):
    def score(self, query: str, documents: list[str]) -> list[float]:
        """One relevance score per document, in the order of `documents`."""
        ...


class JinaReranker:
    """Jina's hosted rerank endpoint. The timeout applies to each phase of the request."""

    def __init__(
        self,
        api_key: str,
        model: str,
        timeout: float,
        *,
        client: httpx.Client | None = None,
    ) -> None:
        if not api_key:
            raise ValueError("a Jina API key is required")
        self._api_key = api_key
        self._model = model
        self._timeout = timeout
        self._client = client or httpx.Client()

    def score(self, query: str, documents: list[str]) -> list[float]:
        body = {
            "model": self._model,
            "query": query,
            "documents": documents,
            "top_n": len(documents),
            "return_documents": False,
        }
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Accept": "application/json",
        }
        return _post_for_scores(
            self._client,
            JINA_RERANK_URL,
            headers,
            body,
            self._timeout,
            len(documents),
        )


class CohereReranker:
    """Cohere's v2 rerank endpoint. Trial keys may not be used in production (ADR 0039)."""

    def __init__(
        self,
        api_key: str,
        model: str,
        timeout: float,
        *,
        client: httpx.Client | None = None,
    ) -> None:
        if not api_key:
            raise ValueError("a Cohere API key is required")
        self._api_key = api_key
        self._model = model
        self._timeout = timeout
        self._client = client or httpx.Client()

    def score(self, query: str, documents: list[str]) -> list[float]:
        body = {
            "model": self._model,
            "query": query,
            "documents": documents,
            "top_n": len(documents),
        }
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Accept": "application/json",
        }
        return _post_for_scores(
            self._client,
            COHERE_RERANK_URL,
            headers,
            body,
            self._timeout,
            len(documents),
        )


def _post_for_scores(
    client: httpx.Client,
    url: str,
    headers: dict[str, str],
    body: dict,
    timeout: float,
    expected: int,
) -> list[float]:
    try:
        response = client.post(url, json=body, headers=headers, timeout=timeout)
    except httpx.TimeoutException as exc:
        raise RerankError("timeout") from exc
    except httpx.HTTPError as exc:
        raise RerankError("network", type(exc).__name__) from exc
    if response.status_code == 429:
        raise RerankError("rate_limited")
    if response.status_code >= 500:
        raise RerankError("server_error", str(response.status_code))
    if response.status_code >= 400:
        raise RerankError("http_error", str(response.status_code))
    return _parse_scores(response, expected)


def _parse_scores(response: httpx.Response, expected: int) -> list[float]:
    try:
        results = response.json()["results"]
        scores: list[float | None] = [None] * expected
        for item in results:
            index, value = item["index"], item["relevance_score"]
            if isinstance(index, bool) or not isinstance(index, int):
                raise TypeError("index")
            if isinstance(value, bool) or not isinstance(value, int | float):
                raise TypeError("relevance_score")
            if not 0 <= index < expected or scores[index] is not None:
                raise ValueError("index")
            if not math.isfinite(value):
                raise ValueError("relevance_score")
            scores[index] = float(value)
    except (ValueError, KeyError, TypeError) as exc:
        raise RerankError("bad_response", type(exc).__name__) from exc
    if any(value is None for value in scores):
        raise RerankError("bad_response", "missing results")
    return [value for value in scores if value is not None]


@dataclass(frozen=True)
class RerankOutcome:
    """The chunks to show, whether a rerank call was made, why it fell back, how long it took."""

    hits: list[Hit]
    called: bool = False
    fallback: str | None = None
    seconds: float = 0.0


def rerank_hits(
    hits: list[Hit],
    query: str,
    reranker: Reranker,
    k: int,
    *,
    timer: Callable[[], float] = time.perf_counter,
) -> RerankOutcome:
    """Reorder `hits` by the reranker's score and keep `k`; on any failure keep cosine order.

    Fewer than two hits are returned as they are, without a call: there is nothing to reorder.
    """
    if len(hits) < 2:
        return RerankOutcome(hits[:k])
    began = timer()
    try:
        scores = reranker.score(query, [hit.text for hit in hits])
        if len(scores) != len(hits):
            raise RerankError("bad_response", "wrong number of scores")
    except RerankError as exc:
        seconds = timer() - began
        logger.warning("rerank fell back to cosine order (%s)", exc.reason)
        return RerankOutcome(hits[:k], True, exc.reason, seconds)
    seconds = timer() - began
    order = sorted(range(len(hits)), key=lambda i: (-scores[i], i))
    ranked = [replace(hits[i], rerank_score=scores[i]) for i in order[:k]]
    return RerankOutcome(ranked, True, None, seconds)


def retrieve_reranked(
    conn: psycopg.Connection,
    embedder: Embedder,
    question: str,
    reranker: Reranker,
    *,
    k: int,
    min_score: float | None,
    candidates: int,
    timer: Callable[[], float] = time.perf_counter,
) -> RerankOutcome:
    """The `candidates` nearest chunks, minus any below `min_score`, reranked, then the top `k`.

    The gate stays on the raw cosine and is applied before the reranker sees anything, so
    a question is refused exactly when vector search would refuse it.
    """
    pool = retrieve(
        conn, embedder, question, k=candidates, min_score=min_score, mode="vector"
    )
    return rerank_hits(pool, question, reranker, k, timer=timer)


def get_reranker(settings: Settings) -> Reranker | None:
    if settings.reranker == "none":
        return None
    if settings.reranker == "cohere":
        return CohereReranker(
            settings.cohere_api_key,
            settings.cohere_rerank_model,
            settings.rerank_timeout_seconds,
        )
    return JinaReranker(
        settings.jina_api_key,
        settings.jina_rerank_model,
        settings.rerank_timeout_seconds,
    )
