"""The timing record of one question and its log line (ADR 0040).

Stages are in whole milliseconds. Time to first token is measured at the server, at
the moment the first token is pulled from the model, so it leaves out the network and
the browser. The log line never contains the question, the answer or a key.
"""

import json
import logging
import sys
import time
from dataclasses import asdict, dataclass

from app.embeddings import Embedder

timing_log = logging.getLogger("app.timing")


def configure_timing_log() -> None:
    """Print the timing lines to stdout, where Render collects logs. Safe to repeat."""
    if timing_log.handlers:
        return
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("%(message)s"))
    timing_log.addHandler(handler)
    timing_log.setLevel(logging.INFO)
    timing_log.propagate = False


def milliseconds(seconds: float) -> int:
    return round(seconds * 1000)


@dataclass
class QueryTiming:
    """What one question cost. A stage that did not run stays None."""

    query_id: int
    embed_ms: int | None = None
    retrieve_ms: int | None = None
    rerank_ms: int | None = None
    ttft_ms: int | None = None
    llm_ms: int | None = None
    total_ms: int | None = None
    provider: str | None = None
    llm_attempts: int | None = None
    llm_fallback: bool | None = None
    hits: int = 0
    outcome: str = "ok"

    def event_payload(self) -> dict:
        """The `timings` object of the `done` event."""
        return {
            "embed_ms": self.embed_ms,
            "retrieve_ms": self.retrieve_ms,
            "rerank_ms": self.rerank_ms,
            "ttft_ms": self.ttft_ms,
            "llm_ms": self.llm_ms,
            "total_ms": self.total_ms,
            "provider": self.provider,
            "llm_attempts": self.llm_attempts,
            "llm_fallback": self.llm_fallback,
        }

    def log_line(self) -> str:
        return json.dumps({"event": "ask", **asdict(self)}, sort_keys=True)

    def log(self) -> None:
        timing_log.info(self.log_line())


class TimedEmbedder:
    """Wraps an embedder and adds up the seconds spent embedding questions."""

    def __init__(self, inner: Embedder) -> None:
        self._inner = inner
        self.seconds = 0.0

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._inner.embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        began = time.perf_counter()
        try:
            return self._inner.embed_query(text)
        finally:
            self.seconds += time.perf_counter() - began
