import hashlib
import math
import random
from typing import Any, Protocol

from google.genai.errors import ClientError
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from app.config import Settings

BATCH_SIZE = 50
RATE_LIMIT_MESSAGE = (
    "The embedding service is rate-limited right now. Please try again in a minute."
)


class EmbeddingRateLimitError(Exception):
    """The embedding provider rejected the call because a quota was reached."""


class Embedder(Protocol):
    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class FakeEmbedder:
    """Deterministic offline embedder: the same text always gives the same vector."""

    def __init__(self, dim: int = 768) -> None:
        self._dim = dim

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        # sha256 (not hash()) so the seed is the same in every process.
        seed = int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "big")
        rng = random.Random(seed)
        values = [rng.gauss(0.0, 1.0) for _ in range(self._dim)]
        norm = math.sqrt(sum(v * v for v in values))
        return [v / norm for v in values]


def _is_rate_limit(error: BaseException) -> bool:
    """True if any exception in the __cause__ chain is a Gemini 429."""
    cause: BaseException | None = error
    while cause is not None:
        if isinstance(cause, ClientError) and cause.code == 429:
            return True
        cause = cause.__cause__
    return False


class GeminiEmbedder:
    """Gemini embeddings through LangChain. No retry on purpose (ADR 0009)."""

    def __init__(
        self,
        api_key: str,
        model: str,
        dim: int,
        batch_size: int = BATCH_SIZE,
        client: Any | None = None,  # injectable so tests never touch the network
    ) -> None:
        self._dim = dim
        self._batch_size = batch_size
        self._client = client or GoogleGenerativeAIEmbeddings(
            model=model, google_api_key=api_key, output_dimensionality=dim
        )

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = self._call(
            self._client.embed_documents, texts, batch_size=self._batch_size
        )
        for vector in vectors:
            self._check_length(vector)
        return vectors

    def embed_query(self, text: str) -> list[float]:
        vector = self._call(self._client.embed_query, text)
        self._check_length(vector)
        return vector

    def _check_length(self, vector: list[float]) -> None:
        if len(vector) != self._dim:
            raise ValueError(f"Expected {self._dim} numbers, got {len(vector)}")

    @staticmethod
    def _call(fn: Any, *args: Any, **kwargs: Any) -> Any:
        try:
            return fn(*args, **kwargs)
        except Exception as error:
            if _is_rate_limit(error):
                raise EmbeddingRateLimitError(RATE_LIMIT_MESSAGE) from error
            raise


def get_embedder(settings: Settings) -> Embedder:
    if settings.embedder == "fake":
        return FakeEmbedder(settings.embedding_dim)
    return GeminiEmbedder(
        api_key=settings.gemini_api_key,
        model=settings.embedding_model,
        dim=settings.embedding_dim,
    )
