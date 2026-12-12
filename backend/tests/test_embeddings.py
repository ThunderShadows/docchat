import math

import pytest
from google.genai.errors import ClientError

from app.config import get_settings
from app.embeddings import (
    EmbeddingRateLimitError,
    FakeEmbedder,
    GeminiEmbedder,
    get_embedder,
)


def test_guard_pytest_uses_the_fake_embedder() -> None:
    # If this fails, a test could call the real Gemini API (ADR 0008).
    assert isinstance(get_embedder(get_settings()), FakeEmbedder)


def test_fake_vector_has_768_numbers_and_unit_length() -> None:
    vector = FakeEmbedder().embed_query("hello")
    assert len(vector) == 768
    assert math.isclose(sum(x * x for x in vector), 1.0, rel_tol=1e-9)


def test_fake_is_deterministic_and_depends_on_the_text() -> None:
    fake = FakeEmbedder()
    assert fake.embed_query("hello") == fake.embed_query("hello")
    assert fake.embed_query("hello") != fake.embed_query("world")


def test_fake_documents_and_query_agree() -> None:
    fake = FakeEmbedder()
    assert fake.embed_documents(["a", "b"])[0] == fake.embed_query("a")


def test_fake_handles_more_than_50_texts() -> None:
    vectors = FakeEmbedder().embed_documents([f"chunk {i}" for i in range(120)])
    assert len(vectors) == 120
    assert all(len(v) == 768 for v in vectors)


class StubClient:
    """Stands in for GoogleGenerativeAIEmbeddings; never touches the network."""

    def __init__(self, dim: int = 768, error: Exception | None = None) -> None:
        self.dim = dim
        self.error = error
        self.calls: list[tuple[int, int]] = []

    def embed_documents(self, texts: list[str], batch_size: int) -> list[list[float]]:
        self.calls.append((len(texts), batch_size))
        if self.error:
            raise self.error
        return [[0.0] * self.dim for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        if self.error:
            raise self.error
        return [0.0] * self.dim


def make_embedder(client: StubClient) -> GeminiEmbedder:
    return GeminiEmbedder(api_key="x", model="m", dim=768, client=client)


def wrapped_api_error(code: int) -> Exception:
    """Mimic the library: a generic error whose __cause__ is the API ClientError."""
    wrapped = RuntimeError("Error embedding content")
    wrapped.__cause__ = ClientError(
        code, {"error": {"code": code, "status": "ERR", "message": "m"}}
    )
    return wrapped


def test_gemini_sends_batch_size_50_to_the_client() -> None:
    client = StubClient()
    vectors = make_embedder(client).embed_documents(["x"] * 120)
    assert client.calls == [(120, 50)]
    assert len(vectors) == 120


def test_gemini_empty_input_makes_no_call() -> None:
    client = StubClient()
    assert make_embedder(client).embed_documents([]) == []
    assert client.calls == []


@pytest.mark.parametrize("method", ["documents", "query"])
def test_gemini_rejects_vectors_that_are_not_768_long(method: str) -> None:
    embedder = make_embedder(StubClient(dim=3072))
    with pytest.raises(ValueError, match="768"):
        if method == "documents":
            embedder.embed_documents(["x"])
        else:
            embedder.embed_query("x")


@pytest.mark.parametrize("method", ["documents", "query"])
def test_gemini_429_becomes_embedding_rate_limit_error(method: str) -> None:
    embedder = make_embedder(StubClient(error=wrapped_api_error(429)))
    with pytest.raises(EmbeddingRateLimitError, match="try again"):
        if method == "documents":
            embedder.embed_documents(["x"])
        else:
            embedder.embed_query("x")


def test_gemini_other_errors_pass_through_unchanged() -> None:
    embedder = make_embedder(StubClient(error=wrapped_api_error(400)))
    with pytest.raises(RuntimeError, match="Error embedding content"):
        embedder.embed_query("x")
