"""POST /api/ask tests. Offline: FakeLlm or scripted models, fake embedder, test DB."""

import json
from collections.abc import Callable, Iterator

import psycopg
import pytest
from fastapi.testclient import TestClient

from app.ask import GENERIC_ERROR_MESSAGE, NO_ANSWER_MESSAGE, sse
from app.config import get_settings
from app.embeddings import EmbeddingRateLimitError, FakeEmbedder
from app.ingestion import ingest_document
from app.llm import (
    INTERRUPTED_MESSAGE,
    RATE_LIMITED_MESSAGE,
    FakeLlm,
    Llm,
    LlmUnavailableError,
)
from app.main import app, embedder_dependency, llm_dependency

PARAGRAPHS = [
    "Cats sleep for most of the day and hunt at dusk, using whiskers to sense space.",
    "Dogs were domesticated from wolves and read human gestures better than apes do.",
    "Birds migrate along fixed flyways, guided by the sun, stars and magnetic field.",
    "Bees tell hive mates where flowers are with a waggle dance that encodes distance.",
    "Octopuses have three hearts and can squeeze through any gap larger than their beak.",
    "Whales sing songs that travel hundreds of kilometres through the deep ocean.",
]


def parse_sse(text: str) -> list[tuple[str, dict]]:
    events = []
    for block in text.strip().split("\n\n"):
        event_line, data_line = block.split("\n")
        events.append(
            (
                event_line.removeprefix("event: "),
                json.loads(data_line.removeprefix("data: ")),
            )
        )
    return events


def ask(client: TestClient, question: str):
    return client.post("/api/ask", json={"question": question})


def query_rows(db: psycopg.Connection) -> list[tuple]:
    return db.execute(
        "SELECT question, answer, latency_ms, top_score FROM queries ORDER BY id"
    ).fetchall()


class Scripted:
    """A model that yields `pieces`, then optionally raises `error`."""

    def __init__(self, pieces: list[str], error: Exception | None = None) -> None:
        self.pieces = pieces
        self.error = error

    def stream(self, system: str, user: str) -> Iterator[str]:
        yield from self.pieces
        if self.error:
            raise self.error


@pytest.fixture
def use_llm() -> Iterator[Callable[[Llm], Llm]]:
    def _use(llm: Llm) -> Llm:
        app.dependency_overrides[llm_dependency] = lambda: llm
        return llm

    yield _use
    app.dependency_overrides.pop(llm_dependency, None)


@pytest.fixture
def animals(db: psycopg.Connection) -> list[str]:
    """One document where each paragraph is exactly one chunk."""
    ingest_document(
        db,
        FakeEmbedder(),
        "animals.txt",
        "\n\n".join(PARAGRAPHS).encode(),
        chunk_size=120,
        chunk_overlap=0,
    )
    return PARAGRAPHS


def test_sse_event_is_one_data_line_even_with_newlines() -> None:
    assert sse("token", {"token": "a\nb — c"}) == (
        'event: token\ndata: {"token": "a\\nb — c"}\n\n'
    )


def test_streams_sources_then_tokens_then_done(
    client: TestClient, use_llm, animals: list[str]
) -> None:
    llm = use_llm(FakeLlm("Cats sleep a lot [1]."))

    response = ask(client, animals[0])

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["cache-control"] == "no-cache"
    events = parse_sse(response.text)
    names = [name for name, _ in events]
    assert names[0] == "sources"
    assert names[-1] == "done"
    assert set(names[1:-1]) == {"token"}
    assert len(names) > 3
    tokens = [data["token"] for name, data in events if name == "token"]
    assert "".join(tokens) == "Cats sleep a lot [1]."

    sources = events[0][1]["sources"]
    assert [s["id"] for s in sources] == [1]
    assert sources[0]["text"] == animals[0]
    assert sources[0]["filename"] == "animals.txt"
    assert sources[0]["page"] == 1
    assert sources[0]["score"] == pytest.approx(1.0, abs=1e-4)

    system, user = llm.calls[0]
    assert user.startswith(f"Sources:\n[1] (animals.txt p.1) {animals[0]}")
    assert user.endswith(f"Question: {animals[0]}")
    assert "[1]" in system
    assert not any(paragraph in user for paragraph in animals[1:])
    assert len(llm.calls) == 1


def test_done_event_matches_the_saved_query_row(
    client: TestClient, db: psycopg.Connection, use_llm, animals: list[str]
) -> None:
    use_llm(FakeLlm("Cats sleep a lot [1]."))

    events = parse_sse(ask(client, f"  {animals[0]}  ").text)

    done = events[-1][1]
    assert isinstance(done["query_id"], int)
    assert isinstance(done["latency_ms"], int)
    assert done["top_score"] == pytest.approx(1.0, abs=1e-4)
    [(question, answer, latency_ms, top_score)] = query_rows(db)
    assert question == animals[0]
    assert answer == "Cats sleep a lot [1]."
    assert latency_ms == done["latency_ms"]
    assert top_score == pytest.approx(1.0, abs=1e-4)
    row_id = db.execute("SELECT id FROM queries").fetchone()[0]
    assert row_id == done["query_id"]


def test_no_hits_skips_the_model_and_answers_i_dont_know(
    client: TestClient, db: psycopg.Connection, use_llm
) -> None:
    llm = use_llm(FakeLlm())

    response = ask(client, "Anything at all?")

    events = parse_sse(response.text)
    assert [name for name, _ in events] == ["sources", "token", "done"]
    assert events[0][1] == {"sources": []}
    assert events[1][1] == {"token": NO_ANSWER_MESSAGE}
    assert events[2][1]["top_score"] is None
    assert llm.calls == []
    [(question, answer, latency_ms, top_score)] = query_rows(db)
    assert (question, answer, top_score) == (
        "Anything at all?",
        NO_ANSWER_MESSAGE,
        None,
    )
    assert latency_ms is not None


def test_only_weak_hits_take_the_i_dont_know_path_without_a_model_call(
    client: TestClient, db: psycopg.Connection, use_llm, animals: list[str]
) -> None:
    llm = use_llm(FakeLlm())
    question = "What is the capital of France?"

    events = parse_sse(ask(client, question).text)

    assert db.execute("SELECT count(*) FROM chunks").fetchone()[0] == len(animals)
    assert [name for name, _ in events] == ["sources", "token", "done"]
    assert events[0][1] == {"sources": []}
    assert events[1][1] == {"token": NO_ANSWER_MESSAGE}
    assert events[2][1]["top_score"] is None
    assert llm.calls == []
    [(saved_question, answer, latency_ms, top_score)] = query_rows(db)
    assert (saved_question, answer, top_score) == (question, NO_ANSWER_MESSAGE, None)
    assert latency_ms is not None


@pytest.mark.parametrize(
    "threshold, expected_sources",
    [
        ("-1", 5),
        ("0.99", 1),
        ("1.5", 0),
    ],
)
def test_the_threshold_comes_from_settings(
    client: TestClient,
    use_llm,
    animals: list[str],
    monkeypatch: pytest.MonkeyPatch,
    threshold: str,
    expected_sources: int,
) -> None:
    llm = use_llm(FakeLlm("ok"))
    monkeypatch.setenv("RETRIEVAL_MIN_SCORE", threshold)
    get_settings.cache_clear()

    events = parse_sse(ask(client, animals[0]).text)

    assert len(events[0][1]["sources"]) == expected_sources
    assert len(llm.calls) == (1 if expected_sources else 0)


def test_model_unavailable_before_streaming_is_a_503(
    client: TestClient, db: psycopg.Connection, use_llm, animals: list[str]
) -> None:
    use_llm(Scripted([], LlmUnavailableError(RATE_LIMITED_MESSAGE, rate_limited=True)))

    response = ask(client, animals[0])

    assert response.status_code == 503
    assert response.json() == {"detail": RATE_LIMITED_MESSAGE}
    [(_, answer, latency_ms, top_score)] = query_rows(db)
    assert answer is None
    assert latency_ms is not None
    assert top_score == pytest.approx(1.0, abs=1e-4)


def test_model_failure_after_streaming_started_is_an_error_event(
    client: TestClient, db: psycopg.Connection, use_llm, animals: list[str]
) -> None:
    use_llm(Scripted(["Hel", "lo "], LlmUnavailableError(INTERRUPTED_MESSAGE)))

    response = ask(client, animals[0])

    assert response.status_code == 200
    events = parse_sse(response.text)
    assert [name for name, _ in events] == ["sources", "token", "token", "error"]
    assert events[-1][1] == {"message": INTERRUPTED_MESSAGE}
    [(_, answer, latency_ms, _)] = query_rows(db)
    assert answer == "Hello "
    assert latency_ms is not None


def test_unexpected_failure_while_streaming_gives_a_generic_error_event(
    client: TestClient, db: psycopg.Connection, use_llm, animals: list[str]
) -> None:
    use_llm(Scripted(["a"], RuntimeError("boom")))

    events = parse_sse(ask(client, animals[0]).text)

    assert [name for name, _ in events] == ["sources", "token", "error"]
    assert events[-1][1] == {"message": GENERIC_ERROR_MESSAGE}
    assert "boom" not in json.dumps(events)
    assert query_rows(db)[0][1] == "a"


def test_embedding_rate_limit_is_a_429_and_saves_nothing(
    client: TestClient, db: psycopg.Connection, use_llm
) -> None:
    class Limited:
        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            raise EmbeddingRateLimitError("rate-limited, try again in a minute")

        def embed_query(self, text: str) -> list[float]:
            raise EmbeddingRateLimitError("rate-limited, try again in a minute")

    use_llm(FakeLlm())
    app.dependency_overrides[embedder_dependency] = lambda: Limited()
    try:
        response = ask(client, "Anything?")
    finally:
        app.dependency_overrides.pop(embedder_dependency, None)

    assert response.status_code == 429
    assert "rate-limited" in response.json()["detail"]
    assert query_rows(db) == []


@pytest.mark.parametrize(
    "body",
    [{}, {"question": ""}, {"question": "   "}, {"question": "x" * 2001}, {"q": "hi"}],
)
def test_bad_request_bodies_are_422_and_saved_nowhere(
    client: TestClient, db: psycopg.Connection, use_llm, body: dict
) -> None:
    use_llm(FakeLlm())

    response = client.post("/api/ask", json=body)

    assert response.status_code == 422
    assert query_rows(db) == []


def done_event(
    client: TestClient, question: str
) -> tuple[list[tuple[str, dict]], dict]:
    events = parse_sse(ask(client, question).text)
    assert events[-1][0] == "done"
    return events, events[-1][1]


def test_done_says_no_answer_false_for_a_normal_answer(
    client: TestClient, use_llm, animals: list[str]
) -> None:
    use_llm(FakeLlm("Cats sleep a lot [1]."))

    _, done = done_event(client, animals[0])

    assert done["no_answer"] is False


def test_done_says_no_answer_true_on_the_zero_hits_path(
    client: TestClient, use_llm
) -> None:
    llm = use_llm(FakeLlm())

    events, done = done_event(client, "Anything at all?")

    assert events[0][1] == {"sources": []}
    assert done["no_answer"] is True
    assert llm.calls == []


def test_done_says_no_answer_true_when_the_model_replies_with_the_exact_message(
    client: TestClient, db: psycopg.Connection, use_llm, animals: list[str]
) -> None:
    use_llm(FakeLlm(NO_ANSWER_MESSAGE))

    events, done = done_event(client, animals[0])

    assert len(events[0][1]["sources"]) == 1
    assert done["no_answer"] is True
    [(_, answer, _, top_score)] = query_rows(db)
    assert answer == NO_ANSWER_MESSAGE
    assert top_score == pytest.approx(1.0, abs=1e-4)


def test_done_ignores_whitespace_around_the_exact_message(
    client: TestClient, use_llm, animals: list[str]
) -> None:
    use_llm(FakeLlm(f"\n {NO_ANSWER_MESSAGE} \n"))

    _, done = done_event(client, animals[0])

    assert done["no_answer"] is True


@pytest.mark.parametrize(
    "answer",
    [
        "I could not find the answer in the provided documents.",
        f"{NO_ANSWER_MESSAGE} Cats sleep a lot [1].",
        f'"{NO_ANSWER_MESSAGE}"',
        NO_ANSWER_MESSAGE.lower(),
        NO_ANSWER_MESSAGE.removesuffix("."),
    ],
)
def test_done_says_no_answer_false_for_anything_but_the_exact_message(
    client: TestClient, use_llm, animals: list[str], answer: str
) -> None:
    use_llm(FakeLlm(answer))

    _, done = done_event(client, animals[0])

    assert done["no_answer"] is False


def test_a_stream_that_fails_sends_an_error_and_no_done(
    client: TestClient, use_llm, animals: list[str]
) -> None:
    use_llm(Scripted([NO_ANSWER_MESSAGE[:10]], error=RuntimeError("boom")))

    names = [name for name, _ in parse_sse(ask(client, animals[0]).text)]

    assert names[-1] == "error"
    assert "done" not in names
