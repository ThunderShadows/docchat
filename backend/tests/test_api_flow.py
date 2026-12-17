"""One end-to-end journey through the HTTP API (task 15).

Offline: the fake embedder is chosen by the EMBEDDER setting, the model is a
FakeLlm, and the database is the throwaway test database.
"""

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient
from test_ask import parse_sse

from app.ask import NO_ANSWER_MESSAGE
from app.llm import FakeLlm
from app.main import app, llm_dependency

# One short line, so it becomes exactly one chunk. The fake embedder only scores
# identical text as close (1.0), so the matching question repeats the line.
DOCUMENT = "Employees may work from home up to three days a week."
ANSWER = "Up to three days a week [1]."  # 7 words, so the FakeLlm sends 7 tokens
OFF_TOPIC = "What is the capital of France?"


@pytest.fixture
def fake_llm() -> Iterator[FakeLlm]:
    llm = FakeLlm(ANSWER)
    app.dependency_overrides[llm_dependency] = lambda: llm
    yield llm
    app.dependency_overrides.pop(llm_dependency, None)


def ask(client: TestClient, question: str) -> list[tuple[str, dict]]:
    response = client.post("/api/ask", json={"question": question})
    assert response.status_code == 200
    return parse_sse(response.text)


def test_upload_then_ask_then_feedback_then_stats(
    client: TestClient, fake_llm: FakeLlm
) -> None:
    # Nothing recorded yet.
    assert client.get("/api/stats").json() == {
        "count": 0,
        "median_latency_ms": None,
        "avg_top_score": None,
        "thumbs_up_rate": None,
    }

    # 1. Upload a document.
    upload = client.post(
        "/api/documents",
        files={"file": ("policy.txt", DOCUMENT.encode(), "text/plain")},
    )
    assert upload.status_code == 201
    assert upload.json()["status"] == "ingested"
    listed = client.get("/api/documents").json()
    assert [(d["filename"], d["chunks"]) for d in listed] == [("policy.txt", 1)]

    # 2. Ask a question the document answers: sources, then tokens, then done.
    answered = ask(client, DOCUMENT)
    names = [name for name, _ in answered]
    assert names == ["sources", *["token"] * 7, "done"]
    [source] = answered[0][1]["sources"]
    assert (source["id"], source["filename"], source["page"]) == (1, "policy.txt", 1)
    assert source["text"] == DOCUMENT
    assert (
        "".join(data["token"] for name, data in answered if name == "token") == ANSWER
    )
    done = answered[-1][1]
    assert done["top_score"] == pytest.approx(1.0, abs=1e-3)
    assert len(fake_llm.calls) == 1
    assert DOCUMENT in fake_llm.calls[0][1]  # the model saw the retrieved source

    # 3. Ask something the documents do not cover: no sources, no model call.
    unanswered = ask(client, OFF_TOPIC)
    assert [name for name, _ in unanswered] == ["sources", "token", "done"]
    assert unanswered[0][1] == {"sources": []}
    assert unanswered[1][1] == {"token": NO_ANSWER_MESSAGE}
    assert len(fake_llm.calls) == 1  # unchanged
    missed = unanswered[-1][1]
    assert missed["query_id"] != done["query_id"]

    # Both questions count, but nobody has voted yet.
    before_votes = client.get("/api/stats").json()
    assert before_votes["count"] == 2
    assert before_votes["thumbs_up_rate"] is None
    # The average only covers the answered question; the median covers both.
    assert before_votes["avg_top_score"] == pytest.approx(done["top_score"], abs=1e-4)
    assert before_votes["median_latency_ms"] == pytest.approx(
        (done["latency_ms"] + missed["latency_ms"]) / 2, abs=0.06
    )

    # 4. Feedback changes the stats, and a changed vote changes them again.
    def vote(query_id: int, thumbs: int) -> None:
        response = client.post(
            f"/api/queries/{query_id}/feedback", json={"thumbs": thumbs}
        )
        assert response.status_code == 200
        assert response.json() == {"id": query_id, "thumbs": thumbs}

    def thumbs_up_rate() -> float | None:
        return client.get("/api/stats").json()["thumbs_up_rate"]

    vote(done["query_id"], 1)
    assert thumbs_up_rate() == 1.0
    vote(missed["query_id"], -1)
    assert thumbs_up_rate() == 0.5
    vote(done["query_id"], -1)  # change of mind: the last vote wins
    assert thumbs_up_rate() == 0.0
    assert client.get("/api/stats").json()["count"] == 2  # votes add no rows
