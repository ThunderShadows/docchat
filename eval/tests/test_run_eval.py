"""Tests for eval/run_eval.py with fakes: no network, no real model, no API key.

The orchestration runs against the real scratch database docchat_eval on the local Postgres
(the same container the backend tests use); only localhost sockets are allowed. Every test
resets that database's schema anyway, so nothing here touches the main `docchat` database.
"""

import hashlib
import json
import re
import signal
import socket
import time
import urllib.request
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, ClassVar

import pytest
import run_eval
import safety
from fetch_docs import build_pdf
from google.genai import errors as genai_errors
from run_eval import (
    GeminiJudge,
    JudgeError,
    JudgeRateLimitError,
    build_judge_prompt,
    format_summary,
    is_rate_limit,
    load_golden,
    reset_schema,
    run_evaluation,
    write_run,
)
from safety import DocInfo, SafetyError, build_eval_settings, plan_run

from app.chunking import extract_pages
from app.config import Settings
from app.embeddings import EmbeddingRateLimitError
from app.llm import RATE_LIMITED_MESSAGE, UNAVAILABLE_MESSAGE, LlmUnavailableError
from app.rerank import RerankError
from app.retrieval import Hit

PASSWORD = "docchat"
GEMINI_KEY = "gem-fake-key"
GROK_KEY = "xai-fake-key"
BASE_URL = f"postgresql://docchat:{PASSWORD}@localhost:5433/docchat"
GOLDEN_FILE = Path(__file__).resolve().parents[1] / "golden.jsonl"

LOCAL = {"127.0.0.1", "::1", "localhost"}
ENV_NAMES = [
    "DATABASE_URL", "GEMINI_API_KEY", "GROK_API_KEY", "XAI_API_KEY", "EMBEDDER", "LLM",
    "LLM_CHAIN", "RETRIEVAL_MIN_SCORE", "RETRIEVAL_K", "CHUNK_SIZE", "CHUNK_OVERLAP",
    "EMBEDDING_MODEL", "EMBEDDING_DIM", "GEMINI_CHAT_MODEL", "GROK_MODEL", "API_KEY",
    "AUTH_DISABLED", "ALLOWED_ORIGIN", "JINA_API_KEY", "RERANKER", "JINA_RERANK_MODEL",
    "RERANK_CANDIDATES", "RERANK_TIMEOUT_SECONDS", "RETRIEVAL_MODE", "COHERE_API_KEY",
    "COHERE_RERANK_MODEL",
]  # fmt: skip


@pytest.fixture(autouse=True)
def isolated(monkeypatch: pytest.MonkeyPatch) -> None:
    """Only localhost sockets (the scratch database); no setting leaks in from the shell."""
    real_connect = socket.socket.connect

    def local_only(self: socket.socket, address: Any) -> Any:
        host = address[0] if isinstance(address, tuple) else address
        if isinstance(host, str) and (host in LOCAL or host.startswith("/")):
            return real_connect(self, address)
        raise AssertionError(f"network access in an offline test: {address!r}")

    def blocked(*args: object, **kwargs: object) -> None:
        raise AssertionError("network access in an offline test")

    monkeypatch.setattr(socket.socket, "connect", local_only)
    monkeypatch.setattr(urllib.request, "urlopen", blocked)
    for name in ENV_NAMES:
        monkeypatch.delenv(name, raising=False)


class WordEmbedder:
    """Deterministic bag-of-words vectors: texts that share words are close (cosine)."""

    def __init__(
        self, fail_query_at: int | None = None, fail_documents: bool = False
    ) -> None:
        self.fail_query_at = fail_query_at
        self.fail_documents = fail_documents
        self.queries: list[str] = []
        self.document_calls = 0

    @staticmethod
    def _vector(text: str) -> list[float]:
        values = [0.0] * 768
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            values[int(hashlib.sha256(word.encode()).hexdigest(), 16) % 768] += 1.0
        norm = sum(v * v for v in values) ** 0.5 or 1.0
        return [v / norm for v in values]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.document_calls += 1
        if self.fail_documents:
            raise EmbeddingRateLimitError("embedding rate limit")
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        self.queries.append(text)
        if self.fail_query_at == len(self.queries):
            raise EmbeddingRateLimitError("embedding rate limit")
        return self._vector(text)


class ScriptedLlm:
    """Answers by the question found in the prompt; can fail on the nth model call."""

    provider_names: ClassVar[list[str]] = ["gemini"]

    def __init__(
        self,
        replies: dict[str, str] | None = None,
        fail_at: int | None = None,
        failure: Exception | None = None,
        stream_failure_at: int | None = None,
        fail_on: tuple[int, ...] = (),
    ) -> None:
        self.replies = replies or REPLIES
        self.fail_at = fail_at
        self.fail_on = fail_on
        self.failure = failure or LlmUnavailableError(
            RATE_LIMITED_MESSAGE, rate_limited=True
        )
        self.stream_failure_at = stream_failure_at
        self.calls: list[tuple[str, str]] = []

    def stream(self, system: str, user: str) -> Iterator[str]:
        self.calls.append((system, user))
        number = len(self.calls)
        if self.fail_at == number or number in self.fail_on:
            raise self.failure
        reply = next(text for key, text in self.replies.items() if key in user)
        words = reply.split(" ")
        for position, word in enumerate(words):
            if self.stream_failure_at == number and position == 1:
                raise self.failure
            yield word if position == len(words) - 1 else word + " "


class FakeJudge:
    model = "judge-model-x"

    def __init__(self, reply: str | Callable[[int], str] = "yes", fail_at: int | None = None,
                 failure: Exception | None = None, fail_on: tuple[int, ...] = ()) -> None:  # fmt: skip
        self.reply = reply
        self.fail_at = fail_at
        self.fail_on = fail_on
        self.failure = failure or JudgeRateLimitError("judge: HTTP 429")
        self.calls: list[tuple[str, str]] = []

    def verdict(self, system: str, user: str) -> str:
        self.calls.append((system, user))
        if self.fail_at == len(self.calls) or len(self.calls) in self.fail_on:
            raise self.failure
        return self.reply(len(self.calls)) if callable(self.reply) else self.reply


class Clock:
    """A clock that moves one second per reading."""

    def __init__(self) -> None:
        self.ticks = 0

    def __call__(self) -> datetime:
        self.ticks += 1
        return datetime(2026, 12, 21, 10, 0, self.ticks, tzinfo=UTC)


NOTES = "Maximum line length is seventy nine characters.\n"
PDF_PAGES = [
    "Capital letters mean timestamp separator.",
    "Leap seconds are marked specially.",
]
REPLIES = {
    "maximum line length": "The limit is seventy nine characters [1].",
    "leap seconds": "Leap seconds are marked specially [1].",
    "volcano": "this reply is never used",
}
QUESTIONS = [
    {
        "id": 1, "q": "What is the maximum line length?", "expected_doc": "notes.txt",
        "expected_page": None, "evidence": "Maximum line length is seventy nine characters.",
        "must_include": [["seventy nine", "79"]],
    },
    {
        "id": 2, "q": "How are leap seconds marked?", "expected_doc": "rfc.pdf",
        "expected_page": 2, "evidence": "Leap seconds are marked", "must_include": [["leap"]],
    },
    {
        "id": 3, "q": "Tell me about volcano eruptions", "expected_doc": "notes.txt",
        "expected_page": None, "evidence": "Maximum line length", "must_include": [["lava"]],
    },
]  # fmt: skip


def documents() -> list[DocInfo]:
    text = NOTES.encode()
    pdf = build_pdf(PDF_PAGES)
    return [
        DocInfo("notes.txt", hashlib.sha256(text).hexdigest(), text, extract_pages("notes.txt", text)),
        DocInfo("rfc.pdf", hashlib.sha256(pdf).hexdigest(), pdf, extract_pages("rfc.pdf", pdf)),
    ]  # fmt: skip


def write_golden(tmp_path: Path, questions: list[dict] = QUESTIONS) -> Path:
    path = tmp_path / "golden.jsonl"
    path.write_text("".join(json.dumps(q) + "\n" for q in questions), encoding="utf-8")
    return path


def base_settings(**overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "database_url": BASE_URL,
        "gemini_api_key": GEMINI_KEY,
        "grok_api_key": GROK_KEY,
        "llm_chain": "grok,gemini",
        "embedder": "fake",
    }
    return Settings(_env_file=None, **{**values, **overrides})


@pytest.fixture
def conn() -> Iterator[Any]:
    connection = safety.connect_eval_db(BASE_URL)
    try:
        yield connection
    finally:
        connection.close()


def make_run(
    tmp_path: Path, conn: Any, chunk_size: int = 500, **parts: Any
) -> run_eval.RunOutcome:
    settings = build_eval_settings(base_settings(), chunk_size)
    docs = documents()
    golden = load_golden(write_golden(tmp_path, parts.pop("questions", QUESTIONS)))
    judge = parts.pop("judge", None) or FakeJudge()
    plan_options = parts.pop("plan_options", {})
    plan = plan_run(settings, docs, len(golden.questions), judge.model, **plan_options)
    last_run = tmp_path / "last_run.json"
    retrieval_only = plan_options.get("retrieval_only", False)
    llm = parts.pop("llm", None) or ScriptedLlm()
    return run_evaluation(
        conn=conn,
        settings=settings,
        embedder=parts.pop("embedder", None) or WordEmbedder(),
        llm=None if retrieval_only else llm,
        judge=None if retrieval_only else judge,
        documents=docs,
        golden=golden,
        plan=plan,
        runs_dir=tmp_path / "runs",
        last_run_path=last_run,
        now=Clock(),
        log=parts.pop("log", None) or (lambda line: None),
        sleep=parts.pop("sleep", None) or (lambda seconds: None),
        **parts,
    )


def test_a_complete_run_scores_saves_and_copies_to_last_run(
    tmp_path: Path, conn: Any
) -> None:
    embedder, llm, judge = WordEmbedder(), ScriptedLlm(), FakeJudge("yes")
    outcome = make_run(tmp_path, conn, embedder=embedder, llm=llm, judge=judge)
    run = outcome.run

    assert outcome.complete and run["complete"] and run["stopped"] is None
    assert outcome.path == tmp_path / "runs" / "20261221T100001Z-chunk500.json"
    assert run["run_id"] == "20261221T100001Z-chunk500" and run["label"] == "chunk500"
    assert run["started_at"] == "2026-12-21T10:00:01Z" and run["finished_at"].endswith(
        "Z"
    )

    metrics = run["metrics"]
    assert (metrics["questions"], metrics["hits"], metrics["must_include_ok"]) == (
        3,
        2,
        2,
    )
    assert (metrics["faithful_yes"], metrics["faithful_no"], metrics["idk"]) == (
        2,
        0,
        1,
    )
    assert (metrics["unparsed"], metrics["errors"]) == (0, 0)
    assert metrics["hit_rate_at_5"] == pytest.approx(2 / 3)
    assert metrics["faithfulness"] == 1.0

    assert run["calls"] == {"query_embeddings": 3, "answers": 2, "judge": 2}
    assert len(embedder.queries) == 3 and len(llm.calls) == 2 and len(judge.calls) == 2

    saved = json.loads(outcome.path.read_text(encoding="utf-8"))
    assert saved == run
    assert json.loads((tmp_path / "last_run.json").read_text(encoding="utf-8")) == run
    assert not list((tmp_path).rglob("*.tmp"))


def test_the_run_file_has_the_agreed_shape(tmp_path: Path, conn: Any) -> None:
    run = make_run(tmp_path, conn).run

    assert set(run) == {
        "run_id", "label", "started_at", "finished_at", "complete", "stopped",
        "settings", "dataset", "calls", "metrics", "questions",
    }  # fmt: skip
    assert run["settings"] == {
        "mode": "full",
        "runs": 1,
        "refusal_rule": run["settings"]["refusal_rule"],
        "chunk_size": 500,
        "chunk_overlap": 50,
        "retrieval_k": 5,
        "retrieval_min_score": 0.55,
        "retrieval_mode": "vector",
        "hybrid_candidates": 20,
        "rrf_k": 60,
        "reranker": "none",
        "rerank_model": None,
        "rerank_candidates": 20,
        "rerank_timeout_seconds": 3.0,
        "rerank_gap_seconds": None,
        "embedding_model": "gemini-embedding-001",
        "embedding_dim": 768,
        "answer_model": Settings.model_fields["gemini_chat_model"].default,
        "answer_temperature": "provider default (not set)",
        "judge_model": "judge-model-x",
        "judge_temperature": 0,
        "database": "docchat_eval on localhost:5433",
        "question_timeout_seconds": 120,
        "ingest_timeout_seconds": 900,
        "retry_extra_attempts": 2,
        "retry_wait_seconds": 15,
        "score_note": run["settings"]["score_note"],
    }
    dataset = run["dataset"]
    assert dataset["file"] == "golden.jsonl" and dataset["questions"] == 3
    assert (
        dataset["sha256"]
        == hashlib.sha256((tmp_path / "golden.jsonl").read_bytes()).hexdigest()
    )
    assert [d["name"] for d in dataset["documents"]] == ["notes.txt", "rfc.pdf"]
    assert all(
        len(d["sha256"]) == 64 and d["chunks"] >= 1 for d in dataset["documents"]
    )
    assert set(run["metrics"]) == {
        "questions", "answerable_questions", "hits", "hit_rate_at_5", "mrr_at_5",
        "ndcg_at_5", "evidence_found", "must_include_ok", "must_include_rate",
        "faithful_yes", "faithful_no", "unparsed", "idk", "errors", "answerable_errors",
        "total_errors", "faithfulness",
        "false_refusals", "false_refusal_rate", "refusal_matches",
        "unanswerable_questions", "unanswerable_errors", "refused", "corrected",
        "corrected_uncited", "refusal_accuracy", "refusal_only_accuracy",
        "fabrication_rate", "refusal_by_type", "p50_latency_ms", "p95_latency_ms",
        "refusals_seen", "refusals_shown_as_answers", "refusals_shown_as_card",
        "refusals_shown_as_answers_rate", "answerable_shown_as_no_answer",
    }  # fmt: skip


def test_each_question_keeps_what_is_needed_to_audit_it(
    tmp_path: Path, conn: Any
) -> None:
    judge = FakeJudge("yes.")
    llm = ScriptedLlm()
    run = make_run(tmp_path, conn, judge=judge, llm=llm).run
    first, second, third = run["questions"]

    assert set(first) == {
        "id", "q", "retrieved", "context", "expected_doc", "expected_page", "answer",
        "judge_raw", "hit", "evidence_found", "must_include_ok", "idk", "faithful", "error",
        "attempts", "latency_ms", "answerable", "refusal", "reciprocal_rank", "ndcg",
        "relevant_chunks", "sources_shown", "no_answer",
    }  # fmt: skip
    assert first["sources_shown"] == 1 and first["no_answer"] is False
    assert first["attempts"] == {"answer": 1, "judge": 1}
    assert first["answer"] == "The limit is seventy nine characters [1]."
    assert first["judge_raw"] == "yes." and first["faithful"] == "yes"
    assert first["hit"] and first["must_include_ok"] and first["error"] is None
    assert isinstance(first["latency_ms"], int)

    top = first["retrieved"][0]
    assert set(top) == {"document", "page", "score", "kept", "snippet"}
    assert (
        top["document"] == "notes.txt" and top["kept"] is True and top["score"] >= 0.55
    )
    assert len(top["snippet"]) <= run_eval.SNIPPET_CHARS
    assert first["context"].startswith("[1] (notes.txt p.1) Maximum line length")

    assert first["context"] in llm.calls[0][1]
    assert (
        first["context"] in judge.calls[0][1] and first["answer"] in judge.calls[0][1]
    )

    assert (
        second["hit"]
        and second["expected_page"] == 2
        and second["retrieved"][0]["page"] == 2
    )

    assert third["idk"] and third["context"] is None and third["judge_raw"] is None
    assert (
        third["faithful"] is None and not third["hit"] and not third["must_include_ok"]
    )
    assert all(entry["kept"] is False for entry in third["retrieved"])


def test_chunks_below_the_minimum_score_are_kept_in_the_file_with_their_raw_score(
    tmp_path: Path, conn: Any
) -> None:
    run = make_run(tmp_path, conn).run
    third = run["questions"][2]["retrieved"]
    assert third
    assert all(0.0 <= entry["score"] < 0.55 for entry in third)
    assert all(isinstance(entry["score"], float) for entry in third)


def test_a_chunk_size_of_800_is_recorded_and_labelled(
    tmp_path: Path, conn: Any
) -> None:
    outcome = make_run(tmp_path, conn, chunk_size=800)
    assert outcome.run["label"] == "chunk800"
    assert outcome.run["settings"]["chunk_size"] == 800
    assert outcome.run["settings"]["chunk_overlap"] == 100
    assert outcome.path.name.endswith("-chunk800.json")


def test_the_run_resets_the_schema_so_an_earlier_run_leaves_nothing_behind(
    tmp_path: Path, conn: Any
) -> None:
    make_run(tmp_path, conn)
    make_run(tmp_path, conn)
    assert conn.execute("SELECT count(*) FROM documents").fetchone()[0] == 2
    assert conn.execute("SELECT count(*) FROM queries").fetchone()[0] == 3
    assert conn.execute("SELECT current_database()").fetchone()[0] == "docchat_eval"


def test_the_run_file_holds_no_secret(tmp_path: Path, conn: Any) -> None:
    outcome = make_run(tmp_path, conn)
    text = outcome.path.read_text(encoding="utf-8")
    for secret in (GEMINI_KEY, GROK_KEY, "postgresql://", "password"):
        assert secret not in text


def test_judge_verdicts_are_parsed_strictly_and_counted(
    tmp_path: Path, conn: Any
) -> None:
    replies = {1: "no", 2: "I think so"}
    run = make_run(tmp_path, conn, judge=FakeJudge(lambda n: replies[n])).run
    metrics = run["metrics"]
    assert (metrics["faithful_yes"], metrics["faithful_no"], metrics["unparsed"]) == (
        0,
        1,
        1,
    )
    assert metrics["faithfulness"] == 0.0
    assert [q["judge_raw"] for q in run["questions"][:2]] == ["no", "I think so"]
    assert [q["faithful"] for q in run["questions"][:2]] == ["no", "unparsed"]


def test_an_answer_that_fails_for_another_reason_is_an_error_and_the_run_goes_on(
    tmp_path: Path, conn: Any
) -> None:
    llm = ScriptedLlm(
        fail_at=1, failure=LlmUnavailableError("The AI service is unavailable.")
    )
    judge = FakeJudge()
    run = make_run(tmp_path, conn, llm=llm, judge=judge).run

    assert run["complete"] and run["metrics"]["errors"] == 1
    first = run["questions"][0]
    assert first["error"].startswith("answer: LlmUnavailableError")
    assert (
        first["judge_raw"] is None
        and first["faithful"] is None
        and not first["must_include_ok"]
    )
    assert len(judge.calls) == 1
    assert run["metrics"]["faithfulness"] == 1.0


def test_a_judge_failure_that_is_not_a_429_is_an_error_but_keeps_the_answer(
    tmp_path: Path, conn: Any
) -> None:
    judge = FakeJudge(fail_at=1, failure=JudgeError("judge: HTTP 400", status=400))
    run = make_run(tmp_path, conn, judge=judge).run
    first = run["questions"][0]
    assert run["complete"] and run["metrics"]["errors"] == 1
    assert first["error"].startswith("judge: JudgeError") and first["answer"]
    assert first["faithful"] is None and first["judge_raw"] is None


def test_a_model_that_writes_the_refusal_itself_is_not_judged(
    tmp_path: Path, conn: Any
) -> None:
    refusal = "I don't know — that isn't covered in your documents."
    llm = ScriptedLlm(
        replies={
            "maximum line length": refusal,
            "leap seconds": REPLIES["leap seconds"],
        }
    )
    judge = FakeJudge()
    run = make_run(tmp_path, conn, llm=llm, judge=judge).run
    first = run["questions"][0]
    assert first["idk"] and first["judge_raw"] is None and first["faithful"] is None
    assert len(judge.calls) == 1
    assert run["metrics"]["idk"] == 2 and run["metrics"]["faithful_yes"] == 1


def test_a_failed_answer_is_not_judged_and_does_not_count_as_a_model_call(
    tmp_path: Path, conn: Any
) -> None:
    llm = ScriptedLlm(fail_at=1, failure=LlmUnavailableError("down"))
    judge = FakeJudge()
    run = make_run(tmp_path, conn, llm=llm, judge=judge).run
    assert run["calls"] == {"query_embeddings": 3, "answers": 2, "judge": 1}


def test_an_answer_that_breaks_mid_stream_is_an_error_and_is_not_judged(
    tmp_path: Path, conn: Any
) -> None:
    llm = ScriptedLlm(
        stream_failure_at=1, failure=LlmUnavailableError("The answer was interrupted.")
    )
    judge = FakeJudge()
    run = make_run(tmp_path, conn, llm=llm, judge=judge).run
    first = run["questions"][0]
    assert run["complete"] and first["error"] == "The answer was interrupted."
    assert first["answer"] and first["judge_raw"] is None and first["faithful"] is None
    assert len(judge.calls) == 1


def test_a_right_chunk_that_the_minimum_score_filters_out_is_a_miss(
    tmp_path: Path, conn: Any
) -> None:
    weak = {**QUESTIONS[0], "id": 9, "q": "line length limit please"}
    run = make_run(tmp_path, conn, questions=[weak]).run
    (question,) = run["questions"]
    top = question["retrieved"][0]
    assert (
        top["document"] == "notes.txt"
        and 0 < top["score"] < 0.55
        and top["kept"] is False
    )
    assert question["hit"] is False and question["evidence_found"] is False
    assert question["idk"] is True and question["context"] is None


def test_retrieved_entries_are_shortened_and_keep_six_decimals_of_score() -> None:
    hit = Hit(1, 1, "a.txt", 3, "x" * 500, 0.123456789)
    entry = run_eval._retrieved_entry(hit, 0.1)
    assert len(entry["snippet"]) == run_eval.SNIPPET_CHARS == 200
    assert entry["score"] == 0.123457 and entry["kept"] is True and entry["page"] == 3
    assert run_eval._retrieved_entry(hit, 0.2)["kept"] is False
    at_limit = Hit(1, 1, "a.txt", 1, "t", 0.55)
    assert run_eval._retrieved_entry(at_limit, 0.55)["kept"] is True


def assert_partial(outcome: run_eval.RunOutcome, stage: str, question_id: Any) -> None:
    run = outcome.run
    assert not outcome.complete and run["complete"] is False
    assert (
        run["stopped"]["stage"] == stage
        and run["stopped"]["question_id"] == question_id
    )
    saved = json.loads(outcome.path.read_text(encoding="utf-8"))
    assert saved == run
    assert run["metrics"]["questions"] == len(run["questions"])


def test_the_first_answer_429_stops_the_run_and_keeps_what_was_done(
    tmp_path: Path, conn: Any
) -> None:
    (tmp_path / "last_run.json").write_text('{"from": "an earlier good run"}\n')
    embedder, llm, judge = WordEmbedder(), ScriptedLlm(fail_at=2), FakeJudge()
    outcome = make_run(tmp_path, conn, embedder=embedder, llm=llm, judge=judge)

    assert_partial(outcome, "answer", 2)
    assert [q["id"] for q in outcome.run["questions"]] == [1]
    assert (
        outcome.run["metrics"]["questions"] == 1
        and outcome.run["metrics"]["faithful_yes"] == 1
    )
    assert len(embedder.queries) == 2 and len(llm.calls) == 2
    assert len(judge.calls) == 1
    assert (
        tmp_path / "last_run.json"
    ).read_text() == '{"from": "an earlier good run"}\n'


def test_a_429_inside_the_answer_stream_also_stops_the_run(
    tmp_path: Path, conn: Any
) -> None:
    llm = ScriptedLlm(stream_failure_at=2)
    outcome = make_run(tmp_path, conn, llm=llm)
    assert_partial(outcome, "answer", 2)
    assert [q["id"] for q in outcome.run["questions"]] == [1]


def test_a_429_while_embedding_a_question_stops_the_run(
    tmp_path: Path, conn: Any
) -> None:
    llm, judge = ScriptedLlm(), FakeJudge()
    outcome = make_run(
        tmp_path, conn, embedder=WordEmbedder(fail_query_at=2), llm=llm, judge=judge
    )
    assert_partial(outcome, "retrieval", 2)
    assert [q["id"] for q in outcome.run["questions"]] == [1]
    assert len(llm.calls) == 1 and len(judge.calls) == 1


def test_a_429_from_the_judge_stops_the_run_and_drops_that_question(
    tmp_path: Path, conn: Any
) -> None:
    llm, judge = ScriptedLlm(), FakeJudge(fail_at=2)
    outcome = make_run(tmp_path, conn, llm=llm, judge=judge)
    assert_partial(outcome, "judge", 2)
    assert [q["id"] for q in outcome.run["questions"]] == [1]
    assert len(llm.calls) == 2 and len(judge.calls) == 2


def test_a_429_while_ingesting_saves_a_run_with_no_questions(
    tmp_path: Path, conn: Any
) -> None:
    embedder, llm, judge = WordEmbedder(fail_documents=True), ScriptedLlm(), FakeJudge()
    outcome = make_run(tmp_path, conn, embedder=embedder, llm=llm, judge=judge)

    assert_partial(outcome, "ingest", None)
    assert outcome.run["questions"] == [] and outcome.run["metrics"]["questions"] == 0
    assert outcome.run["metrics"]["hit_rate_at_5"] is None
    assert embedder.queries == [] and llm.calls == [] and judge.calls == []
    assert not (tmp_path / "last_run.json").exists()
    assert [d["name"] for d in outcome.run["dataset"]["documents"]] == [
        "notes.txt",
        "rfc.pdf",
    ]


def test_an_unexpected_error_while_ingesting_is_not_hidden(
    tmp_path: Path, conn: Any
) -> None:
    class Broken(WordEmbedder):
        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            raise RuntimeError("disk on fire")

    with pytest.raises(RuntimeError, match="disk on fire"):
        make_run(tmp_path, conn, embedder=Broken())
    assert not (tmp_path / "runs").exists()


def test_is_rate_limit_knows_the_three_kinds_of_429() -> None:
    assert is_rate_limit(EmbeddingRateLimitError("x"))
    assert is_rate_limit(JudgeRateLimitError("x"))
    assert is_rate_limit(LlmUnavailableError("x", rate_limited=True))
    for other in (
        LlmUnavailableError("x"),
        JudgeError("x"),
        RuntimeError("429"),
        ValueError(),
    ):
        assert not is_rate_limit(other)


def test_the_question_embedding_is_cached_and_a_failure_is_not() -> None:
    inner = WordEmbedder(fail_query_at=1)
    cached = run_eval.CountingEmbedder(inner)
    with pytest.raises(EmbeddingRateLimitError):
        cached.embed_query("hello world")
    assert cached.query_calls == 0
    first = cached.embed_query("hello world")
    assert cached.embed_query("hello world") == first
    assert cached.query_calls == 1 and len(inner.queries) == 2
    assert cached.embed_documents(["a"]) == inner.embed_documents(["a"])


class OtherDatabase:
    def __init__(self) -> None:
        self.statements: list[str] = []

    def execute(self, sql: str, params: Any = None) -> Any:
        self.statements.append(sql)

        class Row:
            def fetchone(self) -> tuple[str]:
                return ("docchat",)

        return Row()


def test_reset_schema_refuses_any_database_but_docchat_eval() -> None:
    other = OtherDatabase()
    with pytest.raises(SafetyError, match="expected 'docchat_eval'"):
        reset_schema(other)
    assert not any("DROP" in s for s in other.statements)


def test_write_run_leaves_last_run_alone_when_none_is_given(tmp_path: Path) -> None:
    last = tmp_path / "last_run.json"
    last.write_text("old")
    path = write_run({"run_id": "r1"}, tmp_path / "runs", None)
    assert (
        json.loads(path.read_text()) == {"run_id": "r1"} and last.read_text() == "old"
    )
    write_run({"run_id": "r2"}, tmp_path / "runs", last)
    assert json.loads(last.read_text()) == {"run_id": "r2"}


def test_the_real_golden_file_loads_and_its_documents_are_known() -> None:
    golden = load_golden(GOLDEN_FILE, ["pep-0008.txt", "rfc3339.pdf"])
    assert len(golden.questions) == 54 and golden.name == "golden.jsonl"
    assert golden.sha256 == hashlib.sha256(GOLDEN_FILE.read_bytes()).hexdigest()


def test_unanswerable_questions_need_only_a_type(tmp_path: Path) -> None:
    refusal = {
        "id": 2,
        "q": "How does X work?",
        "answerable": False,
        "unanswerable_type": "near_miss",
    }
    golden = load_golden(write_golden(tmp_path, [QUESTIONS[0], refusal]))
    assert [q["id"] for q in golden.questions] == [1, 2]
    with pytest.raises(SafetyError, match="unanswerable_type"):
        load_golden(write_golden(tmp_path, [{**refusal, "unanswerable_type": "other"}]))
    with pytest.raises(SafetyError, match="answerable must be"):
        load_golden(write_golden(tmp_path, [{**refusal, "answerable": "no"}]))
    unknown_doc = {**QUESTIONS[0], "id": 3}
    with pytest.raises(SafetyError, match="unknown document"):
        load_golden(write_golden(tmp_path, [refusal, unknown_doc]), ["other.txt"])


def test_golden_problems_are_refused(tmp_path: Path) -> None:
    broken = dict(QUESTIONS[0])
    del broken["evidence"]
    with pytest.raises(SafetyError, match="missing"):
        load_golden(write_golden(tmp_path, [broken]))
    with pytest.raises(SafetyError, match="repeats id 1"):
        load_golden(write_golden(tmp_path, [QUESTIONS[0], QUESTIONS[0]]))
    with pytest.raises(SafetyError, match="unknown document"):
        load_golden(write_golden(tmp_path, QUESTIONS), ["other.txt"])
    empty = tmp_path / "empty.jsonl"
    empty.write_text("\n")
    with pytest.raises(SafetyError, match="no questions"):
        load_golden(empty)


class FakeGenaiClient:
    def __init__(
        self, text: str | None = "yes", error: Exception | None = None
    ) -> None:
        self.calls: list[dict[str, Any]] = []
        self.models = self
        self._text, self._error = text, error

    def generate_content(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if self._error:
            raise self._error

        class Response:
            text = self._text

        return Response()


def test_the_judge_calls_gemini_once_at_temperature_zero() -> None:
    client = FakeGenaiClient("yes")
    judge = GeminiJudge("unused-key", "judge-model-x", client=client)
    assert judge.verdict("SYSTEM", "USER") == "yes"
    (call,) = client.calls
    assert call["model"] == "judge-model-x" and call["contents"] == "USER"
    assert (
        call["config"].temperature == 0
        and call["config"].system_instruction == "SYSTEM"
    )


def test_the_judge_turns_a_missing_text_into_an_empty_reply() -> None:
    assert GeminiJudge("k", "m", client=FakeGenaiClient(None)).verdict("s", "u") == ""


def test_the_judge_separates_a_429_from_other_failures() -> None:
    limited = genai_errors.ClientError(
        429, {"error": {"message": "quota", "status": "X"}}
    )
    broken = genai_errors.ServerError(
        500, {"error": {"message": "boom", "status": "Y"}}
    )
    with pytest.raises(JudgeRateLimitError):
        GeminiJudge("k", "m", client=FakeGenaiClient(error=limited)).verdict("s", "u")
    with pytest.raises(JudgeError, match="HTTP 500") as error:
        GeminiJudge("k", "m", client=FakeGenaiClient(error=broken)).verdict("s", "u")
    assert not isinstance(error.value, JudgeRateLimitError)


def test_the_judge_prompt_asks_for_yes_or_no_and_carries_context_and_answer() -> None:
    system, user = build_judge_prompt(
        "Q?", "[1] (a.txt p.1) some text", "An answer [1]."
    )
    assert "exactly one word: yes or no" in system and "untrusted" in system
    for part in (
        "Sources:\n[1] (a.txt p.1) some text",
        "Question: Q?",
        "Answer:\nAn answer [1].",
        "yes or no",
    ):
        assert part in user


class FakeTime:
    """A clock that only moves when the fake sleep is called; records each sleep."""

    def __init__(self) -> None:
        self.now_value = 1000.0
        self.sleeps: list[float] = []

    def now(self) -> float:
        return self.now_value

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now_value += seconds

    def advance(self, seconds: float) -> None:
        self.now_value += seconds


class Recorder:
    """Stands in for everything main() would build, and records what was built when."""

    def __init__(self, llm: Any = None, base: Settings | None = None) -> None:
        self.events: list[str] = []
        self.llm = llm or ScriptedLlm()
        self.base = base or base_settings()
        self.seen_settings: list[Settings] = []
        self.time = FakeTime()

    @property
    def sleeps(self) -> list[float]:
        return self.time.sleeps

    def make_llm(self, settings: Settings) -> Any:
        self.events.append("llm")
        self.seen_settings.append(settings)
        return self.llm

    def make_embedder(self, settings: Settings) -> Any:
        self.events.append("embedder")
        return WordEmbedder()

    def make_judge(self, settings: Settings) -> Any:
        self.events.append("judge")
        return FakeJudge()

    def connect(self, url: str) -> Any:
        self.events.append("connect")
        return safety.connect_eval_db(url)

    def run(self, tmp_path: Path, *argv: str, **extra: Any) -> tuple[int, list[str]]:
        lines: list[str] = []
        options: dict[str, Any] = {
            "base_settings": self.base,
            "documents_loader": documents,
            "golden_path": write_golden(tmp_path),
            "runs_dir": tmp_path / "runs",
            "last_run_path": tmp_path / "last_run.json",
            "make_embedder": self.make_embedder,
            "make_llm": self.make_llm,
            "make_judge": self.make_judge,
            "connect": self.connect,
            "interactive": False,
            "out": lines.append,
            "sleep": self.time.sleep,
            "clock": self.time.now,
        }
        code = run_eval.main(list(argv), **{**options, **extra})
        return code, lines


def test_plan_only_prints_the_plan_and_builds_nothing(tmp_path: Path) -> None:
    rec = Recorder()
    code, lines = rec.run(tmp_path, "--chunk-size", "500", "--plan")
    text = "\n".join(lines)
    assert code == 0 and rec.events == []
    assert (
        "nothing has been called yet" in text
        and "total                 at most" in text
    )
    assert "A Grok key was found in the settings and is ignored" in text
    assert not (tmp_path / "runs").exists()


def test_without_yes_and_without_a_terminal_nothing_starts(tmp_path: Path) -> None:
    rec = Recorder()
    code, lines = rec.run(tmp_path, "--chunk-size", "500")
    assert code == 2 and rec.events == [] and lines[-1] == "Not started."


def test_typing_no_does_not_start_and_typing_y_does(tmp_path: Path, conn: Any) -> None:
    rec = Recorder()
    code, _ = rec.run(
        tmp_path, "--chunk-size", "500", ask=lambda prompt: "n", interactive=True
    )
    assert code == 2 and rec.events == []
    code, _ = rec.run(
        tmp_path, "--chunk-size", "500", ask=lambda prompt: "y", interactive=True
    )
    assert code == 0 and "connect" in rec.events


def test_the_real_work_starts_only_after_the_plan_is_printed_and_confirmed(
    tmp_path: Path, conn: Any
) -> None:
    rec = Recorder()
    code, lines = rec.run(tmp_path, "--chunk-size", "800", "--yes")
    text = "\n".join(lines)

    assert code == 0
    assert rec.events == ["llm", "embedder", "judge", "connect"]
    assert text.index("nothing has been called yet") < text.index("Ingesting notes.txt")
    assert "hit rate @5        0.67  (2/3)" in text
    assert "must-include rate  0.67  (2/3)" in text
    assert "faithfulness       1.00  (yes 2, no 0, unparsed 0, idk 1, errors 0)" in text
    assert "and last_run.json" in lines[-1]
    assert (tmp_path / "last_run.json").exists()
    assert len(list((tmp_path / "runs").glob("*-chunk800.json"))) == 1


def test_the_chain_the_run_uses_is_gemini_only_even_with_a_hostile_base(
    tmp_path: Path, conn: Any
) -> None:
    rec = Recorder()
    rec.run(tmp_path, "--chunk-size", "500", "--yes")
    (settings,) = rec.seen_settings
    assert (settings.llm_chain, settings.grok_api_key, settings.embedder) == (
        "gemini",
        "",
        "gemini",
    )


def test_a_chain_that_could_reach_grok_is_refused_before_any_connection(
    tmp_path: Path,
) -> None:
    llm = ScriptedLlm()
    llm.provider_names = ["grok", "gemini"]
    rec = Recorder(llm=llm)
    code, _ = rec.run(tmp_path, "--chunk-size", "500", "--yes")
    assert (
        code == 1 and "connect" not in rec.events and not (tmp_path / "runs").exists()
    )


def test_guards_refuse_before_anything_is_built(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cases = [
        (["--chunk-size", "600", "--yes"], None),
        (["--chunk-size", "500", "--min-score", "0", "--yes"], None),
        (["--chunk-size", "500", "--max-calls", "5", "--yes"], None),
        (
            ["--chunk-size", "500", "--yes"],
            base_settings(database_url="postgresql://u:p@db.neon.tech/x"),
        ),
        (["--chunk-size", "500", "--yes"], base_settings(gemini_api_key="")),
    ]
    for argv, base in cases:
        rec = Recorder(base=base)
        code, lines = rec.run(tmp_path, *argv)
        assert code == 1 and rec.events == [] and lines == []
    assert capsys.readouterr().err.count("Refused:") == len(cases)


def test_a_missing_document_is_refused_with_a_pointer_to_fetch_docs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def missing() -> list[DocInfo]:
        raise SafetyError(
            "pep-0008.txt is missing; run: backend/.venv/bin/python eval/fetch_docs.py"
        )

    rec = Recorder()
    code, _ = rec.run(
        tmp_path, "--chunk-size", "500", "--yes", documents_loader=missing
    )
    assert code == 1 and "fetch_docs.py" in capsys.readouterr().err and rec.events == []


def test_a_429_gives_exit_code_3_and_says_the_numbers_are_partial(
    tmp_path: Path, conn: Any
) -> None:
    rec = Recorder(llm=ScriptedLlm(fail_at=2))
    code, lines = rec.run(tmp_path, "--chunk-size", "500", "--yes")
    text = "\n".join(lines)
    assert code == 3
    assert "(INCOMPLETE)" in text and "stopped at answer (rate limit)" in text
    assert "only the 1 finished questions" in text
    assert lines[-1].endswith("(last_run.json not changed)")
    assert not (tmp_path / "last_run.json").exists()
    assert len(list((tmp_path / "runs").glob("*.json"))) == 1


def test_the_connection_is_closed_even_when_the_run_fails(tmp_path: Path) -> None:
    opened: list[Any] = []

    class Broken(WordEmbedder):
        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            raise RuntimeError("disk on fire")

    def connect(url: str) -> Any:
        opened.append(safety.connect_eval_db(url))
        return opened[-1]

    rec = Recorder()
    rec.make_embedder = lambda settings: Broken()  # type: ignore[method-assign]
    rec.connect = connect  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="disk on fire"):
        rec.run(tmp_path, "--chunk-size", "500", "--yes")
    assert len(opened) == 1 and opened[0].closed


def test_the_script_runs_directly_without_the_test_setup(tmp_path: Path) -> None:
    """The tests get backend/ on the path from conftest; a real `python eval/run_eval.py`
    must find `app` by itself."""
    import subprocess
    import sys

    script = Path(run_eval.__file__).resolve()
    done = subprocess.run(
        [sys.executable, str(script), "--help"],
        capture_output=True, text=True, cwd=tmp_path, timeout=60, check=False,
    )  # fmt: skip
    assert done.returncode == 0, done.stderr
    assert "--chunk-size" in done.stdout and "--plan" in done.stdout


class RecordingInner:
    """Records every embed_documents call; can refuse (429) on the nth one."""

    def __init__(self, fail_at: int | None = None) -> None:
        self.batches: list[list[str]] = []
        self.fail_at = fail_at
        self.queries: list[str] = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.batches.append(list(texts))
        if self.fail_at == len(self.batches):
            raise EmbeddingRateLimitError("embedding rate limit")
        return [[float(len(t))] for t in texts]

    def embed_query(self, text: str) -> list[float]:
        self.queries.append(text)
        return [0.5]


def test_documents_go_in_batches_of_20_with_a_pause_between_batches() -> None:
    inner, sleeps = RecordingInner(), []
    paced = run_eval.PacedEmbedder(inner, sleep=sleeps.append)
    texts = [f"t{n}" for n in range(45)]
    vectors = paced.embed_documents(texts)

    assert [len(b) for b in inner.batches] == [20, 20, 5]
    assert [t for b in inner.batches for t in b] == texts
    assert vectors == [[float(len(t))] for t in texts]
    assert sleeps == [20, 20]


def test_exact_multiples_and_small_inputs_make_no_extra_batch_or_pause() -> None:
    inner, sleeps = RecordingInner(), []
    paced = run_eval.PacedEmbedder(inner, sleep=sleeps.append)
    paced.embed_documents(["a"] * 20)
    assert [len(b) for b in inner.batches] == [20] and sleeps == []
    assert paced.embed_documents([]) == [] and len(inner.batches) == 1 and sleeps == []


def test_the_pause_also_comes_between_two_documents() -> None:
    inner, sleeps = RecordingInner(), []
    paced = run_eval.PacedEmbedder(inner, sleep=sleeps.append)
    paced.embed_documents(["a"] * 3)
    paced.embed_documents(["b"] * 3)
    paced.embed_documents(["c"] * 3)
    assert len(inner.batches) == 3 and sleeps == [20, 20]
    assert paced.batches_sent == 3


def test_questions_are_not_batched_or_paused() -> None:
    inner, sleeps = RecordingInner(), []
    paced = run_eval.PacedEmbedder(inner, sleep=sleeps.append)
    assert paced.embed_query("why?") == [0.5] and paced.embed_query("how?") == [0.5]
    assert inner.queries == ["why?", "how?"] and sleeps == []


def test_a_429_stops_at_once_with_no_retry_and_no_further_pause() -> None:
    inner, sleeps = RecordingInner(fail_at=2), []
    paced = run_eval.PacedEmbedder(inner, sleep=sleeps.append)
    with pytest.raises(EmbeddingRateLimitError):
        paced.embed_documents(["a"] * 70)
    assert len(inner.batches) == 2
    assert sleeps == [20]


def test_the_batch_size_and_pause_can_be_set_and_are_checked() -> None:
    inner, sleeps = RecordingInner(), []
    paced = run_eval.PacedEmbedder(
        inner, batch_size=2, pause_seconds=0.5, sleep=sleeps.append
    )
    paced.embed_documents(["a"] * 5)
    assert [len(b) for b in inner.batches] == [2, 2, 1] and sleeps == [0.5, 0.5]
    for batch, pause in ((0, 20), (-1, 20), (20, -1)):
        with pytest.raises(ValueError):
            run_eval.PacedEmbedder(inner, batch_size=batch, pause_seconds=pause)


def test_the_pacing_defaults_are_the_agreed_ones() -> None:
    paced = run_eval.PacedEmbedder(RecordingInner())
    assert (paced._batch_size, paced._pause) == (20, 20)
    assert paced._sleep is time.sleep


def test_the_pause_is_announced_while_waiting() -> None:
    logged: list[str] = []
    paced = run_eval.PacedEmbedder(
        RecordingInner(), sleep=lambda s: None, log=logged.append
    )
    paced.embed_documents(["a"] * 25)
    assert logged == ["  pausing 20 s before the next embedding batch ..."]


def test_main_paces_the_real_embedder_and_never_sleeps_for_real_in_tests(
    tmp_path: Path, conn: Any
) -> None:
    rec = Recorder()
    code, lines = rec.run(tmp_path, "--chunk-size", "500", "--yes")
    assert code == 0
    assert rec.sleeps == [20, 6, 6, 6]
    assert any("pausing 20 s" in line for line in lines)


def test_a_429_while_pacing_in_main_still_gives_a_partial_run(
    tmp_path: Path, conn: Any
) -> None:
    rec = Recorder()
    rec.make_embedder = lambda settings: WordEmbedder(fail_documents=True)  # type: ignore[method-assign]
    code, lines = rec.run(tmp_path, "--chunk-size", "500", "--yes")
    assert code == 3 and rec.sleeps == []
    assert "stopped at ingest (rate limit)" in "\n".join(lines)


def test_the_chat_pacer_spaces_calls_by_the_gap_and_never_waits_for_the_first() -> None:
    clock = FakeTime()
    pacer = run_eval.ChatPacer(6, sleep=clock.sleep, clock=clock.now)
    pacer.wait()
    assert clock.sleeps == []
    pacer.wait()
    assert clock.sleeps == [6]
    clock.advance(10)
    pacer.wait()
    assert clock.sleeps == [6]
    clock.advance(4)
    pacer.wait()
    assert clock.sleeps == [6, 2]
    assert pacer.calls == 4


def test_the_chat_pacer_measures_from_the_start_of_the_previous_call() -> None:
    clock = FakeTime()
    pacer = run_eval.ChatPacer(6, sleep=clock.sleep, clock=clock.now)
    pacer.wait()
    clock.advance(2.5)
    pacer.wait()
    assert clock.sleeps == [3.5]


def test_the_chat_pacer_defaults_and_checks() -> None:
    pacer = run_eval.ChatPacer()
    assert (pacer._gap, pacer._sleep, pacer._clock) == (6, time.sleep, time.monotonic)
    with pytest.raises(ValueError):
        run_eval.ChatPacer(-1)
    clock = FakeTime()
    zero = run_eval.ChatPacer(0, sleep=clock.sleep, clock=clock.now)
    zero.wait()
    zero.wait()
    assert clock.sleeps == []


class OrderLlm:
    """Records when the model is called, relative to the pacer's waits."""

    provider_names: ClassVar[list[str]] = ["gemini"]

    def __init__(self, events: list[str], failure: Exception | None = None) -> None:
        self.events, self.failure = events, failure

    def stream(self, system: str, user: str) -> Iterator[str]:
        self.events.append("llm")
        if self.failure:
            raise self.failure
        yield "a "
        yield "b"


def test_the_paced_llm_waits_before_the_model_is_called_and_passes_everything_through() -> (
    None
):
    clock, events = FakeTime(), []
    pacer = run_eval.ChatPacer(
        6, sleep=lambda s: (events.append("wait"), clock.sleep(s)), clock=clock.now
    )
    llm = run_eval.PacedLlm(OrderLlm(events), pacer)
    assert llm.provider_names == ["gemini"]
    assert list(llm.stream("s", "u")) == ["a ", "b"]
    assert list(llm.stream("s", "u")) == ["a ", "b"]
    assert events == ["llm", "wait", "llm"]


def test_the_paced_llm_lets_a_429_through_without_retrying() -> None:
    clock, events = FakeTime(), []
    pacer = run_eval.ChatPacer(6, sleep=clock.sleep, clock=clock.now)
    llm = run_eval.PacedLlm(
        OrderLlm(events, LlmUnavailableError("limit", rate_limited=True)), pacer
    )
    with pytest.raises(LlmUnavailableError):
        list(llm.stream("s", "u"))
    assert events == ["llm"] and clock.sleeps == [] and pacer.calls == 1


def test_a_llm_without_provider_names_reports_none() -> None:
    class Bare:
        def stream(self, system: str, user: str) -> Iterator[str]:
            yield "x"

    assert run_eval.PacedLlm(Bare(), run_eval.ChatPacer()).provider_names is None


def test_the_paced_judge_waits_and_passes_the_reply_and_a_429_through() -> None:
    clock = FakeTime()
    pacer = run_eval.ChatPacer(6, sleep=clock.sleep, clock=clock.now)
    judge = run_eval.PacedJudge(FakeJudge("yes"), pacer)
    assert judge.model == "judge-model-x"
    assert judge.verdict("s", "u") == "yes" and judge.verdict("s", "u") == "yes"
    assert clock.sleeps == [6]
    limited = run_eval.PacedJudge(FakeJudge(fail_at=1), pacer)
    with pytest.raises(JudgeRateLimitError):
        limited.verdict("s", "u")


def test_answers_and_judge_calls_share_one_gap() -> None:
    clock, events = FakeTime(), []
    pacer = run_eval.ChatPacer(6, sleep=clock.sleep, clock=clock.now)
    llm = run_eval.PacedLlm(OrderLlm(events), pacer)
    judge = run_eval.PacedJudge(FakeJudge("yes"), pacer)
    list(llm.stream("s", "u"))
    judge.verdict("s", "u")
    list(llm.stream("s", "u"))
    assert clock.sleeps == [6, 6] and pacer.calls == 3


def test_a_chat_429_in_main_stops_with_no_retry_and_no_extra_wait(
    tmp_path: Path, conn: Any
) -> None:
    llm = ScriptedLlm(fail_at=2)
    rec = Recorder(llm=llm)
    code, _ = rec.run(tmp_path, "--chunk-size", "500", "--yes")
    assert code == 3 and len(llm.calls) == 2
    assert rec.sleeps == [20, 6, 6]


def alarm_is_idle() -> bool:
    return signal.getitimer(signal.ITIMER_REAL) == (0.0, 0.0)


def test_time_limit_lets_a_quick_step_finish_and_restores_the_signal_state() -> None:
    before = signal.getsignal(signal.SIGALRM)
    with run_eval.time_limit(5):
        pass
    assert alarm_is_idle() and signal.getsignal(signal.SIGALRM) == before


def test_time_limit_interrupts_a_step_that_takes_too_long() -> None:
    before = signal.getsignal(signal.SIGALRM)
    began = time.monotonic()
    with (
        pytest.raises(run_eval.StepTimeout, match=r"timed out after 0\.2 s"),
        run_eval.time_limit(0.2),
    ):
        time.sleep(10)
    assert time.monotonic() - began < 3
    assert alarm_is_idle() and signal.getsignal(signal.SIGALRM) == before


def test_time_limit_interrupts_a_read_that_waits_on_a_silent_socket() -> None:
    """What actually happened: a request sent, a reply that never comes."""
    quiet, _other = socket.socketpair()
    try:
        with pytest.raises(run_eval.StepTimeout), run_eval.time_limit(0.2):
            quiet.recv(1)
    finally:
        quiet.close()
        _other.close()
    assert alarm_is_idle()


def test_time_limit_is_cancelled_when_the_step_raises_something_else() -> None:
    with pytest.raises(ZeroDivisionError), run_eval.time_limit(5):
        1 / 0  # noqa: B018
    assert alarm_is_idle()


def test_time_limit_must_be_positive() -> None:
    for bad in (0, -1):
        with pytest.raises(ValueError), run_eval.time_limit(bad):
            pass


def test_the_default_limits_are_the_agreed_ones() -> None:
    import inspect

    parameters = inspect.signature(run_evaluation).parameters
    assert parameters["question_timeout"].default == 120
    assert parameters["ingest_timeout"].default == 900


class Slow:
    """Mixin helper: sleeps for a long time on the nth call."""

    @staticmethod
    def hang() -> None:
        time.sleep(30)


class HangingLlm(ScriptedLlm):
    def __init__(self, hang_at: int) -> None:
        super().__init__()
        self.hang_at = hang_at

    def stream(self, system: str, user: str) -> Iterator[str]:
        if len(self.calls) + 1 == self.hang_at:
            self.calls.append((system, user))
            Slow.hang()
        yield from super().stream(system, user)


class HangingJudge(FakeJudge):
    def __init__(self, hang_at: int) -> None:
        super().__init__("yes")
        self.hang_at = hang_at

    def verdict(self, system: str, user: str) -> str:
        if len(self.calls) + 1 == self.hang_at:
            self.calls.append((system, user))
            Slow.hang()
        return super().verdict(system, user)


class HangingEmbedder(WordEmbedder):
    def __init__(
        self, hang_query_at: int | None = None, hang_documents: bool = False
    ) -> None:
        super().__init__()
        self.hang_query_at, self.hang_documents = hang_query_at, hang_documents

    def embed_query(self, text: str) -> list[float]:
        if self.hang_query_at == len(self.queries) + 1:
            self.queries.append(text)
            Slow.hang()
        return super().embed_query(text)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if self.hang_documents:
            Slow.hang()
        return super().embed_documents(texts)


def run_with_limits(tmp_path: Path, conn: Any, **parts: Any) -> run_eval.RunOutcome:
    settings = build_eval_settings(base_settings(), 500)
    docs = documents()
    golden = load_golden(write_golden(tmp_path))
    judge = parts.pop("judge", None) or FakeJudge()
    plan = plan_run(settings, docs, len(golden.questions), judge.model)
    return run_evaluation(
        conn=conn, settings=settings, documents=docs, golden=golden, plan=plan,
        embedder=parts.pop("embedder", None) or WordEmbedder(),
        llm=parts.pop("llm", None) or ScriptedLlm(),
        judge=judge, runs_dir=tmp_path / "runs", last_run_path=tmp_path / "last_run.json",
        now=Clock(), log=lambda line: None,
        sleep=parts.pop("sleep", None) or (lambda seconds: None), **parts,
    )  # fmt: skip


def test_an_answer_that_hangs_is_recorded_as_an_error_and_the_run_goes_on(
    tmp_path: Path, conn: Any
) -> None:
    judge = FakeJudge()
    outcome = run_with_limits(
        tmp_path, conn, llm=HangingLlm(hang_at=1), judge=judge, question_timeout=0.4
    )
    run = outcome.run
    first = run["questions"][0]
    assert outcome.complete and run["complete"] and len(run["questions"]) == 3
    assert run["metrics"]["errors"] == 1
    assert first["error"] == "answer: StepTimeout: timed out after 0.4 s"
    assert first["answer"] == "" and first["judge_raw"] is None
    assert first["must_include_ok"] is False and first["hit"] is True
    assert (
        run["questions"][1]["error"] is None
        and run["questions"][1]["faithful"] == "yes"
    )
    assert len(judge.calls) == 1
    assert alarm_is_idle()


def test_a_judge_call_that_hangs_is_an_error_that_keeps_the_answer(
    tmp_path: Path, conn: Any
) -> None:
    outcome = run_with_limits(
        tmp_path, conn, judge=HangingJudge(hang_at=1), question_timeout=0.4
    )
    first = outcome.run["questions"][0]
    assert outcome.complete and outcome.run["metrics"]["errors"] == 1
    assert first["error"] == "judge: StepTimeout: timed out after 0.4 s"
    assert first["answer"] and first["judge_raw"] is None and first["faithful"] is None
    assert outcome.run["questions"][1]["faithful"] == "yes"


def test_a_question_embedding_that_hangs_is_an_error_at_the_retrieval_stage(
    tmp_path: Path, conn: Any
) -> None:
    outcome = run_with_limits(
        tmp_path, conn, embedder=HangingEmbedder(hang_query_at=1), question_timeout=0.4
    )
    first = outcome.run["questions"][0]
    assert (
        outcome.complete
        and first["error"] == "retrieval: StepTimeout: timed out after 0.4 s"
    )
    assert "retrieved" not in first and outcome.run["metrics"]["errors"] == 1
    assert not first["hit"]


def test_each_question_has_its_own_time_budget(tmp_path: Path, conn: Any) -> None:
    llm = HangingLlm(hang_at=1)
    outcome = run_with_limits(tmp_path, conn, llm=llm, question_timeout=0.4)
    assert [q["error"] is None for q in outcome.run["questions"]] == [False, True, True]


def test_an_ingest_that_hangs_stops_the_run_and_saves_a_partial_file(
    tmp_path: Path, conn: Any
) -> None:
    llm = ScriptedLlm()
    outcome = run_with_limits(
        tmp_path,
        conn,
        embedder=HangingEmbedder(hang_documents=True),
        llm=llm,
        ingest_timeout=0.4,
    )
    assert not outcome.complete and outcome.run["questions"] == []
    assert outcome.run["stopped"] == {
        "stage": "ingest",
        "question_id": None,
        "message": "notes.txt: timed out after 0.4 s",
    }
    assert outcome.path.exists() and not (tmp_path / "last_run.json").exists()
    assert llm.calls == [] and alarm_is_idle()


def on_disk(tmp_path: Path) -> dict[str, Any]:
    (path,) = list((tmp_path / "runs").glob("*.json"))
    return json.loads(path.read_text(encoding="utf-8"))


def test_the_run_file_exists_after_ingest_and_grows_after_every_question(
    tmp_path: Path, conn: Any
) -> None:
    seen: list[tuple[int, bool, Any]] = []

    class SpyEmbedder(WordEmbedder):
        def embed_query(self, text: str) -> list[float]:
            seen.append(snapshot_now())
            return super().embed_query(text)

    def snapshot_now() -> tuple[int, bool, Any]:
        run = on_disk(tmp_path)
        return len(run["questions"]), run["complete"], run["finished_at"]

    outcome = run_with_limits(tmp_path, conn, embedder=SpyEmbedder())
    assert seen == [(0, False, None), (1, False, None), (2, False, None)]
    final = on_disk(tmp_path)
    assert (
        final["complete"] is True
        and final["finished_at"]
        and len(final["questions"]) == 3
    )
    assert final == outcome.run
    assert not list((tmp_path / "runs").glob("*.tmp"))


def test_an_in_progress_file_never_becomes_last_run(tmp_path: Path, conn: Any) -> None:
    class SpyJudge(FakeJudge):
        def verdict(self, system: str, user: str) -> str:
            assert not (tmp_path / "last_run.json").exists()
            return super().verdict(system, user)

    outcome = run_with_limits(tmp_path, conn, judge=SpyJudge())
    assert (tmp_path / "last_run.json").exists() and outcome.complete


def test_ctrl_c_saves_the_partial_run_marked_interrupted_and_stops(
    tmp_path: Path, conn: Any
) -> None:
    llm = ScriptedLlm(fail_at=2, failure=KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt):
        run_with_limits(tmp_path, conn, llm=llm)
    saved = on_disk(tmp_path)
    assert saved["complete"] is False and saved["finished_at"]
    assert saved["stopped"] == {
        "stage": "answer",
        "question_id": 2,
        "message": "interrupted",
    }
    assert [q["id"] for q in saved["questions"]] == [1]
    assert not (tmp_path / "last_run.json").exists() and alarm_is_idle()


def test_ctrl_c_during_ingest_saves_a_file_too(tmp_path: Path, conn: Any) -> None:
    class Interrupt(WordEmbedder):
        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        run_with_limits(tmp_path, conn, embedder=Interrupt())
    saved = on_disk(tmp_path)
    assert saved["stopped"] == {
        "stage": "ingest",
        "question_id": None,
        "message": "interrupted",
    }
    assert saved["questions"] == []


def test_each_log_line_is_flushed_at_once(monkeypatch: pytest.MonkeyPatch) -> None:
    class Out:
        def __init__(self) -> None:
            self.text, self.flushes = "", 0

        def write(self, data: str) -> int:
            self.text += data
            return len(data)

        def flush(self) -> None:
            self.flushes += 1

    out = Out()
    monkeypatch.setattr("sys.stdout", out)
    run_eval._say("hello")
    run_eval._say("world")
    assert out.text == "hello\nworld\n" and out.flushes >= 2


def test_the_command_line_entry_is_line_buffered_and_turns_sigterm_into_a_save(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    handlers: dict[int, Any] = {}
    monkeypatch.setattr(
        signal, "signal", lambda number, handler: handlers.setdefault(number, handler)
    )
    reconfigured: list[dict[str, Any]] = []

    class Out:
        def reconfigure(self, **kwargs: Any) -> None:
            reconfigured.append(kwargs)

        def write(self, data: str) -> int:
            return len(data)

        def flush(self) -> None:
            pass

    monkeypatch.setattr("sys.stdout", Out())
    monkeypatch.setattr(run_eval, "main", lambda: 3)
    assert run_eval._cli() == 3
    assert reconfigured == [{"line_buffering": True}]
    assert handlers[signal.SIGTERM] is run_eval._terminate
    with pytest.raises(KeyboardInterrupt):
        run_eval._terminate(signal.SIGTERM, None)

    def interrupted() -> int:
        raise KeyboardInterrupt

    monkeypatch.setattr(run_eval, "main", interrupted)
    assert run_eval._cli() == 130
    assert "partial run file was saved" in capsys.readouterr().err


BUSY = LlmUnavailableError(UNAVAILABLE_MESSAGE)


def test_is_server_error_picks_only_the_failures_worth_another_try() -> None:
    yes = [
        BUSY,
        JudgeError("judge: HTTP 500", status=500),
        JudgeError("judge: HTTP 503", status=503),
    ]
    no = [
        LlmUnavailableError(RATE_LIMITED_MESSAGE, rate_limited=True),
        LlmUnavailableError(UNAVAILABLE_MESSAGE, rate_limited=True),
        LlmUnavailableError("The answer stopped partway."),
        JudgeRateLimitError("judge: HTTP 429"),
        EmbeddingRateLimitError("429"),
        JudgeError("judge: HTTP 400", status=400),
        JudgeError("judge: HTTP 499", status=499),
        JudgeError("judge failed"),
        run_eval.StepTimeout("timed out"),
        RuntimeError("boom"),
    ]
    assert all(run_eval.is_server_error(error) for error in yes)
    assert not any(run_eval.is_server_error(error) for error in no)


def test_the_judge_keeps_the_http_status_it_failed_with() -> None:
    class Failing:
        class models:
            @staticmethod
            def generate_content(**kwargs: Any) -> Any:
                raise genai_errors.APIError(503, {"error": {"message": "busy"}})

    judge = run_eval.GeminiJudge("k", "m", client=Failing())
    with pytest.raises(JudgeError) as caught:
        judge.verdict("s", "u")
    assert caught.value.status == 503 and str(caught.value) == "judge: HTTP 503"
    assert "k" not in str(caught.value)


def retry_call(
    step: Callable[[], Any], **overrides: Any
) -> tuple[Any, dict[str, int], list[float]]:
    sleeps: list[float] = []
    tries = {"answer": 0}
    options: dict[str, Any] = {
        "key": "answer", "tries": tries, "limit": 5, "extra_attempts": 2, "wait": 15,
        "sleep": sleeps.append, "log": lambda line: None, "label": "step",
    }  # fmt: skip
    result = run_eval.attempt_with_retries(step, **{**options, **overrides})
    return result, tries, sleeps


def test_attempt_with_retries_stops_after_the_extra_attempts_are_used() -> None:
    calls: list[int] = []

    def always_busy() -> None:
        calls.append(1)
        raise BUSY

    sleeps: list[float] = []
    tries = {"answer": 0}
    with pytest.raises(LlmUnavailableError):
        run_eval.attempt_with_retries(
            always_busy, key="answer", tries=tries, limit=5, extra_attempts=2, wait=15,
            sleep=sleeps.append, log=lambda line: None, label="x",
        )  # fmt: skip
    assert len(calls) == 3 and tries == {"answer": 3} and sleeps == [15, 15]


def test_attempt_with_retries_returns_the_first_good_result_and_counts_tries() -> None:
    outcomes = iter([BUSY, BUSY, "fine"])

    def flaky() -> str:
        value = next(outcomes)
        if isinstance(value, Exception):
            raise value
        return value

    result, tries, sleeps = retry_call(flaky)
    assert result == "fine" and tries == {"answer": 3} and sleeps == [15, 15]


def test_attempt_with_retries_does_not_retry_anything_else() -> None:
    for error in (
        LlmUnavailableError(RATE_LIMITED_MESSAGE, rate_limited=True),
        RuntimeError("boom"),
        run_eval.StepTimeout("late"),
        JudgeError("judge: HTTP 404", status=404),
    ):
        calls: list[int] = []

        def failing(error: Exception = error, calls: list[int] = calls) -> None:
            calls.append(1)
            raise error

        sleeps: list[float] = []
        with pytest.raises(type(error)):
            retry_call(failing, sleep=sleeps.append)
        assert len(calls) == 1 and sleeps == []


def test_attempt_with_retries_lets_ctrl_c_through_without_a_retry() -> None:
    calls: list[int] = []

    def interrupted() -> None:
        calls.append(1)
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        retry_call(interrupted)
    assert len(calls) == 1


def test_attempt_with_retries_gives_each_try_its_own_time_limit_and_waits_outside_it() -> (
    None
):
    outcomes = iter([BUSY, "fine"])

    def slowish() -> str:
        time.sleep(0.3)
        value = next(outcomes)
        if isinstance(value, Exception):
            raise value
        return value

    result, tries, _ = retry_call(
        slowish, limit=0.4, sleep=lambda seconds: time.sleep(0.6)
    )
    assert result == "fine" and tries == {"answer": 2} and alarm_is_idle()


def test_an_answer_that_fails_twice_with_a_server_error_is_tried_again(
    tmp_path: Path, conn: Any
) -> None:
    clock, logs = FakeTime(), []
    llm = ScriptedLlm(fail_on=(1, 2), failure=BUSY)
    judge = FakeJudge()
    outcome = make_run(
        tmp_path, conn, llm=llm, judge=judge, sleep=clock.sleep, log=logs.append
    )
    run = outcome.run
    first = run["questions"][0]
    assert first["error"] is None and first["faithful"] == "yes" and first["answer"]
    assert first["attempts"] == {"answer": 3, "judge": 1}
    assert [q["attempts"] for q in run["questions"][1:]] == [
        {"answer": 1, "judge": 1},
        {"answer": 1, "judge": 0},
    ]
    assert clock.sleeps == [15, 15]
    assert run["metrics"]["errors"] == 0 and outcome.clean
    assert run["calls"]["answers"] == len(llm.calls) == 4
    assert run["calls"]["judge"] == len(judge.calls) == 2
    assert any("trying again in 15 s (try 2 of 3)" in line for line in logs)
    assert any("trying again in 15 s (try 3 of 3)" in line for line in logs)


def test_an_answer_that_keeps_failing_is_an_error_after_three_tries(
    tmp_path: Path, conn: Any
) -> None:
    clock = FakeTime()
    judge = FakeJudge()
    llm = ScriptedLlm(fail_on=(1, 2, 3), failure=BUSY)
    outcome = make_run(tmp_path, conn, llm=llm, judge=judge, sleep=clock.sleep)
    first = outcome.run["questions"][0]
    assert outcome.complete and outcome.run["metrics"]["errors"] == 1
    assert first["error"].startswith("answer: LlmUnavailableError: ")
    assert first["attempts"] == {"answer": 3, "judge": 0}
    assert first["answer"] == "" and first["judge_raw"] is None
    assert first["must_include_ok"] is False
    assert clock.sleeps == [15, 15]
    assert len(judge.calls) == 1


def test_a_judge_call_that_fails_with_a_server_error_is_tried_again(
    tmp_path: Path, conn: Any
) -> None:
    clock = FakeTime()
    judge = FakeJudge(fail_on=(1,), failure=JudgeError("judge: HTTP 503", status=503))
    outcome = make_run(tmp_path, conn, judge=judge, sleep=clock.sleep)
    first = outcome.run["questions"][0]
    assert first["error"] is None and first["faithful"] == "yes"
    assert first["attempts"] == {"answer": 1, "judge": 2}
    assert clock.sleeps == [15] and outcome.clean
    assert outcome.run["calls"]["judge"] == len(judge.calls) == 3


def test_a_judge_that_keeps_failing_is_an_error_that_keeps_the_answer(
    tmp_path: Path, conn: Any
) -> None:
    clock = FakeTime()
    judge = FakeJudge(
        fail_on=(1, 2, 3), failure=JudgeError("judge: HTTP 503", status=503)
    )
    outcome = make_run(tmp_path, conn, judge=judge, sleep=clock.sleep)
    first = outcome.run["questions"][0]
    assert first["error"] == "judge: JudgeError: judge: HTTP 503"
    assert first["answer"] and first["faithful"] is None
    assert first["attempts"] == {"answer": 1, "judge": 3} and clock.sleeps == [15, 15]
    assert outcome.complete and not outcome.clean


def test_other_failures_are_recorded_at_once_without_a_retry(
    tmp_path: Path, conn: Any
) -> None:
    cases = [
        ("llm", ScriptedLlm(fail_on=(1,), failure=RuntimeError("boom")), None, "answer: RuntimeError: boom"),
        ("llm", ScriptedLlm(fail_on=(1,), failure=LlmUnavailableError("stopped")), None, "answer: LlmUnavailableError: stopped"),
        ("judge", None, FakeJudge(fail_on=(1,), failure=JudgeError("judge: HTTP 400", status=400)), "judge: JudgeError: judge: HTTP 400"),
        ("judge", None, FakeJudge(fail_on=(1,), failure=JudgeError("judge: HTTP 503")), "judge: JudgeError: judge: HTTP 503"),
    ]  # fmt: skip
    for step, llm, judge, expected in cases:
        clock = FakeTime()
        extra = {"llm": llm} if llm else {"judge": judge}
        outcome = make_run(tmp_path, conn, sleep=clock.sleep, **extra)
        first = outcome.run["questions"][0]
        assert first["error"] == expected, expected
        assert first["attempts"][step if step == "judge" else "answer"] == 1
        assert clock.sleeps == []


def test_a_429_is_never_retried_and_still_stops_the_run(
    tmp_path: Path, conn: Any
) -> None:
    for extra in ({"llm": ScriptedLlm(fail_at=1)}, {"judge": FakeJudge(fail_at=1)}):
        clock = FakeTime()
        outcome = make_run(tmp_path, conn, sleep=clock.sleep, **extra)
        assert not outcome.complete and outcome.run["stopped"]["question_id"] == 1
        assert clock.sleeps == [] and not (tmp_path / "last_run.json").exists()


def test_a_timeout_is_recorded_and_not_retried(tmp_path: Path, conn: Any) -> None:
    clock = FakeTime()
    outcome = run_with_limits(
        tmp_path,
        conn,
        llm=HangingLlm(hang_at=1),
        question_timeout=0.4,
        sleep=clock.sleep,
    )
    first = outcome.run["questions"][0]
    assert first["error"] == "answer: StepTimeout: timed out after 0.4 s"
    assert first["attempts"] == {"answer": 1, "judge": 0} and clock.sleeps == []


def test_the_wait_between_tries_does_not_count_against_the_time_limit(
    tmp_path: Path, conn: Any
) -> None:
    outcome = run_with_limits(
        tmp_path, conn, llm=ScriptedLlm(fail_on=(1,), failure=BUSY),
        question_timeout=0.4, retry_wait=1, sleep=lambda seconds: time.sleep(0.6),
    )  # fmt: skip
    first = outcome.run["questions"][0]
    assert first["error"] is None and first["attempts"]["answer"] == 2


def test_the_number_of_extra_tries_and_the_wait_come_from_the_plan(
    tmp_path: Path, conn: Any
) -> None:
    clock = FakeTime()
    llm = ScriptedLlm(fail_on=(1, 2), failure=BUSY)
    outcome = make_run(
        tmp_path, conn, llm=llm, sleep=clock.sleep, retry_extra_attempts=1, retry_wait=7
    )
    assert outcome.run["questions"][0]["attempts"]["answer"] == 2
    assert outcome.run["questions"][0]["error"].startswith(
        "answer: LlmUnavailableError"
    )
    assert clock.sleeps == [7]
    clock = FakeTime()
    outcome = make_run(
        tmp_path, conn, llm=ScriptedLlm(fail_on=(1,), failure=BUSY), sleep=clock.sleep,
        retry_extra_attempts=0,
    )  # fmt: skip
    assert outcome.run["questions"][0]["attempts"]["answer"] == 1 and clock.sleeps == []


def test_a_finished_run_with_an_errored_question_does_not_replace_last_run(
    tmp_path: Path, conn: Any
) -> None:
    last_run = tmp_path / "last_run.json"
    last_run.write_text('{"keep": "the earlier good run"}\n', encoding="utf-8")
    outcome = make_run(
        tmp_path, conn, judge=FakeJudge(fail_at=1, failure=JudgeError("judge: HTTP 400", status=400))
    )  # fmt: skip
    assert (
        outcome.complete and not outcome.clean and outcome.run["metrics"]["errors"] == 1
    )
    assert last_run.read_text(encoding="utf-8") == '{"keep": "the earlier good run"}\n'
    saved = json.loads(outcome.path.read_text(encoding="utf-8"))
    assert saved["complete"] is True and saved == outcome.run


def test_a_finished_run_without_errors_still_replaces_last_run(
    tmp_path: Path, conn: Any
) -> None:
    last_run = tmp_path / "last_run.json"
    last_run.write_text("{}\n", encoding="utf-8")
    outcome = make_run(tmp_path, conn)
    assert outcome.complete and outcome.clean
    assert json.loads(last_run.read_text(encoding="utf-8")) == outcome.run


def test_a_run_that_recovered_through_a_retry_counts_as_clean(
    tmp_path: Path, conn: Any
) -> None:
    outcome = make_run(tmp_path, conn, llm=ScriptedLlm(fail_on=(1,), failure=BUSY))
    assert outcome.clean and (tmp_path / "last_run.json").exists()


def test_the_summary_says_why_last_run_was_not_updated(
    tmp_path: Path, conn: Any
) -> None:
    rec = Recorder(llm=ScriptedLlm(fail_on=(1, 2, 3), failure=BUSY))
    code, lines = rec.run(tmp_path, "--chunk-size", "500", "--yes")
    assert code == 0
    assert lines[-1].endswith("(last_run.json not changed: 1 question(s) had errors)")
    assert not (tmp_path / "last_run.json").exists()
    assert rec.sleeps.count(15) == 2


def test_the_summary_for_a_clean_run_mentions_last_run(
    tmp_path: Path, conn: Any
) -> None:
    rec = Recorder()
    code, lines = rec.run(tmp_path, "--chunk-size", "500", "--yes")
    assert code == 0 and lines[-1].endswith("and last_run.json")
    assert (tmp_path / "last_run.json").exists()


FAR = {
    "id": 4,
    "q": "Explain quantum entanglement of photons",
    "answerable": False,
    "unanswerable_type": "out_of_corpus",
}
CLOSE = {
    "id": 5,
    "q": "Is the maximum line length seventy nine characters in the leap seconds?",
    "answerable": False,
    "unanswerable_type": "near_miss",
}
MIXED = [QUESTIONS[0], FAR, CLOSE]


def test_unanswerable_questions_are_scored_for_refusal_and_never_judged(
    tmp_path: Path, conn: Any
) -> None:
    judge, llm = FakeJudge(), ScriptedLlm()
    run = make_run(
        tmp_path,
        conn,
        questions=MIXED,
        judge=judge,
        llm=llm,
        plan_options={"answerable": 1},
    ).run
    metrics = run["metrics"]
    assert (
        metrics["answerable_questions"] == 1 and metrics["unanswerable_questions"] == 2
    )
    assert (metrics["refused"], metrics["corrected"]) == (1, 0)
    assert metrics["refusal_accuracy"] == 0.5 and metrics["fabrication_rate"] == 0.5
    assert metrics["refusal_by_type"]["out_of_corpus"]["refused"] == 1
    assert metrics["refusal_by_type"]["near_miss"]["refused"] == 0
    assert len(judge.calls) == 1 and len(llm.calls) == 2
    far, close = run["questions"][1], run["questions"][2]
    assert far["answerable"] is False and far["refusal"] == "message"
    assert far["unanswerable_type"] == "out_of_corpus" and "expected_doc" not in far
    assert close["refusal"] is None and close["faithful"] is None
    assert run["calls"]["judge"] == 1 and run["calls"]["answers"] == 2


def test_ranking_metrics_use_the_relevant_chunks_in_the_database(
    tmp_path: Path, conn: Any
) -> None:
    run = make_run(tmp_path, conn).run
    first = run["questions"][0]
    assert first["relevant_chunks"] == 1
    assert first["reciprocal_rank"] == 1.0 and first["ndcg"] == 1.0
    assert run["metrics"]["mrr_at_5"] is not None
    assert run["metrics"]["ndcg_at_5"] is not None
    assert isinstance(run["metrics"]["p50_latency_ms"], int)


def test_retrieval_only_makes_no_chat_or_judge_call(tmp_path: Path, conn: Any) -> None:
    judge, llm = FakeJudge(), ScriptedLlm()
    outcome = make_run(
        tmp_path,
        conn,
        questions=MIXED,
        judge=judge,
        llm=llm,
        plan_options={"answerable": 1, "retrieval_only": True},
    )
    run = outcome.run
    assert judge.calls == [] and llm.calls == []
    assert run["calls"] == {"query_embeddings": 3, "answers": 0, "judge": 0}
    assert run["settings"]["mode"] == "retrieval_only"
    assert run["settings"]["answer_model"] is None
    assert run["settings"]["judge_model"] is None
    metrics = run["metrics"]
    assert metrics["hit_rate_at_5"] == 1.0 and metrics["mrr_at_5"] == 1.0
    assert metrics["must_include_rate"] is None and metrics["faithfulness"] is None
    assert metrics["refusal_matches"]["unanswerable"] == {
        "message": 0,
        "phrase": 0,
        "threshold": 1,
    }
    assert metrics["refusal_accuracy"] == 0.5
    assert all(record["answer"] is None for record in run["questions"])
    assert outcome.complete and not outcome.clean
    assert not (tmp_path / "last_run.json").exists()


def test_a_full_run_needs_the_model_and_the_judge(tmp_path: Path, conn: Any) -> None:
    settings = build_eval_settings(base_settings(), 500)
    docs = documents()
    golden = load_golden(write_golden(tmp_path))
    plan = plan_run(settings, docs, len(golden.questions), "judge-model-x")
    with pytest.raises(SafetyError, match="answering model and the judge"):
        run_evaluation(
            conn=conn,
            settings=settings,
            embedder=WordEmbedder(),
            llm=None,
            judge=None,
            documents=docs,
            golden=golden,
            plan=plan,
            runs_dir=tmp_path / "runs",
            last_run_path=tmp_path / "last_run.json",
        )


def test_several_runs_ingest_once_and_report_their_stability(
    tmp_path: Path, conn: Any
) -> None:
    embedder, llm, judge = WordEmbedder(), ScriptedLlm(), FakeJudge()
    outcome = make_run(
        tmp_path,
        conn,
        embedder=embedder,
        llm=llm,
        judge=judge,
        plan_options={"runs": 3},
    )
    run = outcome.run
    assert embedder.document_calls == 2 and len(embedder.queries) == 3
    assert len(run["extra_runs"]) == 2 and [e["run"] for e in run["extra_runs"]] == [
        2,
        3,
    ]
    assert (run["runs_planned"], run["runs_finished"]) == (3, 3)
    hit = run["stability"]["hit_rate_at_5"]
    assert hit["n"] == 3 and hit["min"] == hit["max"] == hit["mean"]
    assert run["settings"]["runs"] == 3
    assert len(run["questions"]) == 3 and len(run["extra_runs"][1]["questions"]) == 3
    assert len(llm.calls) == 3 * 3 - 3 * 1 and len(judge.calls) == 3 * 2
    assert outcome.complete and outcome.clean


def test_a_rate_limit_in_a_later_run_keeps_the_finished_runs(
    tmp_path: Path, conn: Any
) -> None:
    first_pass_calls = 2
    outcome = make_run(
        tmp_path,
        conn,
        llm=ScriptedLlm(fail_at=first_pass_calls + 1),
        plan_options={"runs": 2},
    )
    run = outcome.run
    assert not outcome.complete and not outcome.clean
    assert run["runs_planned"] == 2 and run["runs_finished"] == 1
    assert len(run["questions"]) == 3 and len(run["extra_runs"][0]["questions"]) == 0
    assert run["stopped"]["stage"] == "answer"
    assert run["stability"]["hit_rate_at_5"]["n"] == 1


def test_plan_only_for_retrieval_only_shows_zero_chat_calls(tmp_path: Path) -> None:
    rec = Recorder()
    code, lines = rec.run(tmp_path, "--chunk-size", "800", "--retrieval-only", "--plan")
    text = "\n".join(lines)
    assert code == 0 and rec.events == []
    assert "retrieval only: embeds and retrieves, no chat or judge calls" in text
    assert "answers               none (retrieval only)" in text
    assert "judge verdicts        none (retrieval only)" in text
    assert "Chat calls (answers and judge)" not in text
    assert "chunk800-retrieval" in text


def test_plan_shows_the_exact_call_budget_for_several_runs(tmp_path: Path) -> None:
    rec = Recorder()
    code, lines = rec.run(
        tmp_path, "--chunk-size", "800", "--runs", "3", "--plan", "--max-calls", "1000"
    )
    text = "\n".join(lines)
    assert code == 0 and rec.events == []
    assert "full run, 3 passes over the questions" in text
    assert "questions       3 (3 answerable, 0 unanswerable)" in text
    assert "answers               at most 9 (3 questions x 3;" in text
    assert "judge verdicts        at most 9 (3 answerable questions x 3;" in text


def test_several_runs_over_the_cap_are_refused_before_anything_is_built(
    tmp_path: Path,
) -> None:
    rec = Recorder()
    code, _ = rec.run(
        tmp_path, "--chunk-size", "800", "--runs", "5", "--max-calls", "20", "--yes"
    )
    assert code == 1 and rec.events == []


def test_runs_and_retrieval_only_cannot_be_combined(tmp_path: Path) -> None:
    rec = Recorder()
    code, _ = rec.run(
        tmp_path, "--chunk-size", "800", "--runs", "2", "--retrieval-only", "--plan"
    )
    assert code == 1 and rec.events == []


def test_a_retrieval_only_run_builds_no_model_and_no_judge(
    tmp_path: Path, conn: Any
) -> None:
    rec = Recorder()
    code, lines = rec.run(
        tmp_path, "--chunk-size", "800", "--retrieval-only", "--yes", "--label", "probe"
    )
    assert code == 0
    assert rec.events == ["embedder", "connect"]
    assert len(list((tmp_path / "runs").glob("*-probe.json"))) == 1
    assert not (tmp_path / "last_run.json").exists()
    assert "a retrieval-only run is a probe" in lines[-1]
    assert any("MRR@5" in line for line in lines)


def test_a_run_needs_a_chunk_size(tmp_path: Path) -> None:
    rec = Recorder()
    code, _ = rec.run(tmp_path, "--plan")
    assert code == 1 and rec.events == []


def test_the_summary_shows_refusal_numbers_with_how_each_refusal_matched(
    tmp_path: Path, conn: Any
) -> None:
    run = make_run(tmp_path, conn, questions=MIXED, plan_options={"answerable": 1}).run
    text = run_eval.format_summary(run)
    assert "MRR@5" in text and "nDCG@5" in text
    assert "refusal accuracy   0.50  (refused 1, corrected 0 of 2 scored)" in text
    assert "fabrication rate   0.50" in text
    assert "out_of_corpus" in text and "near_miss" in text
    assert "refusals matched by message/phrase/threshold" in text
    assert "latency            p50" in text


def judged_run(tmp_path: Path, conn: Any) -> Path:
    outcome = make_run(tmp_path, conn)
    return outcome.path


def test_export_audit_writes_a_checklist_without_the_judge_verdict(
    tmp_path: Path, conn: Any
) -> None:
    run_path = judged_run(tmp_path, conn)
    lines: list[str] = []
    code = run_eval.main(
        ["--export-audit", "2", "--run-file", str(run_path), "--audit-seed", "3"],
        audits_dir=tmp_path / "audits",
        out=lines.append,
    )
    assert code == 0 and "Wrote 2 items" in lines[0]
    written = sorted((tmp_path / "audits").iterdir())
    assert [p.suffix for p in written] == [".json", ".md"]
    audit = json.loads(written[0].read_text())
    assert len(audit["items"]) == 2 and audit["seed"] == 3
    assert all(item["human_label"] is None for item in audit["items"])
    markdown = written[1].read_text()
    assert "judge_verdict" not in markdown and "faithful   - [ ] unfaithful" in markdown


def test_export_audit_refuses_more_items_than_were_judged(
    tmp_path: Path, conn: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    run_path = judged_run(tmp_path, conn)
    code = run_eval.main(
        ["--export-audit", "50", "--run-file", str(run_path)],
        audits_dir=tmp_path / "audits",
    )
    assert code == 1 and "fewer than 50" in capsys.readouterr().err
    assert not (tmp_path / "audits").exists()


def test_score_audit_reports_the_judge_against_the_labels(tmp_path: Path) -> None:
    audit = {
        "run_id": "r",
        "items": [
            {"id": 1, "judge_verdict": "yes", "human_label": "faithful"},
            {"id": 2, "judge_verdict": "yes", "human_label": "unfaithful"},
            {"id": 3, "judge_verdict": "no", "human_label": "unfaithful"},
            {"id": 4, "judge_verdict": "yes", "human_label": None},
        ],
    }
    path = tmp_path / "audit.json"
    path.write_text(json.dumps(audit))
    lines: list[str] = []
    assert run_eval.main(["--score-audit", str(path)], out=lines.append) == 0
    text = "\n".join(lines)
    assert "3 of 4 items labelled" in text and "TPR         1.00" in text
    assert "TNR         0.50" in text and "1 item(s) have no label" in text


def test_the_progress_line_shows_no_must_include_verdict_when_nothing_was_generated() -> (
    None
):
    from scoring import QuestionResult

    retrieved = QuestionResult(7, True, False, False, False, None, generated=False)
    answered = QuestionResult(8, True, True, True, False, "yes", generated=True)
    missed = QuestionResult(9, True, True, False, False, "yes", generated=True)
    assert "hit=Y must=- " in run_eval._progress_line(1, 3, retrieved)
    assert "must=Y " in run_eval._progress_line(2, 3, answered)
    assert "must=N " in run_eval._progress_line(3, 3, missed)


class ScriptedGenaiClient:
    """A stand-in Gemini client that works through a script of failures and replies, one per
    call, and records every call (a fake network that times out)."""

    def __init__(self, *script: BaseException | str) -> None:
        self.script = list(script)
        self.calls: list[dict[str, Any]] = []
        self.models = self

    def generate_content(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        step = self.script.pop(0)
        if isinstance(step, BaseException):
            raise step
        return type("Reply", (), {"text": step})()


def test_the_judge_tries_a_timed_out_call_once_more_and_returns_the_reply() -> None:
    import httpx2

    client = ScriptedGenaiClient(httpx2.ReadTimeout("slow"), "yes")
    assert GeminiJudge("k", "m", client=client).verdict("s", "u") == "yes"
    assert len(client.calls) == 2 and client.calls[0] == client.calls[1]


@pytest.mark.parametrize("module_name", ["httpx", "httpx2"])
def test_the_judge_gives_up_after_two_timed_out_tries(module_name: str) -> None:
    import importlib

    module = importlib.import_module(module_name)
    client = ScriptedGenaiClient(
        module.ReadTimeout("slow"), module.ConnectTimeout("slow")
    )
    with pytest.raises(JudgeError, match="on all 2 tries") as error:
        GeminiJudge("k", "m", client=client).verdict("s", "u")
    assert error.value.status is None and len(client.calls) == 2
    assert not run_eval.is_server_error(error.value)
    assert not run_eval.is_rate_limit(error.value)


def test_the_judge_does_not_retry_an_api_error_at_the_network_level() -> None:
    broken = genai_errors.ServerError(
        503, {"error": {"message": "busy", "status": "Y"}}
    )
    client = ScriptedGenaiClient(broken, "yes")
    with pytest.raises(JudgeError, match="HTTP 503"):
        GeminiJudge("k", "m", client=client).verdict("s", "u")
    assert len(client.calls) == 1
    limited = genai_errors.ClientError(429, {"error": {"message": "q", "status": "X"}})
    client = ScriptedGenaiClient(limited, "yes")
    with pytest.raises(JudgeRateLimitError):
        GeminiJudge("k", "m", client=client).verdict("s", "u")
    assert len(client.calls) == 1


def test_the_judge_client_gets_a_30_second_network_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[dict[str, Any]] = []

    def fake_client(**kwargs: Any) -> Any:
        seen.append(kwargs)
        return ScriptedGenaiClient("yes")

    monkeypatch.setattr(run_eval.genai, "Client", fake_client)
    GeminiJudge("key", "m")
    GeminiJudge("key", "m", timeout_seconds=12)
    assert [call["http_options"].timeout for call in seen] == [30000, 12000]
    assert safety.JUDGE_HTTP_TIMEOUT_SECONDS == 30 and safety.JUDGE_NETWORK_TRIES == 2


def test_both_judge_tries_fit_inside_the_step_limit() -> None:
    worst = safety.JUDGE_HTTP_TIMEOUT_SECONDS * safety.JUDGE_NETWORK_TRIES
    assert worst < safety.QUESTION_TIMEOUT_SECONDS


def test_the_judge_prompt_model_and_temperature_are_unchanged() -> None:
    client = ScriptedGenaiClient("yes")
    GeminiJudge("k", "judge-model", client=client).verdict("the system", "the user")
    call = client.calls[0]
    assert call["model"] == "judge-model" and call["contents"] == "the user"
    assert call["config"].system_instruction == "the system"
    assert call["config"].temperature == run_eval.JUDGE_TEMPERATURE == 0


def test_a_run_absorbs_one_judge_timeout_and_records_no_error(
    tmp_path: Path, conn: Any
) -> None:
    import httpx2

    slow_once = GeminiJudge(
        "k",
        "judge-model-x",
        client=ScriptedGenaiClient(httpx2.ReadTimeout("slow"), "yes"),
    )
    run = make_run(tmp_path, conn, judge=slow_once).run
    first = run["questions"][0]
    assert first["error"] is None and first["faithful"] == "yes"
    assert first["attempts"]["judge"] == 1


def test_a_run_records_a_judge_that_times_out_twice_and_goes_on(
    tmp_path: Path, conn: Any
) -> None:
    import httpx2

    class AlwaysSlow(GeminiJudge):
        def __init__(self) -> None:
            super().__init__(
                "k",
                "judge-model-x",
                client=ScriptedGenaiClient(*[httpx2.ReadTimeout("slow")] * 8),
            )

    run = make_run(tmp_path, conn, judge=AlwaysSlow()).run
    assert run["complete"] and run["metrics"]["total_errors"] >= 1
    first = run["questions"][0]
    assert first["error"].startswith(
        "judge: JudgeError: judge: ReadTimeout on all 2 tries"
    )
    assert len(run["questions"]) == 3


OWN_WORDS = "I could not find the answer in the provided documents."
EXACT_MESSAGE = "I don't know — that isn't covered in your documents."


def run_shown(tmp_path: Path, conn: Any, reply: str) -> dict[str, Any]:
    return make_run(
        tmp_path,
        conn,
        questions=[FAR, CLOSE],
        llm=ScriptedLlm(replies={"maximum line length": reply}),
        plan_options={"answerable": 0},
    ).run


def test_a_refusal_in_the_models_own_words_is_counted_as_shown_with_sources(
    tmp_path: Path, conn: Any
) -> None:
    run = run_shown(tmp_path, conn, OWN_WORDS)
    far, close = run["questions"]
    assert far["sources_shown"] == 0 and far["no_answer"] is True
    assert close["sources_shown"] >= 1 and close["no_answer"] is False
    metrics = run["metrics"]
    assert metrics["refusals_seen"] == 2
    assert metrics["refusals_shown_as_answers"] == 1
    assert metrics["refusals_shown_as_card"] == 1
    assert metrics["refusals_shown_as_answers_rate"] == 0.5
    assert metrics["answerable_shown_as_no_answer"] == 0
    assert "refusals shown as answers with sources  1 of 2" in run_eval.format_summary(
        run
    )


def test_the_exact_message_with_sources_is_shown_as_the_card_by_the_final_event(
    tmp_path: Path, conn: Any
) -> None:
    run = run_shown(tmp_path, conn, EXACT_MESSAGE)
    close = run["questions"][1]
    assert close["sources_shown"] >= 1 and close["no_answer"] is True
    assert close["refusal"] == "message"
    metrics = run["metrics"]
    assert metrics["refusals_shown_as_answers"] == 0
    assert metrics["refusals_shown_as_card"] == 2
    assert metrics["refusals_shown_as_answers_rate"] == 0.0


def test_an_answerable_question_that_gets_the_exact_message_is_counted(
    tmp_path: Path, conn: Any
) -> None:
    llm = ScriptedLlm(
        replies={
            "maximum line length": EXACT_MESSAGE,
            "leap seconds": REPLIES["leap seconds"],
        }
    )
    run = make_run(tmp_path, conn, llm=llm).run
    first, second, third = run["questions"]
    assert first["no_answer"] is True and first["sources_shown"] >= 1
    assert second["no_answer"] is False and second["sources_shown"] >= 1
    assert third["sources_shown"] == 0 and third["no_answer"] is True
    assert run["metrics"]["answerable_shown_as_no_answer"] == 2


def test_a_retrieval_only_run_records_nothing_about_what_the_user_saw(
    tmp_path: Path, conn: Any
) -> None:
    run = make_run(tmp_path, conn, plan_options={"retrieval_only": True}).run
    assert "refusals_seen" not in run["metrics"]
    assert all("sources_shown" not in q for q in run["questions"])


def test_the_event_stream_reader_reports_what_the_user_saw(
    tmp_path: Path, conn: Any
) -> None:
    run = run_shown(tmp_path, conn, OWN_WORDS)
    assert run["metrics"]["total_errors"] == 0
    answer = run_eval.AppAnswer("x", 1, None)
    assert answer.sources_shown is None and answer.no_answer is None


KEYWORD_GOLDEN = Path(__file__).resolve().parents[1] / "golden-keyword-v1.jsonl"
KEYWORD_GOLDEN_SHA256 = (
    "2bfda4091ede72c5c43f91d70d8f89b60068452a76d9c57349743107286554d7"
)


def test_the_keyword_question_file_is_the_one_written_before_any_run() -> None:
    golden = load_golden(KEYWORD_GOLDEN, ["pep-0008.txt", "rfc3339.pdf"])
    assert golden.name == "golden-keyword-v1.jsonl"
    assert golden.sha256 == KEYWORD_GOLDEN_SHA256
    assert len(golden.questions) == 8
    assert sum(q["answerable"] for q in golden.questions) == 7
    assert [q["id"] for q in golden.questions] == list(range(101, 109))


def test_eval_settings_force_the_retrieval_mode_and_its_defaults() -> None:
    settings = build_eval_settings(base_settings(), 800, retrieval_mode="hybrid")
    assert settings.retrieval_mode == "hybrid"
    assert (settings.hybrid_candidates, settings.rrf_k) == (20, 60)
    assert build_eval_settings(base_settings(), 800).retrieval_mode == "vector"


def test_an_unknown_retrieval_mode_is_refused() -> None:
    with pytest.raises(SafetyError):
        build_eval_settings(base_settings(), 800, retrieval_mode="semantic")


def test_the_plan_names_the_hybrid_settings_and_the_question_file(
    tmp_path: Path,
) -> None:
    other = tmp_path / "keyword.jsonl"
    other.write_text(
        write_golden(tmp_path).read_text(encoding="utf-8"), encoding="utf-8"
    )
    rec = Recorder()
    code, lines = rec.run(
        tmp_path, "--chunk-size", "800", "--retrieval-mode", "hybrid",
        "--golden", str(other), "--retrieval-only", "--plan",
    )  # fmt: skip
    text = "\n".join(lines)
    assert code == 0 and rec.events == []
    assert "hybrid: 20 vector + 20 full-text candidates, RRF k=60" in text
    assert "question file   keyword.jsonl (never gated, never last_run.json)" in text


def test_a_run_on_another_question_file_never_replaces_last_run(
    tmp_path: Path, conn: Any
) -> None:
    other = tmp_path / "keyword.jsonl"
    other.write_text(
        write_golden(tmp_path).read_text(encoding="utf-8"), encoding="utf-8"
    )
    settings = build_eval_settings(base_settings(), 500)
    docs = documents()
    golden = load_golden(other)
    judge = FakeJudge()
    outcome = run_evaluation(
        conn=conn, settings=settings, documents=docs, golden=golden,
        plan=plan_run(settings, docs, len(golden.questions), judge.model),
        embedder=WordEmbedder(), llm=ScriptedLlm(), judge=judge,
        runs_dir=tmp_path / "runs", last_run_path=tmp_path / "last_run.json",
        now=Clock(), log=lambda line: None, sleep=lambda seconds: None,
    )  # fmt: skip
    assert outcome.complete and not outcome.clean
    assert not (tmp_path / "last_run.json").exists()


def test_a_grading_key_that_matches_no_chunk_stops_the_plan_before_any_call() -> None:
    settings = build_eval_settings(base_settings(), 500)
    bad_text = {
        "id": 7, "q": "x", "expected_doc": "notes.txt", "expected_page": None,
        "evidence": "text that is not in the notes", "answerable": True,
    }  # fmt: skip
    bad_page = {**bad_text, "id": 8, "expected_doc": "rfc.pdf", "expected_page": 9}
    with pytest.raises(SafetyError, match=r"answerable question\(s\) 7, 8"):
        plan_run(settings, documents(), 2, "m", golden_questions=[bad_text, bad_page])


def test_the_plan_lists_the_relevant_chunks_of_each_answerable_question(
    tmp_path: Path,
) -> None:
    rec = Recorder()
    code, lines = rec.run(tmp_path, "--chunk-size", "500", "--plan")
    text = "\n".join(lines)
    assert code == 0 and rec.events == []
    assert "relevant chunks per answerable question" in text
    assert "1:1 2:1 3:1" in text


def test_a_run_with_a_grading_key_that_matches_nothing_builds_and_calls_nothing(
    tmp_path: Path,
) -> None:
    broken = [{**QUESTIONS[0], "evidence": "text that is not in the notes"}]
    (tmp_path / "broken").mkdir()
    rec = Recorder()
    code, _ = rec.run(
        tmp_path,
        "--chunk-size",
        "500",
        "--yes",
        golden_path=write_golden(tmp_path / "broken", broken),
    )
    assert code == 1 and rec.events == []


class FlatEmbedder:
    """Every text gets the same vector, so every chunk is at cosine 1.0 to every question."""

    @staticmethod
    def _vector() -> list[float]:
        return [1.0] + [0.0] * 767

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector() for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector()


class ReversingReranker:
    """Scores later chunks higher, so the cosine order is reversed; or fails with `error`."""

    def __init__(self, error: str | None = None) -> None:
        self.error = error
        self.calls: list[list[str]] = []

    def score(self, query: str, documents: list[str]) -> list[float]:
        self.calls.append(documents)
        if self.error:
            raise RerankError(self.error)
        return [float(i) for i in range(len(documents))]


def rerank_base() -> Settings:
    return base_settings(jina_api_key="jina-fake-key", cohere_api_key="co-fake-key")


def rerank_run(
    tmp_path: Path,
    conn: Any,
    reranker: Any,
    sleeps: list[float] | None = None,
    provider: str = "jina",
) -> run_eval.RunOutcome:
    settings = build_eval_settings(rerank_base(), 500, reranker=provider)
    docs = documents()
    golden = load_golden(write_golden(tmp_path))
    plan = plan_run(
        settings, docs, len(golden.questions), "judge-model-x", retrieval_only=True
    )
    pauses = [] if sleeps is None else sleeps
    return run_evaluation(
        conn=conn, settings=settings, documents=docs, golden=golden, plan=plan,
        embedder=FlatEmbedder(), llm=None, judge=None, reranker=reranker,
        runs_dir=tmp_path / "runs", last_run_path=tmp_path / "last_run.json",
        now=Clock(), log=lambda line: None, sleep=pauses.append,
    )  # fmt: skip


def test_eval_settings_force_the_reranker_and_its_defaults() -> None:
    settings = build_eval_settings(rerank_base(), 800, reranker="jina")
    assert settings.reranker == "jina"
    assert settings.jina_api_key == "jina-fake-key"
    assert (settings.rerank_candidates, settings.rerank_timeout_seconds) == (20, 10.0)
    assert settings.jina_rerank_model == "jina-reranker-v3.5"
    assert settings.retrieval_mode == "vector"


def test_without_the_reranker_the_key_is_not_carried_into_the_run() -> None:
    settings = build_eval_settings(rerank_base(), 800)
    assert settings.reranker == "none" and settings.jina_api_key == ""


def test_the_reranker_is_refused_without_a_key_with_hybrid_or_when_unknown() -> None:
    with pytest.raises(SafetyError, match="JINA_API_KEY"):
        build_eval_settings(base_settings(), 800, reranker="jina")
    with pytest.raises(SafetyError, match="vector"):
        build_eval_settings(
            rerank_base(), 800, retrieval_mode="hybrid", reranker="jina"
        )
    with pytest.raises(SafetyError, match="none, jina or cohere"):
        build_eval_settings(rerank_base(), 800, reranker="voyage")


def test_a_reranker_plan_needs_a_retrieval_only_run() -> None:
    settings = build_eval_settings(rerank_base(), 500, reranker="jina")
    with pytest.raises(SafetyError, match="retrieval-only"):
        plan_run(settings, documents(), 2, "m")


def test_the_plan_names_the_reranker_its_calls_and_its_pacing(tmp_path: Path) -> None:
    rec = Recorder(base=rerank_base())
    code, lines = rec.run(
        tmp_path, "--chunk-size", "500", "--reranker", "jina", "--retrieval-only",
        "--plan",
    )  # fmt: skip
    text = "\n".join(lines)
    assert code == 0 and rec.events == []
    assert "reranked by jina (jina-reranker-v3.5)" in text
    assert "fail-open after 10 s" in text
    assert "jina rerank calls    at most 3" in text
    assert "100 requests and 100,000 tokens a minute" in text
    assert "stops at the first rerank fallback" in text


def test_a_reranked_retrieval_run_records_scores_timings_and_the_pause(
    tmp_path: Path, conn: Any
) -> None:
    reranker = ReversingReranker()
    pauses: list[float] = []
    outcome = rerank_run(tmp_path, conn, reranker, pauses)
    run = outcome.run

    assert outcome.complete and not outcome.clean
    assert not (tmp_path / "last_run.json").exists()
    assert run["settings"]["reranker"] == "jina"
    assert run["settings"]["rerank_model"] == "jina-reranker-v3.5"
    assert run["rerank"]["fallbacks"] == 0
    called = [q for q in run["questions"] if q["rerank"]["called"]]
    assert run["rerank"]["calls"] == len(called) == len(reranker.calls) >= 1
    for question in called:
        assert all(
            entry["kept"] and "rerank_score" in entry for entry in question["retrieved"]
        )
    assert pauses.count(run_eval.RERANK_GAP_SECONDS["jina"]) == len(called)
    assert "rerank step" in format_summary(run)


def test_a_rerank_fallback_stops_the_run_and_saves_a_partial_file(
    tmp_path: Path, conn: Any
) -> None:
    outcome = rerank_run(tmp_path, conn, ReversingReranker(error="rate_limited"))
    run = outcome.run

    assert not outcome.complete
    assert run["stopped"]["stage"] == "rerank"
    assert "rate_limited" in run["stopped"]["message"]
    assert run["stopped"]["question_id"] not in [q["id"] for q in run["questions"]]
    assert "stopped at rerank (rerank fallback)" in format_summary(run)
    assert not (tmp_path / "last_run.json").exists()


def test_the_runner_refuses_a_reranker_setting_without_a_reranker(
    tmp_path: Path, conn: Any
) -> None:
    with pytest.raises(SafetyError, match="disagree"):
        rerank_run(tmp_path, conn, None)


def test_main_builds_the_reranker_and_writes_a_run_with_the_rerank_summary(
    tmp_path: Path, conn: Any
) -> None:
    rec = Recorder(base=rerank_base())
    code, _lines = rec.run(
        tmp_path, "--chunk-size", "500", "--reranker", "jina", "--retrieval-only",
        "--yes", make_reranker=lambda settings: ReversingReranker(),
    )  # fmt: skip
    files = list((tmp_path / "runs").glob("*.json"))
    assert code == 0 and len(files) == 1
    assert "rerank" in json.loads(files[0].read_text(encoding="utf-8"))


def test_eval_settings_force_the_cohere_reranker_and_keep_only_its_key() -> None:
    settings = build_eval_settings(rerank_base(), 800, reranker="cohere")
    assert settings.reranker == "cohere"
    assert settings.cohere_api_key == "co-fake-key" and settings.jina_api_key == ""
    assert settings.cohere_rerank_model == "rerank-v3.5"
    assert settings.retrieval_mode == "vector"
    with pytest.raises(SafetyError, match="COHERE_API_KEY"):
        build_eval_settings(base_settings(jina_api_key="j"), 800, reranker="cohere")


def test_the_cohere_plan_names_the_trial_limit_and_the_pacing(tmp_path: Path) -> None:
    rec = Recorder(base=rerank_base())
    code, lines = rec.run(
        tmp_path, "--chunk-size", "500", "--reranker", "cohere", "--retrieval-only",
        "--plan",
    )  # fmt: skip
    text = "\n".join(lines)
    assert code == 0 and rec.events == []
    assert "reranked by cohere (rerank-v3.5)" in text
    assert "cohere rerank calls" in text
    assert "start at least 6.5 s apart (at most 9 a minute" in text
    assert "10 requests a minute and may not be used in production" in text


def test_a_cohere_run_pauses_6_5_seconds_after_each_rerank_call(
    tmp_path: Path, conn: Any
) -> None:
    pauses: list[float] = []
    outcome = rerank_run(tmp_path, conn, ReversingReranker(), pauses, "cohere")
    calls = outcome.run["rerank"]["calls"]
    assert outcome.complete and calls >= 1
    assert outcome.run["settings"]["reranker"] == "cohere"
    assert outcome.run["settings"]["rerank_model"] == "rerank-v3.5"
    assert outcome.run["settings"]["rerank_gap_seconds"] == 6.5
    assert pauses.count(6.5) == calls


def test_the_eval_timeout_is_10_seconds_only_when_a_reranker_runs() -> None:
    assert Settings.model_fields["rerank_timeout_seconds"].default == 3.0
    assert build_eval_settings(rerank_base(), 800).rerank_timeout_seconds == 3.0
    for provider in ("jina", "cohere"):
        forced = build_eval_settings(rerank_base(), 800, reranker=provider)
        assert forced.rerank_timeout_seconds == 10.0
