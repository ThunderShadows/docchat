"""Offline tests for eval/safety.py: the guards, the forced settings and the run plan.

No network, no database, no API key: connections are fakes, keys are made-up strings.
"""

import dataclasses
import socket
import urllib.request
from pathlib import Path
from typing import Any

import fetch_docs
import pytest
import safety
from fetch_docs import Source, build_pdf, sha256_hex
from safety import (
    ALLOWED_CHUNKING,
    DEFAULT_MAX_CALLS,
    DEFAULT_MIN_SCORE,
    EVAL_DB_NAME,
    DocInfo,
    DocPlan,
    SafetyError,
    assert_gemini_only,
    build_eval_settings,
    confirm_start,
    connect_eval_db,
    database_label,
    enforce_cap,
    eval_database_url,
    format_plan,
    load_documents,
    plan_run,
)

from app.chunking import chunk_pages
from app.config import Settings
from app.llm import FakeLlm, get_llm

PASSWORD = "s3cret-pw"
GEMINI_KEY = "gem-fake-key"
GROK_KEY = "xai-fake-key"
BASE_URL = f"postgresql://docchat:{PASSWORD}@localhost:5433/docchat"

ENV_NAMES = [
    "DATABASE_URL", "GEMINI_API_KEY", "GROK_API_KEY", "XAI_API_KEY", "EMBEDDER", "LLM",
    "LLM_CHAIN", "RETRIEVAL_MIN_SCORE", "RETRIEVAL_K", "CHUNK_SIZE", "CHUNK_OVERLAP",
    "EMBEDDING_MODEL", "EMBEDDING_DIM", "GEMINI_CHAT_MODEL", "GROK_MODEL", "API_KEY",
    "AUTH_DISABLED", "ALLOWED_ORIGIN",
]  # fmt: skip


@pytest.fixture(autouse=True)
def isolated(monkeypatch: pytest.MonkeyPatch) -> None:
    """No network, and no setting leaks in from the shell that runs the tests."""

    def blocked(*args: object, **kwargs: object) -> None:
        raise AssertionError("network access in an offline test")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(urllib.request, "urlopen", blocked)
    for name in ENV_NAMES:
        monkeypatch.delenv(name, raising=False)


def base_settings(**overrides: Any) -> Settings:
    """Settings as a hostile .env could produce them: Grok first, a Grok key, fake embedder,
    odd chunking and a low score. The eval must override all of it."""
    values: dict[str, Any] = {
        "database_url": BASE_URL,
        "gemini_api_key": GEMINI_KEY,
        "grok_api_key": GROK_KEY,
        "llm_chain": "grok,gemini",
        "embedder": "fake",
        "chunk_size": 2000,
        "chunk_overlap": 7,
        "retrieval_k": 9,
        "retrieval_min_score": 0.1,
    }
    return Settings(_env_file=None, **{**values, **overrides})


def test_the_database_name_is_forced_and_everything_else_is_kept() -> None:
    assert eval_database_url(BASE_URL) == (
        f"postgresql://docchat:{PASSWORD}@localhost:5433/docchat_eval"
    )


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("postgresql://u:p@localhost/docchat", "postgresql://u:p@localhost/docchat_eval"),
        ("postgres://u:p@127.0.0.1:5432/x", "postgres://u:p@127.0.0.1:5432/docchat_eval"),
        ("postgresql://u:p@[::1]:5433/docchat", "postgresql://u:p@[::1]:5433/docchat_eval"),
        ("postgresql://u:p@LOCALHOST/docchat", "postgresql://u:p@LOCALHOST/docchat_eval"),
        ("postgresql://u:p@localhost/docchat_eval", "postgresql://u:p@localhost/docchat_eval"),
        ("postgresql://u:p@localhost/", "postgresql://u:p@localhost/docchat_eval"),
        ("postgresql://u:p@localhost", "postgresql://u:p@localhost/docchat_eval"),
        ("postgresql://u:p@localhost/d?sslmode=disable", "postgresql://u:p@localhost/docchat_eval?sslmode=disable"),
        ("postgresql://u:p@localhost/d#frag", "postgresql://u:p@localhost/docchat_eval"),
        ("postgresql://u:p%40ss%2Fw%3Ard@localhost:5433/d", "postgresql://u:p%40ss%2Fw%3Ard@localhost:5433/docchat_eval"),
    ],
)  # fmt: skip
def test_local_urls_are_accepted(url: str, expected: str) -> None:
    assert eval_database_url(url) == expected


@pytest.mark.parametrize(
    "url",
    [
        f"postgresql://docchat:{PASSWORD}@ep-cool-123.eu-central-1.aws.neon.tech/docchat?sslmode=require",
        f"postgresql://docchat:{PASSWORD}@db.example.com:5432/docchat",
        f"postgresql://docchat:{PASSWORD}@10.0.0.5/docchat",
        f"postgresql://docchat:{PASSWORD}@0.0.0.0/docchat",
        f"postgresql://docchat:{PASSWORD}@localhost.evil.com/docchat",
        f"postgresql://localhost:{PASSWORD}@evil.com/docchat",
        f"postgresql://docchat:{PASSWORD}@localhost,evil.com/docchat",
        f"postgresql://docchat:{PASSWORD}@%6cocalhost/docchat",
        f"postgresql://docchat:{PASSWORD}@/docchat",
        f"postgresql:///docchat?host=/var/run/postgresql&password={PASSWORD}",
        f"postgresql://docchat:{PASSWORD}@localhost/docchat?host=evil.com",
        f"postgresql://docchat:{PASSWORD}@localhost/docchat?HOST=evil.com",
        f"postgresql://docchat:{PASSWORD}@localhost/docchat?hostaddr=10.0.0.5",
        f"postgresql://docchat:{PASSWORD}@localhost/docchat?dbname=docchat",
        f"postgresql://docchat:{PASSWORD}@localhost/docchat?service=prod",
        f"mysql://docchat:{PASSWORD}@localhost/docchat",
        f"host=localhost dbname=docchat password={PASSWORD}",
        "",
        f"postgresql://docchat:{PASSWORD}@[::1/docchat",
    ],
)
def test_other_urls_are_refused_and_the_message_hides_the_password(url: str) -> None:
    with pytest.raises(SafetyError) as error:
        eval_database_url(url)
    assert PASSWORD not in str(error.value)


def test_the_forced_name_is_always_docchat_eval() -> None:
    for name in ("docchat", "postgres", "docchat_test", "template1", "", "a/b"):
        url = eval_database_url(f"postgresql://u:p@localhost:5433/{name}")
        assert database_label(url)[0] == EVAL_DB_NAME


def test_database_label_has_no_credentials() -> None:
    assert database_label(BASE_URL) == ("docchat", "localhost:5433")
    assert database_label("postgresql://u:p@[::1]/x") == ("x", "[::1]:5432")
    assert PASSWORD not in "".join(database_label(BASE_URL))


class FakeResult:
    def __init__(self, row: tuple | None) -> None:
        self._row = row

    def fetchone(self) -> tuple | None:
        return self._row


class FakeConn:
    def __init__(
        self, url: str, exists: bool, current: str, fail: bool = False
    ) -> None:
        self.url, self.exists, self.current, self.fail = url, exists, current, fail
        self.statements: list[str] = []
        self.closed = False

    def execute(self, sql: str, params: tuple | None = None) -> FakeResult:
        self.statements.append(sql)
        if self.fail:
            raise RuntimeError("boom")
        if "pg_database" in sql:
            assert params == (EVAL_DB_NAME,)
            return FakeResult((1,) if self.exists else None)
        if "current_database" in sql:
            return FakeResult((self.current,))
        return FakeResult(None)

    def close(self) -> None:
        self.closed = True


class FakeConnector:
    def __init__(
        self, exists: bool = True, current: str = EVAL_DB_NAME, fail_admin: bool = False
    ):
        self.exists, self.current, self.fail_admin = exists, current, fail_admin
        self.conns: list[FakeConn] = []
        self.kwargs: list[dict[str, Any]] = []

    def __call__(self, url: str, **kwargs: Any) -> FakeConn:
        self.kwargs.append(kwargs)
        is_admin = url.split("?")[0].endswith("/postgres")
        conn = FakeConn(
            url, self.exists, self.current, fail=is_admin and self.fail_admin
        )
        self.conns.append(conn)
        return conn


def test_connect_uses_the_admin_database_only_to_look_and_returns_the_eval_connection() -> (
    None
):
    connector = FakeConnector(exists=True)
    conn = connect_eval_db(BASE_URL, connect=connector)

    admin, eval_conn = connector.conns
    assert admin.url.endswith("/postgres")
    assert eval_conn.url == eval_database_url(BASE_URL)
    assert conn is eval_conn and not conn.closed
    assert admin.closed
    assert not any("CREATE" in s for s in admin.statements)


def test_connect_creates_the_database_when_it_is_missing() -> None:
    connector = FakeConnector(exists=False)
    connect_eval_db(BASE_URL, connect=connector)

    admin = connector.conns[0]
    assert [s for s in admin.statements if "CREATE" in s] == [
        'CREATE DATABASE "docchat_eval"'
    ]
    assert admin.closed


def test_connect_never_names_another_database_and_uses_autocommit() -> None:
    connector = FakeConnector()
    connect_eval_db(BASE_URL, connect=connector)

    names = {database_label(conn.url)[0] for conn in connector.conns}
    assert names == {"postgres", EVAL_DB_NAME}
    assert all(kwargs == {"autocommit": True} for kwargs in connector.kwargs)


def test_connect_refuses_a_wrong_current_database_and_closes_it() -> None:
    connector = FakeConnector(current="docchat")
    with pytest.raises(SafetyError, match="'docchat'.*'docchat_eval'"):
        connect_eval_db(BASE_URL, connect=connector)
    assert connector.conns[-1].closed


def test_connect_refuses_a_bad_url_before_connecting_at_all() -> None:
    connector = FakeConnector()
    with pytest.raises(SafetyError):
        connect_eval_db(
            f"postgresql://u:{PASSWORD}@db.neon.tech/docchat", connect=connector
        )
    assert connector.conns == []


def test_connect_closes_the_admin_connection_even_when_it_fails() -> None:
    connector = FakeConnector(fail_admin=True)
    with pytest.raises(RuntimeError, match="boom"):
        connect_eval_db(BASE_URL, connect=connector)
    assert connector.conns[0].closed
    assert len(connector.conns) == 1


def test_assert_eval_connection_accepts_only_the_eval_database() -> None:
    safety.assert_eval_connection(FakeConn("u", True, EVAL_DB_NAME))
    for other in ("docchat", "postgres", "docchat_test", ""):
        with pytest.raises(SafetyError, match="expected 'docchat_eval'"):
            safety.assert_eval_connection(FakeConn("u", True, other))


def test_constants_are_the_decided_ones() -> None:
    assert EVAL_DB_NAME == "docchat_eval"
    assert ALLOWED_CHUNKING == {500: 50, 800: 100}
    assert (
        DEFAULT_MIN_SCORE
        == 0.55
        == Settings.model_fields["retrieval_min_score"].default
    )
    assert DEFAULT_MAX_CALLS == 200
    assert (safety.EMBED_BATCH_TEXTS, safety.EMBED_PAUSE_SECONDS) == (20, 20)
    assert safety.CHAT_GAP_SECONDS == 6
    assert (safety.QUESTION_TIMEOUT_SECONDS, safety.INGEST_TIMEOUT_SECONDS) == (
        120,
        900,
    )
    assert (safety.RETRY_EXTRA_ATTEMPTS, safety.RETRY_WAIT_SECONDS) == (2, 15)
    assert safety.RETRIEVAL_K == 5
    assert safety.LOCAL_HOSTS == {"localhost", "127.0.0.1", "::1"}


@pytest.mark.parametrize(("size", "overlap"), [(500, 50), (800, 100)])
def test_forced_values_override_a_hostile_base(size: int, overlap: int) -> None:
    base = base_settings()
    settings = build_eval_settings(base, size)

    assert (
        settings.database_url
        == f"postgresql://docchat:{PASSWORD}@localhost:5433/docchat_eval"
    )
    assert settings.embedder == "gemini"
    assert (settings.chunk_size, settings.chunk_overlap) == (size, overlap)
    assert settings.retrieval_k == 5
    assert settings.retrieval_min_score == 0.55
    assert settings.llm == "chain"
    assert settings.llm_chain == "gemini"
    assert settings.grok_api_key == ""
    assert settings.gemini_api_key == GEMINI_KEY


def test_a_hostile_environment_cannot_reach_grok(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name, value in {
        "DATABASE_URL": BASE_URL,
        "GEMINI_API_KEY": GEMINI_KEY,
        "XAI_API_KEY": GROK_KEY,
        "LLM": "chain",
        "LLM_CHAIN": "grok,gemini",
        "EMBEDDER": "fake",
        "RETRIEVAL_MIN_SCORE": "0.1",
        "RETRIEVAL_K": "9",
        "CHUNK_SIZE": "2000",
        "CHUNK_OVERLAP": "7",
    }.items():
        monkeypatch.setenv(name, value)

    base = Settings(_env_file=None)
    assert get_llm(base).provider_names == ["grok", "gemini"]

    settings = build_eval_settings(base, 500)
    llm = get_llm(settings)
    assert llm.provider_names == ["gemini"]
    assert_gemini_only(llm)
    assert (settings.llm_chain, settings.grok_api_key) == ("gemini", "")
    assert settings.embedder == "gemini"
    assert (settings.chunk_size, settings.chunk_overlap, settings.retrieval_k) == (
        500,
        50,
        5,
    )
    assert settings.retrieval_min_score == 0.55


def test_the_base_settings_are_not_changed() -> None:
    base = base_settings()
    build_eval_settings(base, 800)
    assert (base.llm_chain, base.grok_api_key, base.chunk_size) == (
        "grok,gemini",
        GROK_KEY,
        2000,
    )


@pytest.mark.parametrize(
    "size", [0, 1, 400, 499, 501, 799, 1000, -500, True, "500", 500.0, None]
)
def test_only_the_two_chunk_sizes_are_allowed(size: Any) -> None:
    with pytest.raises(SafetyError):
        build_eval_settings(base_settings(), size)


def test_min_score_default_override_and_refusals() -> None:
    assert build_eval_settings(base_settings(), 500).retrieval_min_score == 0.55
    assert build_eval_settings(base_settings(), 500, 0.4).retrieval_min_score == 0.4
    assert build_eval_settings(base_settings(), 500, 1).retrieval_min_score == 1.0
    for bad in (0, -0.1, 1.01, float("nan"), float("inf"), True, "0.5"):
        with pytest.raises(SafetyError):
            build_eval_settings(base_settings(), 500, bad)  # type: ignore[arg-type]


def test_a_gemini_key_is_required() -> None:
    for key in ("", "   "):
        with pytest.raises(SafetyError, match="GEMINI_API_KEY"):
            build_eval_settings(base_settings(gemini_api_key=key), 500)


def test_a_non_local_database_in_the_base_is_refused() -> None:
    with pytest.raises(SafetyError):
        build_eval_settings(
            base_settings(database_url="postgresql://u:p@db.neon.tech/x"), 500
        )


def test_assert_gemini_only() -> None:
    gemini_only = get_llm(build_eval_settings(base_settings(), 500))
    assert_gemini_only(gemini_only)
    with pytest.raises(SafetyError, match="grok"):
        assert_gemini_only(get_llm(base_settings()))
    with pytest.raises(SafetyError):
        assert_gemini_only(get_llm(base_settings(llm_chain="gemini,grok")))
    with pytest.raises(SafetyError):
        assert_gemini_only(FakeLlm())
    with pytest.raises(SafetyError):
        assert_gemini_only(None)


def fake_docs(tmp_path: Path, pdf_pages: int = 3) -> tuple[Path, tuple[Source, ...]]:
    text = b"plain text document\n"
    rfc = b"rfc text\n"
    for name, data in (("a.txt", text), ("rfc.txt", rfc)):
        (tmp_path / name).write_bytes(data)
    (tmp_path / "rfc.pdf").write_bytes(
        build_pdf([f"page {n}" for n in range(1, pdf_pages + 1)])
    )
    sources = tuple(
        Source(name, f"https://example.invalid/{name}", sha256_hex(data))
        for name, data in (("a.txt", text), ("rfc.txt", rfc))
    )
    return tmp_path, sources


def load(tmp_path: Path, sources: tuple[Source, ...], **kwargs: Any) -> list[DocInfo]:
    options: dict[str, Any] = {
        "ingest": ("a.txt", "rfc.pdf"),
        "pdf_name": "rfc.pdf",
        "expected_pages": 3,
    }
    return load_documents(tmp_path, sources=sources, **{**options, **kwargs})


def test_load_documents_returns_verified_documents(tmp_path: Path) -> None:
    docs_dir, sources = fake_docs(tmp_path)
    text_doc, pdf_doc = load(docs_dir, sources)

    assert text_doc.name == "a.txt" and text_doc.pages == ["plain text document\n"]
    assert text_doc.sha256 == sources[0].sha256
    assert pdf_doc.name == "rfc.pdf" and len(pdf_doc.pages) == 3
    assert pdf_doc.sha256 == sha256_hex((docs_dir / "rfc.pdf").read_bytes())
    assert pdf_doc.data == (docs_dir / "rfc.pdf").read_bytes()


def test_load_documents_refuses_a_missing_source_and_points_to_fetch_docs(
    tmp_path: Path,
) -> None:
    docs_dir, sources = fake_docs(tmp_path)
    (docs_dir / "a.txt").unlink()
    with pytest.raises(SafetyError, match=r"a\.txt is missing.*fetch_docs"):
        load(docs_dir, sources)


def test_load_documents_refuses_a_changed_source(tmp_path: Path) -> None:
    docs_dir, sources = fake_docs(tmp_path)
    (docs_dir / "rfc.txt").write_bytes(b"rfc text, edited\n")
    with pytest.raises(SafetyError, match=r"rfc\.txt does not match its pinned sha256"):
        load(docs_dir, sources)


def test_load_documents_refuses_a_missing_pdf(tmp_path: Path) -> None:
    docs_dir, sources = fake_docs(tmp_path)
    (docs_dir / "rfc.pdf").unlink()
    with pytest.raises(SafetyError, match=r"rfc\.pdf is missing"):
        load(docs_dir, sources)


@pytest.mark.parametrize("pages", [2, 4])
def test_load_documents_refuses_a_pdf_with_the_wrong_page_count(
    tmp_path: Path, pages: int
) -> None:
    docs_dir, sources = fake_docs(tmp_path, pdf_pages=pages)
    with pytest.raises(SafetyError, match=f"has {pages} pages, expected 3"):
        load(docs_dir, sources)


def test_load_documents_refuses_an_unknown_document(tmp_path: Path) -> None:
    docs_dir, sources = fake_docs(tmp_path)
    with pytest.raises(SafetyError, match="not a known evaluation document"):
        load(docs_dir, sources, ingest=("a.txt", "other.txt"))


def test_load_documents_with_the_real_pins_refuses_an_empty_folder(
    tmp_path: Path,
) -> None:
    with pytest.raises(SafetyError, match="fetch_docs"):
        load_documents(tmp_path)


SMALL = ["alpha beta gamma. " * 20]
MEDIUM = ["".join(f"Sentence number {i} says hello. " for i in range(40))]
BIG = ["".join(f"Sentence number {i} says hello. " for i in range(900))]


def docs() -> list[DocInfo]:
    return [
        DocInfo("small.txt", "a" * 64, b"", SMALL),
        DocInfo("medium.txt", "b" * 64, b"", MEDIUM),
        DocInfo("rfc3339.pdf", "c" * 64, b"", BIG),
    ]


def make_plan(size: int = 500, questions: int = 20, **kwargs: Any) -> safety.Plan:
    settings = build_eval_settings(base_settings(), size)
    return plan_run(settings, docs(), questions, judge_model="judge-model-x", **kwargs)


def test_plan_counts_chunks_and_embedding_requests_exactly_at_500() -> None:
    plan = make_plan(500)
    assert [(d.name, d.chunks, d.embed_requests) for d in plan.docs] == [
        ("small.txt", 1, 1),
        ("medium.txt", 3, 1),
        ("rfc3339.pdf", 64, 4),
    ]
    assert plan.doc_embed_requests == 6
    assert plan.query_embeds == plan.chat_calls_max == plan.judge_calls_max == 20
    assert plan.total_calls_max == 6 + 20 + 20 + 20


def test_plan_counts_at_800() -> None:
    plan = make_plan(800)
    assert [(d.name, d.chunks, d.embed_requests) for d in plan.docs] == [
        ("small.txt", 1, 1),
        ("medium.txt", 2, 1),
        ("rfc3339.pdf", 41, 3),
    ]
    assert plan.total_calls_max == 5 + 60


def test_plan_pacing_numbers() -> None:
    plan = make_plan(500)
    assert (plan.embed_batch, plan.embed_pause) == (20, 20)
    assert plan.doc_texts == 1 + 3 + 64
    expected_chars = sum(
        len(c.text)
        for pages in (SMALL, MEDIUM, BIG)
        for c in chunk_pages(pages, 500, 50)
    )
    assert sum(d.chars for d in plan.docs) == expected_chars > 0
    assert plan.est_tokens == expected_chars // 4
    assert plan.ingest_pause_seconds == 100
    assert make_plan(800).ingest_pause_seconds == 4 * 20
    one = dataclasses.replace(plan, docs=(DocPlan("a.txt", "x", 3, 1),))
    assert one.ingest_pause_seconds == 0
    assert dataclasses.replace(plan, docs=()).ingest_pause_seconds == 0


def test_plan_chat_pacing_numbers() -> None:
    plan = make_plan(500)
    assert plan.chat_gap == 6
    assert plan.chat_calls_total_max == 40
    assert plan.chat_pause_seconds_max == 39 * 6
    assert make_plan(500, questions=1).chat_pause_seconds_max == 6
    assert dataclasses.replace(plan, questions=0).chat_pause_seconds_max == 0


def test_plan_totals_follow_the_number_of_questions() -> None:
    assert make_plan(500, questions=5).total_calls_max == 6 + 15
    assert make_plan(500, questions=1).questions == 1


def test_plan_records_the_run_settings_without_credentials() -> None:
    plan = make_plan(500)
    assert plan.label == "chunk500" and make_plan(800).label == "chunk800"
    assert (plan.db_name, plan.db_host) == ("docchat_eval", "localhost:5433")
    assert (plan.chunk_size, plan.chunk_overlap, plan.k, plan.min_score) == (
        500,
        50,
        5,
        0.55,
    )
    assert plan.embedding_model == "gemini-embedding-001" and plan.embedding_dim == 768
    assert plan.chat_model == Settings.model_fields["gemini_chat_model"].default
    assert plan.judge_model == "judge-model-x"


def test_plan_refuses_settings_that_are_not_an_eval_run() -> None:
    good = build_eval_settings(base_settings(), 500)
    bad = {
        "the main database": good.model_copy(update={"database_url": BASE_URL}),
        "a chunk pair that is not allowed": good.model_copy(
            update={"chunk_overlap": 100}
        ),
        "an odd chunk size": good.model_copy(
            update={"chunk_size": 1000, "chunk_overlap": 100}
        ),
        "Grok in the chain": good.model_copy(update={"llm_chain": "grok,gemini"}),
        "a Grok key": good.model_copy(update={"grok_api_key": GROK_KEY}),
        "the fake model": good.model_copy(update={"llm": "fake"}),
    }
    for reason, settings in bad.items():
        with pytest.raises(SafetyError):
            plan_run(settings, docs(), 20, "j")
        assert reason
    with pytest.raises(SafetyError, match="no questions"):
        plan_run(good, docs(), 0, "j")


def test_the_cap_refuses_a_bigger_plan_and_allows_an_equal_one() -> None:
    plan = make_plan(500)
    enforce_cap(plan)
    enforce_cap(plan, plan.total_calls_max)
    with pytest.raises(SafetyError, match="up to 66 API calls.*cap of 65"):
        enforce_cap(plan, plan.total_calls_max - 1)
    with pytest.raises(SafetyError, match="at least 1"):
        enforce_cap(plan, 0)
    with pytest.raises(SafetyError):
        enforce_cap(make_plan(500, questions=80))


def test_the_printout_shows_the_whole_plan() -> None:
    text = format_plan(make_plan(500))
    for expected in [
        "chunk500",
        "nothing has been called yet",
        "docchat_eval on localhost:5433",
        "gemini-embedding-001, 768 dimensions",
        "judge-model-x",
        "temperature 0",
        "500 characters, overlap 50",
        "top 5, minimum score 0.55",
        "small.txt",
        "aaaaaaaaaaaa...",
        "64 chunks, 4 embedding request(s)",
        "document embeddings   6 requests (68 texts, up to 20 per request)",
        "question embeddings   20",
        "answers               at most 20",
        "judge verdicts        at most 20",
        "total                 at most 66",
        "Pacing: document embeddings go in batches of 20 texts with a 20 s pause between batches",
        "at most 60 texts a minute",
        "tokens in all, estimated as characters / 4",
        "The pauses add about 1.7 minutes before the first question.",
        "Chat calls (answers and judge) start at least 6 s apart (at most 10 a minute)",
        "that adds up to about 3.9 minutes.",
        "In all about 5.6 minutes of pauses, plus the time of the calls themselves.",
        "Time limits: 120 s per step of a question (retrieval, each answer try, each judge try)",
        "a step that hangs is recorded as an error and the run goes on",
        "900 s per document's ingest (a hung ingest stops the run and saves a partial file).",
        "Server errors: an answer or judge call that fails with a server error",
        "never a 429) is tried up to 2 more times, 15 s apart",
        "the question is recorded as an error and counts as a miss",
        "add up to 80 calls and 20 minutes (--max-calls checks only the planned 66 calls",
        "The run file is rewritten after every question, so an interruption keeps what is done.",
        "Free tier only",
        safety.RATE_LIMITS_URL,
        "first rate-limit error",
        "partial run marked incomplete",
    ]:
        assert expected in text, expected


def test_the_printout_never_shows_a_password_or_a_key() -> None:
    text = format_plan(make_plan(500))
    for secret in (PASSWORD, GEMINI_KEY, GROK_KEY):
        assert secret not in text


def test_the_printout_mentions_an_ignored_grok_key_only_when_there_was_one() -> None:
    assert "Grok key was found" not in format_plan(make_plan(500))
    assert "Grok key was found in the settings and is ignored" in format_plan(
        make_plan(500, grok_key_ignored=True)
    )


def test_the_printout_flags_a_pdf_that_differs_from_the_recorded_build() -> None:
    assert "differs from the recorded build" in format_plan(make_plan(500))
    recorded = docs()
    recorded[2] = DocInfo("rfc3339.pdf", fetch_docs.KNOWN_PDF_SHA256, b"", BIG)
    plan = plan_run(build_eval_settings(base_settings(), 500), recorded, 20, "j")
    assert "differs from the recorded build" not in format_plan(plan)


def never_asked(prompt: str) -> str:
    raise AssertionError("should not ask")


def test_yes_flag_starts_without_asking() -> None:
    assert confirm_start(True, ask=never_asked, interactive=False)
    assert confirm_start(True, ask=never_asked, interactive=True)


def test_without_a_terminal_and_without_yes_it_does_not_start() -> None:
    assert not confirm_start(False, ask=never_asked, interactive=False)


@pytest.mark.parametrize("answer", ["y", "Y", "yes", " YES ", "Yes\n"])
def test_typed_yes_starts(answer: str) -> None:
    assert confirm_start(False, ask=lambda prompt: answer, interactive=True)


@pytest.mark.parametrize("answer", ["", "n", "no", "N", "yep", "yy", "ok", "1", "y es"])
def test_anything_else_does_not_start(answer: str) -> None:
    assert not confirm_start(False, ask=lambda prompt: answer, interactive=True)


def test_end_of_input_does_not_start() -> None:
    def closed(prompt: str) -> str:
        raise EOFError

    assert not confirm_start(False, ask=closed, interactive=True)


def test_the_worst_case_of_the_retries_is_worked_out_from_the_plan() -> None:
    plan = make_plan(500)
    assert plan.retry_attempts == 2 and plan.retry_wait == 15
    assert plan.retry_calls_max == 80
    assert plan.retry_wait_minutes_max == 20.0
    small = make_plan(500, questions=3)
    assert small.retry_calls_max == 12 and small.retry_wait_minutes_max == 3.0
    assert plan.total_calls_max == 66
    safety.enforce_cap(plan, 66)


def test_plan_counts_answerable_questions_runs_and_retrieval_only() -> None:
    plan = make_plan(800, questions=54, answerable=36)
    assert plan.answerable_questions == 36 and plan.unanswerable_questions == 18
    assert (plan.chat_calls_max, plan.judge_calls_max) == (54, 36)
    assert plan.total_calls_max == plan.doc_embed_requests + 54 + 54 + 36
    triple = make_plan(800, questions=54, answerable=36, runs=3)
    assert (triple.chat_calls_max, triple.judge_calls_max) == (162, 108)
    assert triple.query_embeds == 54
    only = make_plan(800, questions=54, answerable=36, retrieval_only=True)
    assert (only.chat_calls_max, only.judge_calls_max) == (0, 0)
    assert only.total_calls_max == only.doc_embed_requests + 54
    assert only.retry_calls_max == 0


def test_the_default_cap_fits_one_54_question_run_but_not_three() -> None:
    enforce_cap(make_plan(800, questions=54, answerable=36))
    with pytest.raises(SafetyError, match="above the cap of 200"):
        enforce_cap(make_plan(800, questions=54, answerable=36, runs=3))
    enforce_cap(make_plan(800, questions=54, answerable=36, runs=3), 400)


def test_plan_options_are_checked() -> None:
    with pytest.raises(SafetyError, match="--runs must be"):
        make_plan(500, runs=0)
    with pytest.raises(SafetyError, match="--runs must be"):
        make_plan(500, runs=safety.MAX_RUNS + 1)
    with pytest.raises(SafetyError, match="--runs must be"):
        make_plan(500, runs=True)
    with pytest.raises(SafetyError, match="cannot go with --retrieval-only"):
        make_plan(500, runs=2, retrieval_only=True)
    with pytest.raises(SafetyError, match="answerable count"):
        make_plan(500, questions=5, answerable=6)
    with pytest.raises(SafetyError, match="--label"):
        make_plan(500, label="Bad Label")
    assert make_plan(500, label="baseline-v2-vector").label == "baseline-v2-vector"


def test_the_printout_says_how_the_call_budget_is_built() -> None:
    text = format_plan(make_plan(800, questions=54, answerable=36, runs=2))
    assert "mode            full run, 2 passes over the questions" in text
    assert "questions       54 (36 answerable, 18 unanswerable)" in text
    assert "answers               at most 108 (54 questions x 2;" in text
    assert "judge verdicts        at most 72 (36 answerable questions x 2;" in text
    assert "unanswerable questions are not judged" in text


def test_the_retrieval_only_printout_has_no_chat_paragraphs() -> None:
    text = format_plan(make_plan(800, questions=54, answerable=36, retrieval_only=True))
    assert "mode            retrieval only" in text
    assert "chat model      not called (retrieval only)" in text
    assert "judge model     not called (retrieval only)" in text
    assert "Chat calls (answers and judge)" not in text
    assert "Server errors:" not in text and "Time limits:" not in text


def test_a_plain_plan_keeps_the_old_printout() -> None:
    text = format_plan(make_plan(500))
    assert "mode  " not in text and "answerable" not in text
    assert "answers               at most 20" in text


def test_the_printout_explains_the_judge_network_timeout() -> None:
    text = format_plan(make_plan(800, questions=54, answerable=36))
    assert (
        "Judge calls: each try has its own 30 s network timeout and is tried once more "
        "if the network times out (2 tries at most), inside the 120 s step limit."
        in text
    )
    only = format_plan(make_plan(800, questions=54, answerable=36, retrieval_only=True))
    assert "Judge calls:" not in only
