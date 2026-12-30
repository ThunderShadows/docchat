"""Safety checks and the run plan for the evaluation (ADR 0024 and its addendum).

Everything here is pure or takes its dependencies as arguments, so it is tested offline:
no network, no database, no API key. run_eval.py composes these pieces.

What it guarantees:
- The eval only ever talks to a database called docchat_eval on a local host.
- The settings are built explicitly (never the cached app settings): real Gemini embeddings,
  the two allowed chunk configurations, k = 5, and a chat chain of Gemini only.
- A plan with exact counts is shown before any real work, and a run needs a "yes".
"""

from __future__ import annotations

import math
import re
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import SplitResult, parse_qsl, urlsplit, urlunsplit

import _backend_path  # noqa: F401  (side effect: backend/ on sys.path)
import psycopg
from fetch_docs import (
    DOCS_DIR,
    EXPECTED_RFC_PAGES,
    KNOWN_PDF_SHA256,
    RFC_PDF_NAME,
    SOURCES,
    Source,
    sha256_hex,
)

from app.chunking import chunk_pages, extract_pages
from app.config import Settings

EVAL_DB_NAME = "docchat_eval"
ADMIN_DB_NAME = "postgres"
LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
FORBIDDEN_QUERY_KEYS = frozenset({"host", "hostaddr", "dbname", "service"})

ALLOWED_CHUNKING = {500: 50, 800: 100}
RETRIEVAL_K = 5
DEFAULT_MIN_SCORE: float = Settings.model_fields["retrieval_min_score"].default
DEFAULT_MAX_CALLS = 200
MAX_RUNS = 10
EMBED_BATCH_TEXTS = 20
EMBED_PAUSE_SECONDS = 20
CHAT_GAP_SECONDS = 6
RERANK_GAP_SECONDS = {"jina": 3, "cohere": 6.5}
EVAL_RERANK_TIMEOUT_SECONDS = 10.0
QUESTION_TIMEOUT_SECONDS = 120
JUDGE_HTTP_TIMEOUT_SECONDS = 30
JUDGE_NETWORK_TRIES = 2
INGEST_TIMEOUT_SECONDS = 900
RETRY_EXTRA_ATTEMPTS = 2
RETRY_WAIT_SECONDS = 15
INGEST_DOCS = ("pep-0008.txt", RFC_PDF_NAME)
RATE_LIMITS_URL = "https://ai.google.dev/gemini-api/docs/rate-limits"


class SafetyError(Exception):
    """A guard refused to continue. The message never contains a password or a key."""


def _checked_parts(base_url: str) -> SplitResult:
    try:
        parts = urlsplit(base_url)
        host = parts.hostname
    except ValueError as error:
        raise SafetyError("DATABASE_URL could not be parsed") from error
    if parts.scheme not in ("postgresql", "postgres"):
        raise SafetyError("DATABASE_URL must be a postgresql:// URL")
    if host not in LOCAL_HOSTS:
        raise SafetyError(
            f"refusing host {host!r}: the evaluation only runs on a local database "
            f"({', '.join(sorted(LOCAL_HOSTS))})"
        )
    keys = {key.lower() for key, _ in parse_qsl(parts.query, keep_blank_values=True)}
    if keys & FORBIDDEN_QUERY_KEYS:
        raise SafetyError(
            "refusing a DATABASE_URL whose query string sets "
            f"{', '.join(sorted(keys & FORBIDDEN_QUERY_KEYS))}"
        )
    return parts


def _with_database(parts: SplitResult, name: str) -> str:
    return urlunsplit((parts.scheme, parts.netloc, f"/{name}", parts.query, ""))


def eval_database_url(base_url: str) -> str:
    """The app's DATABASE_URL with the database name forced to docchat_eval.

    Host, port, user, password and options are kept. Refused: a host that is not local, a
    URL whose query string overrides the host or the database, and a non-postgres URL.
    """
    return _with_database(_checked_parts(base_url), EVAL_DB_NAME)


def database_label(url: str) -> tuple[str, str]:
    """(database name, 'host:port') of a URL, without credentials."""
    parts = urlsplit(url)
    host = parts.hostname or ""
    host = f"[{host}]" if ":" in host else host
    return parts.path.lstrip("/"), f"{host}:{parts.port or 5432}"


def connect_eval_db(
    base_url: str, connect: Callable[..., Any] = psycopg.connect
) -> psycopg.Connection:
    """Open a connection to docchat_eval, creating the database if it is missing.

    This is the only way the evaluation opens a database connection. It checks the URL before
    connecting at all, and checks `current_database()` after.
    """
    url = eval_database_url(base_url)
    admin = connect(_with_database(urlsplit(url), ADMIN_DB_NAME), autocommit=True)
    try:
        exists = admin.execute(
            "SELECT 1 FROM pg_database WHERE datname = %s", (EVAL_DB_NAME,)
        ).fetchone()
        if exists is None:
            admin.execute(f'CREATE DATABASE "{EVAL_DB_NAME}"')
    finally:
        admin.close()

    conn = connect(url, autocommit=True)
    try:
        assert_eval_connection(conn)
    except SafetyError:
        conn.close()
        raise
    return conn


def assert_eval_connection(conn: Any) -> None:
    """Raise unless the connection is to docchat_eval. Call it before anything destructive."""
    name = conn.execute("SELECT current_database()").fetchone()[0]
    if name != EVAL_DB_NAME:
        raise SafetyError(f"connected to database {name!r}, expected {EVAL_DB_NAME!r}")


def _checked_min_score(min_score: float | None) -> float:
    if min_score is None:
        return DEFAULT_MIN_SCORE
    if isinstance(min_score, bool) or not isinstance(min_score, (int, float)):
        raise SafetyError("min score must be a number")
    if not 0 < min_score <= 1:
        raise SafetyError("min score must be above 0 and at most 1")
    return float(min_score)


def build_eval_settings(
    base: Settings,
    chunk_size: int,
    min_score: float | None = None,
    *,
    retrieval_mode: str = "vector",
    reranker: str = "none",
) -> Settings:
    """Settings for one run. `base` supplies the secrets and model names; the rest is forced.

    Explicit keyword arguments beat `.env` and the environment, so a hostile environment
    (LLM_CHAIN=grok,gemini, a Grok key, EMBEDDER=fake, ...) cannot change a forced value.
    """
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int):
        raise SafetyError("chunk size must be 500 or 800")
    if chunk_size not in ALLOWED_CHUNKING:
        allowed = ", ".join(f"{s}/{o}" for s, o in ALLOWED_CHUNKING.items())
        raise SafetyError(
            f"chunk size {chunk_size} is not allowed (size/overlap: {allowed})"
        )
    score = _checked_min_score(min_score)
    if retrieval_mode not in ("vector", "hybrid"):
        raise SafetyError("retrieval mode must be vector or hybrid")
    if reranker not in ("none", "jina", "cohere"):
        raise SafetyError("reranker must be none, jina or cohere")
    if reranker != "none":
        if retrieval_mode != "vector":
            raise SafetyError("the reranker goes with vector retrieval (ADR 0039)")
        provider_key = base.jina_api_key if reranker == "jina" else base.cohere_api_key
        if not provider_key.strip():
            raise SafetyError(
                f"{reranker.upper()}_API_KEY is required for --reranker {reranker}"
            )
    if not base.gemini_api_key.strip():
        raise SafetyError(
            "GEMINI_API_KEY is required: the evaluation uses real embeddings"
        )

    forced = {
        "database_url": eval_database_url(base.database_url),
        "embedder": "gemini",
        "chunk_size": chunk_size,
        "chunk_overlap": ALLOWED_CHUNKING[chunk_size],
        "retrieval_k": RETRIEVAL_K,
        "retrieval_min_score": score,
        "retrieval_mode": retrieval_mode,
        "hybrid_candidates": Settings.model_fields["hybrid_candidates"].default,
        "rrf_k": Settings.model_fields["rrf_k"].default,
        "reranker": reranker,
        "jina_api_key": base.jina_api_key if reranker == "jina" else "",
        "jina_rerank_model": Settings.model_fields["jina_rerank_model"].default,
        "cohere_api_key": base.cohere_api_key if reranker == "cohere" else "",
        "cohere_rerank_model": Settings.model_fields["cohere_rerank_model"].default,
        "rerank_candidates": Settings.model_fields["rerank_candidates"].default,
        "rerank_timeout_seconds": (
            Settings.model_fields["rerank_timeout_seconds"].default
            if reranker == "none"
            else EVAL_RERANK_TIMEOUT_SECONDS
        ),
        "llm": "chain",
        "llm_chain": "gemini",
        "grok_api_key": "",
    }
    return Settings(**{**base.model_dump(), **forced})


def assert_gemini_only(llm: object) -> None:
    """Refuse to continue unless the built chat chain is exactly ['gemini']."""
    names = getattr(llm, "provider_names", None)
    if names != ["gemini"]:
        raise SafetyError(f"the chat chain must be only gemini, found {names!r}")


@dataclass(frozen=True)
class DocInfo:
    name: str
    sha256: str
    data: bytes
    pages: list[str]


def load_documents(
    docs_dir: Path = DOCS_DIR,
    ingest: Sequence[str] = INGEST_DOCS,
    sources: Sequence[Source] = SOURCES,
    pdf_name: str = RFC_PDF_NAME,
    expected_pages: int = EXPECTED_RFC_PAGES,
) -> list[DocInfo]:
    """Read the documents from eval/docs, checking every pinned source and the PDF page count."""
    hint = "run: backend/.venv/bin/python eval/fetch_docs.py"
    verified: dict[str, bytes] = {}
    for source in sources:
        path = docs_dir / source.name
        if not path.is_file():
            raise SafetyError(f"{source.name} is missing from {docs_dir}; {hint}")
        data = path.read_bytes()
        if sha256_hex(data) != source.sha256:
            raise SafetyError(f"{source.name} does not match its pinned sha256; {hint}")
        verified[source.name] = data

    documents = []
    for name in ingest:
        if name in verified:
            data = verified[name]
        elif name == pdf_name:
            path = docs_dir / name
            if not path.is_file():
                raise SafetyError(f"{name} is missing from {docs_dir}; {hint}")
            data = path.read_bytes()
        else:
            raise SafetyError(f"{name} is not a known evaluation document")
        pages = extract_pages(name, data)
        if name == pdf_name and len(pages) != expected_pages:
            raise SafetyError(
                f"{name} has {len(pages)} pages, expected {expected_pages}; {hint}"
            )
        documents.append(
            DocInfo(name=name, sha256=sha256_hex(data), data=data, pages=pages)
        )
    return documents


@dataclass(frozen=True)
class DocPlan:
    name: str
    sha256: str
    chunks: int
    embed_requests: int
    chars: int = 0


@dataclass(frozen=True)
class Plan:
    label: str
    db_name: str
    db_host: str
    embedding_model: str
    embedding_dim: int
    chat_model: str
    judge_model: str
    chunk_size: int
    chunk_overlap: int
    k: int
    min_score: float
    docs: tuple[DocPlan, ...]
    questions: int
    grok_key_ignored: bool
    embed_batch: int = EMBED_BATCH_TEXTS
    embed_pause: int = EMBED_PAUSE_SECONDS
    chat_gap: int = CHAT_GAP_SECONDS
    question_timeout: int = QUESTION_TIMEOUT_SECONDS
    ingest_timeout: int = INGEST_TIMEOUT_SECONDS
    retry_attempts: int = RETRY_EXTRA_ATTEMPTS
    retry_wait: int = RETRY_WAIT_SECONDS
    answerable: int | None = None
    runs: int = 1
    retrieval_only: bool = False
    retrieval_mode: str = "vector"
    hybrid_candidates: int = 20
    rrf_k: int = 60
    golden_file: str = "golden.jsonl"
    relevant_chunks: tuple[tuple[int, int], ...] = ()
    reranker: str = "none"
    rerank_candidates: int = 20
    rerank_model: str = ""
    rerank_timeout: float = 3.0

    @property
    def rerank_calls_max(self) -> int:
        return 0 if self.reranker == "none" else self.questions

    @property
    def rerank_tokens_per_call(self) -> int:
        """Rough size of one rerank request: the candidate chunks, estimated as characters / 4."""
        return self.rerank_candidates * self.est_tokens // max(self.doc_texts, 1)

    @property
    def rerank_gap(self) -> float:
        return RERANK_GAP_SECONDS.get(self.reranker, 0)

    @property
    def rerank_pause_seconds_max(self) -> float:
        return self.rerank_calls_max * self.rerank_gap

    @property
    def answerable_questions(self) -> int:
        return self.questions if self.answerable is None else self.answerable

    @property
    def unanswerable_questions(self) -> int:
        return self.questions - self.answerable_questions

    @property
    def detailed(self) -> bool:
        """True when the plan has more to say than a plain one-pass run of answerable questions."""
        return self.answerable is not None or self.runs > 1 or self.retrieval_only

    @property
    def retry_calls_max(self) -> int:
        """Extra calls if every answer and judge call needed all its retries (worst case)."""
        return self.chat_calls_total_max * self.retry_attempts

    @property
    def retry_wait_minutes_max(self) -> float:
        return self.chat_calls_total_max * self.retry_attempts * self.retry_wait / 60

    @property
    def doc_embed_requests(self) -> int:
        return sum(doc.embed_requests for doc in self.docs)

    @property
    def doc_texts(self) -> int:
        return sum(doc.chunks for doc in self.docs)

    @property
    def est_tokens(self) -> int:
        return sum(doc.chars for doc in self.docs) // 4

    @property
    def chat_calls_total_max(self) -> int:
        """Answers plus judge calls (fewer when the app answers "I don't know")."""
        return self.chat_calls_max + self.judge_calls_max

    @property
    def chat_pause_seconds_max(self) -> int:
        """Waiting between chat calls, at most (none before the first)."""
        return max(0, self.chat_calls_total_max - 1) * self.chat_gap

    @property
    def ingest_pause_seconds(self) -> int:
        """Total waiting between embedding requests (none before the first)."""
        return max(0, self.doc_embed_requests - 1) * self.embed_pause

    @property
    def query_embeds(self) -> int:
        return self.questions

    @property
    def chat_calls_max(self) -> int:
        return 0 if self.retrieval_only else self.questions * self.runs

    @property
    def judge_calls_max(self) -> int:
        return 0 if self.retrieval_only else self.answerable_questions * self.runs

    @property
    def total_calls_max(self) -> int:
        return (
            self.doc_embed_requests
            + self.query_embeds
            + self.chat_calls_max
            + self.judge_calls_max
        )


def relevant_chunk_counts(
    questions: Sequence[dict[str, Any]], chunked: dict[str, list[Any]]
) -> tuple[tuple[int, int], ...]:
    """(question id, how many chunks are relevant) for each answerable question.

    The same rule as `scoring.is_relevant`: the expected document, and the expected page
    for a page question or the verbatim evidence phrase for a text question.
    """
    counts = []
    for question in questions:
        if not question.get("answerable", True):
            continue
        chunks = chunked.get(question["expected_doc"], [])
        if question["expected_page"] is None:
            n = sum(question["evidence"] in chunk.text for chunk in chunks)
        else:
            n = sum(chunk.page == question["expected_page"] for chunk in chunks)
        counts.append((int(question["id"]), n))
    return tuple(counts)


def plan_run(
    settings: Settings,
    documents: Sequence[DocInfo],
    questions: int,
    judge_model: str,
    grok_key_ignored: bool = False,
    *,
    answerable: int | None = None,
    runs: int = 1,
    retrieval_only: bool = False,
    label: str | None = None,
    golden_file: str = "golden.jsonl",
    golden_questions: Sequence[dict[str, Any]] | None = None,
) -> Plan:
    """Exact counts from chunking the documents locally. Refuses settings that are not an eval's.

    `answerable` is how many of the questions have an answer in the documents (only those
    are judged). `runs` repeats the question pass; `retrieval_only` makes no chat or judge
    calls at all.
    """
    db_name, db_host = database_label(settings.database_url)
    if db_name != EVAL_DB_NAME:
        raise SafetyError(
            f"the plan's database is {db_name!r}, expected {EVAL_DB_NAME!r}"
        )
    if ALLOWED_CHUNKING.get(settings.chunk_size) != settings.chunk_overlap:
        raise SafetyError(
            f"chunking {settings.chunk_size}/{settings.chunk_overlap} is not an allowed pair"
        )
    if (
        settings.llm != "chain"
        or settings.llm_provider_names != ["gemini"]
        or settings.grok_api_key
    ):
        raise SafetyError("the plan's chat chain is not gemini only")
    if questions < 1:
        raise SafetyError("there are no questions to run")
    if answerable is not None and not 0 <= answerable <= questions:
        raise SafetyError("the answerable count must be between 0 and the questions")
    if isinstance(runs, bool) or not isinstance(runs, int) or not 1 <= runs <= MAX_RUNS:
        raise SafetyError(f"--runs must be a whole number from 1 to {MAX_RUNS}")
    if retrieval_only and runs > 1:
        raise SafetyError(
            "--runs needs generated answers; it cannot go with --retrieval-only"
        )
    if settings.reranker != "none" and not retrieval_only:
        raise SafetyError(
            "--reranker is measured with --retrieval-only first (ADR 0039)"
        )
    if label is not None and not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,60}", label):
        raise SafetyError("--label may use only lowercase letters, digits and hyphens")

    doc_plans = []
    chunked: dict[str, list[Any]] = {}
    for doc in documents:
        chunks = chunk_pages(doc.pages, settings.chunk_size, settings.chunk_overlap)
        chunked[doc.name] = chunks
        doc_plans.append(
            DocPlan(
                name=doc.name,
                sha256=doc.sha256,
                chunks=len(chunks),
                embed_requests=math.ceil(len(chunks) / EMBED_BATCH_TEXTS),
                chars=sum(len(chunk.text) for chunk in chunks),
            )
        )
    relevant = (
        ()
        if golden_questions is None
        else relevant_chunk_counts(golden_questions, chunked)
    )
    missing = [qid for qid, count in relevant if count == 0]
    if missing:
        raise SafetyError(
            "no chunk is relevant to answerable question(s) "
            + ", ".join(str(qid) for qid in missing)
            + ": the grading keys (evidence or page) match nothing, so every retrieval "
            "would score as a miss. Nothing was called."
        )
    return Plan(
        label=label or f"chunk{settings.chunk_size}",
        db_name=db_name,
        db_host=db_host,
        embedding_model=settings.embedding_model,
        embedding_dim=settings.embedding_dim,
        chat_model=settings.gemini_chat_model,
        judge_model=judge_model,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        k=settings.retrieval_k,
        min_score=settings.retrieval_min_score,
        docs=tuple(doc_plans),
        questions=questions,
        grok_key_ignored=grok_key_ignored,
        answerable=answerable,
        runs=runs,
        retrieval_only=retrieval_only,
        retrieval_mode=settings.retrieval_mode,
        hybrid_candidates=settings.hybrid_candidates,
        rrf_k=settings.rrf_k,
        golden_file=golden_file,
        relevant_chunks=relevant,
        reranker=settings.reranker,
        rerank_candidates=settings.rerank_candidates,
        rerank_model=rerank_model_name(settings),
        rerank_timeout=settings.rerank_timeout_seconds,
    )


def enforce_cap(plan: Plan, max_calls: int = DEFAULT_MAX_CALLS) -> None:
    if max_calls < 1:
        raise SafetyError("--max-calls must be at least 1")
    if plan.total_calls_max > max_calls:
        raise SafetyError(
            f"the plan needs up to {plan.total_calls_max} API calls, above the cap of "
            f"{max_calls} (--max-calls)"
        )


def _hybrid_text(plan: Plan) -> str:
    if plan.retrieval_mode != "hybrid":
        return ""
    return (
        f", hybrid: {plan.hybrid_candidates} vector + {plan.hybrid_candidates} "
        f"full-text candidates, RRF k={plan.rrf_k}, raw-cosine filter before the cut"
    )


def rerank_model_name(settings: Settings) -> str:
    if settings.reranker == "jina":
        return settings.jina_rerank_model
    if settings.reranker == "cohere":
        return settings.cohere_rerank_model
    return ""


def _rerank_text(plan: Plan) -> str:
    if plan.reranker == "none":
        return ""
    return (
        f", reranked by {plan.reranker} ({plan.rerank_model}): the {plan.rerank_candidates} "
        f"nearest chunks minus any below the minimum score, best {plan.k} kept; "
        f"fail-open after {plan.rerank_timeout:g} s"
    )


def _rerank_call_lines(plan: Plan) -> list[str]:
    if plan.reranker == "none":
        return []
    return [
        (
            f"    {plan.reranker} rerank calls    at most {plan.rerank_calls_max} (one per question "
            "with two or more chunks at or above the minimum score; not Gemini calls)"
        )
    ]


def _rerank_pacing_lines(plan: Plan) -> list[str]:
    if plan.reranker == "none":
        return []
    per_minute = int(60 // plan.rerank_gap)
    if plan.reranker == "jina":
        limit = (
            f"about {plan.rerank_tokens_per_call * per_minute} tokens a minute at "
            f"about {plan.rerank_tokens_per_call} tokens a call); the free Jina key allows "
            "100 requests and 100,000 tokens a minute"
        )
    else:
        limit = (
            "the Cohere trial key allows 10 requests a minute and may not be used "
            "in production)"
        )
    return [
        (
            f"  Rerank calls start at least {plan.rerank_gap:g} s apart (at most {per_minute} "
            f"a minute; {limit}. That adds up to about "
            f"{plan.rerank_pause_seconds_max / 60:.1f} minutes."
        ),
        (
            "  The run stops at the first rerank fallback (timeout, 429, 5xx or a bad "
            "response) and saves a partial run: a run with any fallback is void (ADR 0039)."
        ),
    ]


def _mode_lines(plan: Plan) -> list[str]:
    if not plan.detailed:
        return []
    if plan.retrieval_only:
        mode = "retrieval only: embeds and retrieves, no chat or judge calls"
    else:
        passes = "1 pass" if plan.runs == 1 else f"{plan.runs} passes"
        mode = f"full run, {passes} over the questions"
    lines = [
        f"  mode            {mode}",
        (
            f"  questions       {plan.questions} ({plan.answerable_questions} answerable, "
            f"{plan.unanswerable_questions} unanswerable)"
        ),
    ]
    if plan.golden_file != "golden.jsonl":
        lines.append(
            f"  question file   {plan.golden_file} (never gated, never last_run.json)"
        )
    if plan.relevant_chunks:
        lines.append(
            "  relevant chunks per answerable question (id:count; each needs at least 1)"
        )
        pairs = [f"{qid}:{count}" for qid, count in plan.relevant_chunks]
        for start in range(0, len(pairs), 12):
            lines.append("    " + " ".join(pairs[start : start + 12]))
    return lines


def _call_lines(plan: Plan) -> list[str]:
    if not plan.detailed:
        return [
            f"    answers               at most {plan.chat_calls_max}",
            f"    judge verdicts        at most {plan.judge_calls_max}",
        ]
    if plan.retrieval_only:
        return [
            "    answers               none (retrieval only)",
            "    judge verdicts        none (retrieval only)",
        ]
    return [
        (
            f"    answers               at most {plan.chat_calls_max} "
            f"({plan.questions} questions x {plan.runs}; none for a question "
            "with nothing above the minimum score)"
        ),
        (
            f"    judge verdicts        at most {plan.judge_calls_max} "
            f"({plan.answerable_questions} answerable questions x {plan.runs}; "
            "unanswerable questions are not judged)"
        ),
    ]


def format_plan(plan: Plan) -> str:
    lines = [
        f"Evaluation run {plan.label}  (nothing has been called yet)",
        "",
        f"  database        {plan.db_name} on {plan.db_host} (tables are reset for this run)",
        f"  embeddings      {plan.embedding_model}, {plan.embedding_dim} dimensions",
        f"  chat model      {plan.chat_model}  (Gemini only, the app's own answer path)",
        f"  judge model     {plan.judge_model}  (temperature 0)",
        f"  chunking        {plan.chunk_size} characters, overlap {plan.chunk_overlap}",
        f"  retrieval       top {plan.k}, minimum score {plan.min_score}"
        + _hybrid_text(plan)
        + _rerank_text(plan),
        *_mode_lines(plan),
        "",
        "  documents",
    ]
    for doc in plan.docs:
        note = ""
        if doc.name == RFC_PDF_NAME and doc.sha256 != KNOWN_PDF_SHA256:
            note = "  (differs from the recorded build: another tool version)"
        lines.append(
            f"    {doc.name:<14} sha256 {doc.sha256[:12]}...  {doc.chunks} chunks, "
            f"{doc.embed_requests} embedding request(s){note}"
        )
    lines += [
        "",
        "  API calls",
        (
            f"    document embeddings   {plan.doc_embed_requests} requests "
            f"({plan.doc_texts} texts, up to {plan.embed_batch} per request)"
        ),
        f"    question embeddings   {plan.query_embeds}",
        *_call_lines(plan),
        f"    total                 at most {plan.total_calls_max}",
        *_rerank_call_lines(plan),
        "",
        (
            f"  Pacing: document embeddings go in batches of {plan.embed_batch} texts "
            f"with a {plan.embed_pause} s pause between batches"
        ),
        (
            f"  (at most {plan.embed_batch * 60 // plan.embed_pause} texts a minute; "
            f"about {plan.est_tokens} tokens in all, estimated as characters / 4)."
        ),
        (
            f"  The pauses add about {plan.ingest_pause_seconds / 60:.1f} minutes "
            "before the first question."
        ),
        (
            f"  Chat calls (answers and judge) start at least {plan.chat_gap} s apart "
            f"(at most {60 // plan.chat_gap} a minute); that adds up to about "
            f"{plan.chat_pause_seconds_max / 60:.1f} minutes."
        ),
        (
            f"  Time limits: {plan.question_timeout} s per step of a question (retrieval, each "
            "answer try, each judge try); a step that hangs is recorded as an error and the run "
            f"goes on. {plan.ingest_timeout} s per document's ingest "
            "(a hung ingest stops the run and saves a partial file)."
        ),
        (
            f"  Judge calls: each try has its own {JUDGE_HTTP_TIMEOUT_SECONDS} s network timeout and "
            f"is tried once more if the network times out ({JUDGE_NETWORK_TRIES} tries at most), "
            f"inside the {plan.question_timeout} s step limit. The second try is not counted in the "
            "totals above."
        ),
        (
            f"  Server errors: an answer or judge call that fails with a server error (5xx or "
            f'"AI service unavailable"; never a 429) is tried up to {plan.retry_attempts} more '
            f"times, {plan.retry_wait} s apart. If it still fails, the question is recorded as "
            "an error and counts as a miss. Only in a bad outage could this add up to "
            f"{plan.retry_calls_max} calls and {plan.retry_wait_minutes_max:.0f} minutes "
            f"(--max-calls checks only the planned {plan.total_calls_max} calls, not these)."
        ),
        *_rerank_pacing_lines(plan),
        "  The run file is rewritten after every question, so an interruption keeps what is done.",
        (
            "  In all about "
            f"{(plan.ingest_pause_seconds + plan.chat_pause_seconds_max + plan.rerank_pause_seconds_max) / 60:.1f} "
            "minutes of pauses, plus the time of the calls themselves."
        ),
        "",
        "  Free tier only: no paid provider is used.",
        f"  Limits: {RATE_LIMITS_URL}",
        "  The run stops at the first rate-limit error and saves a partial run marked incomplete.",
    ]
    if plan.retrieval_only:
        chat_only = (
            "  Chat calls",
            "  Judge calls",
            "  Server errors",
            "  Time limits",
        )
        lines = [line for line in lines if not line.startswith(chat_only)]
        lines = [
            "  chat model      not called (retrieval only)"
            if line.startswith("  chat model")
            else "  judge model     not called (retrieval only)"
            if line.startswith("  judge model")
            else line
            for line in lines
        ]
    if plan.grok_key_ignored:
        lines.append("  A Grok key was found in the settings and is ignored.")
    return "\n".join(lines)


def confirm_start(
    yes: bool,
    ask: Callable[[str], str] = input,
    interactive: bool | None = None,
) -> bool:
    """True with --yes, or when the person types y or yes. Without a terminal, only --yes."""
    if yes:
        return True
    if interactive is None:
        interactive = sys.stdin.isatty()
    if not interactive:
        return False
    try:
        answer = ask("Start this run? [y/N] ")
    except EOFError:
        return False
    return answer.strip().lower() in {"y", "yes"}
