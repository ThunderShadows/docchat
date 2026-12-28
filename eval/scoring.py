"""Pure scoring functions for the evaluation (ADR 0024, extended for evaluation v2).

No network, no database, no model calls: every function here takes plain values, so it can
be tested offline. run_eval.py does the retrieving, answering and judging, then hands the
results to these functions.

Definitions:
- relevant chunk: a chunk from the expected document that is on the expected page (PDF
  questions) or contains the evidence phrase (text questions, which have no pages).
- hit@5: one of the first 5 retrieved chunks is relevant. The evidence check is also
  reported on its own, page-independent, as a diagnostic.
- MRR@5: 1 / rank of the first relevant chunk among the first 5 retrieved, 0 if none.
- nDCG@5: binary relevance, DCG = sum of 1 / log2(rank + 1) over relevant chunks in the top
  5; the ideal DCG places min(5, relevant chunks in the index) relevant chunks first.
  "Retrieved" means what the app keeps: chunks under the minimum score are already gone.
- must-include: every item must match; an item is a string or a list of alternatives
  (any one is enough). Comparison is lowercase with whitespace collapsed.
- refusal: the answer is the app's fixed message ("message"), or one sentence of it says
  it "could not find ... in the (provided) documents" ("phrase"; the rule was widened from
  one exact sentence after the first v2 baseline, see ADR 0036). In retrieval-only runs there is no
  answer: nothing above the minimum score counts as a refusal ("threshold"). A refusal is
  not an answer: it fails must-include and is left out of the faithfulness rate.
- unanswerable question: correct if it is refused, or (false-premise questions that name
  the text they contradict) if the answer contains the contradiction terms and cites a
  source from the contradicting document. The two are counted separately.
- faithfulness: yes / (yes + no) over judged answers. Refusals and unparsed replies are
  counted separately. With nothing judged the rate is None, not 0.
- Rates over answerable questions never include unanswerable ones, and the refusal rates
  never include errored questions (an error is neither a refusal nor an answer).
- latency percentiles use the nearest-rank method (no interpolation).
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol

import _backend_path  # noqa: F401  (side effect: backend/ on sys.path)

from app.ask import NO_ANSWER_MESSAGE

RETRIEVAL_K = 5
UNANSWERABLE_TYPES = ("out_of_corpus", "near_miss", "false_premise")
REFUSAL_PHRASE = "could not find ... in the (provided) documents"
REFUSAL_PATTERN = re.compile(
    r"could not find\b(?:(?![.!?](?:\s|$)).)*?\bin the (?:provided )?documents?\b",
    re.IGNORECASE,
)
REFUSAL_KINDS = ("message", "phrase", "threshold")

Verdict = Literal["yes", "no", "unparsed"]

CITATION = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


class HitLike(Protocol):
    """What scoring needs from a retrieved chunk (app.retrieval.Hit has these)."""

    filename: str
    page: int
    text: str
    score: float


@dataclass(frozen=True)
class QuestionResult:
    id: int
    hit: bool
    evidence_found: bool
    must_include_ok: bool
    idk: bool
    faithful: Verdict | None
    error: bool = False
    answerable: bool = True
    unanswerable_type: str | None = None
    refusal: str | None = None
    corrected: bool = False
    correction_uncited: bool = False
    generated: bool = True
    reciprocal_rank: float | None = None
    ndcg: float | None = None
    latency_ms: int | None = None
    sources_shown: int | None = None
    no_answer: bool | None = None


def card_shown(sources_shown: int, no_answer: bool | None) -> bool:
    """True when the user sees the "I don't know" card, not an answer: the app sent no
    sources, or its final event said the answer is the fixed message (ADR 0037)."""
    return sources_shown == 0 or no_answer is True


def normalize(text: str) -> str:
    """Lowercase and collapse runs of whitespace (so line breaks do not matter)."""
    return re.sub(r"\s+", " ", text.lower()).strip()


def _item_matches(answer: str, item: str | Sequence[str]) -> bool:
    alternatives = [item] if isinstance(item, str) else list(item)
    if any(not alternative.strip() for alternative in alternatives):
        raise ValueError(
            "must_include has an empty alternative, which would match anything"
        )
    return any(normalize(alternative) in answer for alternative in alternatives)


def must_include_ok(answer: str, items: Sequence[str | Sequence[str]]) -> bool:
    """True if every item matches the answer; an item matches if any alternative does."""
    if not items:
        raise ValueError("must_include is empty, so the question would always pass")
    normalized = normalize(answer)
    return all(_item_matches(normalized, item) for item in items)


def is_no_answer(answer: str) -> bool:
    """True only for the app's fixed refusal message (ignoring surrounding whitespace)."""
    return answer.strip() == NO_ANSWER_MESSAGE


def refusal_kind(answer: str) -> Literal["message", "phrase"] | None:
    """How the answer refuses, if it does: the exact fixed message, or a sentence that says
    it could not find the answer in the (provided) documents."""
    if is_no_answer(answer):
        return "message"
    if REFUSAL_PATTERN.search(normalize(answer)):
        return "phrase"
    return None


def parse_judge_reply(raw: str) -> Verdict:
    """Strict yes/no. Case, surrounding whitespace and one final full stop are ignored;
    anything else (extra words, markdown, an empty reply) is 'unparsed', never guessed."""
    reply = raw.strip()
    if reply.endswith("."):
        reply = reply[:-1].rstrip()
    reply = reply.lower()
    if reply == "yes":
        return "yes"
    if reply == "no":
        return "no"
    return "unparsed"


def is_relevant(hit: HitLike, question: Mapping[str, Any]) -> bool:
    """The relevance rule shared by hit@5, MRR@5 and nDCG@5."""
    if hit.filename != question["expected_doc"]:
        return False
    if question["expected_page"] is None:
        return question["evidence"] in hit.text
    return hit.page == question["expected_page"]


def is_hit(
    hits: Sequence[HitLike], question: Mapping[str, Any], k: int = RETRIEVAL_K
) -> tuple[bool, bool]:
    """Return (hit, evidence_found) for the first `k` retrieved chunks.

    `hits` is what the app retrieves, so chunks under the minimum score are already gone:
    a question whose right chunk is filtered out is a miss, as it is in the live app.
    """
    evidence = question["evidence"]
    from_document = [h for h in hits[:k] if h.filename == question["expected_doc"]]
    evidence_found = any(evidence in h.text for h in from_document)
    return any(is_relevant(h, question) for h in hits[:k]), evidence_found


def reciprocal_rank(
    hits: Sequence[HitLike], question: Mapping[str, Any], k: int = RETRIEVAL_K
) -> float:
    """1 / rank of the first relevant chunk in the first `k`, or 0.0 if there is none."""
    for rank, hit in enumerate(hits[:k], start=1):
        if is_relevant(hit, question):
            return 1 / rank
    return 0.0


def ndcg_at_k(
    hits: Sequence[HitLike],
    question: Mapping[str, Any],
    relevant_total: int,
    k: int = RETRIEVAL_K,
) -> float | None:
    """Binary-relevance nDCG over the first `k`. `relevant_total` is how many chunks in the
    index are relevant to the question; the ideal ranking holds min(k, relevant_total) of
    them. None when nothing in the index is relevant (the question cannot be scored)."""
    flags = [is_relevant(h, question) for h in hits[:k]]
    if relevant_total < sum(flags):
        raise ValueError("relevant_total is smaller than the relevant chunks retrieved")
    if relevant_total == 0:
        return None
    dcg = sum(1 / math.log2(rank + 1) for rank, flag in enumerate(flags, 1) if flag)
    ideal = sum(
        1 / math.log2(rank + 1) for rank in range(1, min(k, relevant_total) + 1)
    )
    return dcg / ideal


def cites_document(answer: str, hits: Sequence[HitLike], filename: str) -> bool:
    """True if the answer carries a [n] marker (or [n, m]) whose source n is from `filename`.

    Sources are numbered from 1 in the order the app sent them, which is the order of `hits`.
    """
    for group in CITATION.findall(answer):
        for number in (int(part) for part in group.split(",")):
            if 1 <= number <= len(hits) and hits[number - 1].filename == filename:
                return True
    return False


def _correction(
    question: Mapping[str, Any], hits: Sequence[HitLike], answer: str
) -> tuple[bool, bool]:
    """(corrected, uncited) for a false-premise answer that is not a refusal."""
    contradicted = question.get("contradicted_by")
    terms = question.get("contradicted_by_terms")
    if not contradicted or not terms:
        return False, False
    if not must_include_ok(answer, terms):
        return False, False
    if cites_document(answer, hits, contradicted["expected_doc"]):
        return True, False
    return False, True


def score_question(
    question: Mapping[str, Any],
    hits: Sequence[HitLike],
    answer: str | None,
    judge_reply: str | None = None,
    error: bool = False,
    relevant_total: int | None = None,
    latency_ms: int | None = None,
    sources_shown: int | None = None,
    no_answer: bool | None = None,
) -> QuestionResult:
    """Score one question. `answer` may be '' (and `judge_reply` None) if the call failed,
    and None in a retrieval-only run, where no answer is generated at all.

    `sources_shown` and `no_answer` are what the app's event stream told the user (how many
    sources it sent, and the `no_answer` flag of the final event). They only feed the
    "shown as" metrics; when they are None those metrics are left out."""
    generated = answer is not None
    text = answer or ""
    answerable = question.get("answerable", True)
    if not generated:
        refusal = None if hits else "threshold"
    else:
        refusal = refusal_kind(text)
    idk = generated and is_no_answer(text)

    if not answerable:
        corrected, uncited = (False, False)
        if generated and refusal is None and not error:
            corrected, uncited = _correction(question, hits, text)
        return QuestionResult(
            id=question["id"],
            hit=False,
            evidence_found=False,
            must_include_ok=False,
            idk=idk,
            faithful=None,
            error=error,
            answerable=False,
            unanswerable_type=question["unanswerable_type"],
            refusal=refusal,
            corrected=corrected,
            correction_uncited=uncited,
            generated=generated,
            latency_ms=latency_ms,
            sources_shown=sources_shown,
            no_answer=no_answer,
        )

    hit, evidence_found = is_hit(hits, question)
    matched = (
        generated
        and refusal is None
        and must_include_ok(text, question["must_include"])
    )
    faithful: Verdict | None = None
    if generated and refusal is None and not error and judge_reply is not None:
        faithful = parse_judge_reply(judge_reply)
    ndcg = None
    if relevant_total is not None:
        ndcg = ndcg_at_k(hits, question, relevant_total)
    return QuestionResult(
        id=question["id"],
        hit=hit,
        evidence_found=evidence_found,
        must_include_ok=matched,
        idk=idk,
        faithful=faithful,
        error=error,
        refusal=refusal,
        generated=generated,
        reciprocal_rank=reciprocal_rank(hits, question),
        ndcg=ndcg,
        latency_ms=latency_ms,
        sources_shown=sources_shown,
        no_answer=no_answer,
    )


def _rate(part: int, whole: int) -> float | None:
    return part / whole if whole else None


def _mean(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None


def percentile(values: Sequence[int | float], p: float) -> int | float | None:
    """Nearest-rank percentile: the smallest value with at least p percent at or below it."""
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, math.ceil(p / 100 * len(ordered)) - 1)]


def _refusal_matches(results: Sequence[QuestionResult]) -> dict[str, int]:
    return {kind: sum(r.refusal == kind for r in results) for kind in REFUSAL_KINDS}


def _unanswerable_block(
    unanswerable: Sequence[QuestionResult],
) -> dict[str, Any]:
    scored = [r for r in unanswerable if not r.error]
    refused = sum(r.refusal is not None for r in scored)
    corrected = sum(r.corrected for r in scored)
    by_type: dict[str, dict[str, Any]] = {}
    for kind in UNANSWERABLE_TYPES:
        part = [r for r in scored if r.unanswerable_type == kind]
        part_refused = sum(r.refusal is not None for r in part)
        part_corrected = sum(r.corrected for r in part)
        by_type[kind] = {
            "questions": len([r for r in unanswerable if r.unanswerable_type == kind]),
            "scored": len(part),
            "refused": part_refused,
            "corrected": part_corrected,
            "refusal_accuracy": _rate(part_refused + part_corrected, len(part)),
        }
    accuracy = _rate(refused + corrected, len(scored))
    return {
        "unanswerable_questions": len(unanswerable),
        "unanswerable_errors": len(unanswerable) - len(scored),
        "refused": refused,
        "corrected": corrected,
        "corrected_uncited": sum(r.correction_uncited for r in scored),
        "refusal_accuracy": accuracy,
        "refusal_only_accuracy": _rate(refused, len(scored)),
        "fabrication_rate": None if accuracy is None else 1 - accuracy,
        "refusal_by_type": by_type,
    }


def _shown_block(results: Sequence[QuestionResult]) -> dict[str, Any]:
    """What the user would see, from the app's own event stream (ADR 0037).

    `refusals_shown_as_answers` counts refusals (the fixed message or the model's own
    words) that still reached the user as an ordinary answer with sources, which is what
    the exact-message prompt and the `no_answer` flag are meant to remove.
    `answerable_shown_as_no_answer` counts answerable questions the user would have seen
    the "I don't know" card for. Both leave errored and retrieval-only questions out. The
    block is empty when no result carries the event data, so run files from before it
    existed keep their metrics exactly.
    """
    seen = [
        r
        for r in results
        if r.sources_shown is not None and r.generated and not r.error
    ]
    if not any(r.sources_shown is not None for r in results):
        return {}
    refused = [r for r in seen if not r.answerable and r.refusal is not None]
    as_answer = [
        r for r in refused if not card_shown(r.sources_shown or 0, r.no_answer)
    ]
    hidden = [
        r
        for r in seen
        if r.answerable and card_shown(r.sources_shown or 0, r.no_answer)
    ]
    return {
        "refusals_seen": len(refused),
        "refusals_shown_as_answers": len(as_answer),
        "refusals_shown_as_card": len(refused) - len(as_answer),
        "refusals_shown_as_answers_rate": _rate(len(as_answer), len(refused)),
        "answerable_shown_as_no_answer": len(hidden),
    }


def shown_lines(metrics: Mapping[str, Any]) -> list[str]:
    """The printed form of the "shown as" metrics, empty when the run did not record them."""
    if "refusals_seen" not in metrics:
        return []
    seen = metrics["refusals_seen"]
    return [
        (
            "  refusals shown as answers with sources  "
            f"{metrics['refusals_shown_as_answers']} of {seen}  "
            f'(the "I don\'t know" card was shown for {metrics["refusals_shown_as_card"]})'
        ),
        (
            '  answerable questions that showed the "I don\'t know" card  '
            f"{metrics['answerable_shown_as_no_answer']}"
        ),
    ]


def summarize(results: Sequence[QuestionResult]) -> dict[str, Any]:
    """The metrics block of a run file: counts always, rates as fractions or None.

    hit, ranking and must-include rates are over answerable questions (an errored question
    is a miss); faithfulness is over judged answers only; the refusal metrics are over
    unanswerable questions and false_refusal_rate over answerable ones, both leaving
    errored questions out. `total_errors` counts errored questions of both kinds, so a run
    with errors can be told apart from a clean one (`errors` is the same number, kept for
    older run files).
    """
    answerable = [r for r in results if r.answerable]
    unanswerable = [r for r in results if not r.answerable]
    total = len(answerable)
    hits = sum(r.hit for r in answerable)
    matched = sum(r.must_include_ok for r in answerable)
    any_generated = any(r.generated for r in answerable)
    judged = [
        r.faithful
        for r in answerable
        if r.refusal is None and not r.idk and not r.error and r.generated
    ]
    yes = judged.count("yes")
    no = judged.count("no")
    scored = [r for r in answerable if not r.error]
    false_refusals = sum(r.refusal is not None for r in scored)
    latencies = [r.latency_ms for r in results if r.latency_ms is not None]
    return {
        "questions": len(results),
        "answerable_questions": total,
        "hits": hits,
        "hit_rate_at_5": _rate(hits, total),
        "mrr_at_5": _mean(
            [r.reciprocal_rank for r in answerable if r.reciprocal_rank is not None]
        ),
        "ndcg_at_5": _mean([r.ndcg for r in answerable if r.ndcg is not None]),
        "evidence_found": sum(r.evidence_found for r in answerable),
        "must_include_ok": matched,
        "must_include_rate": _rate(matched, total) if any_generated else None,
        "faithful_yes": yes,
        "faithful_no": no,
        "unparsed": judged.count("unparsed"),
        "idk": sum(r.idk for r in results),
        "errors": sum(r.error for r in results),
        "answerable_errors": sum(r.error for r in answerable),
        "total_errors": sum(r.error for r in results),
        "faithfulness": _rate(yes, yes + no),
        "false_refusals": false_refusals,
        "false_refusal_rate": _rate(false_refusals, len(scored)),
        "refusal_matches": {
            "answerable": _refusal_matches(scored),
            "unanswerable": _refusal_matches([r for r in unanswerable if not r.error]),
        },
        **_unanswerable_block(unanswerable),
        **_shown_block(results),
        "p50_latency_ms": percentile(latencies, 50),
        "p95_latency_ms": percentile(latencies, 95),
    }


STABILITY_KEYS = (
    "hit_rate_at_5",
    "mrr_at_5",
    "ndcg_at_5",
    "must_include_rate",
    "faithfulness",
    "false_refusal_rate",
    "refusal_accuracy",
    "fabrication_rate",
    "errors",
    "p50_latency_ms",
    "p95_latency_ms",
)


def stability(
    metrics: Sequence[Mapping[str, Any]],
) -> dict[str, dict[str, int | float] | None]:
    """Mean, min and max of the key metrics over several runs of the same question set.

    A metric that is None in every run (it does not apply) is None here; one that is None
    in some runs is summarised over the runs where it has a value, and `n` says how many.
    """
    summary: dict[str, dict[str, int | float] | None] = {}
    for key in STABILITY_KEYS:
        values = [m[key] for m in metrics if m.get(key) is not None]
        summary[key] = (
            {
                "mean": sum(values) / len(values),
                "min": min(values),
                "max": max(values),
                "n": len(values),
            }
            if values
            else None
        )
    return summary
