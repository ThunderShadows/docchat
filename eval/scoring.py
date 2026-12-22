"""Pure scoring functions for the evaluation (ADR 0024).

No network, no database, no model calls: every function here takes plain values, so it can
be tested offline. run_eval.py does the retrieving, answering and judging, then hands the
results to these functions.

Definitions (all fixed by the ADR):
- hit@5: a PDF question is a hit if one of the first 5 retrieved chunks comes from the
  expected document and the expected page. A text question (no pages) is a hit if one of
  them comes from the expected document and contains the question's evidence phrase.
  The evidence check is also reported on its own, page-independent, as a diagnostic.
- must-include: every item must match; an item is a string or a list of alternatives
  (any one is enough). Comparison is lowercase with whitespace collapsed.
- "I don't know": the answer equals the app's fixed refusal message. A refusal the model
  writes itself is not detected here; it simply fails must-include. An idk answer is a
  must-include miss and is left out of the faithfulness rate.
- faithfulness: yes / (yes + no) over judged answers. idk and unparsed replies are counted
  separately. With nothing judged the rate is None, not 0.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol

import _backend_path  # noqa: F401  (side effect: backend/ on sys.path)

from app.ask import NO_ANSWER_MESSAGE

RETRIEVAL_K = 5  # hit@5

Verdict = Literal["yes", "no", "unparsed"]


class HitLike(Protocol):
    """What scoring needs from a retrieved chunk (app.retrieval.Hit has these)."""

    filename: str
    page: int
    text: str
    score: float


@dataclass(frozen=True)
class QuestionResult:
    id: int
    hit: bool  # hit@5 as defined in the module docstring
    evidence_found: (
        bool  # diagnostic: evidence phrase in a chunk of the document, any page
    )
    must_include_ok: bool
    idk: bool
    faithful: Verdict | None  # None: not judged (idk, no judge reply, or an error)
    error: bool = False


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


def is_hit(
    hits: Sequence[HitLike], question: Mapping[str, Any], k: int = RETRIEVAL_K
) -> tuple[bool, bool]:
    """Return (hit, evidence_found) for the first `k` retrieved chunks.

    `hits` is what the app retrieves, so chunks under the minimum score are already gone:
    a question whose right chunk is filtered out is a miss, as it is in the live app.
    """
    document = question["expected_doc"]
    page = question["expected_page"]
    evidence = question["evidence"]

    from_document = [hit for hit in hits[:k] if hit.filename == document]
    evidence_found = any(evidence in hit.text for hit in from_document)
    if page is None:
        return evidence_found, evidence_found
    return any(hit.page == page for hit in from_document), evidence_found


def score_question(
    question: Mapping[str, Any],
    hits: Sequence[HitLike],
    answer: str,
    judge_reply: str | None = None,
    error: bool = False,
) -> QuestionResult:
    """Score one question. `answer` may be '' (and `judge_reply` None) if the call failed."""
    hit, evidence_found = is_hit(hits, question)
    idk = is_no_answer(answer)
    # A refusal never counts as containing the facts, whatever the items are.
    matched = (not idk) and must_include_ok(answer, question["must_include"])
    faithful: Verdict | None = None
    if not idk and not error and judge_reply is not None:
        faithful = parse_judge_reply(judge_reply)
    return QuestionResult(
        id=question["id"],
        hit=hit,
        evidence_found=evidence_found,
        must_include_ok=matched,
        idk=idk,
        faithful=faithful,
        error=error,
    )


def _rate(part: int, whole: int) -> float | None:
    return part / whole if whole else None


def summarize(results: Sequence[QuestionResult]) -> dict[str, int | float | None]:
    """The metrics block of a run file: counts always, rates as fractions or None.

    hit and must-include rates are over all questions (an errored question is a miss);
    faithfulness is over judged answers only.
    """
    questions = len(results)
    hits = sum(r.hit for r in results)
    matched = sum(r.must_include_ok for r in results)
    judged = [r.faithful for r in results if not r.idk and not r.error]
    yes = judged.count("yes")
    no = judged.count("no")
    return {
        "questions": questions,
        "hits": hits,
        "hit_rate_at_5": _rate(hits, questions),
        "evidence_found": sum(r.evidence_found for r in results),
        "must_include_ok": matched,
        "must_include_rate": _rate(matched, questions),
        "faithful_yes": yes,
        "faithful_no": no,
        "unparsed": judged.count("unparsed"),
        "idk": sum(r.idk for r in results),
        "errors": sum(r.error for r in results),
        "faithfulness": _rate(yes, yes + no),
    }
