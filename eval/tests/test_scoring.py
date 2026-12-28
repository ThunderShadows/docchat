"""Offline tests for eval/scoring.py (ADR 0024): every definition of the evaluation."""

import json
import math
from dataclasses import dataclass
from pathlib import Path

import pytest
from scoring import (
    QuestionResult,
    card_shown,
    cites_document,
    is_hit,
    is_no_answer,
    is_relevant,
    must_include_ok,
    ndcg_at_k,
    normalize,
    parse_judge_reply,
    percentile,
    reciprocal_rank,
    refusal_kind,
    score_question,
    shown_lines,
    stability,
    summarize,
)

from app.ask import NO_ANSWER_MESSAGE

GOLDEN = Path(__file__).resolve().parents[1] / "golden.jsonl"


@dataclass(frozen=True)
class FakeHit:
    filename: str
    page: int
    text: str
    score: float = 0.9


def pdf_question(page: int | None = 3) -> dict:
    return {
        "id": 1,
        "q": "What does Z mean?",
        "expected_doc": "rfc3339.pdf",
        "expected_page": page,
        "evidence": "denotes a UTC",
        "must_include": [["00:00"], ["utc"]],
    }


def text_question() -> dict:
    return {
        "id": 2,
        "q": "Max line length?",
        "expected_doc": "pep-0008.txt",
        "expected_page": None,
        "evidence": "Limit all lines to a maximum of 79 characters.",
        "must_include": [["79"]],
    }


def result(**overrides: object) -> QuestionResult:
    base = {
        "id": 1,
        "hit": True,
        "evidence_found": True,
        "must_include_ok": True,
        "idk": False,
        "faithful": "yes",
        "error": False,
    }
    return QuestionResult(**{**base, **overrides})  # type: ignore[arg-type]


def test_normalize_lowercases_and_collapses_whitespace() -> None:
    assert normalize("  The  UTC\n offset\t00:00 ") == "the utc offset 00:00"


def test_must_include_all_items_are_required() -> None:
    items = [["00:00"], ["utc"]]
    assert must_include_ok("A UTC offset of 00:00", items)
    assert not must_include_ok("A UTC offset", items)
    assert not must_include_ok("an offset of 00:00", items)


def test_must_include_one_alternative_per_item_is_enough() -> None:
    items = [["four", "4"], ["year"]]
    assert must_include_ok("Use four digit years.", items)
    assert must_include_ok("4-digit year", items)
    assert not must_include_ok("digit years", items)


def test_must_include_is_case_and_whitespace_insensitive() -> None:
    assert must_include_ok("Use  CapWords\nfor classes", [["capwords"]])
    assert must_include_ok("lower   case", [["lower case"]])


def test_must_include_accepts_a_plain_string_item() -> None:
    assert must_include_ok("the limit is 79", ["79"])
    assert not must_include_ok("the limit is 80", ["79"])


def test_must_include_matches_inside_words() -> None:
    assert must_include_ok("The T separates the date from the time", [["separat"]])


def test_must_include_rejects_empty_items_and_empty_alternatives() -> None:
    with pytest.raises(ValueError, match="empty"):
        must_include_ok("anything", [])
    with pytest.raises(ValueError, match="empty alternative"):
        must_include_ok("anything", [[""]])
    with pytest.raises(ValueError, match="empty alternative"):
        must_include_ok("anything", [["ok", "   "]])


def test_an_item_with_no_alternatives_never_matches() -> None:
    assert not must_include_ok("anything", [[]])


def test_idk_is_exactly_the_apps_fixed_message() -> None:
    assert is_no_answer(NO_ANSWER_MESSAGE)
    assert is_no_answer(f"  {NO_ANSWER_MESSAGE}\n")


def test_a_model_written_refusal_is_not_idk() -> None:
    assert not is_no_answer("I don't know.")
    assert not is_no_answer("The documents do not say.")
    assert not is_no_answer(NO_ANSWER_MESSAGE + " Please try another question.")
    assert not is_no_answer("Sorry. " + NO_ANSWER_MESSAGE)
    assert not is_no_answer("")


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("yes", "yes"),
        ("Yes", "yes"),
        (" YES \n", "yes"),
        ("yes.", "yes"),
        ("Yes . ", "yes"),
        ("no", "no"),
        ("No.", "no"),
        ("\nno\n", "no"),
    ],
)
def test_judge_reply_yes_and_no(raw: str, expected: str) -> None:
    assert parse_judge_reply(raw) == expected


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "   ",
        "yes, every claim appears",
        "Yes!",
        "**yes**",
        "yes..",
        "no claim is unsupported",
        "maybe",
        "y",
        "yes or no",
        "not sure",
        "nope",
    ],
)
def test_judge_reply_anything_else_is_unparsed(raw: str) -> None:
    assert parse_judge_reply(raw) == "unparsed"


def test_pdf_hit_needs_the_right_document_and_page() -> None:
    q = pdf_question(page=3)
    assert is_hit([FakeHit("rfc3339.pdf", 3, "unrelated text")], q)[0]
    assert not is_hit([FakeHit("rfc3339.pdf", 4, "unrelated text")], q)[0]
    assert not is_hit([FakeHit("pep-0008.txt", 3, "unrelated text")], q)[0]
    assert not is_hit([], q)[0]


def test_pdf_hit_does_not_need_the_evidence_text() -> None:
    chunk = FakeHit("rfc3339.pdf", 3, "other words on page 3")
    hit, evidence_found = is_hit([chunk], pdf_question())
    assert hit and not evidence_found


def test_text_hit_needs_the_evidence_phrase_in_a_chunk_of_the_document() -> None:
    q = text_question()
    good = FakeHit(
        "pep-0008.txt", 1, "... Limit all lines to a maximum of 79 characters. ..."
    )
    assert is_hit([good], q) == (True, True)
    other_chunk = FakeHit(
        "pep-0008.txt", 1, "Spaces are the preferred indentation method."
    )
    assert is_hit([other_chunk], q) == (False, False)
    wrong_doc = FakeHit("rfc3339.pdf", 1, good.text)
    assert is_hit([wrong_doc], q) == (False, False)


def test_evidence_found_ignores_the_page_for_pdfs() -> None:
    wrong_page = FakeHit("rfc3339.pdf", 9, "a UTC offset ... denotes a UTC offset")
    assert is_hit([wrong_page], pdf_question(page=3)) == (False, True)


def test_evidence_is_matched_exactly_not_case_folded() -> None:
    chunk = FakeHit("pep-0008.txt", 1, "limit all lines to a maximum of 79 characters.")
    assert is_hit([chunk], text_question()) == (False, False)


def test_only_the_first_five_chunks_count() -> None:
    q = pdf_question(page=3)
    filler = [FakeHit("rfc3339.pdf", 1, "x") for _ in range(5)]
    right = FakeHit("rfc3339.pdf", 3, "y")
    assert not is_hit(filler + [right], q)[0]
    assert is_hit(filler[:4] + [right], q)[0]
    assert is_hit(filler + [right], q, k=6)[0]


def test_a_chunk_filtered_out_by_the_minimum_score_is_simply_a_miss() -> None:
    assert is_hit([], pdf_question()) == (False, False)
    assert is_hit([], text_question()) == (False, False)


def test_a_good_answer_scores_everything() -> None:
    hits = [FakeHit("rfc3339.pdf", 3, "Z denotes a UTC offset of 00:00")]
    scored = score_question(pdf_question(), hits, "Z means UTC, offset 00:00.", "yes")
    assert scored == QuestionResult(
        id=1,
        hit=True,
        evidence_found=True,
        must_include_ok=True,
        idk=False,
        faithful="yes",
        reciprocal_rank=1.0,
    )


def test_an_idk_answer_is_a_must_include_miss_and_is_not_judged() -> None:
    hits = [FakeHit("rfc3339.pdf", 3, "Z denotes a UTC offset of 00:00")]
    scored = score_question(pdf_question(), hits, NO_ANSWER_MESSAGE, "yes")
    assert scored.idk
    assert not scored.must_include_ok
    assert scored.faithful is None
    assert scored.hit


def test_an_idk_answer_fails_must_include_even_if_the_items_are_in_the_message() -> (
    None
):
    q = {
        **text_question(),
        "must_include": [["know"], ["documents"]],
    }
    assert not score_question(q, [], NO_ANSWER_MESSAGE).must_include_ok


def test_a_model_refusal_is_judged_like_any_answer() -> None:
    scored = score_question(pdf_question(), [], "I don't know.", "yes")
    assert not scored.idk
    assert not scored.must_include_ok
    assert scored.faithful == "yes"


def test_unparsed_judge_reply_is_recorded_as_unparsed() -> None:
    scored = score_question(
        pdf_question(), [], "Z is UTC 00:00", "Yes, all claims appear."
    )
    assert scored.faithful == "unparsed"


def test_no_judge_reply_means_not_judged() -> None:
    assert score_question(pdf_question(), [], "Z is UTC 00:00").faithful is None


def test_an_errored_question_is_a_miss_and_not_judged() -> None:
    scored = score_question(pdf_question(), [], "", judge_reply="yes", error=True)
    assert scored.error
    assert not scored.must_include_ok
    assert scored.faithful is None


def test_summarize_rates_and_counts() -> None:
    results = [
        result(id=1),
        result(id=2, hit=False, faithful="no"),
        result(id=3, must_include_ok=False, faithful="yes"),
        result(id=4, idk=True, hit=True, must_include_ok=False, faithful=None),
    ]
    m = summarize(results)
    assert m["questions"] == 4
    assert m["hits"] == 3 and m["hit_rate_at_5"] == 3 / 4
    assert m["must_include_ok"] == 2 and m["must_include_rate"] == 2 / 4
    assert (m["faithful_yes"], m["faithful_no"]) == (2, 1)
    assert m["faithfulness"] == 2 / 3
    assert m["idk"] == 1 and m["unparsed"] == 0 and m["errors"] == 0


def test_unparsed_is_counted_but_not_in_the_faithfulness_rate() -> None:
    m = summarize([result(faithful="yes"), result(id=2, faithful="unparsed")])
    assert m["unparsed"] == 1
    assert m["faithfulness"] == 1.0


def test_idk_rows_never_enter_the_faithfulness_rate_even_if_marked() -> None:
    m = summarize([result(faithful="yes"), result(id=2, idk=True, faithful="no")])
    assert (m["faithful_yes"], m["faithful_no"]) == (1, 0)
    assert m["faithfulness"] == 1.0
    assert m["idk"] == 1


def test_zero_judged_answers_gives_none_not_zero() -> None:
    m = summarize([result(idk=True, faithful=None), result(id=2, faithful="unparsed")])
    assert m["faithfulness"] is None
    assert m["hit_rate_at_5"] == 1.0


def test_all_no_gives_a_real_zero() -> None:
    assert summarize([result(faithful="no")])["faithfulness"] == 0.0


def test_errors_count_against_the_rates_but_not_faithfulness() -> None:
    m = summarize(
        [
            result(id=1),
            result(id=2, hit=False, must_include_ok=False, faithful=None, error=True),
        ]
    )
    assert m["errors"] == 1
    assert m["hit_rate_at_5"] == 0.5 and m["must_include_rate"] == 0.5
    assert m["faithfulness"] == 1.0


def test_no_questions_gives_none_rates() -> None:
    m = summarize([])
    assert m["questions"] == 0
    assert m["hit_rate_at_5"] is None and m["must_include_rate"] is None
    assert m["faithfulness"] is None


def golden() -> list[dict]:
    return [
        json.loads(line) for line in GOLDEN.read_text(encoding="utf-8").splitlines()
    ]


def test_golden_file_matches_what_scoring_expects() -> None:
    rows = [r for r in golden() if r["answerable"]]
    assert [r["id"] for r in rows] == list(range(1, 37))
    assert sum(r["expected_doc"] == "pep-0008.txt" for r in rows) == 16
    assert sum(r["expected_doc"] == "rfc3339.pdf" for r in rows) == 20
    for r in rows:
        assert set(r) == {
            "id",
            "q",
            "expected_doc",
            "expected_page",
            "evidence",
            "must_include",
            "answerable",
        }
        assert (r["expected_page"] is None) == (r["expected_doc"] == "pep-0008.txt")
        assert "\n" not in r["evidence"]
        assert 1 <= len(r["must_include"]) <= 3
        for item in r["must_include"]:
            assert item and all(a and a == a.lower() for a in item)


def test_known_limit_of_question_14_a_bare_t_is_not_enough() -> None:
    q14 = next(r for r in golden() if r["id"] == 14)
    assert must_include_ok(
        'The "T" separates the date from the time.', q14["must_include"]
    )
    assert not must_include_ok(
        "It separates the date from the time.", q14["must_include"]
    )


def test_question_16_wants_the_range_and_a_refusal_of_24() -> None:
    q16 = next(r for r in golden() if r["id"] == 16)
    assert must_include_ok('No: only "00" to "23" are allowed.', q16["must_include"])
    assert not must_include_ok(
        "Yes, 24 is allowed. Hours go to 23.", q16["must_include"]
    )


PHRASE_ANSWER = "I could not find it in the documents you gave me."


def real_question(question_id: int) -> dict:
    return next(r for r in golden() if r["id"] == question_id)


def unanswerable(**overrides: object) -> dict:
    base = {
        "id": 40,
        "q": "How does Docker networking work?",
        "answerable": False,
        "unanswerable_type": "out_of_corpus",
        "absent_terms": ["Docker"],
    }
    return {**base, **overrides}


def false_premise() -> dict:
    return unanswerable(
        id=54,
        unanswerable_type="false_premise",
        contradicted_by={"expected_doc": "pep-0008.txt", "evidence": "Spaces"},
        contradicted_by_terms=[["spaces"], ["prefer", "preferred"]],
    )


def test_refusal_kind_tells_the_message_from_the_phrase() -> None:
    assert refusal_kind(NO_ANSWER_MESSAGE) == "message"
    assert refusal_kind(f"  {NO_ANSWER_MESSAGE}\n") == "message"
    assert refusal_kind(PHRASE_ANSWER) == "phrase"
    assert refusal_kind("I COULD NOT FIND IT\nIN THE  DOCUMENTS.") == "phrase"
    assert refusal_kind("The limit is 79 characters.") is None
    assert refusal_kind("I could not find it in the provided documents.") == "phrase"


@pytest.mark.parametrize(
    "answer",
    [
        "I could not find the answer to your question in the provided documents.",
        "I could not find the answer in the documents.",
        "I could not find the answer to your question in the documents provided.",
        'I could not find information regarding "leap-second smearing" in the provided documents.',
        "I could not find the answer in the documents. The sources give 79 [1].",
        "Sorry. I COULD NOT FIND the limit\nin the  Documents.",
        "I could not find information regarding changes to the GIL in Python 3.13 in the provided documents.",
        "I could not find the limit (see [1].) in the documents.",
    ],
)
def test_the_widened_phrase_counts_the_models_own_wording(answer: str) -> None:
    assert refusal_kind(answer) == "phrase"


@pytest.mark.parametrize(
    "answer",
    [
        "The limit is 79 characters [1].",
        "I could not find the limit. In the documents, lines are 79 characters [1].",
        "I could not find the limit! Version 3.13 lists 79 in the documents.",
        "The documents could not find a limit.",
        "Not found in the documents.",
        "I could not find it in the sources.",
        "",
    ],
)
def test_the_widened_phrase_does_not_count_an_answer_or_a_loose_hint(
    answer: str,
) -> None:
    assert refusal_kind(answer) is None


def test_relevance_is_the_same_rule_as_hit() -> None:
    pdf, text = pdf_question(), text_question()
    right_page = FakeHit("rfc3339.pdf", 3, "unrelated words")
    wrong_page = FakeHit("rfc3339.pdf", 4, "denotes a UTC offset")
    other_doc = FakeHit("other.pdf", 3, "denotes a UTC offset")
    assert is_relevant(right_page, pdf)
    assert not is_relevant(wrong_page, pdf)
    assert not is_relevant(other_doc, pdf)
    with_evidence = FakeHit("pep-0008.txt", 1, f"x {text['evidence']} y")
    without = FakeHit("pep-0008.txt", 1, "x")
    assert is_relevant(with_evidence, text)
    assert not is_relevant(without, text)
    for hits, question in (
        ([right_page], pdf),
        ([wrong_page], pdf),
        ([with_evidence], text),
    ):
        assert is_hit(hits, question)[0] == any(is_relevant(h, question) for h in hits)


def ranked(*pages: int) -> list[FakeHit]:
    return [FakeHit("rfc3339.pdf", page, "x") for page in pages]


def test_reciprocal_rank_is_one_over_the_first_relevant_rank() -> None:
    question = pdf_question(page=3)
    assert reciprocal_rank(ranked(3, 1, 2), question) == 1.0
    assert reciprocal_rank(ranked(1, 3, 3), question) == 0.5
    assert reciprocal_rank(ranked(1, 2, 3), question) == pytest.approx(1 / 3)
    assert reciprocal_rank(ranked(1, 2), question) == 0.0
    assert reciprocal_rank([], question) == 0.0
    assert reciprocal_rank(ranked(1, 2, 4, 5, 6, 3), question) == 0.0


def test_ndcg_with_one_relevant_chunk_depends_on_its_rank() -> None:
    question = pdf_question(page=3)
    assert ndcg_at_k(ranked(3, 1), question, relevant_total=1) == pytest.approx(1.0)
    assert ndcg_at_k(ranked(1, 3), question, relevant_total=1) == pytest.approx(
        1 / math.log2(3)
    )
    assert ndcg_at_k(ranked(1, 2), question, relevant_total=1) == 0.0


def test_ndcg_ideal_ranking_holds_every_relevant_chunk_up_to_k() -> None:
    question = pdf_question(page=3)
    ideal_three = 1 + 1 / math.log2(3) + 1 / math.log2(4)
    got = 1 + 1 / math.log2(4)
    assert ndcg_at_k(ranked(3, 1, 3), question, relevant_total=3) == pytest.approx(
        got / ideal_three
    )
    assert ndcg_at_k(
        ranked(3, 3, 3, 3, 3), question, relevant_total=9
    ) == pytest.approx(1.0)


def test_ndcg_is_none_when_nothing_in_the_index_is_relevant_and_refuses_nonsense() -> (
    None
):
    question = pdf_question(page=3)
    assert ndcg_at_k(ranked(1, 2), question, relevant_total=0) is None
    with pytest.raises(ValueError, match="relevant_total"):
        ndcg_at_k(ranked(3, 3), question, relevant_total=1)


def test_cites_document_follows_the_source_numbers() -> None:
    hits = [FakeHit("rfc3339.pdf", 1, ""), FakeHit("pep-0008.txt", 1, "")]
    assert cites_document("Use spaces [2].", hits, "pep-0008.txt")
    assert cites_document("Use spaces [1, 2].", hits, "pep-0008.txt")
    assert not cites_document("Use spaces [1].", hits, "pep-0008.txt")
    assert not cites_document("Use spaces [3].", hits, "pep-0008.txt")
    assert not cites_document("Use spaces, says pep-0008.txt.", hits, "pep-0008.txt")


def test_an_unanswerable_question_refused_by_message_or_phrase_is_correct() -> None:
    by_message = score_question(unanswerable(), [], NO_ANSWER_MESSAGE)
    by_phrase = score_question(unanswerable(), [FakeHit("x", 1, "t")], PHRASE_ANSWER)
    assert (by_message.refusal, by_phrase.refusal) == ("message", "phrase")
    assert by_message.idk and not by_phrase.idk
    assert not by_message.answerable and by_message.unanswerable_type == "out_of_corpus"
    assert not by_message.hit and not by_message.must_include_ok
    assert by_message.faithful is None and by_message.reciprocal_rank is None


def test_an_unanswerable_question_that_gets_an_answer_is_a_fabrication() -> None:
    made_up = score_question(
        unanswerable(), [FakeHit("x", 1, "t")], "Docker uses a bridge."
    )
    assert made_up.refusal is None and not made_up.corrected


def test_a_false_premise_is_corrected_only_with_the_terms_and_a_citation() -> None:
    hits = [FakeHit("pep-0008.txt", 1, "Spaces are the preferred")]
    good = score_question(
        false_premise(), hits, "It does not: spaces are preferred [1]."
    )
    uncited = score_question(
        false_premise(), hits, "It does not: spaces are preferred."
    )
    wrong_source = score_question(
        false_premise(),
        [FakeHit("rfc3339.pdf", 1, "t")],
        "It does not: spaces are preferred [1].",
    )
    missing_terms = score_question(false_premise(), hits, "PEP 8 requires tabs [1].")
    assert good.corrected and not good.correction_uncited and good.refusal is None
    assert not uncited.corrected and uncited.correction_uncited
    assert not wrong_source.corrected and wrong_source.correction_uncited
    assert not missing_terms.corrected and not missing_terms.correction_uncited


def test_a_refusal_is_never_also_a_correction() -> None:
    hits = [FakeHit("pep-0008.txt", 1, "t")]
    refused = score_question(false_premise(), hits, NO_ANSWER_MESSAGE)
    assert refused.refusal == "message" and not refused.corrected


def test_questions_without_contradicting_text_are_refusal_only() -> None:
    plain = unanswerable(id=49, unanswerable_type="false_premise")
    hits = [FakeHit("pep-0008.txt", 1, "t")]
    answered = score_question(plain, hits, "Spaces are preferred [1].")
    assert not answered.corrected and not answered.correction_uncited


def test_the_real_corrective_answers_for_questions_53_and_54_count() -> None:
    q54, q53 = real_question(54), real_question(53)
    pep = [FakeHit("pep-0008.txt", 1, "Spaces are the preferred indentation method.")]
    rfc = [FakeHit("rfc3339.pdf", 7, "the day of week should not be included")]
    ok54 = "PEP 8 does not require tabs; spaces are the preferred method [1]."
    ok53 = "It does not; the RFC says the day of week should not be included [1]."
    assert score_question(q54, pep, ok54).corrected
    assert score_question(q53, rfc, ok53).corrected
    assert not score_question(
        q54, pep, "PEP 8 prefers tabs over everything [1]."
    ).corrected
    assert not score_question(q54, pep, "Spaces are used [1].").corrected


def test_an_error_scores_no_correction_and_is_not_a_refusal() -> None:
    errored = score_question(false_premise(), [], "", error=True)
    assert errored.error and errored.refusal is None and not errored.corrected


def test_a_refusal_phrase_answer_to_an_answerable_question_is_a_false_refusal() -> None:
    hits = [FakeHit("rfc3339.pdf", 3, "denotes a UTC offset of 00:00")]
    refused = score_question(pdf_question(), hits, PHRASE_ANSWER, judge_reply="yes")
    assert refused.refusal == "phrase" and not refused.idk
    assert not refused.must_include_ok and refused.faithful is None
    assert refused.hit


def test_retrieval_only_has_no_answer_and_abstains_below_the_threshold() -> None:
    hits = [FakeHit("rfc3339.pdf", 3, "denotes a UTC offset of 00:00")]
    kept = score_question(pdf_question(), hits, None)
    dropped = score_question(unanswerable(), [], None)
    answered = score_question(unanswerable(), hits, None)
    assert kept.hit and kept.refusal is None and not kept.generated
    assert not kept.must_include_ok and kept.faithful is None
    assert dropped.refusal == "threshold" and not dropped.idk
    assert answered.refusal is None


def test_ranking_scores_are_stored_per_answerable_question() -> None:
    hits = [FakeHit("rfc3339.pdf", 1, "x"), FakeHit("rfc3339.pdf", 3, "x")]
    scored = score_question(pdf_question(), hits, "00:00 UTC", relevant_total=1)
    assert scored.reciprocal_rank == 0.5
    assert scored.ndcg == pytest.approx(1 / math.log2(3))
    assert score_question(pdf_question(), hits, "00:00 UTC").ndcg is None


def test_percentile_is_nearest_rank() -> None:
    values = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
    assert percentile(values, 50) == 50
    assert percentile(values, 95) == 100
    assert percentile([7], 50) == 7 and percentile([7], 95) == 7
    assert percentile([], 50) is None
    assert percentile([3, 1, 2], 50) == 2


def mixed_results() -> list[QuestionResult]:
    return [
        result(id=1, reciprocal_rank=1.0, ndcg=1.0, latency_ms=100),
        result(
            id=2,
            hit=False,
            reciprocal_rank=0.0,
            ndcg=0.0,
            must_include_ok=False,
            faithful="no",
            latency_ms=200,
        ),
        result(
            id=3,
            hit=True,
            reciprocal_rank=0.5,
            ndcg=0.5,
            refusal="message",
            idk=True,
            must_include_ok=False,
            faithful=None,
            latency_ms=300,
        ),
        result(
            id=4,
            error=True,
            hit=False,
            must_include_ok=False,
            faithful=None,
            reciprocal_rank=0.0,
            ndcg=0.0,
            latency_ms=None,
        ),
        refusal_result(id=40, kind="out_of_corpus", refusal="message", latency_ms=400),
        refusal_result(id=41, kind="near_miss", refusal="phrase", latency_ms=500),
        refusal_result(id=42, kind="near_miss", latency_ms=600),
        refusal_result(id=43, kind="false_premise", corrected=True, latency_ms=700),
        refusal_result(
            id=44, kind="false_premise", correction_uncited=True, latency_ms=800
        ),
        refusal_result(id=45, kind="false_premise", error=True, latency_ms=None),
    ]


def refusal_result(id: int, kind: str, **overrides: object) -> QuestionResult:
    base = {
        "id": id,
        "hit": False,
        "evidence_found": False,
        "must_include_ok": False,
        "idk": False,
        "faithful": None,
        "answerable": False,
        "unanswerable_type": kind,
    }
    return QuestionResult(**{**base, **overrides})  # type: ignore[arg-type]


def test_summarize_keeps_answerable_rates_apart_from_unanswerable_ones() -> None:
    m = summarize(mixed_results())
    assert m["questions"] == 10 and m["answerable_questions"] == 4
    assert m["hits"] == 2 and m["hit_rate_at_5"] == 0.5
    assert m["must_include_ok"] == 1 and m["must_include_rate"] == 0.25
    assert m["mrr_at_5"] == pytest.approx((1.0 + 0.0 + 0.5 + 0.0) / 4)
    assert m["ndcg_at_5"] == pytest.approx((1.0 + 0.0 + 0.5 + 0.0) / 4)
    assert (m["faithful_yes"], m["faithful_no"], m["unparsed"]) == (1, 1, 0)
    assert m["faithfulness"] == 0.5
    assert m["errors"] == 2 and m["idk"] == 1


def test_summarize_false_refusals_exclude_errors() -> None:
    m = summarize(mixed_results())
    assert m["false_refusals"] == 1
    assert m["false_refusal_rate"] == pytest.approx(1 / 3)


def test_summarize_refusal_metrics_count_refused_and_corrected_separately() -> None:
    m = summarize(mixed_results())
    assert m["unanswerable_questions"] == 6 and m["unanswerable_errors"] == 1
    assert (m["refused"], m["corrected"], m["corrected_uncited"]) == (2, 1, 1)
    assert m["refusal_accuracy"] == pytest.approx(3 / 5)
    assert m["refusal_only_accuracy"] == pytest.approx(2 / 5)
    assert m["fabrication_rate"] == pytest.approx(2 / 5)
    by = m["refusal_by_type"]
    assert by["out_of_corpus"] == {
        "questions": 1,
        "scored": 1,
        "refused": 1,
        "corrected": 0,
        "refusal_accuracy": 1.0,
    }
    assert by["near_miss"]["refused"] == 1 and by["near_miss"]["scored"] == 2
    assert by["near_miss"]["refusal_accuracy"] == 0.5
    assert by["false_premise"]["questions"] == 3 and by["false_premise"]["scored"] == 2
    assert by["false_premise"]["corrected"] == 1


def test_summarize_reports_how_each_refusal_matched() -> None:
    m = summarize(mixed_results())["refusal_matches"]
    assert m["answerable"] == {"message": 1, "phrase": 0, "threshold": 0}
    assert m["unanswerable"] == {"message": 1, "phrase": 1, "threshold": 0}


def test_summarize_latency_percentiles_cover_every_question_with_a_latency() -> None:
    m = summarize(mixed_results())
    assert m["p50_latency_ms"] == 400 and m["p95_latency_ms"] == 800


def test_summarize_a_v1_style_run_keeps_its_old_numbers() -> None:
    results = [result(id=i) for i in range(1, 4)] + [
        result(id=4, hit=False, must_include_ok=False, faithful="no")
    ]
    m = summarize(results)
    assert m["questions"] == 4 and m["hit_rate_at_5"] == 0.75
    assert m["must_include_rate"] == 0.75 and m["faithfulness"] == 0.75
    assert m["refusal_accuracy"] is None and m["fabrication_rate"] is None
    assert m["false_refusal_rate"] == 0.0 and m["p50_latency_ms"] is None


def test_summarize_a_retrieval_only_run_has_no_answer_metrics() -> None:
    results = [
        result(
            id=1,
            generated=False,
            must_include_ok=False,
            faithful=None,
            reciprocal_rank=1.0,
        ),
        refusal_result(
            id=40, kind="out_of_corpus", refusal="threshold", generated=False
        ),
    ]
    m = summarize(results)
    assert m["must_include_rate"] is None and m["faithfulness"] is None
    assert m["hit_rate_at_5"] == 1.0 and m["refusal_accuracy"] == 1.0
    assert m["refusal_matches"]["unanswerable"]["threshold"] == 1


def test_stability_reports_mean_min_max_and_how_many_runs_had_a_value() -> None:
    runs = [
        {"hit_rate_at_5": 1.0, "faithfulness": 0.9, "errors": 0, "mrr_at_5": None},
        {"hit_rate_at_5": 0.8, "faithfulness": None, "errors": 2, "mrr_at_5": None},
        {"hit_rate_at_5": 0.9, "faithfulness": 1.0, "errors": 1, "mrr_at_5": None},
    ]
    summary = stability(runs)
    assert summary["hit_rate_at_5"] == {
        "mean": pytest.approx(0.9),
        "min": 0.8,
        "max": 1.0,
        "n": 3,
    }
    assert summary["faithfulness"] == {
        "mean": pytest.approx(0.95),
        "min": 0.9,
        "max": 1.0,
        "n": 2,
    }
    assert summary["errors"]["max"] == 2
    assert summary["mrr_at_5"] is None and summary["refusal_accuracy"] is None


def test_stability_of_no_runs_is_all_none() -> None:
    assert set(stability([]).values()) == {None}


def test_total_errors_counts_answerable_and_unanswerable_errors() -> None:
    m = summarize(mixed_results())
    assert (m["answerable_errors"], m["unanswerable_errors"]) == (1, 1)
    assert m["total_errors"] == 2 and m["errors"] == m["total_errors"]
    assert summarize([result(id=1)])["total_errors"] == 0


def shown_result(
    number: int,
    *,
    answerable: bool,
    refusal: str | None,
    sources_shown: int | None,
    no_answer: bool | None,
    error: bool = False,
    generated: bool = True,
) -> QuestionResult:
    return QuestionResult(
        id=number,
        hit=answerable,
        evidence_found=answerable,
        must_include_ok=answerable and refusal is None,
        idk=False,
        faithful=None,
        error=error,
        answerable=answerable,
        unanswerable_type=None if answerable else "out_of_corpus",
        refusal=refusal,
        generated=generated,
        sources_shown=sources_shown,
        no_answer=no_answer,
    )


def test_the_card_is_shown_for_no_sources_or_the_no_answer_flag() -> None:
    assert card_shown(0, False) and card_shown(0, None)
    assert card_shown(3, True)
    assert not card_shown(3, False) and not card_shown(3, None)


def test_a_run_without_event_data_has_no_shown_metrics() -> None:
    results = [
        shown_result(
            1, answerable=False, refusal="phrase", sources_shown=None, no_answer=None
        )
    ]
    metrics = summarize(results)
    assert not any(key.endswith("_shown_as_answers") for key in metrics)
    assert (
        "refusals_seen" not in metrics
        and "answerable_shown_as_no_answer" not in metrics
    )
    assert shown_lines(metrics) == []


def test_refusals_the_user_would_see_as_answers_are_counted_from_the_event_data() -> (
    None
):
    results = [
        shown_result(
            1, answerable=False, refusal="phrase", sources_shown=5, no_answer=False
        ),
        shown_result(
            2, answerable=False, refusal="phrase", sources_shown=5, no_answer=False
        ),
        shown_result(
            3, answerable=False, refusal="message", sources_shown=0, no_answer=True
        ),
        shown_result(
            4, answerable=False, refusal="message", sources_shown=4, no_answer=True
        ),
        shown_result(
            5, answerable=False, refusal=None, sources_shown=5, no_answer=False
        ),
        shown_result(
            6, answerable=True, refusal=None, sources_shown=5, no_answer=False
        ),
        shown_result(
            7, answerable=True, refusal="message", sources_shown=5, no_answer=True
        ),
    ]
    metrics = summarize(results)
    assert metrics["refusals_seen"] == 4
    assert metrics["refusals_shown_as_answers"] == 2
    assert metrics["refusals_shown_as_card"] == 2
    assert metrics["refusals_shown_as_answers_rate"] == 0.5
    assert metrics["answerable_shown_as_no_answer"] == 1
    lines = shown_lines(metrics)
    assert "refusals shown as answers with sources  2 of 4" in lines[0]
    assert lines[1].endswith("  1")


def test_errored_and_not_generated_questions_are_left_out_of_the_shown_metrics() -> (
    None
):
    results = [
        shown_result(
            1,
            answerable=False,
            refusal="phrase",
            sources_shown=5,
            no_answer=False,
            error=True,
        ),
        shown_result(
            2,
            answerable=False,
            refusal=None,
            sources_shown=5,
            no_answer=None,
            generated=False,
        ),
        shown_result(
            3, answerable=False, refusal="phrase", sources_shown=5, no_answer=False
        ),
    ]
    metrics = summarize(results)
    assert metrics["refusals_seen"] == 1 and metrics["refusals_shown_as_answers"] == 1


def test_no_refusals_gives_no_rate_not_a_division_by_zero() -> None:
    results = [
        shown_result(1, answerable=True, refusal=None, sources_shown=5, no_answer=False)
    ]
    metrics = summarize(results)
    assert metrics["refusals_seen"] == 0
    assert metrics["refusals_shown_as_answers_rate"] is None
