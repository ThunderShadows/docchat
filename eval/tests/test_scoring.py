"""Offline tests for eval/scoring.py (ADR 0024): every definition of the evaluation."""

import json
from dataclasses import dataclass
from pathlib import Path

import pytest
from scoring import (
    QuestionResult,
    is_hit,
    is_no_answer,
    must_include_ok,
    normalize,
    parse_judge_reply,
    score_question,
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


# --- normalize and must_include ---------------------------------------------------


def test_normalize_lowercases_and_collapses_whitespace() -> None:
    assert normalize("  The  UTC\n offset\t00:00 ") == "the utc offset 00:00"


def test_must_include_all_items_are_required() -> None:
    items = [["00:00"], ["utc"]]
    assert must_include_ok("A UTC offset of 00:00", items)
    assert not must_include_ok("A UTC offset", items)  # first item missing
    assert not must_include_ok("an offset of 00:00", items)  # second item missing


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
    # "separat" is deliberately a stem (separates, separated, separator)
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


# --- "I don't know" ----------------------------------------------------------------


def test_idk_is_exactly_the_apps_fixed_message() -> None:
    assert is_no_answer(NO_ANSWER_MESSAGE)
    assert is_no_answer(f"  {NO_ANSWER_MESSAGE}\n")


def test_a_model_written_refusal_is_not_idk() -> None:
    assert not is_no_answer("I don't know.")
    assert not is_no_answer("The documents do not say.")
    assert not is_no_answer(NO_ANSWER_MESSAGE + " Please try another question.")
    assert not is_no_answer("Sorry. " + NO_ANSWER_MESSAGE)
    assert not is_no_answer("")


# --- judge reply -------------------------------------------------------------------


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


# --- hit@5 -------------------------------------------------------------------------


def test_pdf_hit_needs_the_right_document_and_page() -> None:
    q = pdf_question(page=3)
    assert is_hit([FakeHit("rfc3339.pdf", 3, "unrelated text")], q)[0]
    assert not is_hit([FakeHit("rfc3339.pdf", 4, "unrelated text")], q)[0]  # wrong page
    assert not is_hit([FakeHit("pep-0008.txt", 3, "unrelated text")], q)[
        0
    ]  # wrong document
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
    assert is_hit([other_chunk], q) == (False, False)  # right document, wrong chunk
    wrong_doc = FakeHit("rfc3339.pdf", 1, good.text)
    assert is_hit([wrong_doc], q) == (False, False)


def test_evidence_found_ignores_the_page_for_pdfs() -> None:
    # right document, wrong page, evidence phrase present: a miss, but the page-independent
    # diagnostic is true
    wrong_page = FakeHit("rfc3339.pdf", 9, "a UTC offset ... denotes a UTC offset")
    assert is_hit([wrong_page], pdf_question(page=3)) == (False, True)


def test_evidence_is_matched_exactly_not_case_folded() -> None:
    chunk = FakeHit("pep-0008.txt", 1, "limit all lines to a maximum of 79 characters.")
    assert is_hit([chunk], text_question()) == (False, False)


def test_only_the_first_five_chunks_count() -> None:
    q = pdf_question(page=3)
    filler = [FakeHit("rfc3339.pdf", 1, "x") for _ in range(5)]
    right = FakeHit("rfc3339.pdf", 3, "y")
    assert not is_hit(filler + [right], q)[0]  # the right chunk is 6th
    assert is_hit(filler[:4] + [right], q)[0]  # 5th
    assert is_hit(filler + [right], q, k=6)[0]


def test_a_chunk_filtered_out_by_the_minimum_score_is_simply_a_miss() -> None:
    # the app drops weak hits before the eval sees them: no chunks, no hit
    assert is_hit([], pdf_question()) == (False, False)
    assert is_hit([], text_question()) == (False, False)


# --- one question ------------------------------------------------------------------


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
    )


def test_an_idk_answer_is_a_must_include_miss_and_is_not_judged() -> None:
    hits = [FakeHit("rfc3339.pdf", 3, "Z denotes a UTC offset of 00:00")]
    scored = score_question(pdf_question(), hits, NO_ANSWER_MESSAGE, "yes")
    assert scored.idk
    assert not scored.must_include_ok
    assert scored.faithful is None  # even though a judge reply was given
    assert scored.hit  # retrieval is scored on its own


def test_an_idk_answer_fails_must_include_even_if_the_items_are_in_the_message() -> (
    None
):
    q = {
        **text_question(),
        "must_include": [["know"], ["documents"]],
    }  # both in the message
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


# --- the run summary ---------------------------------------------------------------


def test_summarize_rates_and_counts() -> None:
    results = [
        result(id=1),  # hit, ok, yes
        result(id=2, hit=False, faithful="no"),
        result(id=3, must_include_ok=False, faithful="yes"),
        result(id=4, idk=True, hit=True, must_include_ok=False, faithful=None),
    ]
    m = summarize(results)
    assert m["questions"] == 4
    assert m["hits"] == 3 and m["hit_rate_at_5"] == 3 / 4
    assert m["must_include_ok"] == 2 and m["must_include_rate"] == 2 / 4
    assert (m["faithful_yes"], m["faithful_no"]) == (2, 1)
    assert m["faithfulness"] == 2 / 3  # idk excluded from the denominator
    assert m["idk"] == 1 and m["unparsed"] == 0 and m["errors"] == 0


def test_unparsed_is_counted_but_not_in_the_faithfulness_rate() -> None:
    m = summarize([result(faithful="yes"), result(id=2, faithful="unparsed")])
    assert m["unparsed"] == 1
    assert m["faithfulness"] == 1.0  # 1 / (1 + 0), not 1 / 2


def test_idk_rows_never_enter_the_faithfulness_rate_even_if_marked() -> None:
    m = summarize([result(faithful="yes"), result(id=2, idk=True, faithful="no")])
    assert (m["faithful_yes"], m["faithful_no"]) == (1, 0)
    assert m["faithfulness"] == 1.0
    assert m["idk"] == 1


def test_zero_judged_answers_gives_none_not_zero() -> None:
    m = summarize([result(idk=True, faithful=None), result(id=2, faithful="unparsed")])
    assert m["faithfulness"] is None
    assert m["hit_rate_at_5"] == 1.0  # still over all questions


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


# --- the golden file against these rules -------------------------------------------


def golden() -> list[dict]:
    return [
        json.loads(line) for line in GOLDEN.read_text(encoding="utf-8").splitlines()
    ]


def test_golden_file_matches_what_scoring_expects() -> None:
    rows = golden()
    assert [r["id"] for r in rows] == list(range(1, 21))
    assert sum(r["expected_doc"] == "pep-0008.txt" for r in rows) == 10
    assert sum(r["expected_doc"] == "rfc3339.pdf" for r in rows) == 10
    for r in rows:
        assert set(r) == {
            "id",
            "q",
            "expected_doc",
            "expected_page",
            "evidence",
            "must_include",
        }
        assert (r["expected_page"] is None) == (r["expected_doc"] == "pep-0008.txt")
        assert "\n" not in r["evidence"]
        assert 1 <= len(r["must_include"]) <= 3
        for item in r["must_include"]:
            assert item and all(
                a and a == a.lower() for a in item
            )  # normalize() lowercases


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
