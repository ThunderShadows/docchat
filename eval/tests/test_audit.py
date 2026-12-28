"""Offline tests for eval/audit.py: the judge-calibration helper."""

import pytest
from audit import (
    export_audit,
    format_audit_score,
    judged_answers,
    score_audit,
)


def question(number: int, verdict: str | None, **overrides: object) -> dict:
    base = {
        "id": number,
        "q": f"Question {number}?",
        "answerable": True,
        "answer": f"Answer {number} [1].",
        "context": f"[1] (doc p.1) source text {number}",
        "faithful": verdict,
    }
    return {**base, **overrides}


def run_file() -> dict:
    return {
        "run_id": "20261229T000000Z-test",
        "questions": [
            question(3, "yes"),
            question(1, "no"),
            question(2, "unparsed"),
            question(4, None),
            question(5, "yes", answerable=False),
            question(6, "yes", answer=""),
            question(7, "yes", context=None),
            question(8, "yes"),
        ],
    }


def test_only_answerable_questions_judged_yes_or_no_are_candidates() -> None:
    assert [q["id"] for q in judged_answers(run_file())] == [1, 3, 8]


def test_export_is_seeded_sorted_and_hides_nothing_needed_to_label() -> None:
    audit, checklist = export_audit(run_file(), 2, seed=7)
    again, _ = export_audit(run_file(), 2, seed=7)
    assert audit == again
    ids = [item["id"] for item in audit["items"]]
    assert ids == sorted(ids) and len(set(ids)) == 2
    assert audit["run_id"] == "20261229T000000Z-test" and audit["seed"] == 7
    item = audit["items"][0]
    assert set(item) == {
        "id", "question", "context", "answer", "judge_verdict", "human_label",
    }  # fmt: skip
    assert item["human_label"] is None
    assert "source text" in checklist and "Answer " in checklist


def test_the_checklist_does_not_show_the_judge_verdict() -> None:
    _, checklist = export_audit(run_file(), 3)
    assert "judge_verdict" not in checklist
    assert "yes" not in checklist.lower().replace("yesterday", "")
    assert "- [ ] faithful   - [ ] unfaithful" in checklist


def test_different_seeds_can_pick_different_items() -> None:
    picks = {
        tuple(i["id"] for i in export_audit(run_file(), 1, seed=s)[0]["items"])
        for s in range(20)
    }
    assert len(picks) > 1


def test_export_refuses_a_bad_sample_size() -> None:
    with pytest.raises(ValueError, match="at least 1"):
        export_audit(run_file(), 0)
    with pytest.raises(ValueError, match="only 3 judged answers"):
        export_audit(run_file(), 4)


def labelled(*pairs: tuple[str, str | None]) -> dict:
    return {
        "items": [
            {"id": n, "judge_verdict": verdict, "human_label": label}
            for n, (verdict, label) in enumerate(pairs, start=1)
        ]
    }


def test_score_counts_the_confusion_matrix_and_rates() -> None:
    score = score_audit(
        labelled(
            ("yes", "faithful"),
            ("yes", "faithful"),
            ("no", "faithful"),
            ("no", "unfaithful"),
            ("yes", "unfaithful"),
            ("yes", None),
        )
    )
    assert score["confusion"] == {
        "judge_yes_human_faithful": 2,
        "judge_no_human_faithful": 1,
        "judge_no_human_unfaithful": 1,
        "judge_yes_human_unfaithful": 1,
    }
    assert score["tpr"] == pytest.approx(2 / 3) and score["tnr"] == 0.5
    assert score["agreement"] == pytest.approx(3 / 5)
    assert (score["items"], score["labelled"], score["unlabelled"]) == (6, 5, 1)


def test_tnr_is_none_when_no_answer_is_labelled_unfaithful() -> None:
    score = score_audit(labelled(("yes", "faithful"), ("yes", "faithful")))
    assert score["tpr"] == 1.0 and score["tnr"] is None
    assert "TNR cannot be estimated" in format_audit_score(score)


def test_nothing_labelled_gives_no_rates() -> None:
    score = score_audit(labelled(("yes", None)))
    assert score["tpr"] is None and score["tnr"] is None and score["agreement"] is None
    assert "TNR cannot be estimated" not in format_audit_score(score)


def test_an_unknown_label_is_refused() -> None:
    with pytest.raises(ValueError, match="human_label must be one of"):
        score_audit(labelled(("yes", "good")))
    with pytest.raises(ValueError, match="judge_verdict"):
        score_audit(labelled(("maybe", "faithful")))
