"""Offline tests for eval/check_gate.py: the golden-file checks and the baseline comparison."""

import hashlib
import json
from pathlib import Path
from typing import Any

import check_gate
import pytest

REAL_GOLDEN = Path(__file__).resolve().parents[1] / "golden.jsonl"

ANSWERABLE = {
    "id": 1,
    "q": "What is the limit?",
    "answerable": True,
    "expected_doc": "pep-0008.txt",
    "expected_page": None,
    "evidence": "Limit all lines to a maximum of 79 characters.",
    "must_include": [["79"]],
}
UNANSWERABLE = {
    "id": 2,
    "q": "What is quantum entanglement?",
    "answerable": False,
    "unanswerable_type": "out_of_corpus",
    "absent_terms": ["quantum"],
}
FALSE_PREMISE = {
    "id": 3,
    "q": "Why does PEP 8 require tabs?",
    "answerable": False,
    "unanswerable_type": "false_premise",
    "absent_terms": [],
    "contradicted_by": {
        "expected_doc": "pep-0008.txt",
        "evidence": "Spaces are the preferred",
    },
    "contradicted_by_terms": [["spaces"]],
}


def golden_file(tmp_path: Path, *questions: dict[str, Any]) -> Path:
    path = tmp_path / "golden.jsonl"
    path.write_text("".join(json.dumps(q) + "\n" for q in questions), encoding="utf-8")
    return path


def problems_for(tmp_path: Path, *questions: dict[str, Any]) -> list[str]:
    return check_gate.check_golden(golden_file(tmp_path, *questions))[0]


def test_the_real_golden_file_is_well_formed() -> None:
    problems, counts = check_gate.check_golden(REAL_GOLDEN)
    assert problems == []
    assert counts == {"questions": 54, "answerable": 36, "unanswerable": 18}


def test_a_small_valid_file_has_no_problems(tmp_path: Path) -> None:
    assert problems_for(tmp_path, ANSWERABLE, UNANSWERABLE, FALSE_PREMISE) == []


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"id": 0}, "id must be a positive whole number"),
        ({"id": True}, "id must be a positive whole number"),
        ({"q": "  "}, "q must be a non-empty string"),
        ({"expected_doc": "other.txt"}, "expected_doc must be one of"),
        ({"expected_page": 3}, "a text document has no page"),
        ({"expected_page": 0}, "expected_page must be null or a page number"),
        ({"evidence": ""}, "evidence must be one non-empty line"),
        ({"evidence": "two\nlines"}, "evidence must be one non-empty line"),
        ({"must_include": []}, "must_include must be a non-empty list"),
        ({"must_include": [[]]}, "must_include every item must be a non-empty list"),
        ({"must_include": [[""]]}, "must_include every alternative must be"),
        ({"answerable": "yes"}, "answerable must be true or false"),
        ({"surprise": 1}, "unknown field"),
    ],
)
def test_bad_answerable_questions_are_reported(
    tmp_path: Path, change: dict[str, Any], message: str
) -> None:
    problems = problems_for(tmp_path, {**ANSWERABLE, **change}, UNANSWERABLE)
    assert any(message in problem for problem in problems), problems


def test_a_pdf_question_needs_a_page(tmp_path: Path) -> None:
    pdf = {**ANSWERABLE, "expected_doc": "rfc3339.pdf", "expected_page": None}
    assert any("needs one" in p for p in problems_for(tmp_path, pdf, UNANSWERABLE))
    pdf["expected_page"] = 8
    assert problems_for(tmp_path, pdf, UNANSWERABLE) == []


def test_an_answerable_question_may_leave_answerable_out(tmp_path: Path) -> None:
    v1 = {k: v for k, v in ANSWERABLE.items() if k != "answerable"}
    assert problems_for(tmp_path, v1, UNANSWERABLE) == []


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"unanswerable_type": "weird"}, "unanswerable_type must be one of"),
        ({"absent_terms": "quantum"}, "absent_terms must be a list"),
        ({"absent_terms": [""]}, "absent_terms must be a list"),
        ({"absent_terms": []}, "needs absent_terms or contradicted_by"),
        ({"contradicted_by_terms": [["x"]]}, "contradicted_by_terms without"),
        ({"expected_doc": "pep-0008.txt"}, "unknown field"),
    ],
)
def test_bad_unanswerable_questions_are_reported(
    tmp_path: Path, change: dict[str, Any], message: str
) -> None:
    problems = problems_for(tmp_path, ANSWERABLE, {**UNANSWERABLE, **change})
    assert any(message in problem for problem in problems), problems


def test_a_false_premise_proof_needs_a_document_evidence_and_terms(
    tmp_path: Path,
) -> None:
    broken = {**FALSE_PREMISE, "contradicted_by": {"expected_doc": "nope.txt"}}
    broken["contradicted_by_terms"] = []
    problems = problems_for(tmp_path, ANSWERABLE, broken)
    assert any("contradicted_by needs expected_doc and evidence" in p for p in problems)
    assert any("contradicted_by_terms must be a non-empty list" in p for p in problems)


def test_duplicate_ids_and_missing_kinds_are_reported(tmp_path: Path) -> None:
    twin = {**UNANSWERABLE, "id": 1}
    assert any(
        "id 1 is used twice" in p for p in problems_for(tmp_path, ANSWERABLE, twin)
    )
    assert any("no unanswerable" in p for p in problems_for(tmp_path, ANSWERABLE))
    assert any("no answerable" in p for p in problems_for(tmp_path, UNANSWERABLE))


def test_bad_lines_and_missing_files_are_reported(tmp_path: Path) -> None:
    path = tmp_path / "golden.jsonl"
    path.write_text('{"id": 1\n[1, 2]\n\n', encoding="utf-8")
    problems, _ = check_gate.check_golden(path)
    assert any("line 1: not valid JSON" in p for p in problems)
    assert any("line 2: not a JSON object" in p for p in problems)
    missing, _ = check_gate.check_golden(tmp_path / "absent.jsonl")
    assert any("cannot read" in p for p in missing)


def metrics(**overrides: Any) -> dict[str, Any]:
    base = {
        "hit_rate_at_5": 0.9,
        "mrr_at_5": 0.8,
        "ndcg_at_5": 0.8,
        "must_include_rate": 0.9,
        "faithfulness": 0.95,
        "refusal_accuracy": 0.8,
        "false_refusal_rate": 0.05,
        "fabrication_rate": 0.2,
        "errors": 0,
        "total_errors": 0,
    }
    return {**base, **overrides}


def run_file(sha: str, **overrides: Any) -> dict[str, Any]:
    metric_overrides = overrides.pop("metrics", {})
    return {
        "complete": True,
        "dataset": {"sha256": sha},
        "metrics": metrics(**metric_overrides),
        **overrides,
    }


def failed(checks: list[check_gate.Check]) -> list[str]:
    return [c.name for c in checks if not c.passed]


def test_the_same_run_never_regresses() -> None:
    run = run_file("x")
    assert failed(check_gate.compare_runs(run, run, 1 / 36, 1 / 18)) == []


def test_one_question_worth_of_drop_is_allowed_and_two_are_not() -> None:
    base = run_file("x")
    one = run_file("x", metrics={"hit_rate_at_5": 0.9 - 1 / 36})
    two = run_file("x", metrics={"hit_rate_at_5": 0.9 - 2 / 36})
    assert failed(check_gate.compare_runs(base, one, 1 / 36, 1 / 18)) == []
    assert failed(check_gate.compare_runs(base, two, 1 / 36, 1 / 18)) == [
        "hit_rate_at_5"
    ]


def test_refusal_metrics_use_their_own_margin() -> None:
    base = run_file("x")
    one = run_file(
        "x",
        metrics={"refusal_accuracy": 0.8 - 1 / 18, "fabrication_rate": 0.2 + 1 / 18},
    )
    two = run_file(
        "x",
        metrics={"refusal_accuracy": 0.8 - 2 / 18, "fabrication_rate": 0.2 + 2 / 18},
    )
    assert failed(check_gate.compare_runs(base, one, 1 / 36, 1 / 18)) == []
    assert failed(check_gate.compare_runs(base, two, 1 / 36, 1 / 18)) == [
        "refusal_accuracy",
        "fabrication_rate",
    ]


def test_false_refusal_may_only_rise_by_one_question() -> None:
    base = run_file("x")
    worse = run_file("x", metrics={"false_refusal_rate": 0.05 + 2 / 36})
    assert failed(check_gate.compare_runs(base, worse, 1 / 36, 1 / 18)) == [
        "false_refusal_rate"
    ]


def test_wide_margins_let_a_bigger_drop_through() -> None:
    base = run_file("x")
    worse = run_file("x", metrics={"hit_rate_at_5": 0.5})
    assert failed(check_gate.compare_runs(base, worse, 0.5, 1 / 18)) == []


def test_a_metric_missing_from_the_candidate_fails_and_from_the_baseline_is_skipped() -> (
    None
):
    base = run_file("x")
    gone = run_file("x", metrics={"mrr_at_5": None})
    assert failed(check_gate.compare_runs(base, gone, 1 / 36, 1 / 18)) == ["mrr_at_5"]
    assert failed(check_gate.compare_runs(gone, gone, 1 / 36, 1 / 18)) == []


def test_errors_are_counted_over_every_pass() -> None:
    run = run_file(
        "x", extra_runs=[{"metrics": {"total_errors": 2}}, {"metrics": {"errors": 1}}]
    )
    assert check_gate.total_errors(run) == 3
    assert check_gate.total_errors({"metrics": {"errors": 4}}) == 4


def test_check_run_flags_incomplete_foreign_and_errored_runs() -> None:
    assert failed(check_gate.check_run("candidate", run_file("abc"), "abc", 0)) == []
    bad = run_file("zzz", complete=False, metrics={"total_errors": 1})
    assert failed(check_gate.check_run("candidate", bad, "abc", 0)) == [
        "candidate is complete",
        "candidate matches golden.jsonl",
        "candidate has at most 0 errored question(s)",
    ]
    one_error = run_file("abc", metrics={"total_errors": 1})
    assert failed(check_gate.check_run("candidate", one_error, "abc", 1)) == []


def test_targets_are_reported_as_pass_or_miss_and_never_fail() -> None:
    lines = check_gate.format_targets(
        metrics(
            hit_rate_at_5=0.9,
            refusal_accuracy=0.5,
            false_refusal_rate=0.2,
            faithfulness=None,
        )
    )
    assert lines == [
        "  TARGET PASS  hit_rate_at_5 >= 0.90: 0.900",
        "  TARGET MISS  refusal_accuracy >= 0.85: 0.500",
        "  TARGET MISS  false_refusal_rate <= 0.10: 0.200",
        "  TARGET n/a   faithfulness >= 0.90: no value",
    ]


class Workspace:
    """A temporary golden file, runs folder and last_run.json for main()."""

    def __init__(self, tmp_path: Path, *questions: dict[str, Any]) -> None:
        self.golden = golden_file(tmp_path, *(questions or (ANSWERABLE, UNANSWERABLE)))
        self.sha = hashlib.sha256(self.golden.read_bytes()).hexdigest()
        self.runs = tmp_path / "runs"
        self.runs.mkdir()
        self.last = tmp_path / "last_run.json"

    def write_baseline(self, **overrides: Any) -> Path:
        path = self.runs / "20261229T000000Z-baseline-v2-vector.json"
        path.write_text(json.dumps(run_file(self.sha, **overrides)), encoding="utf-8")
        return path

    def write_last(self, **overrides: Any) -> None:
        self.last.write_text(
            json.dumps(run_file(self.sha, **overrides)), encoding="utf-8"
        )

    def run(self, *argv: str) -> tuple[int, str]:
        lines: list[str] = []
        code = check_gate.main(
            ["--golden", str(self.golden), *argv],
            runs_dir=self.runs,
            last_run_path=self.last,
            out=lines.append,
        )
        return code, "\n".join(lines)


def test_main_passes_when_the_baseline_is_the_candidate(tmp_path: Path) -> None:
    ws = Workspace(tmp_path)
    ws.write_baseline()
    code, text = ws.run()
    assert code == 0 and "Gate passed" in text
    assert "candidate 20261229T000000Z-baseline-v2-vector.json" in text
    assert "margins   answerable 1.0000, refusal 1.0000, max errors 0" in text
    assert "Targets (information only, never a failure):" in text


def test_main_uses_last_run_json_as_the_candidate_when_it_exists(
    tmp_path: Path,
) -> None:
    ws = Workspace(tmp_path)
    ws.write_baseline()
    ws.write_last(metrics={"hit_rate_at_5": 0.0})
    code, text = ws.run("--answerable-margin", "0.1")
    assert code == 1 and "candidate last_run.json" in text
    assert "FAIL  hit_rate_at_5" in text and "Gate FAILED" in text
    assert ws.run("--answerable-margin", "1")[0] == 0


def test_main_fails_a_baseline_with_errors_unless_allowed(tmp_path: Path) -> None:
    ws = Workspace(tmp_path)
    ws.write_baseline(metrics={"errors": 1, "total_errors": 1})
    code, text = ws.run()
    assert code == 1 and "FAIL  baseline has at most 0 errored question(s)" in text
    assert ws.run("--max-errors", "1")[0] == 0
    assert ws.run("--max-errors", "-1")[0] == 1


def test_main_fails_when_the_golden_file_changed_since_the_baseline(
    tmp_path: Path,
) -> None:
    ws = Workspace(tmp_path)
    ws.write_baseline()
    extra = json.dumps({**UNANSWERABLE, "id": 9}) + "\n"
    ws.golden.write_text(ws.golden.read_text() + extra)
    code, text = ws.run()
    assert code == 1 and "baseline matches golden.jsonl: made from a different" in text


def test_main_stops_early_on_a_broken_golden_file(tmp_path: Path) -> None:
    ws = Workspace(tmp_path)
    ws.write_baseline()
    ws.golden.write_text(json.dumps({**ANSWERABLE, "id": 0}) + "\n")
    code, text = ws.run()
    assert code == 1 and "golden: line 1: id must be a positive whole number" in text
    assert "baseline  " not in text


def test_main_reports_a_missing_or_duplicate_baseline(tmp_path: Path) -> None:
    ws = Workspace(tmp_path)
    code, text = ws.run()
    assert code == 1 and "found 0" in text
    ws.write_baseline()
    (ws.runs / "20270101T000000Z-baseline-v2-vector.json").write_text("{}")
    code, text = ws.run()
    assert code == 1 and "found 2" in text


def test_main_rejects_a_file_that_is_not_a_run(tmp_path: Path) -> None:
    ws = Workspace(tmp_path)
    path = ws.write_baseline()
    path.write_text('{"hello": 1}', encoding="utf-8")
    code, text = ws.run()
    assert code == 1 and "is not a run file" in text
    path.write_text("not json", encoding="utf-8")
    assert ws.run()[0] == 1


def test_the_default_margins_are_one_question_worth(tmp_path: Path) -> None:
    questions = [
        *({**ANSWERABLE, "id": n} for n in range(1, 37)),
        *({**UNANSWERABLE, "id": n} for n in range(37, 55)),
    ]
    ws = Workspace(tmp_path, *questions)
    ws.write_baseline()
    _, text = ws.run()
    assert "margins   answerable 0.0278, refusal 0.0556, max errors 0" in text


def rejudged_run(sha: str = "abc") -> dict[str, Any]:
    import rejudge
    from test_rejudge import make_run

    new = rejudge.build_rejudged_run(
        make_run(),
        {2: ("yes", None, 1)},
        run_id="20261229T100000Z-baseline-v2-vector",
        rejudged_at="2026-12-29T10:00:00Z",
    )
    new["dataset"] = {"sha256": sha}
    new["metrics"]["total_errors"] = 0
    return new


def test_a_rejudged_run_with_full_provenance_and_matching_metrics_is_accepted() -> None:
    import rejudge
    from test_rejudge import make_run

    run = rejudge.build_rejudged_run(
        make_run(),
        {2: ("yes", None, 1)},
        run_id="r",
        rejudged_at="2026-12-29T10:00:00Z",
    )
    run["dataset"] = {"sha256": "abc"}
    checks = check_gate.check_run("baseline", run, "abc", 1)
    assert failed(checks) == []
    names = [c.name for c in checks]
    assert "baseline re-judge provenance is complete" in names
    assert "baseline metrics match its stored questions" in names
    detail = next(c.detail for c in checks if "provenance" in c.name)
    assert "Q2" in detail and "20261228T080000Z-baseline-v2-vector" in detail


@pytest.mark.parametrize(
    "key", ["rejudged_from", "rejudged_question_ids", "rejudged_at"]
)
def test_a_rejudged_run_missing_a_provenance_field_is_rejected(key: str) -> None:
    run = rejudged_run()
    del run[key]
    run["metrics"] = {**run["metrics"]}
    assert "baseline re-judge provenance is complete" in failed(
        check_gate.check_run("baseline", run, "abc", 5)
    )


def test_a_marker_without_any_provenance_field_is_rejected() -> None:
    run = rejudged_run()
    for key in ("rejudged_from", "rejudged_question_ids", "rejudged_at"):
        del run[key]
    assert "baseline re-judge provenance is complete" in failed(
        check_gate.check_run("baseline", run, "abc", 5)
    )


def test_a_rejudged_run_with_a_different_golden_is_rejected() -> None:
    run = rejudged_run(sha="other")
    assert "baseline matches golden.jsonl" in failed(
        check_gate.check_run("baseline", run, "abc", 5)
    )


def test_a_rejudged_run_whose_metrics_were_edited_is_rejected() -> None:
    import rejudge
    from test_rejudge import make_run

    run = rejudge.build_rejudged_run(
        make_run(), {2: ("yes", None, 1)}, run_id="r", rejudged_at="t"
    )
    run["dataset"] = {"sha256": "abc"}
    run["metrics"]["faithfulness"] = 1.0
    run["metrics"]["faithful_yes"] += 5
    assert "baseline metrics match its stored questions" in failed(
        check_gate.check_run("baseline", run, "abc", 5)
    )


def test_a_plain_run_is_not_asked_for_provenance() -> None:
    names = [
        c.name for c in check_gate.check_run("baseline", run_file("abc"), "abc", 0)
    ]
    assert not any("provenance" in n or "stored questions" in n for n in names)
