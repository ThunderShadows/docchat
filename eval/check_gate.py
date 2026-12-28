"""The evaluation gate CI runs on every pull request: no network, no database, no API key.

    python eval/check_gate.py

It checks two things.

1. golden.jsonl is well formed (unique ids, known documents, non-empty must-include and
   proofs, valid unanswerable types).
2. A saved candidate run has not regressed from the committed baseline run. The baseline is
   the one file in eval/runs named *-baseline-v2-vector.json; the candidate is
   eval/last_run.json when it exists, otherwise the baseline itself. Each metric may fall
   by at most one question's worth: 1 / (answerable questions) for answerable-only metrics,
   1 / (unanswerable questions) for the refusal metrics. Both margins are flags. A run with
   more than --max-errors errored questions (default 0) fails, so a baseline with errors
   cannot quietly shrink the denominators. A run made by `run_eval.py --rejudge` is accepted
   only with all three provenance fields (rejudged_from, rejudged_question_ids,
   rejudged_at) that agree with its per-question markers, and with metrics that recompute
   from its stored questions; the golden SHA must match like for any other run.

What it does not do: it cannot re-run the pipeline, so it catches a broken golden file, a
broken scorer or a committed run that got worse. A code regression that has not been
measured and committed is caught by running the evaluation (see the README).

The README targets (hit@5, refusal accuracy, false refusal, faithfulness) are printed as
information, never as pass/fail: a missed target is a finding, not a red build.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rejudge import provenance_problem, rescore
from scoring import UNANSWERABLE_TYPES

EVAL_DIR = Path(__file__).resolve().parent
GOLDEN_PATH = EVAL_DIR / "golden.jsonl"
RUNS_DIR = EVAL_DIR / "runs"
LAST_RUN_PATH = EVAL_DIR / "last_run.json"
BASELINE_LABEL = "baseline-v2-vector"
KNOWN_DOCS = ("pep-0008.txt", "rfc3339.pdf")
EPSILON = 1e-9

HIGHER_ANSWERABLE = (
    "hit_rate_at_5",
    "mrr_at_5",
    "ndcg_at_5",
    "must_include_rate",
    "faithfulness",
)
HIGHER_REFUSAL = ("refusal_accuracy",)
LOWER_ANSWERABLE = ("false_refusal_rate",)
LOWER_REFUSAL = ("fabrication_rate",)

TARGETS: tuple[tuple[str, str, float], ...] = (
    ("hit_rate_at_5", ">=", 0.90),
    ("refusal_accuracy", ">=", 0.85),
    ("false_refusal_rate", "<=", 0.10),
    ("faithfulness", ">=", 0.90),
)

ANSWERABLE_KEYS = {
    "id",
    "q",
    "answerable",
    "expected_doc",
    "expected_page",
    "evidence",
    "must_include",
}
UNANSWERABLE_KEYS = {
    "id",
    "q",
    "answerable",
    "unanswerable_type",
    "absent_terms",
    "contradicted_by",
    "contradicted_by_terms",
}


@dataclass(frozen=True)
class Check:
    name: str
    passed: bool
    detail: str


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _text(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _groups_problem(groups: object) -> str | None:
    if not isinstance(groups, list) or not groups:
        return "must be a non-empty list"
    for group in groups:
        if not isinstance(group, list) or not group:
            return "every item must be a non-empty list of alternatives"
        if not all(_text(alternative) for alternative in group):
            return "every alternative must be a non-empty string"
    return None


def _question_problems(number: int, question: Mapping[str, Any]) -> list[str]:
    problems: list[str] = []
    where = f"line {number}"
    answerable = question.get("answerable", True)
    if not isinstance(answerable, bool):
        return [f"{where}: answerable must be true or false"]
    allowed = ANSWERABLE_KEYS if answerable else UNANSWERABLE_KEYS
    extra = set(question) - allowed
    if extra:
        problems.append(f"{where}: unknown field(s) {sorted(extra)}")
    if not _is_int(question.get("id")) or question["id"] < 1:
        problems.append(f"{where}: id must be a positive whole number")
    if not _text(question.get("q")):
        problems.append(f"{where}: q must be a non-empty string")

    if answerable:
        doc = question.get("expected_doc")
        if doc not in KNOWN_DOCS:
            problems.append(f"{where}: expected_doc must be one of {list(KNOWN_DOCS)}")
        page = question.get("expected_page", "missing")
        if page == "missing" or not (page is None or (_is_int(page) and page >= 1)):
            problems.append(f"{where}: expected_page must be null or a page number")
        elif isinstance(doc, str) and (page is None) != doc.endswith(".txt"):
            problems.append(f"{where}: a text document has no page, a PDF needs one")
        evidence = question.get("evidence")
        if not _text(evidence) or "\n" in evidence:
            problems.append(f"{where}: evidence must be one non-empty line")
        issue = _groups_problem(question.get("must_include"))
        if issue:
            problems.append(f"{where}: must_include {issue}")
        return problems

    if question.get("unanswerable_type") not in UNANSWERABLE_TYPES:
        problems.append(
            f"{where}: unanswerable_type must be one of {list(UNANSWERABLE_TYPES)}"
        )
    absent = question.get("absent_terms", [])
    if not isinstance(absent, list) or not all(_text(term) for term in absent):
        problems.append(f"{where}: absent_terms must be a list of non-empty strings")
        absent = []
    contradicted = question.get("contradicted_by")
    if contradicted is None:
        if not absent:
            problems.append(f"{where}: needs absent_terms or contradicted_by as proof")
        if "contradicted_by_terms" in question:
            problems.append(f"{where}: contradicted_by_terms without contradicted_by")
    else:
        if (
            not isinstance(contradicted, dict)
            or contradicted.get("expected_doc") not in KNOWN_DOCS
            or not _text(contradicted.get("evidence"))
        ):
            problems.append(f"{where}: contradicted_by needs expected_doc and evidence")
        issue = _groups_problem(question.get("contradicted_by_terms"))
        if issue:
            problems.append(f"{where}: contradicted_by_terms {issue}")
    return problems


def check_golden(path: Path) -> tuple[list[str], dict[str, int]]:
    """(problems, counts) for a golden file. No problems means it is well formed."""
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as error:
        return [f"cannot read {path}: {error}"], {}
    problems: list[str] = []
    questions: list[dict[str, Any]] = []
    for number, line in enumerate(raw.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            question = json.loads(line)
        except ValueError as error:
            problems.append(f"line {number}: not valid JSON ({error})")
            continue
        if not isinstance(question, dict):
            problems.append(f"line {number}: not a JSON object")
            continue
        questions.append(question)
        problems += _question_problems(number, question)
    seen: set[Any] = set()
    for question in questions:
        question_id = question.get("id")
        if question_id in seen:
            problems.append(f"id {question_id} is used twice")
        seen.add(question_id)
    answerable = sum(q.get("answerable", True) is True for q in questions)
    counts = {
        "questions": len(questions),
        "answerable": answerable,
        "unanswerable": len(questions) - answerable,
    }
    if not answerable:
        problems.append("there is no answerable question")
    if counts["unanswerable"] == 0:
        problems.append("there is no unanswerable question")
    return problems, counts


def find_baseline(runs_dir: Path) -> Path:
    """The single committed baseline run, or an error saying what is wrong."""
    found = sorted(runs_dir.glob(f"*-{BASELINE_LABEL}.json"))
    if len(found) != 1:
        raise ValueError(
            f"expected exactly one *-{BASELINE_LABEL}.json in {runs_dir}, "
            f"found {len(found)}"
        )
    return found[0]


def load_run(path: Path) -> dict[str, Any]:
    try:
        run = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError(f"cannot read run file {path}: {error}") from error
    has_metrics = isinstance(run, dict) and isinstance(run.get("metrics"), dict)
    if not has_metrics:
        raise ValueError(f"{path.name} is not a run file (no metrics)")
    return run


def total_errors(run: Mapping[str, Any]) -> int:
    """Errored questions over every pass of the run (the first and any extra runs)."""
    blocks = [run["metrics"], *(e["metrics"] for e in run.get("extra_runs", []))]
    return sum(m.get("total_errors", m.get("errors", 0)) for m in blocks)


def check_run(
    label: str, run: Mapping[str, Any], golden_sha256: str, max_errors: int
) -> list[Check]:
    """Checks that apply to a single run file."""
    sha = run.get("dataset", {}).get("sha256")
    errors = total_errors(run)
    same = sha == golden_sha256
    return [
        *_provenance_checks(label, run),
        *_base_checks(label, run, same, errors, max_errors),
    ]


def _provenance_checks(label: str, run: Mapping[str, Any]) -> list[Check]:
    """A re-judged run is accepted only with complete provenance fields and metrics that
    recompute from its stored questions. A plain run has nothing to check here."""
    problem = provenance_problem(run)
    marked = any(q.get("rejudged") for q in run.get("questions", []))
    if problem is None and not marked and "rejudged_from" not in run:
        return []
    if problem is not None:
        return [Check(f"{label} re-judge provenance is complete", False, problem)]
    try:
        consistent = rescore(run) == run.get("metrics")
    except (KeyError, TypeError, ValueError):
        consistent = False
    ids = ", ".join(f"Q{i}" for i in run["rejudged_question_ids"])
    return [
        Check(
            f"{label} re-judge provenance is complete",
            True,
            f"re-judged {ids} from {run['rejudged_from']} at {run['rejudged_at']}",
        ),
        Check(
            f"{label} metrics match its stored questions",
            consistent,
            "recomputed from the stored questions and equal"
            if consistent
            else "the stored metrics differ from the stored questions",
        ),
    ]


def _base_checks(
    label: str, run: Mapping[str, Any], same: bool, errors: int, max_errors: int
) -> list[Check]:
    return [
        Check(
            f"{label} is complete",
            run.get("complete") is True,
            "finished all questions",
        ),
        Check(
            f"{label} matches golden.jsonl",
            same,
            "same question file"
            if same
            else "made from a different golden.jsonl: run the evaluation again",
        ),
        Check(
            f"{label} has at most {max_errors} errored question(s)",
            errors <= max_errors,
            f"{errors} errored question(s)",
        ),
    ]


def _compare(
    keys: Sequence[str],
    baseline: Mapping[str, Any],
    candidate: Mapping[str, Any],
    margin: float,
    higher_is_better: bool,
) -> list[Check]:
    checks = []
    for key in keys:
        before, after = baseline.get(key), candidate.get(key)
        if before is None:
            checks.append(Check(key, True, "not in the baseline, skipped"))
            continue
        if after is None:
            checks.append(
                Check(key, False, f"baseline {before:.3f}, missing in candidate")
            )
            continue
        if higher_is_better:
            limit = before - margin
            passed = after >= limit - EPSILON
            rule = f"at least {limit:.3f}"
        else:
            limit = before + margin
            passed = after <= limit + EPSILON
            rule = f"at most {limit:.3f}"
        checks.append(
            Check(
                key,
                passed,
                f"baseline {before:.3f}, candidate {after:.3f}, need {rule}",
            )
        )
    return checks


def compare_runs(
    baseline: Mapping[str, Any],
    candidate: Mapping[str, Any],
    answerable_margin: float,
    refusal_margin: float,
) -> list[Check]:
    """No regression from the baseline, within one question's worth per metric."""
    b, c = baseline["metrics"], candidate["metrics"]
    return [
        *_compare(HIGHER_ANSWERABLE, b, c, answerable_margin, True),
        *_compare(HIGHER_REFUSAL, b, c, refusal_margin, True),
        *_compare(LOWER_ANSWERABLE, b, c, answerable_margin, False),
        *_compare(LOWER_REFUSAL, b, c, refusal_margin, False),
    ]


def format_targets(metrics: Mapping[str, Any]) -> list[str]:
    """The README targets as pass/miss findings. Information only."""
    lines = []
    for key, operator, target in TARGETS:
        value = metrics.get(key)
        if value is None:
            lines.append(f"  TARGET n/a   {key} {operator} {target:.2f}: no value")
            continue
        if operator == ">=":
            met = value >= target - EPSILON
        else:
            met = value <= target + EPSILON
        verdict = "PASS" if met else "MISS"
        lines.append(f"  TARGET {verdict}  {key} {operator} {target:.2f}: {value:.3f}")
    return lines


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Check golden.jsonl and compare the saved run with the baseline."
    )
    parser.add_argument("--golden", type=Path, default=GOLDEN_PATH)
    parser.add_argument(
        "--baseline",
        type=Path,
        default=None,
        help=f"default: eval/runs/*-{BASELINE_LABEL}.json",
    )
    parser.add_argument(
        "--candidate", type=Path, default=None, help="default: eval/last_run.json"
    )
    parser.add_argument(
        "--answerable-margin",
        type=float,
        default=None,
        help="allowed drop for answerable-only metrics (default: 1 / answerable questions)",
    )
    parser.add_argument(
        "--refusal-margin",
        type=float,
        default=None,
        help="allowed drop for refusal metrics (default: 1 / unanswerable questions)",
    )
    parser.add_argument(
        "--max-errors",
        type=int,
        default=0,
        help="most errored questions a run may have, over all its passes (default 0)",
    )
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    runs_dir: Path = RUNS_DIR,
    last_run_path: Path = LAST_RUN_PATH,
    out: Callable[[str], None] = print,
) -> int:
    """Exit codes: 0 every check passed, 1 a check failed or a file could not be used."""
    args = build_parser().parse_args(argv)
    if args.max_errors < 0:
        out("--max-errors cannot be negative")
        return 1
    checks: list[Check] = []

    problems, counts = check_golden(args.golden)
    if problems:
        detail = f"{len(problems)} problem(s)"
    else:
        detail = (
            f"{counts['questions']} questions ({counts['answerable']} answerable, "
            f"{counts['unanswerable']} unanswerable)"
        )
    checks.append(Check("golden.jsonl is well formed", not problems, detail))
    for problem in problems:
        out(f"  golden: {problem}")

    candidate_metrics: Mapping[str, Any] | None = None
    if not problems:
        golden_sha = hashlib.sha256(args.golden.read_bytes()).hexdigest()
        answerable_margin = args.answerable_margin
        if answerable_margin is None:
            answerable_margin = 1 / counts["answerable"]
        refusal_margin = args.refusal_margin
        if refusal_margin is None:
            refusal_margin = 1 / counts["unanswerable"]
        try:
            baseline_path = args.baseline or find_baseline(runs_dir)
            baseline = load_run(baseline_path)
            candidate_path = args.candidate or (
                last_run_path if last_run_path.exists() else baseline_path
            )
            candidate = load_run(candidate_path)
        except ValueError as error:
            checks.append(Check("run files can be read", False, str(error)))
        else:
            out(f"  baseline  {baseline_path.name}")
            out(f"  candidate {candidate_path.name}")
            out(
                f"  margins   answerable {answerable_margin:.4f}, "
                f"refusal {refusal_margin:.4f}, max errors {args.max_errors}"
            )
            checks += check_run("baseline", baseline, golden_sha, args.max_errors)
            checks += check_run("candidate", candidate, golden_sha, args.max_errors)
            checks += compare_runs(
                baseline, candidate, answerable_margin, refusal_margin
            )
            candidate_metrics = candidate["metrics"]

    for check in checks:
        out(f"{'PASS' if check.passed else 'FAIL'}  {check.name}: {check.detail}")
    if candidate_metrics is not None:
        out("Targets (information only, never a failure):")
        for line in format_targets(candidate_metrics):
            out(line)
    failed = [c for c in checks if not c.passed]
    out(
        f"Gate {'FAILED' if failed else 'passed'}: "
        f"{len(checks) - len(failed)} of {len(checks)} checks passed"
    )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
