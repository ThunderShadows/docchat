"""Score a saved run again under a chosen refusal rule, offline: no network, no database.

    python eval/rescore.py eval/runs/<run file> --rule strict
    python eval/rescore.py eval/runs/<run file> --rule widened

The run file stores every answer, so the unanswerable questions can be scored again without
asking the model anything. `widened` is the rule the evaluation uses now (the fixed message,
or a sentence of the form "could not find ... in the (provided) documents"). `strict` is the
first rule: the fixed message, or the exact words "could not find it in the documents".
Answerable questions keep their stored results, so only the refusal numbers can move.

The question file is read from eval/golden.jsonl. If its hash differs from the one the run
was made with, a warning says so: the run is then scored against questions it was not asked.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import re
import sys
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import _backend_path  # noqa: F401  (side effect: backend/ on sys.path)
import scoring
from rejudge import result_from_record
from scoring import QuestionResult, score_question, shown_lines, summarize

GOLDEN_PATH = Path(__file__).resolve().parent / "golden.jsonl"
STRICT_PATTERN = re.compile(r"could not find it in the documents", re.IGNORECASE)
RULES = ("strict", "widened")


def load_golden(path: Path) -> dict[int, dict[str, Any]]:
    questions = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            question = json.loads(line)
            questions[question["id"]] = question
    return questions


@contextmanager
def refusal_rule(rule: str) -> Iterator[None]:
    """Use the named refusal pattern inside the block, and put the real one back after."""
    if rule not in RULES:
        raise ValueError(f"unknown rule {rule!r}: choose one of {', '.join(RULES)}")
    original = scoring.REFUSAL_PATTERN
    if rule == "strict":
        scoring.REFUSAL_PATTERN = STRICT_PATTERN
    try:
        yield
    finally:
        scoring.REFUSAL_PATTERN = original


def _rescored(record: Mapping[str, Any], question: Mapping[str, Any]) -> QuestionResult:
    kept = [
        SimpleNamespace(
            filename=hit["document"],
            page=hit["page"],
            text=hit["snippet"],
            score=hit["score"],
        )
        for hit in record.get("retrieved", [])
        if hit.get("kept")
    ]
    return score_question(
        question,
        kept,
        record.get("answer"),
        error=bool(record.get("error")),
        latency_ms=record.get("latency_ms"),
        sources_shown=record.get("sources_shown"),
        no_answer=record.get("no_answer"),
    )


def _with_view(result: QuestionResult, record: Mapping[str, Any]) -> QuestionResult:
    """Fill in what the user saw when the run did not record it: the number of sources the
    app sent (the kept ones) and no `no_answer` flag, because the app that made the run did
    not send one. The stored values win when the run has them."""
    kept = sum(1 for hit in record.get("retrieved", []) if hit.get("kept"))
    return dataclasses.replace(
        result,
        sources_shown=result.sources_shown
        if result.sources_shown is not None
        else kept,
        no_answer=result.no_answer if result.no_answer is not None else False,
    )


def rescore_run(
    run: Mapping[str, Any],
    golden: Mapping[int, Mapping[str, Any]],
    rule: str,
    view: bool = False,
) -> dict[str, Any]:
    """The run's metrics with the unanswerable questions scored again under `rule`.

    With `view`, the "shown as" metrics are added even for a run made before they were
    recorded, using what the app of that time would have shown the user."""
    results = []
    with refusal_rule(rule):
        for record in run["questions"]:
            question = golden[record["id"]]
            if question.get("answerable", True):
                result = result_from_record(record)
            else:
                result = _rescored(record, question)
            results.append(_with_view(result, record) if view else result)
    return summarize(results)


def format_rescore(
    run: Mapping[str, Any],
    metrics: Mapping[str, Any],
    rule: str,
    golden_matches: bool,
) -> str:
    lines = [
        f"Run {run['run_id']} scored again with the {rule} refusal rule (nothing was called)",
    ]
    if not golden_matches:
        lines.append(
            "  WARNING: golden.jsonl is not the file this run was made with, so the "
            "unanswerable questions are scored against questions the run was not asked."
        )
    scored = sum(row["scored"] for row in metrics["refusal_by_type"].values())
    lines += [
        (
            f"  refusal accuracy   {metrics['refusal_accuracy']:.3f}  "
            f"(refused {metrics['refused']} + corrected {metrics['corrected']} "
            f"of {scored} scored)"
        ),
        f"  refusals only      {metrics['refusal_only_accuracy']:.3f}",
        f"  fabrication rate   {metrics['fabrication_rate']:.3f}",
    ]
    for name, row in metrics["refusal_by_type"].items():
        lines.append(
            f"    {name:14} refused {row['refused']}, corrected {row['corrected']} "
            f"of {row['scored']}"
        )
    found = metrics["refusal_matches"]["unanswerable"]
    lines.append(
        "  matched by message/phrase/threshold: "
        f"{found['message']}/{found['phrase']}/{found['threshold']}"
    )
    lines += shown_lines(metrics)
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("run_file", type=Path)
    parser.add_argument("--rule", choices=RULES, required=True)
    parser.add_argument("--golden", type=Path, default=GOLDEN_PATH)
    parser.add_argument(
        "--shown",
        action="store_true",
        help="also count refusals the user would have seen as answers with sources",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        run = json.loads(args.run_file.read_text(encoding="utf-8"))
        golden = load_golden(args.golden)
        if run["settings"].get("mode") != "full":
            raise ValueError("only a full run has answers to score again")
        metrics = rescore_run(run, golden, args.rule, view=args.shown)
    except (OSError, ValueError, KeyError) as error:
        print(f"Cannot rescore: {error}", file=sys.stderr)
        return 1
    digest = hashlib.sha256(args.golden.read_bytes()).hexdigest()
    same = digest == run.get("dataset", {}).get("sha256")
    print(format_rescore(run, metrics, args.rule, same))
    return 0


if __name__ == "__main__":
    sys.exit(main())
