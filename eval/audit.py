"""Judge calibration: label a sample of answers by hand, then measure the judge against you.

The faithfulness judge is the same model that wrote the answers, so it may favour them.
`export_audit` draws a seeded random sample of judged answers from a saved run and writes a
checklist that hides the judge's verdict, so your labels are not anchored by it.
`score_audit` reads the labels back and reports the judge's agreement with you.

Pure functions: no network, no database, no model calls.

Definitions (a "positive" is an answer you label faithful):
- TPR: of the answers you labelled faithful, the share the judge also called faithful.
- TNR: of the answers you labelled unfaithful, the share the judge also called unfaithful.
The sample is uniform (not stratified by the judge's verdict), so both are unbiased
estimates, but with few unfaithful answers TNR is None or very noisy: read the counts.
"""

from __future__ import annotations

import random
from collections.abc import Mapping
from typing import Any

LABELS = ("faithful", "unfaithful")
JUDGE_VERDICTS = ("yes", "no")

INSTRUCTIONS = (
    'For each item set human_label to "faithful" if every claim in the answer is stated in '
    'the sources, or "unfaithful" if any claim is not. Use only the sources shown.'
)


def judged_answers(run: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Answerable questions whose answer was judged yes or no, in id order."""
    rows = [
        q
        for q in run["questions"]
        if q.get("answerable", True)
        and q.get("faithful") in JUDGE_VERDICTS
        and q.get("answer")
        and q.get("context")
    ]
    return sorted(rows, key=lambda q: q["id"])


def export_audit(
    run: Mapping[str, Any], count: int, seed: int = 1
) -> tuple[dict[str, Any], str]:
    """(audit JSON, Markdown checklist) for `count` randomly chosen judged answers."""
    if count < 1:
        raise ValueError("the sample size must be at least 1")
    candidates = judged_answers(run)
    if count > len(candidates):
        raise ValueError(
            f"the run has only {len(candidates)} judged answers, fewer than {count}"
        )
    sample = sorted(
        random.Random(seed).sample(candidates, count), key=lambda q: q["id"]
    )
    items = [
        {
            "id": q["id"],
            "question": q["q"],
            "context": q["context"],
            "answer": q["answer"],
            "judge_verdict": q["faithful"],
            "human_label": None,
        }
        for q in sample
    ]
    audit = {
        "run_id": run["run_id"],
        "seed": seed,
        "instructions": INSTRUCTIONS,
        "items": items,
    }
    return audit, _markdown(audit)


def _markdown(audit: Mapping[str, Any]) -> str:
    lines = [
        f"# Faithfulness audit of run {audit['run_id']}",
        "",
        INSTRUCTIONS,
        "",
        (
            "Write your labels in the JSON file (`human_label`), not here. The judge's "
            "verdicts are in the JSON too, and are left out of this page on purpose."
        ),
        "",
    ]
    for item in audit["items"]:
        lines += [
            f"## Question {item['id']}: {item['question']}",
            "",
            "**Sources**",
            "",
            "```text",
            item["context"],
            "```",
            "",
            "**Answer**",
            "",
            item["answer"],
            "",
            "- [ ] faithful   - [ ] unfaithful",
            "",
        ]
    return "\n".join(lines)


def _rate(part: int, whole: int) -> float | None:
    return part / whole if whole else None


def score_audit(audit: Mapping[str, Any]) -> dict[str, Any]:
    """Compare the judge with your labels. Unlabelled items are counted and left out."""
    labelled = []
    for item in audit["items"]:
        label = item.get("human_label")
        if label is None:
            continue
        if label not in LABELS:
            raise ValueError(
                f"item {item['id']}: human_label must be one of {', '.join(LABELS)}"
            )
        if item["judge_verdict"] not in JUDGE_VERDICTS:
            raise ValueError(f"item {item['id']}: judge_verdict must be yes or no")
        labelled.append(item)

    def count(label: str, verdict: str) -> int:
        return sum(
            i["human_label"] == label and i["judge_verdict"] == verdict
            for i in labelled
        )

    tp, fn = count("faithful", "yes"), count("faithful", "no")
    tn, fp = count("unfaithful", "no"), count("unfaithful", "yes")
    positives, negatives = tp + fn, tn + fp
    return {
        "items": len(audit["items"]),
        "labelled": len(labelled),
        "unlabelled": len(audit["items"]) - len(labelled),
        "human_faithful": positives,
        "human_unfaithful": negatives,
        "confusion": {
            "judge_yes_human_faithful": tp,
            "judge_no_human_faithful": fn,
            "judge_no_human_unfaithful": tn,
            "judge_yes_human_unfaithful": fp,
        },
        "tpr": _rate(tp, positives),
        "tnr": _rate(tn, negatives),
        "agreement": _rate(tp + tn, len(labelled)),
    }


def format_audit_score(score: Mapping[str, Any]) -> str:
    def rate(value: float | None) -> str:
        return "n/a" if value is None else f"{value:.2f}"

    lines = [
        f"Judge vs your labels: {score['labelled']} of {score['items']} items labelled",
        f"  agreement   {rate(score['agreement'])}",
        f"  TPR         {rate(score['tpr'])}  (of {score['human_faithful']} you labelled faithful)",
        f"  TNR         {rate(score['tnr'])}  (of {score['human_unfaithful']} you labelled unfaithful)",
    ]
    if score["unlabelled"]:
        lines.append(f"  {score['unlabelled']} item(s) have no label and were left out")
    if score["human_unfaithful"] == 0 and score["labelled"]:
        lines.append(
            "  TNR cannot be estimated: none of your labelled answers is unfaithful, "
            "so it is not known whether the judge catches bad answers."
        )
    return "\n".join(lines)
