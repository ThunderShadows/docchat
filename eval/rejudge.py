"""Re-judge only the questions whose judge step errored (pure logic, no network).

A judge call can time out or fail while the answer it was judging is fine. `run_eval.py
--rejudge RUN_FILE` asks the judge again for those questions only, reusing the stored answer
and the stored sources word for word, and writes a new run file. The original is never
edited. The new file records where it came from (`rejudged_from`), which questions were
re-judged (`rejudged_question_ids`) and when (`rejudged_at`), and every metric is computed
again from the stored per-question records.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from scoring import QuestionResult, parse_judge_reply, summarize

PROVENANCE_KEYS = ("rejudged_from", "rejudged_question_ids", "rejudged_at")

Reply = tuple[str | None, str | None, int]


class RejudgeError(Exception):
    """The run file cannot be re-judged. The message says why."""


def judge_error_ids(run: Mapping[str, Any]) -> list[int]:
    """Ids of answerable questions whose judge step errored and whose answer and sources
    were stored, so the judge can be asked again about exactly what it was asked before."""
    ids = []
    for question in run["questions"]:
        error = question.get("error")
        if (
            question.get("answerable", True)
            and isinstance(error, str)
            and error.startswith("judge:")
            and question.get("answer")
            and question.get("context")
        ):
            ids.append(question["id"])
    return ids


def check_rejudgeable(run: Mapping[str, Any]) -> list[int]:
    """The ids to re-judge, or RejudgeError if this run file cannot be re-judged."""
    settings = run.get("settings", {})
    if settings.get("mode") != "full":
        raise RejudgeError("only a full run has judge verdicts to redo")
    if run.get("complete") is not True:
        raise RejudgeError("the run is not complete: finish or repeat it first")
    if run.get("extra_runs") or settings.get("runs", 1) != 1:
        raise RejudgeError("a run with several passes cannot be re-judged")
    ids = judge_error_ids(run)
    if not ids:
        raise RejudgeError("no question has a judge error, so there is nothing to redo")
    return ids


def other_errors(run: Mapping[str, Any], ids: Sequence[int]) -> list[int]:
    """Errored questions that re-judging cannot fix (an answer or retrieval error)."""
    return [q["id"] for q in run["questions"] if q.get("error") and q["id"] not in ids]


def result_from_record(record: Mapping[str, Any]) -> QuestionResult:
    """The scored result of one question, rebuilt from what the run file stored."""
    return QuestionResult(
        id=record["id"],
        hit=bool(record.get("hit", False)),
        evidence_found=bool(record.get("evidence_found", False)),
        must_include_ok=bool(record.get("must_include_ok", False)),
        idk=bool(record.get("idk", False)),
        faithful=record.get("faithful"),
        error=bool(record.get("error")),
        answerable=bool(record.get("answerable", True)),
        unanswerable_type=record.get("unanswerable_type"),
        refusal=record.get("refusal"),
        corrected=bool(record.get("corrected", False)),
        correction_uncited=bool(record.get("correction_uncited", False)),
        generated=record.get("answer") is not None,
        reciprocal_rank=record.get("reciprocal_rank"),
        ndcg=record.get("ndcg"),
        latency_ms=record.get("latency_ms"),
        sources_shown=record.get("sources_shown"),
        no_answer=record.get("no_answer"),
    )


def rescore(run: Mapping[str, Any]) -> dict[str, Any]:
    """The metrics block computed again from the stored question records."""
    return summarize([result_from_record(q) for q in run["questions"]])


def build_rejudged_run(
    run: Mapping[str, Any],
    replies: Mapping[int, Reply],
    *,
    run_id: str,
    rejudged_at: str,
) -> dict[str, Any]:
    """A new run dict: the original with the re-judged questions updated, the metrics
    computed again, and the provenance fields added. `replies` maps a question id to
    (raw judge reply or None, error text or None, tries)."""
    ids = sorted(replies)
    allowed = judge_error_ids(run)
    unknown = [i for i in ids if i not in allowed]
    if unknown:
        raise RejudgeError(f"question(s) {unknown} did not have a judge error")
    new = copy.deepcopy(dict(run))
    for record in new["questions"]:
        if record["id"] not in replies:
            continue
        raw, error, tries = replies[record["id"]]
        record["judge_raw"] = raw
        record["faithful"] = parse_judge_reply(raw) if raw is not None else None
        record["error"] = error
        record["attempts"] = {**record.get("attempts", {}), "judge": tries}
        record["rejudged"] = True
    new["metrics"] = rescore(new)
    new["calls"] = {**new.get("calls", {}), "rejudge": len(ids)}
    new["run_id"] = run_id
    new["rejudged_from"] = run["run_id"]
    new["rejudged_question_ids"] = ids
    new["rejudged_at"] = rejudged_at
    return new


def provenance_problem(run: Mapping[str, Any]) -> str | None:
    """None if the run file is a plain run or a properly documented re-judged one; otherwise
    what is wrong. A file that shows signs of a re-judge must carry all three provenance
    fields, and they must agree with the per-question markers."""
    marked = sorted(q["id"] for q in run.get("questions", []) if q.get("rejudged"))
    present = [key for key in PROVENANCE_KEYS if key in run]
    if not marked and not present:
        return None
    missing = [key for key in PROVENANCE_KEYS if key not in run]
    if missing:
        return f"re-judged run without {', '.join(missing)}"
    source, ids, when = (run[key] for key in PROVENANCE_KEYS)
    if not isinstance(source, str) or not source.strip():
        return "rejudged_from must name the original run"
    if not isinstance(when, str) or not when.strip():
        return "rejudged_at must be a timestamp"
    if (
        not isinstance(ids, list)
        or not ids
        or not all(isinstance(i, int) and not isinstance(i, bool) for i in ids)
    ):
        return "rejudged_question_ids must be a non-empty list of question ids"
    if sorted(ids) != marked:
        return f"rejudged_question_ids {sorted(ids)} do not match the marked questions {marked}"
    return None


def format_rejudge_plan(
    run: Mapping[str, Any],
    ids: Sequence[int],
    *,
    judge_model: str,
    network_timeout: float,
    tries: int,
    step_limit: float,
    others: Sequence[int],
    source_name: str,
    calls_cap: int,
) -> str:
    """The plan printed before any call is made."""
    names = ", ".join(f"Q{i}" for i in ids)
    lines = [
        f"Re-judge of run {run['run_id']}  (nothing has been called yet)",
        "",
        f"  file            {source_name}",
        f"  judge model     {judge_model}  (temperature 0, same prompt as the run)",
        (
            f"  questions       {names}  ({len(ids)} with a judge error; their stored "
            "answer and sources are reused as they are)"
        ),
        "",
        "  API calls",
        (
            f"    judge verdicts   at most {len(ids)} (one per question; no embeddings, "
            "no answers, no database)"
        ),
        f"    cap              {calls_cap}",
        "",
        (
            f"  Each try has a {network_timeout:g} s network timeout and is tried once more "
            f"if the network times out ({tries} tries at most), inside the "
            f"{step_limit:g} s step limit. A server error is tried up to 2 more times, "
            "15 s apart; a 429 stops at once and writes nothing."
        ),
        (
            "  The original run file is not edited. The result is a new run file with "
            "`rejudged_from`, `rejudged_question_ids` and `rejudged_at`, and every "
            "metric is computed again."
        ),
        "  last_run.json is written only if the new file has no errors.",
    ]
    if others:
        fixed = ", ".join(f"Q{i}" for i in others)
        lines.append(
            f"  Not fixable here: {fixed} (an error that is not a judge error stays as it is)."
        )
    lines += ["", "  Free tier only: no paid provider is used."]
    return "\n".join(lines)


def judge_step(
    record: Mapping[str, Any],
    verdict: Callable[[str, str], str],
    build_prompt: Callable[[str, str, str], tuple[str, str]],
) -> str:
    """Ask the judge about one stored question: the same prompt the run used."""
    system, user = build_prompt(record["q"], record["context"], record["answer"])
    return verdict(system, user)
