"""Offline tests for eval/rejudge.py and `run_eval.py --rejudge`: no network, no database."""

import copy
import json
import re
import socket
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import rejudge
import run_eval
from rejudge import RejudgeError
from run_eval import JudgeError, JudgeRateLimitError
from scoring import score_question, summarize

from app.ask import NO_ANSWER_MESSAGE
from app.config import Settings

MODEL = "gemini-3.1-flash-lite"
NOW = datetime(2026, 12, 29, 10, 0, 0, tzinfo=UTC)
CONTEXT = "[1] (a.txt p.1) Maximum line length is seventy nine characters."
TIMEOUT = "judge: StepTimeout: timed out after 120 s"
DB_URL = "postgresql://u:p@localhost:5433/docchat"


@pytest.fixture(autouse=True)
def offline(monkeypatch: pytest.MonkeyPatch) -> None:
    def blocked(*args: object, **kwargs: object) -> None:
        raise AssertionError("network access in an offline test")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    for name in ("GEMINI_API_KEY", "GROK_API_KEY", "DATABASE_URL"):
        monkeypatch.delenv(name, raising=False)


def answerable(number: int) -> dict[str, Any]:
    return {
        "id": number,
        "q": f"What is the line limit {number}?",
        "answerable": True,
        "expected_doc": "a.txt",
        "expected_page": None,
        "evidence": "seventy nine",
        "must_include": [["79", "seventy nine"]],
    }


def unanswerable(number: int) -> dict[str, Any]:
    return {
        "id": number,
        "q": "How does OAuth work?",
        "answerable": False,
        "unanswerable_type": "out_of_corpus",
        "absent_terms": ["OAuth"],
    }


def hit() -> SimpleNamespace:
    return SimpleNamespace(
        filename="a.txt",
        page=1,
        text="Maximum line length is seventy nine characters.",
        score=0.8,
    )


def record(
    question: dict[str, Any],
    answer: str,
    judge_raw: str | None,
    error: str | None,
) -> tuple[Any, dict[str, Any]]:
    is_answerable = question.get("answerable", True)
    result = score_question(
        question,
        [hit()],
        answer,
        judge_reply=judge_raw,
        error=error is not None,
        relevant_total=1 if is_answerable else None,
        latency_ms=1200,
    )
    base = {"id": question["id"], "q": question["q"], "context": CONTEXT}
    rec = run_eval._question_record(
        question,
        result,
        answer,
        judge_raw,
        error,
        {"answer": 1, "judge": 1},
        1200,
        1 if is_answerable else None,
        base,
    )
    return result, rec


def make_run(**overrides: Any) -> dict[str, Any]:
    pairs = [
        record(answerable(1), "The limit is 79 [1].", "yes", None),
        record(answerable(2), "It is seventy nine characters [1].", None, TIMEOUT),
        record(unanswerable(3), NO_ANSWER_MESSAGE, None, None),
        record(answerable(4), "", None, "answer: StepTimeout: timed out after 120 s"),
    ]
    run = {
        "run_id": "20261228T080000Z-baseline-v2-vector",
        "label": "baseline-v2-vector",
        "started_at": "2026-12-28T08:00:00Z",
        "finished_at": "2026-12-28T08:20:00Z",
        "complete": True,
        "stopped": None,
        "settings": {
            "mode": "full",
            "runs": 1,
            "chunk_size": 800,
            "judge_model": MODEL,
        },
        "dataset": {"sha256": "abc"},
        "calls": {"query_embeddings": 4, "answers": 4, "judge": 2},
        "metrics": summarize([result for result, _ in pairs]),
        "questions": [rec for _, rec in pairs],
    }
    return {**run, **overrides}


def only_judge_errors() -> dict[str, Any]:
    run = make_run()
    run["questions"][3]["error"] = None
    run["metrics"] = rejudge.rescore(run)
    return run


def test_only_answerable_judge_errors_with_a_stored_answer_and_sources_qualify() -> (
    None
):
    run = make_run()
    assert rejudge.judge_error_ids(run) == [2]
    assert rejudge.other_errors(run, [2]) == [4]
    lost = copy.deepcopy(run)
    lost["questions"][1]["context"] = None
    assert rejudge.judge_error_ids(lost) == []
    blank = copy.deepcopy(run)
    blank["questions"][1]["answer"] = ""
    assert rejudge.judge_error_ids(blank) == []


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"settings": {"mode": "retrieval_only", "runs": 1}}, "only a full run"),
        ({"complete": False}, "not complete"),
        ({"extra_runs": [{"run": 2}]}, "several passes"),
        ({"settings": {"mode": "full", "runs": 3}}, "several passes"),
    ],
)
def test_a_run_that_cannot_be_rejudged_says_why(
    change: dict[str, Any], message: str
) -> None:
    with pytest.raises(RejudgeError, match=message):
        rejudge.check_rejudgeable(make_run(**change))


def test_a_run_without_a_judge_error_has_nothing_to_redo() -> None:
    run = make_run()
    run["questions"][1]["error"] = None
    with pytest.raises(RejudgeError, match="nothing to redo"):
        rejudge.check_rejudgeable(run)
    assert rejudge.check_rejudgeable(make_run()) == [2]


def test_rescoring_the_stored_records_gives_back_the_stored_metrics() -> None:
    run = make_run()
    assert rejudge.rescore(run) == run["metrics"]


def test_rejudging_updates_only_the_judged_question_and_recomputes_the_metrics() -> (
    None
):
    run = make_run()
    before = copy.deepcopy(run)
    new = rejudge.build_rejudged_run(
        run,
        {2: ("yes.", None, 1)},
        run_id="20261229T100000Z-baseline-v2-vector",
        rejudged_at="2026-12-29T10:00:00Z",
    )
    assert run == before
    fixed = new["questions"][1]
    assert fixed["faithful"] == "yes" and fixed["error"] is None
    assert fixed["judge_raw"] == "yes." and fixed["rejudged"] is True
    assert fixed["attempts"] == {"answer": 1, "judge": 1}
    assert fixed["answer"] == run["questions"][1]["answer"]
    assert fixed["context"] == run["questions"][1]["context"]
    for index in (0, 2, 3):
        assert new["questions"][index] == run["questions"][index]
    assert new["metrics"]["total_errors"] == run["metrics"]["total_errors"] - 1
    assert new["metrics"]["faithful_yes"] == run["metrics"]["faithful_yes"] + 1
    assert new["metrics"] == rejudge.rescore(new)
    assert new["calls"] == {**run["calls"], "rejudge": 1}
    assert new["run_id"] == "20261229T100000Z-baseline-v2-vector"
    assert new["rejudged_from"] == run["run_id"]
    assert new["rejudged_question_ids"] == [2]
    assert new["rejudged_at"] == "2026-12-29T10:00:00Z"
    assert rejudge.provenance_problem(new) is None


def test_a_judge_that_fails_again_keeps_the_error_and_the_provenance() -> None:
    run = make_run()
    new = rejudge.build_rejudged_run(
        run,
        {2: (None, "judge: JudgeError: judge: HTTP 500", 3)},
        run_id="r",
        rejudged_at="t",
    )
    again = new["questions"][1]
    assert again["error"].startswith("judge:") and again["faithful"] is None
    assert again["attempts"]["judge"] == 3 and again["rejudged"] is True
    assert new["metrics"]["total_errors"] == run["metrics"]["total_errors"]


def test_a_judge_no_is_recorded_as_no() -> None:
    new = rejudge.build_rejudged_run(
        make_run(), {2: ("no", None, 1)}, run_id="r", rejudged_at="t"
    )
    assert new["questions"][1]["faithful"] == "no"
    assert new["metrics"]["faithful_no"] == 1


def test_a_question_without_a_judge_error_cannot_be_rejudged() -> None:
    with pytest.raises(RejudgeError, match=re.escape("[1]")):
        rejudge.build_rejudged_run(
            make_run(), {1: ("yes", None, 1)}, run_id="r", rejudged_at="t"
        )


def rejudged() -> dict[str, Any]:
    return rejudge.build_rejudged_run(
        make_run(),
        {2: ("yes", None, 1)},
        run_id="r",
        rejudged_at="2026-12-29T10:00:00Z",
    )


def test_a_plain_run_has_no_provenance_problem() -> None:
    assert rejudge.provenance_problem(make_run()) is None


@pytest.mark.parametrize("key", list(rejudge.PROVENANCE_KEYS))
def test_a_rejudged_run_missing_any_provenance_field_is_a_problem(key: str) -> None:
    run = rejudged()
    del run[key]
    assert key in (rejudge.provenance_problem(run) or "")


def test_provenance_fields_without_markers_or_with_wrong_ids_are_a_problem() -> None:
    stray = make_run(rejudged_from="x", rejudged_question_ids=[2], rejudged_at="t")
    assert "do not match" in (rejudge.provenance_problem(stray) or "")
    run = rejudged()
    run["rejudged_question_ids"] = [1]
    assert "do not match" in (rejudge.provenance_problem(run) or "")
    run["rejudged_question_ids"] = []
    assert "non-empty list" in (rejudge.provenance_problem(run) or "")
    run = rejudged()
    run["rejudged_from"] = " "
    assert "rejudged_from" in (rejudge.provenance_problem(run) or "")
    run = rejudged()
    run["rejudged_at"] = ""
    assert "rejudged_at" in (rejudge.provenance_problem(run) or "")


def test_a_marker_alone_is_a_problem() -> None:
    run = make_run()
    run["questions"][1]["rejudged"] = True
    assert "without rejudged_from" in (rejudge.provenance_problem(run) or "")


def test_the_plan_text_lists_the_questions_and_the_guarantees() -> None:
    text = rejudge.format_rejudge_plan(
        make_run(),
        [2],
        judge_model=MODEL,
        network_timeout=30,
        tries=2,
        step_limit=120,
        others=[4],
        source_name="run.json",
        calls_cap=200,
    )
    assert "nothing has been called yet" in text
    assert "questions       Q2  (1 with a judge error" in text
    assert "judge verdicts   at most 1" in text
    assert "30 s network timeout" in text and "120 s step limit" in text
    assert "The original run file is not edited" in text
    assert "last_run.json is written only if the new file has no errors" in text
    assert "Not fixable here: Q4" in text


class FakeJudge:
    model = MODEL

    def __init__(self, *script: str | BaseException) -> None:
        self.script = list(script) or ["yes"]
        self.calls: list[tuple[str, str]] = []

    def verdict(self, system: str, user: str) -> str:
        self.calls.append((system, user))
        step = self.script.pop(0) if len(self.script) > 1 else self.script[0]
        if isinstance(step, BaseException):
            raise step
        return step


def settings(**overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "database_url": DB_URL,
        "gemini_api_key": "gem-fake-key",
        "embedder": "fake",
        **overrides,
    }
    return Settings(_env_file=None, **values)


class Harness:
    def __init__(self, tmp_path: Path, run: dict[str, Any] | None = None) -> None:
        self.runs = tmp_path / "runs"
        self.runs.mkdir()
        self.last = tmp_path / "last_run.json"
        self.source = self.runs / "20261228T080000Z-baseline-v2-vector.json"
        self.source.write_text(json.dumps(run or make_run()), encoding="utf-8")
        self.original = self.source.read_bytes()
        self.built = 0
        self.sleeps: list[float] = []

    def go(
        self,
        judge: FakeJudge | None = None,
        *argv: str,
        base: Settings | None = None,
    ) -> tuple[int, str]:
        lines: list[str] = []
        chosen = judge or FakeJudge()

        def make_judge(_: Settings) -> FakeJudge:
            self.built += 1
            return chosen

        code = run_eval.main(
            ["--rejudge", str(self.source), *argv],
            base_settings=base or settings(),
            runs_dir=self.runs,
            last_run_path=self.last,
            make_judge=make_judge,
            interactive=False,
            out=lines.append,
            sleep=self.sleeps.append,
            clock=lambda: 0.0,
            now=lambda: NOW,
        )
        return code, "\n".join(lines)

    def new_files(self) -> list[Path]:
        return sorted(p for p in self.runs.glob("*.json") if p != self.source)

    def new_run(self) -> dict[str, Any]:
        [path] = self.new_files()
        return json.loads(path.read_text(encoding="utf-8"))


def test_plan_prints_the_plan_and_calls_nothing(tmp_path: Path) -> None:
    harness = Harness(tmp_path)
    code, text = harness.go(None, "--plan")
    assert code == 0 and harness.built == 0
    assert "Q2" in text and "judge verdicts   at most 1" in text
    assert harness.new_files() == [] and not harness.last.exists()


def test_without_yes_and_without_a_terminal_nothing_is_called(tmp_path: Path) -> None:
    harness = Harness(tmp_path)
    code, text = harness.go()
    assert code == 2 and text.endswith("Not started.") and harness.built == 0
    assert harness.new_files() == []


def test_rejudging_asks_the_judge_the_same_question_and_writes_a_new_file(
    tmp_path: Path,
) -> None:
    harness = Harness(tmp_path)
    judge = FakeJudge("yes")
    code, text = harness.go(judge, "--yes")
    assert code == 0 and len(judge.calls) == 1
    system, user = judge.calls[0]
    stored = make_run()["questions"][1]
    expected = run_eval.build_judge_prompt(
        stored["q"], stored["context"], stored["answer"]
    )
    assert (system, user) == expected
    assert harness.source.read_bytes() == harness.original
    [written] = harness.new_files()
    assert written.name == "20261229T100000Z-baseline-v2-vector.json"
    new = harness.new_run()
    assert new["rejudged_from"] == "20261228T080000Z-baseline-v2-vector"
    assert new["rejudged_question_ids"] == [2]
    assert new["rejudged_at"] == "2026-12-29T10:00:00Z"
    assert new["questions"][1]["faithful"] == "yes"
    assert "The original run file was not edited" in text


def test_last_run_is_not_written_while_an_error_is_left(tmp_path: Path) -> None:
    harness = Harness(tmp_path)
    code, text = harness.go(FakeJudge("yes"), "--yes")
    assert code == 0
    assert harness.new_run()["metrics"]["total_errors"] == 1
    assert "last_run.json not changed: 1 question(s) had errors" in text
    assert not harness.last.exists()


def test_when_no_error_is_left_last_run_is_written_from_the_new_file(
    tmp_path: Path,
) -> None:
    harness = Harness(tmp_path, only_judge_errors())
    code, text = harness.go(FakeJudge("yes"), "--yes")
    new = harness.new_run()
    assert code == 0 and new["metrics"]["total_errors"] == 0
    assert "and last_run.json" in text
    assert json.loads(harness.last.read_text(encoding="utf-8")) == new


def test_a_judge_that_fails_again_is_recorded_and_last_run_stays_untouched(
    tmp_path: Path,
) -> None:
    harness = Harness(tmp_path, only_judge_errors())
    broken = JudgeError("judge: ReadTimeout on all 2 tries")
    code, text = harness.go(FakeJudge(broken), "--yes")
    new = harness.new_run()
    assert code == 0 and new["metrics"]["total_errors"] == 1
    assert new["questions"][1]["error"].startswith("judge: JudgeError")
    assert "still an error" in text and not harness.last.exists()


def test_a_server_error_is_tried_again_then_succeeds(tmp_path: Path) -> None:
    harness = Harness(tmp_path)
    busy = JudgeError("judge: HTTP 503", status=503)
    judge = FakeJudge(busy, "yes")
    code, text = harness.go(judge, "--yes")
    assert code == 0 and len(judge.calls) == 2
    assert harness.new_run()["questions"][1]["attempts"]["judge"] == 2
    assert "trying again in 15 s" in text and 15 in harness.sleeps


def test_a_rate_limit_stops_and_writes_nothing(tmp_path: Path) -> None:
    harness = Harness(tmp_path)
    code, text = harness.go(FakeJudge(JudgeRateLimitError("judge: HTTP 429")), "--yes")
    assert code == 3 and "Nothing was written" in text
    assert harness.new_files() == [] and not harness.last.exists()
    assert harness.source.read_bytes() == harness.original


def test_a_changed_judge_model_is_refused(tmp_path: Path) -> None:
    harness = Harness(tmp_path)
    other = settings(gemini_chat_model="another-model")
    code, _ = harness.go(None, "--yes", base=other)
    assert code == 1 and harness.built == 0 and harness.new_files() == []


def test_a_missing_file_and_nothing_to_redo_are_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    harness = Harness(tmp_path)
    harness.source.unlink()
    assert harness.go(None, "--yes")[0] == 1
    clean = make_run()
    clean["questions"][1]["error"] = None
    harness.source.write_text(json.dumps(clean), encoding="utf-8")
    assert harness.go(None, "--yes")[0] == 1
    assert "nothing to redo" in capsys.readouterr().err


def test_the_cap_applies_to_the_rejudge(tmp_path: Path) -> None:
    run = make_run()
    run["questions"][3].update(
        {"error": TIMEOUT, "answer": "It is 79 [1].", "context": CONTEXT}
    )
    harness = Harness(tmp_path, run)
    assert harness.go(None, "--yes", "--max-calls", "1")[0] == 1
    assert harness.built == 0
    assert harness.go(FakeJudge("yes"), "--yes", "--max-calls", "2")[0] == 0


@pytest.mark.parametrize(
    "path",
    sorted(
        (Path(__file__).resolve().parents[1] / "runs").glob("*baseline-v2-vector*.json")
    ),
    ids=lambda p: p.name,
)
def test_rescoring_a_real_saved_run_reproduces_its_stored_metrics(path: Path) -> None:
    run = json.loads(path.read_text(encoding="utf-8"))
    if run["settings"].get("mode") != "full" or run.get("extra_runs"):
        pytest.skip("only a single-pass full run can be rebuilt from its records")
    assert rejudge.rescore(run) == run["metrics"]


def test_a_run_with_user_view_data_round_trips_through_rescore_and_rejudge() -> None:
    run = make_run()
    for record in run["questions"]:
        record["sources_shown"] = 1
        record["no_answer"] = False
    run["metrics"] = rejudge.rescore(run)
    assert "refusals_seen" in run["metrics"]
    new = rejudge.build_rejudged_run(
        run, {2: ("yes", None, 1)}, run_id="r", rejudged_at="t"
    )
    assert new["metrics"] == rejudge.rescore(new)
    assert new["questions"][1]["sources_shown"] == 1
