"""Offline tests for eval/rescore.py: no network, no database."""

import json
import socket
from pathlib import Path
from typing import Any

import pytest
import rescore
import scoring
from test_rejudge import make_run

RUNS = Path(__file__).resolve().parents[1] / "runs"
BASELINE = sorted(RUNS.glob("*-baseline-v2-vector.json"))
FIRST = sorted(RUNS.glob("*-baseline-v2-vector-first.json"))
GOLDEN = rescore.load_golden(rescore.GOLDEN_PATH)


@pytest.fixture(autouse=True)
def offline(monkeypatch: pytest.MonkeyPatch) -> None:
    def blocked(*args: object, **kwargs: object) -> None:
        raise AssertionError("network access in an offline test")

    monkeypatch.setattr(socket.socket, "connect", blocked)


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.mark.skipif(len(BASELINE) != 1, reason="the committed baseline run is not here")
def test_the_widened_rule_reproduces_the_baselines_saved_metrics() -> None:
    run = load(BASELINE[0])
    assert rescore.rescore_run(run, GOLDEN, "widened") == run["metrics"]


@pytest.mark.skipif(len(BASELINE) != 1, reason="the committed baseline run is not here")
def test_the_strict_rule_scores_the_same_baseline_answers_lower() -> None:
    run = load(BASELINE[0])
    strict = rescore.rescore_run(run, GOLDEN, "strict")
    assert (strict["refused"], strict["corrected"]) == (2, 3)
    assert round(strict["refusal_accuracy"], 3) == 0.278
    assert strict["hit_rate_at_5"] == run["metrics"]["hit_rate_at_5"]
    assert strict["faithfulness"] == run["metrics"]["faithfulness"]


@pytest.mark.skipif(len(FIRST) != 1, reason="the committed first run is not here")
def test_both_rules_on_the_first_run_on_the_current_question_file() -> None:
    run = load(FIRST[0])
    strict = rescore.rescore_run(run, GOLDEN, "strict")
    widened = rescore.rescore_run(run, GOLDEN, "widened")
    assert (strict["refused"], strict["corrected"]) == (2, 3)
    assert (widened["refused"], widened["corrected"]) == (16, 2)
    assert round(strict["refusal_accuracy"], 3) == 0.278
    assert widened["refusal_accuracy"] == 1.0


def synthetic_run(answer: str) -> tuple[dict[str, Any], dict[int, dict[str, Any]]]:
    golden = {
        3: {
            "id": 3,
            "q": "How does OAuth work?",
            "answerable": False,
            "unanswerable_type": "out_of_corpus",
            "absent_terms": ["OAuth"],
        }
    }
    record = {
        "id": 3,
        "q": "How does OAuth work?",
        "answerable": False,
        "answer": answer,
        "error": None,
        "retrieved": [],
        "latency_ms": 1000,
    }
    return {**make_run(), "questions": [record]}, golden


def test_the_strict_rule_misses_a_refusal_the_widened_rule_accepts() -> None:
    run, golden = synthetic_run("I could not find that in the provided documents.")
    assert rescore.rescore_run(run, golden, "strict")["refused"] == 0
    assert rescore.rescore_run(run, golden, "widened")["refused"] == 1


def test_both_rules_accept_the_exact_message_and_the_strict_words() -> None:
    from app.ask import NO_ANSWER_MESSAGE

    for answer in (NO_ANSWER_MESSAGE, "I could not find it in the documents."):
        run, golden = synthetic_run(answer)
        for rule in rescore.RULES:
            assert rescore.rescore_run(run, golden, rule)["refused"] == 1


def test_an_answer_that_is_not_a_refusal_is_a_fabrication_under_both_rules() -> None:
    run, golden = synthetic_run("OAuth works with tokens.")
    for rule in rescore.RULES:
        metrics = rescore.rescore_run(run, golden, rule)
        assert metrics["refused"] == 0 and metrics["fabrication_rate"] == 1.0


def test_the_real_refusal_pattern_is_put_back_after_a_rescore() -> None:
    before = scoring.REFUSAL_PATTERN
    run, golden = synthetic_run("anything")
    rescore.rescore_run(run, golden, "strict")
    assert scoring.REFUSAL_PATTERN is before
    with pytest.raises(RuntimeError), rescore.refusal_rule("strict"):
        assert scoring.REFUSAL_PATTERN is rescore.STRICT_PATTERN
        raise RuntimeError("boom")
    assert scoring.REFUSAL_PATTERN is before


def test_an_unknown_rule_is_refused() -> None:
    with pytest.raises(ValueError, match="unknown rule"), rescore.refusal_rule("loose"):
        pass


@pytest.mark.skipif(len(BASELINE) != 1, reason="the committed baseline run is not here")
def test_the_command_prints_the_widened_numbers(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert rescore.main([str(BASELINE[0]), "--rule", "widened"]) == 0
    text = capsys.readouterr().out
    assert "widened refusal rule (nothing was called)" in text
    assert "refusal accuracy   1.000  (refused 16 + corrected 2 of 18 scored)" in text
    assert "matched by message/phrase/threshold: 2/14/0" in text
    assert "WARNING" not in text


@pytest.mark.skipif(len(FIRST) != 1, reason="the committed first run is not here")
def test_the_command_warns_when_the_question_file_changed(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert rescore.main([str(FIRST[0]), "--rule", "strict"]) == 0
    assert "WARNING: golden.jsonl is not the file this run was made with" in (
        capsys.readouterr().out
    )


def test_the_command_refuses_a_retrieval_only_run_and_a_missing_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "run.json"
    path.write_text(
        json.dumps({"settings": {"mode": "retrieval_only"}}), encoding="utf-8"
    )
    assert rescore.main([str(path), "--rule", "widened"]) == 1
    assert "only a full run" in capsys.readouterr().err
    assert rescore.main([str(tmp_path / "none.json"), "--rule", "widened"]) == 1


@pytest.mark.skipif(len(BASELINE) != 1, reason="the committed baseline run is not here")
def test_the_before_number_for_the_committed_baseline_is_14_of_16() -> None:
    run = load(BASELINE[0])
    metrics = rescore.rescore_run(run, GOLDEN, "widened", view=True)
    assert metrics["refusals_seen"] == 16
    assert metrics["refusals_shown_as_answers"] == 14
    assert metrics["refusals_shown_as_card"] == 2
    assert metrics["answerable_shown_as_no_answer"] == 0
    assert "refusals_seen" not in rescore.rescore_run(run, GOLDEN, "widened")


@pytest.mark.skipif(len(BASELINE) != 1, reason="the committed baseline run is not here")
def test_the_command_prints_the_shown_line_only_when_asked(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert rescore.main([str(BASELINE[0]), "--rule", "widened"]) == 0
    assert "shown as answers" not in capsys.readouterr().out
    assert rescore.main([str(BASELINE[0]), "--rule", "widened", "--shown"]) == 0
    assert "refusals shown as answers with sources  14 of 16" in capsys.readouterr().out


def test_a_run_that_stored_what_the_user_saw_keeps_those_values_under_view() -> None:
    run, golden = synthetic_run("I could not find that in the provided documents.")
    record = run["questions"][0]
    record["retrieved"] = [
        {"document": "a.txt", "page": 1, "score": 0.8, "kept": True, "snippet": "x"}
    ]
    record["sources_shown"], record["no_answer"] = 0, True
    plain = rescore.rescore_run(run, golden, "widened")
    assert plain["refusals_shown_as_answers"] == 0 and plain["refusals_seen"] == 1
    assert rescore.rescore_run(run, golden, "widened", view=True) == plain
    del record["sources_shown"], record["no_answer"]
    derived = rescore.rescore_run(run, golden, "widened", view=True)
    assert derived["refusals_shown_as_answers"] == 1
