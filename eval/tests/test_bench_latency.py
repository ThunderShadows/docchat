"""Tests for eval/bench_latency.py: a mock transport, a fake clock, no network, no real key."""

import io
import json
from datetime import UTC, datetime
from pathlib import Path

import bench_latency
import httpx
import pytest
from bench_latency import (
    BenchError,
    Sample,
    check_cold_window,
    in_monitor_window,
    main,
    summarise,
)

KEY = "bench-key-not-a-secret"
URL = "https://api.example.test"
EVENING = datetime(2026, 12, 28, 15, 0, tzinfo=UTC)
SATURDAY = datetime(2026, 12, 26, 6, 0, tzinfo=UTC)
MONDAY_NOON = datetime(2026, 12, 28, 6, 0, tzinfo=UTC)


class Recorder:
    """A mock transport that remembers every request it saw."""

    def __init__(self, status: int = 200, fail: bool = False) -> None:
        self.requests: list[httpx.Request] = []
        self._status = status
        self._fail = fail

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self._fail:
            raise httpx.ConnectTimeout("slow", request=request)
        return httpx.Response(self._status, json={"status": "ok"})

    def client(self) -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(self))

    def paths(self) -> list[str]:
        return [request.url.path for request in self.requests]


def run_main(
    argv: list[str],
    tmp_path: Path,
    recorder: Recorder,
    *,
    now: datetime = EVENING,
    environ: dict[str, str] | None = None,
) -> tuple[int, str, list[float]]:
    out = io.StringIO()
    sleeps: list[float] = []
    code = main(
        [*argv, "--out-dir", str(tmp_path)],
        environ=environ if environ is not None else {},
        client=recorder.client(),
        sleep=sleeps.append,
        now=lambda: now,
        out=out,
    )
    return code, out.getvalue(), sleeps


@pytest.mark.parametrize(
    ("moment", "expected"),
    [
        (datetime(2026, 12, 28, 3, 59, tzinfo=UTC), False),
        (datetime(2026, 12, 28, 4, 0, tzinfo=UTC), True),
        (datetime(2026, 12, 28, 13, 14, tzinfo=UTC), True),
        (datetime(2026, 12, 28, 13, 15, tzinfo=UTC), False),
        (datetime(2026, 12, 25, 12, 0, tzinfo=UTC), True),
        (datetime(2026, 12, 26, 6, 0, tzinfo=UTC), False),
        (datetime(2026, 12, 27, 6, 0, tzinfo=UTC), False),
    ],
)
def test_the_monitor_window_is_weekday_04_to_1315_utc(
    moment: datetime, expected: bool
) -> None:
    assert in_monitor_window(moment) is expected


def test_the_window_is_judged_in_utc_for_any_time_zone() -> None:
    ist = datetime.fromisoformat("2026-12-28T09:30:00+05:30")

    assert in_monitor_window(ist) is True


def test_a_cold_run_that_starts_or_fires_inside_the_window_is_refused() -> None:
    with pytest.raises(BenchError, match="outside the weekday uptime-check window"):
        check_cold_window(MONDAY_NOON, 16)
    with pytest.raises(BenchError):
        check_cold_window(datetime(2026, 12, 28, 3, 50, tzinfo=UTC), 16)
    check_cold_window(EVENING, 16)
    check_cold_window(SATURDAY, 16)


def test_below_twenty_requests_the_p95_is_withheld_but_the_max_is_shown() -> None:
    samples = [Sample(ms, 200) for ms in range(100, 1300, 100)]

    summary = summarise(samples)

    assert summary["n"] == 12
    assert summary["p95_ms"] is None
    assert summary["too_small"] is True
    assert summary["p50_ms"] == 600
    assert summary["max_ms"] == 1200


def test_from_twenty_requests_the_p95_is_shown() -> None:
    samples = [Sample(ms, 200) for ms in range(100, 2100, 100)]

    summary = summarise(samples)

    assert summary["n"] == 20
    assert summary["p95_ms"] == 1900
    assert summary["too_small"] is False


def test_errors_and_non_200_answers_are_counted_but_not_timed() -> None:
    samples = [Sample(100, 200), Sample(5000, 503), Sample(None, None, "ReadTimeout")]

    summary = summarise(samples)

    assert (summary["n"], summary["errors"], summary["max_ms"]) == (1, 2, 100)


def test_warm_mode_primes_once_then_times_n_requests_per_endpoint(
    tmp_path: Path,
) -> None:
    recorder = Recorder()

    code, _, sleeps = run_main(
        ["--url", URL, "--n", "20", "--pause", "0.25"],
        tmp_path,
        recorder,
        environ={"DOCCHAT_API_KEY": KEY},
    )

    assert code == 0
    assert recorder.paths() == ["/health"] + ["/health"] * 20 + ["/api/documents"] * 20
    assert sleeps == [0.25] * 40
    saved = json.loads(next(tmp_path.glob("*-warm.json")).read_text())
    assert saved["health"]["n"] == 20
    assert saved["documents"]["n"] == 20
    assert saved["health"]["too_small"] is False
    assert saved["host"] == "api.example.test"
    assert saved["first_request_status"] == 200


def test_documents_requests_carry_the_key_and_health_requests_do_not(
    tmp_path: Path,
) -> None:
    recorder = Recorder()

    run_main(
        ["--url", URL, "--n", "2"], tmp_path, recorder, environ={"DOCCHAT_API_KEY": KEY}
    )

    for request in recorder.requests:
        has_key = request.headers.get("x-api-key") == KEY
        assert has_key is (request.url.path == "/api/documents")


def test_without_a_key_only_health_is_called(tmp_path: Path) -> None:
    recorder = Recorder()

    run_main(["--url", URL, "--n", "3"], tmp_path, recorder)

    assert set(recorder.paths()) == {"/health"}


def test_the_key_never_reaches_the_output_or_the_saved_file(tmp_path: Path) -> None:
    key_file = tmp_path / "key.txt"
    key_file.write_text(KEY + "\n")
    recorder = Recorder()

    _, output, _ = run_main(
        ["--url", URL, "--n", "2", "--key-file", str(key_file)], tmp_path, recorder
    )

    assert KEY not in output
    for saved in tmp_path.glob("*-warm.json"):
        assert KEY not in saved.read_text()
    assert any(r.headers.get("x-api-key") == KEY for r in recorder.requests)


def test_a_failing_service_is_reported_not_raised(tmp_path: Path) -> None:
    recorder = Recorder(fail=True)

    code, _, _ = run_main(["--url", URL, "--n", "3"], tmp_path, recorder)

    assert code == 0
    saved = json.loads(next(tmp_path.glob("*-warm.json")).read_text())
    assert saved["health"]["n"] == 0
    assert saved["health"]["errors"] == 3
    assert saved["first_request_ms"] is None


def test_cold_mode_inside_the_window_is_refused_and_sends_nothing(
    tmp_path: Path,
) -> None:
    recorder = Recorder()

    code, _, sleeps = run_main(
        ["--url", URL, "--mode", "cold"], tmp_path, recorder, now=MONDAY_NOON
    )

    assert code == 2
    assert recorder.requests == []
    assert sleeps == []
    assert list(tmp_path.glob("*.json")) == []


def test_cold_mode_in_the_evening_waits_then_times_one_request_and_five_more(
    tmp_path: Path,
) -> None:
    recorder = Recorder()

    code, output, sleeps = run_main(
        ["--url", URL, "--mode", "cold", "--idle-minutes", "2"],
        tmp_path,
        recorder,
        now=EVENING,
    )

    assert code == 0
    assert sleeps == [60.0, 60.0]
    assert recorder.paths() == ["/health"] * 6
    saved = json.loads(next(tmp_path.glob("*-cold.json")).read_text())
    assert saved["cold_request_status"] == 200
    assert saved["ran_inside_uptime_window"] is False
    assert len(saved["warm_after_ms"]) == 5
    assert "idle, 2.0 minutes left" in output


def test_the_override_runs_cold_mode_inside_the_window_and_says_so(
    tmp_path: Path,
) -> None:
    recorder = Recorder()

    code, _, _ = run_main(
        ["--url", URL, "--mode", "cold", "--idle-minutes", "0", "--allow-warm-window"],
        tmp_path,
        recorder,
        now=MONDAY_NOON,
    )

    assert code == 0
    saved = json.loads(next(tmp_path.glob("*-cold.json")).read_text())
    assert saved["ran_inside_uptime_window"] is True


def test_a_missing_or_bad_url_is_a_usage_error(tmp_path: Path) -> None:
    recorder = Recorder()

    assert run_main([], tmp_path, recorder)[0] == 2
    assert run_main(["--url", "api.example.test"], tmp_path, recorder)[0] == 2
    assert recorder.requests == []


def test_the_url_can_come_from_the_environment(tmp_path: Path) -> None:
    recorder = Recorder()

    code, _, _ = run_main(
        ["--n", "1"], tmp_path, recorder, environ={"DOCCHAT_API_URL": URL + "/"}
    )

    assert code == 0
    assert str(recorder.requests[0].url) == URL + "/health"


def test_the_help_text_says_where_the_cold_mode_must_run() -> None:
    text = bench_latency.build_parser().format_help()

    assert "MUST RUN OUTSIDE THE UPTIME-CHECK WINDOW" in text
    assert "--allow-warm-window" in text
