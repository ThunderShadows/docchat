"""Latency benchmark for the deployed API: a warm mode and a cold-start mode (ADR 0040, 0041).

Read-only. Only `GET /health` and `GET /api/documents` are called, so no question is
asked and no model quota is used. The access key is read from the environment
(`DOCCHAT_API_KEY`) or from a file given with `--key-file`; it is never printed or saved.

  warm  one priming request (not counted), then N requests per endpoint.
  cold  waits long enough for Render's free instance to fall asleep (it sleeps after 15
        minutes without traffic), then times ONE request to /health and five more after it.

THE COLD MODE MUST RUN OUTSIDE THE UPTIME-CHECK WINDOW. The GitHub Actions check pings
the API every 10 minutes on weekdays from 04:00 to 12:50 UTC (09:30 to 18:20 IST), so the
service never sleeps then and the benchmark would measure a warm service. The script
refuses to run the cold mode inside that window (up to 13:15 UTC, once the last ping has
had 15 minutes to go quiet) unless --allow-warm-window is given. Use evenings and weekends.

A percentile over fewer than 20 requests is not shown; the max always is.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from urllib.parse import urlsplit

import httpx
from scoring import percentile

MIN_SAMPLES = 20
HEALTH_PATH = "/health"
DOCUMENTS_PATH = "/api/documents"
KEY_ENV = "DOCCHAT_API_KEY"
URL_ENV = "DOCCHAT_API_URL"
WINDOW_START_MINUTE = 4 * 60
WINDOW_END_MINUTE = 13 * 60 + 15
COLD_IDLE_MINUTES = 16
WARM_AFTER_COLD = 5
DEFAULT_OUT_DIR = Path(__file__).resolve().parent / "bench"


class BenchError(Exception):
    """A usage problem or a refused run; the message is safe to print."""


@dataclass
class Sample:
    ms: int | None
    status: int | None
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.status == 200 and self.ms is not None


def in_monitor_window(moment: datetime) -> bool:
    """True when the weekday uptime check keeps the service awake at `moment` (UTC)."""
    moment = moment.astimezone(UTC)
    minute = moment.hour * 60 + moment.minute
    return moment.weekday() < 5 and WINDOW_START_MINUTE <= minute < WINDOW_END_MINUTE


def check_cold_window(now: datetime, idle_minutes: float) -> None:
    """Raise `BenchError` if the wait or the timed request would fall inside the window."""
    fires = now + timedelta(minutes=idle_minutes)
    if in_monitor_window(now) or in_monitor_window(fires):
        raise BenchError(
            "The cold-start mode must run outside the weekday uptime-check window "
            "(04:00 to 13:15 UTC, 09:30 to 18:45 IST): the check keeps the service "
            "awake, so this would measure a warm service. Run it in the evening or at "
            "the weekend, or pass --allow-warm-window to run anyway."
        )


def timed_get(
    client: httpx.Client, url: str, headers: dict[str, str], timeout: float
) -> Sample:
    began = time.perf_counter()
    try:
        response = client.get(url, headers=headers, timeout=timeout)
    except httpx.HTTPError as exc:
        return Sample(None, None, type(exc).__name__)
    elapsed = round((time.perf_counter() - began) * 1000)
    return Sample(elapsed, response.status_code)


def summarise(samples: Sequence[Sample]) -> dict:
    """n, p50, p95 (withheld under 20 samples), min and max of the successful requests."""
    times = [sample.ms for sample in samples if sample.ok]
    n = len(times)
    return {
        "n": n,
        "errors": len(samples) - n,
        "p50_ms": percentile(times, 50),
        "p95_ms": None if n < MIN_SAMPLES else percentile(times, 95),
        "min_ms": min(times, default=None),
        "max_ms": max(times, default=None),
        "too_small": n < MIN_SAMPLES,
    }


def run_warm(
    client: httpx.Client,
    base_url: str,
    key: str | None,
    n: int,
    timeout: float,
    pause: float,
    sleep: Callable[[float], None],
) -> dict:
    """Prime the service, then time `n` requests to each endpoint."""
    plan = [("health", HEALTH_PATH, {})]
    if key:
        plan.append(("documents", DOCUMENTS_PATH, {"X-API-Key": key}))
    priming = timed_get(client, base_url + HEALTH_PATH, {}, timeout)
    endpoints = {}
    for name, path, headers in plan:
        samples = []
        for _ in range(n):
            sleep(pause)
            samples.append(timed_get(client, base_url + path, headers, timeout))
        endpoints[name] = summarise(samples)
    return {
        "first_request_ms": priming.ms,
        "first_request_status": priming.status,
        **endpoints,
    }


def run_cold(
    client: httpx.Client,
    base_url: str,
    idle_minutes: float,
    timeout: float,
    sleep: Callable[[float], None],
    announce: Callable[[str], None],
) -> dict:
    """Stay silent for `idle_minutes`, then time one request and five that follow."""
    remaining = idle_minutes * 60
    while remaining > 0:
        step = min(60.0, remaining)
        announce(
            f"idle, {round(remaining / 60, 1)} minutes left before the cold request"
        )
        sleep(step)
        remaining -= step
    cold = timed_get(client, base_url + HEALTH_PATH, {}, timeout)
    after = [
        timed_get(client, base_url + HEALTH_PATH, {}, timeout)
        for _ in range(WARM_AFTER_COLD)
    ]
    return {
        "idle_minutes": idle_minutes,
        "cold_request_ms": cold.ms,
        "cold_request_status": cold.status,
        "cold_request_error": cold.error,
        "warm_after": summarise(after),
        "warm_after_ms": [sample.ms for sample in after],
    }


def read_key(key_file: str | None, environ: dict[str, str]) -> str | None:
    if key_file:
        return Path(key_file).read_text(encoding="utf-8").strip() or None
    return environ.get(KEY_ENV, "").strip() or None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--mode", choices=("warm", "cold"), default="warm")
    parser.add_argument("--url", help=f"API base URL (or set {URL_ENV})")
    parser.add_argument(
        "--key-file", help=f"file holding the access key (or set {KEY_ENV})"
    )
    parser.add_argument("--n", type=int, default=20, help="warm: requests per endpoint")
    parser.add_argument(
        "--pause", type=float, default=0.5, help="warm: seconds between requests"
    )
    parser.add_argument(
        "--timeout", type=float, default=120.0, help="seconds per request"
    )
    parser.add_argument(
        "--idle-minutes",
        type=float,
        default=COLD_IDLE_MINUTES,
        help="cold: minutes to stay silent first (0 if the service has been idle already)",
    )
    parser.add_argument(
        "--allow-warm-window",
        action="store_true",
        help="cold: run inside the uptime-check window anyway (it will measure a warm service)",
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    environ: dict[str, str] | None = None,
    client: httpx.Client | None = None,
    sleep: Callable[[float], None] = time.sleep,
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
    out=sys.stdout,
) -> int:
    args = build_parser().parse_args(argv)
    env = dict(os.environ) if environ is None else environ
    url = (args.url or env.get(URL_ENV, "")).rstrip("/")
    if not url.startswith(("http://", "https://")):
        print(f"Give the API base URL with --url or {URL_ENV}.", file=sys.stderr)
        return 2
    if args.n < 1 or args.timeout <= 0 or args.idle_minutes < 0:
        print(
            "--n must be at least 1, --timeout above 0, --idle-minutes 0 or more.",
            file=sys.stderr,
        )
        return 2
    started = now()
    if args.mode == "cold" and not args.allow_warm_window:
        try:
            check_cold_window(started, args.idle_minutes)
        except BenchError as exc:
            print(str(exc), file=sys.stderr)
            return 2
    key = read_key(args.key_file, env)
    http = client or httpx.Client()

    def announce(message: str) -> None:
        print(message, file=out, flush=True)

    if args.mode == "warm":
        result = run_warm(http, url, key, args.n, args.timeout, args.pause, sleep)
    else:
        result = run_cold(http, url, args.idle_minutes, args.timeout, sleep, announce)
    record = {
        "mode": args.mode,
        "started_at": started.astimezone(UTC).isoformat(timespec="seconds"),
        "host": urlsplit(url).netloc,
        "ran_inside_uptime_window": in_monitor_window(started),
        "measured_from": "the machine that ran this script",
        **result,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stamp = started.astimezone(UTC).strftime("%Y%m%dT%H%M%SZ")
    path = args.out_dir / f"{stamp}-{args.mode}.json"
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record, indent=2), file=out)
    print(f"Saved {path}", file=out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
