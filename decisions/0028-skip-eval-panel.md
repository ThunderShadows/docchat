# 0028. Skip the optional eval panel and recent-questions list on Stats

- **Status:** Accepted
- **Date:** 2026-12-22 (Asia/Calcutta)
- **Notion task:** (Optional) Eval panel and recent questions on Stats (Order 22)
- **Decided by:** Sumanth

## Context
Task 22 is marked optional and "not in the strict MVP". Its "Done when" is: `run_eval` writes `eval/last_run.json` served by `GET /api/eval`; `GET /api/queries?limit=8` lists recent questions; both show on Stats; "or skip with an ADR saying why".
- The runner already writes `eval/runs/<time>-<label>.json` and copies a clean complete run to `eval/last_run.json` (ADR 0024). Both measured runs are merged (PR #20), so the evaluation itself is finished and its numbers are saved.
- The Stats screen already ships four honest cards (ADR 0023). That ADR left the recent-questions table out because it would need a new endpoint that exposes users' question text, and said it should come back only after a privacy decision.
- The remaining work is about 3 hours: two new endpoints, a Stats panel and tests. The M6 deploy tasks are still open.

## Options considered
1. Skip task 22 with this ADR: Stats keeps its four cards; the eval numbers are reported in the README from the saved runs.
2. Build it: `GET /api/eval` serving `last_run.json`, `GET /api/queries?limit=8`, and both on the Stats screen.

## Decision
Option 1: skip task 22.

In Sumanth's words: skip task 22 with a short ADR.

## Consequences
- Good: about 3 hours saved for the deploy milestone; no new public endpoint that exposes question text, so the privacy question in ADR 0023 stays closed; no new surface to test or keep in step with the eval files.
- Bad: the live Stats screen shows no evaluation numbers, and it does not match the eval panel and recent-questions table drawn in the stats wireframe. The README must not claim either.
- Neutral: `eval/last_run.json` is still written and committed, so the panel can be added later without changing the runner. The README quality numbers must come from the saved run files (chunk 500: hit@5 1.00, must-include 0.95, faithfulness 1.00; chunk 800: the same, with one answer timeout), and anything not measured stays in brackets.
- Follow-ups: reuse `last_run.json` if the panel is ever added; a recent-questions list only after a privacy decision (ADR 0023); the open `RETRIEVAL_MIN_SCORE` re-measurement noted in ADR 0024 is not part of this decision.

## Links
- Related: ADR 0023 (Stats screen), ADR 0024 (evaluation design)
