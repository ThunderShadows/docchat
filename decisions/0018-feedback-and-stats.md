# 0018. Feedback and stats endpoints: last vote wins, NULL-aware aggregates

- **Status:** Accepted
- **Date:** 2026-12-17 (Asia/Calcutta)
- **Notion task:** Feedback and stats endpoints (Order 14)
- **Decided by:** Sumanth (took the recommendations)

## Context
Each question already writes a `queries` row (ADR 0015) with `latency_ms`, `top_score` and a nullable `thumbs` (`CHECK thumbs IN (1, -1)`). The task adds a way to rate an answer and a summary endpoint for the stats screen. Rows can have `NULL` latency (the stream never finished) or `NULL` top score (every hit was filtered, ADR 0017), and most rows will have no vote.

## Options
1. **Feedback semantics:** (a) overwrite, last vote wins and it can be changed; (b) set once, 409 on a second vote; (c) overwrite and also allow clearing the vote.
2. **Stats over NULLs:** (a) averages skip NULLs and the count covers every row; (b) count only fully finished rows; (c) treat NULL as 0.
3. **Empty database:** (a) `null` values with `count: 0`; (b) zeros; (c) an error / 404.

## Decision
- **Feedback:** overwrite (1a). `POST /api/queries/{id}/feedback` with JSON `{"thumbs": 1}` or `{"thumbs": -1}` updates the row and returns `{"id": ..., "thumbs": ...}`. An unknown id is 404. The body is `Literal[1, -1]`, anything else (0, 2, a string, a missing field) is 422. No clearing in the MVP.
- **Stats:** `GET /api/stats` returns
  `{"count", "median_latency_ms", "avg_top_score", "thumbs_up_rate"}`.
  - `count` is every `queries` row.
  - The median uses `percentile_cont(0.5) WITHIN GROUP (ORDER BY latency_ms)`. It ignores NULLs, as does `avg(top_score)`.
  - `thumbs_up_rate` is thumbs-up rows divided by rows that have a vote (non-null `thumbs`), a number from 0 to 1.
- **Empty database:** `{"count": 0, "median_latency_ms": null, "avg_top_score": null, "thumbs_up_rate": null}`; a rate with no votes is `null`, not 0.
- Both routes sit on the existing `/api` router, so the API key check (ADR 0016) applies. No migration; the SQL lives in one small module, `app/stats.py`.

## Consequences
- Good: simple and forgiving to use; one query; the frontend can show a dash for `null`; no schema change.
- Bad / risks:
  - Anyone with the key can rate any query id and change another vote (ids are small sequential numbers). Acceptable for a single shared-key demo.
  - A question that was filtered to "I don't know" has a NULL top score, so `avg_top_score` only covers answered questions (see ADR 0017). Rows still streaming also have NULL latency until they finish.
  - Averages are over the whole table, with no time window, and recomputed on each call; fine at demo scale.
  - The median is a continuous percentile, so it can be a value that no single row has (for example 493.5).
- Follow-ups: the stats screen (frontend tasks); an index or window only if the table grows far beyond demo size.

## Links
- Official docs: https://www.postgresql.org/docs/current/functions-aggregate.html , https://fastapi.tiangolo.com/tutorial/path-params-numeric-validations/
- Related ADRs: [0015](0015-ask-stream-design.md), [0016](0016-api-key-dependency-and-cors.md), [0017](0017-idk-threshold.md)
