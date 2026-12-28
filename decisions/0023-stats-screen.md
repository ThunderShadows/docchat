# 0023. Stats screen: four honest cards, refresh on demand

- **Status:** Accepted
- **Date:** 2026-12-17 (Asia/Calcutta)
- **Notion task:** Screen: Stats dashboard (Order 20)
- **Decided by:** Sumanth (took the recommendations)

## Context
The wireframe (`docchat-04-stats`) has four solid cards (Questions asked, Median response time, Thumbs-up rate, Average top match score) and two dashed "small extra" boxes (an evaluation chart and a Recent questions table) that it says can be skipped. `GET /api/stats` returns only four aggregates (ADR 0018): `count` over all queries, `median_latency_ms` and `avg_top_score` that skip NULLs, and `thumbs_up_rate` over rated answers only. On an empty database `count` is 0 and the rest are null. Questions answered "I don't know" have no top score (ADR 0017), so they are left out of the average.

## Options
1. Scope: only the four cards, or also the evaluation panel and the recent-questions table.
2. Freshness: a Refresh button, refetch on tab focus, or both.
3. How to show missing values: a dash with a reason, or zeros.

## Decision
- **Four cards only (1).** The evaluation panel waits for the eval work (task 22). The recent-questions table would need a new endpoint that exposes users' question text; it is skipped.
- **Formatting (2).** Median response time in seconds with one decimal ("2.4 s"; under 0.05 s it reads "< 0.1 s" so a fast answer is not shown as "0.0 s"). Thumbs-up rate as a whole percentage. Average top score with two decimals. A count is shown as it is.
- **Missing data (3).** `null` shows "–" with a short reason ("no votes yet", "no completed answers yet", "no data"); never NaN, and never "0%" for "no votes". A real 0 stays 0 (every rated answer got a thumbs-down is "0%").
- **Captions (5).** Each card has one line saying what is counted: the count includes "I don't know" answers; the median covers finished answers; the thumbs-up rate covers rated answers only; the average top score leaves out "I don't know" answers.
- **Refresh button only (4).** The numbers load when the page opens and when Refresh is pressed; the time of the last update is shown. No polling and no refetch on focus.
- **Loading and errors.** While loading, the cards show "–". A failure shows the server's message with a Retry button; the waking banner already covers a cold start.
- **Left out of the wireframe:** the "GET /api/stats" label and the "Demo: daily limit" text.

## Consequences
- Good: every number says what it counts; no extra endpoint; the formatting is plain functions with unit tests.
- Bad / risks:
  - The numbers are only as fresh as the last Refresh.
  - The "median" and "top score" are over different subsets than the count, which is why the captions matter; a reader who skips them may compare unlike things.
  - The average top score is a retrieval-similarity score, not an accuracy measure; it is not a quality claim.
  - A public demo shows aggregate numbers of whoever used it; they are not per user.
- Follow-ups: the eval panel with task 22; a recent-questions list only if a privacy decision is made first.

## Links
- Official docs: https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Global_Objects/Number/toFixed , https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Global_Objects/Math/round
- Related ADRs: 0017 (idk threshold), 0018 (feedback and stats), 0019 (frontend scaffold)
