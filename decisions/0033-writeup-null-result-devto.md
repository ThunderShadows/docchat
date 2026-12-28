# 0033. Write-up: an honest null result, published on dev.to

- **Status:** Accepted
- **Date:** 2026-12-23 (Asia/Calcutta)
- **Notion task:** Write-up: what changed when I changed the chunk size (Order 30)
- **Decided by:** Sumanth

## Context
The task asks for a write-up of about 500 words (the definition of done says 500-800) on the two eval runs, published and linked from the README. The two runs (chunk 500 vs 800) found no measurable difference in quality: hit rate @5 20/20 in both, faithfulness 100% of the answers judged, one answer timed out in the 800 run.

## Options considered
1. Where: dev.to (free, markdown and tables), or a markdown file in the repo.
2. Angle: an honest null result ("I changed it and nothing changed"), or the task's original title.
3. Extra data: add the average top score and latency from the saved run files, or use only the headline metrics.

## Decision
dev.to as the home of the full write-up (about 600 words), with the honest null-result angle, drafted by Claude and published only by Sumanth. The saved run files supply the extra numbers (average top match score, median time per question); no new run and no new quota.

In Sumanth's words: produce a full dev.to draft of about 600 words with an honest null-result angle, and do not publish anything.

## Consequences
- Good: the claims match the data; no unmeasured number appears; free.
- Bad: a null result is a smaller story than a win. No claim that chunking changed the hit rate can be made, because nothing changed.
- Every draft must stay free of private files, keys and local-only paths, and the demo key stays "ask me".
- After publishing, the URL goes into the README and the landing page's "Write-up" button.

## Links
- Related: ADR 0024 (evaluation design), ADR 0032 (demo access)

## Addendum 2026-12-24: moved to Medium
The venue changed from dev.to to Medium (ADR 0035). The honest null-result angle and the numbers are unchanged.
