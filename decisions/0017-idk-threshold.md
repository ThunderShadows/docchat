# 0017. "I don't know" threshold: drop weak hits, default min score 0.55

- **Status:** Accepted
- **Date:** 2026-12-17 (Asia/Calcutta)
- **Notion task:** "I don't know" threshold (Order 13)
- **Decided by:** Sumanth (behaviour and wording); default value set from a measurement he allowed me to run

## Context
Retrieval always returns the k nearest chunks, even for a question the documents do not cover. Sending those to the model costs quota and invites an invented answer. ADR 0013 already gave `retrieve` an optional `min_score`, and ADR 0015 defined the zero-hit path (no model call, empty sources, one fixed message, queries row still written). The open question was where the cut-off applies and what the number is.

## Options
a. **Filter every hit below the threshold**; if none are left, take the zero-hit path. Reuses what exists.
b. Gate only on the best hit's score; if it passes, send all k hits (including weak ones).
c. A two-tier rule: a hard floor plus a relative gap to the best hit. More tuning than a demo needs.

## Decision
- Option a. Hits with `score < retrieval_min_score` are dropped inside `retrieve`; an empty result takes the existing zero-hit path: no LLM call, `sources` event with an empty list, one token with the existing text, `done`, and the `queries` row is written.
- Wording: the existing string is kept unchanged: "I don't know — that isn't covered in your documents." (no second message).
- Default `retrieval_min_score = 0.55`, set with the `RETRIEVAL_MIN_SCORE` environment variable. `None` still means "keep everything".
- The starting value was 0.35. I measured before accepting it and it was far too low (below).

### Measurement (2026-12-17, real `gemini-embedding-001` @768, chunk 800/100)
One short synthetic policy document (3 chunks) and 20 questions. Score = cosine similarity of the best chunk (top-1). About 21 free-tier embedding calls.

| Group | n | Top-1 score range |
| --- | --- | --- |
| On-topic (answered by the document) | 8 | 0.610 - 0.785 |
| Unrelated (France, bread, quantum computers, football, boiling point, poem) | 6 | 0.471 - 0.513 |
| Same domain, not in the document (CEO salary, email password, stock options, insurance, complaints, weekend hours) | 6 | 0.490 - 0.606 |

- The 0.35 starting value would have filtered nothing: even unrelated questions scored 0.47-0.51.
- 0.55 sits above the highest unrelated score (0.513, margin 0.037) and below the lowest on-topic score (0.610, margin 0.060).
- No threshold separates the same-domain group (up to 0.606) from on-topic questions (from 0.610). Those cases are left to the prompt's rule to say it does not know when the sources do not answer.

## Consequences
- Good: unrelated questions cost no LLM call and return the fixed message; the number is a setting, not a code change; the behaviour is covered offline with the fake embedder.
- Bad / risks:
  - One small document, 20 questions, one phrasing style. The number may be wrong for other documents (longer documents, other languages, scanned text). It is a calibrated default, not a proven constant; the M5 eval should re-measure it with a proper question set.
  - The margin below on-topic scores is 0.06. A vaguely worded real question can score lower and get a wrong "I don't know". Lower the value if that happens; a leaked weak hit is the cheaper failure, because the prompt still tells the model to say when the sources do not answer.
  - The threshold is specific to this embedding model and dimension; changing the embedder means re-measuring.
  - `queries.top_score` is `NULL` when every hit was filtered (the row stores the best kept hit), so the later stats average only covers answered questions.
- Follow-ups: re-measure in the eval (M5) with a labelled set; decide before the stats task whether to also store the best raw score of filtered questions.

## Links
- Related ADRs: [0013](0013-retrieval-function-shape.md), [0015](0015-ask-stream-design.md)
- Docs: https://ai.google.dev/gemini-api/docs/embeddings , https://github.com/pgvector/pgvector#querying
