# 0013. Retrieval: `retrieve()` embeds the question and returns `Hit` objects

- **Status:** Accepted
- **Date:** 2026-12-16 (Asia/Calcutta)
- **Notion task:** Retrieval: top 5 by cosine distance (Order 9)
- **Decided by:** Sumanth

## Context
The prompt builder, the citations (task 11) and the eval (task 18) all consume what retrieval returns, so its shape matters. Retrieval is one SQL query ordered by cosine distance, served by the HNSW index (ADR 0005), with the query vector wrapped as `Vector(...)` (ADR 0011).

## Options
1. **`retrieve(conn, embedder, question, k=5) -> list[Hit]`** - embeds the question itself, returns a frozen dataclass per chunk. Callers pass only the question; the shape is explicit.
2. **`retrieve(conn, query_vector, k)`** - caller embeds. Flexible for tests, but every caller repeats the embed step.
3. **Plain dicts or tuples** - least code, but field names become implicit and the prompt and citations depend on key spelling.

## Decision
Option 1: "Go with option A." `retrieve(conn, embedder, question, k=5) -> list[Hit]` lives in `retrieval.py`. `Hit` is a frozen dataclass with `chunk_id`, `document_id`, `filename`, `page`, `text` and `score`. It embeds the question itself, runs one query `ORDER BY embedding <=> %s LIMIT k` with the vector wrapped as `Vector(...)`, computes `score = 1 - distance`, and joins `documents` for the filename. `k` and an optional `min_score` are configurable through `Settings` (`retrieval_k`, `retrieval_min_score`) so the eval can vary them without editing code.

## Consequences
- Good: callers pass only the question; the prompt and citations get a stable, typed shape; tests pass a stored chunk's text with the fake embedder; the eval can vary `k` and `min_score` from settings.
- Bad / risks: a test that wants a specific vector must go through the embedder. `min_score` is applied after the query (in Python), so it can return fewer than `k` hits; that is intended, and the answer step must handle zero hits. The score is cosine similarity in 0 to 1 only for non-negative-correlated vectors, and can be lower for unrelated text; do not treat it as a probability.
- Follow-ups: `retrieve` takes `k` and `min_score` as parameters; the ask endpoint (task 10) passes the `Settings` values. Revisit the `min_score` default after the eval (task 18).

## Links
- Official docs: https://github.com/pgvector/pgvector#querying , https://github.com/pgvector/pgvector#hnsw
- Related ADRs: [0005](0005-vector-index-hnsw.md), [0009](0009-embedder-interface-and-rate-limits.md), [0011](0011-connection-per-request.md)
