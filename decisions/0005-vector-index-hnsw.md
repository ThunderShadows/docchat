# 0005. Vector index: HNSW with cosine operators

- **Status:** Accepted
- **Date:** 2026-12-09 (Asia/Calcutta)
- **Notion task:** Database schema: migrations/001_init.sql (Order 4)
- **Decided by:** Sumanth

## Context
`chunks.embedding` is `vector(768)` and retrieval orders by cosine distance (`<=>`) to return the top 5 chunks. The task requires an index on this column, the migration runs before any data exists, and the free Neon database has 1 GB of storage.

## Options
1. **HNSW** - layered graph search. Good speed and recall without tuning; works on an empty table and stays correct as rows arrive. Slower to build and the largest index.
2. **IVFFlat** - clusters vectors into lists and searches the nearest few (probes). Faster to build and smaller, but its clusters come from the data present at build time, so it should be created after loading data and may need rebuilding. Recall depends on `lists` and `probes`.
3. **No index (exact scan)** - 100% exact and nothing to tune, but slows as chunks grow and does not meet the task's "HNSW index exists".

## Decision
Option 1, HNSW with `vector_cosine_ops`, using pgvector's defaults (`m = 16`, `ef_construction = 64`). Chosen mainly because the migration runs on an empty table, where HNSW works and IVFFlat does not, and because it matches the architecture in the project plan.

## Consequences
- Good: one line in the migration; no "build after data" step; fits cosine search.
- Bad / risks: larger index than IVFFlat (small at demo scale); approximate results, so recall could in principle be below 100%; inserts are slightly slower.
- Follow-ups: `CREATE INDEX ... USING hnsw (embedding vector_cosine_ops)` in `migrations/001_init.sql`. Revisit `hnsw.ef_search` or the build parameters only if the eval shows a recall problem. Next decision for this task: migration tool.

## Links
- Official docs: https://github.com/pgvector/pgvector , https://www.postgresql.org/docs/current/indexes-intro.html
- Related ADRs: [0003](0003-embedding-model.md)
