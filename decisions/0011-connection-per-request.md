# 0011. Database connections: one per request, one transaction per file

- **Status:** Accepted
- **Date:** 2026-12-12 (Asia/Calcutta)
- **Notion task:** Ingest and list: POST/GET /api/documents with SHA-256 dedupe (Order 7)
- **Decided by:** Sumanth

## Context
With sync endpoints (ADR 0010), each request needs a database connection and ingestion needs an all-or-nothing write. Neon's free tier limits connections and suspends idle compute, and its real behaviour has not been measured yet.

## Options
1. **One connection per request behind a single `get_conn` dependency** - opens `psycopg.connect(DATABASE_URL)` for the request and closes it. Simplest and no stale connections. Costs a connection setup per request (small locally, larger over TLS to Neon).
2. **A small pool from the start** (`psycopg_pool.ConnectionPool` via FastAPI lifespan) - faster and caps connections, but needs an extra package, lifespan code, and stale-connection handling on Neon.

## Decision
Option 1. `get_conn` is a FastAPI dependency that uses `yield`, opening `psycopg.connect(...)` per request and closing it afterwards. It calls `register_vector(conn)` from the `pgvector` package so numpy arrays and `pgvector.Vector` values can be passed to vector columns without hand-building `'[0.1, ...]'` strings. Ingestion order: embed first, then one transaction per file (`with conn.transaction():`) inserting the document and its chunks. Duplicates are detected with `INSERT ... ON CONFLICT (sha256) DO NOTHING RETURNING id`, where no returned row means "already ingested". A pool and `prepare_threshold` stay parked for tasks 24 and 25.

## Consequences
- Good: simple and correct now; `get_conn` is the single place that opens connections, so moving to a pool later changes one function. Embedding before the transaction means a slow Gemini call never holds a transaction open, and a failure saves nothing. The unique `sha256` constraint makes duplicate detection safe even if two uploads race.
- Bad / risks: each request pays a connection setup, which may be noticeable against Neon. A burst of requests could open many connections. `register_vector` needs the `vector` extension to exist in the database, so it fails on a database that has not run the migration. It adds a small cost to each connection.
- Follow-ups: install `psycopg[binary]`, `pgvector` (which brings numpy) and `python-multipart`, then re-freeze. Write a test that confirms what types can be passed as vectors, including whether a plain list works in `<=>` comparisons or needs a `::vector` cast. At deploy (tasks 24 and 25), decide on a pool, and on `prepare_threshold=None` if Neon's pooled endpoint (PgBouncer) is used.

## Links
- Official docs: https://www.psycopg.org/psycopg3/docs/basic/transactions.html , https://www.psycopg.org/psycopg3/docs/advanced/pool.html , https://fastapi.tiangolo.com/tutorial/dependencies/dependencies-with-yield/ , https://github.com/pgvector/pgvector-python
- Related ADRs: [0005](0005-vector-index-hnsw.md), [0006](0006-migration-tool-plain-sql.md), [0009](0009-embedder-interface-and-rate-limits.md), [0010](0010-sync-endpoints-and-driver.md)

## Note 2026-12-16 (verified while implementing task 7)
- `pgvector` does not depend on numpy. We pass `Vector(list)` and it works with no numpy installed (the Consequences line above that says `pgvector` brings numpy is wrong).
- A plain Python list fails in a `<=>` comparison: `operator does not exist: vector <=> double precision[]`. Wrapping it as `Vector(list)` or casting with `%s::vector` works. Retrieval (task 9) will need this.
- `get_conn` opens the connection with `autocommit=True`, so `with conn.transaction():` is a real BEGIN/COMMIT and not a savepoint inside a hidden transaction.
