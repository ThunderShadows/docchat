# 0010. Sync endpoints and sync psycopg

- **Status:** Accepted
- **Date:** 2026-12-12 (Asia/Calcutta)
- **Notion task:** Ingest and list: POST/GET /api/documents with SHA-256 dedupe (Order 7)
- **Decided by:** Sumanth

## Context
The API must ingest uploads and later stream answers. The core steps already written are blocking: pypdf, the text splitter and the LangChain-based `GeminiEmbedder` (sync `embed_documents`). FastAPI runs a plain `def` endpoint in a thread pool, so blocking calls there do not freeze the server, while the same calls inside `async def` would. psycopg 3 supports both sync and async.

## Options
1. **Sync endpoints + sync psycopg** - `def` endpoints, plain `psycopg.connect()`, a sync generator for SSE. Simplest to write, debug and test (`TestClient`). Each request holds a worker thread (default pool about 40).
2. **Async endpoints + async psycopg** - `async def`, `AsyncConnection`, `await`. Handles many concurrent connections with fewer threads, but the blocking libraries must be wrapped in threads, more traps (missed `await`), and tests need async tooling.
3. **Mixed** - sync by default, async only for the SSE stream. Concurrency where streaming needs it, but two styles in one codebase.

## Decision
Option 1: `def` endpoints, sync psycopg, and a sync generator for the SSE stream of `/api/ask`. Reason: every step blocks (PDF parsing, splitting, embedding, the database), so async would only add thread wrappers. Revisit option 3 only if streaming concurrency becomes a problem.

## Consequences
- Good: simplest code and tests; matches the libraries in use; one style everywhere.
- Bad / risks: a sync SSE stream holds a worker thread for the whole answer. That is fine at demo scale on one free Render instance. If it ever becomes a problem, switching only the `/api/ask` endpoint to option 3 is a small change.
- Follow-ups: install `psycopg[binary]` for the driver. Connection management (per request or pool) is decided separately in the next ADR.

## Links
- Official docs: https://fastapi.tiangolo.com/async/ , https://www.psycopg.org/psycopg3/docs/basic/usage.html , https://fastapi.tiangolo.com/advanced/custom-response/
- Related ADRs: [0009](0009-embedder-interface-and-rate-limits.md)
