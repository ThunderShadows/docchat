# 0012. Tests use a separate throwaway `docchat_test` database

- **Status:** Accepted
- **Date:** 2026-12-16 (Asia/Calcutta)
- **Notion task:** Ingestion unit tests (no network) (Order 8)
- **Decided by:** Sumanth

## Context
Ingestion writes to Postgres and commits for real (ADR 0011), so its tests need a real database with pgvector. Tests must stay offline (fake embedder) and must not damage the dev database.

## Options
1. **Separate `docchat_test` database** - a session fixture creates it, applies `001_init.sql`, and drops it at the end; each test starts with emptied tables.
2. **Truncate tables in the dev database** - simplest, but a test run wipes dev data.
3. **Roll back a transaction per test** - fast, but the code under test commits its own transaction, so it does not fit.

## Decision
Option 1: "using option 1: a separate docchat_test database". The fixture drops and recreates `docchat_test` on the same server as `DATABASE_URL`, runs the real migration, and drops it afterwards. Tests fail loudly if no Postgres is reachable (no silent skip).

## Consequences
- Good: dev data is never touched; the real migration is exercised on every run; same shape CI needs.
- Bad / risks: tests need `docker compose up -d` locally. CI needs a pgvector service container (task 21). Creating a database per session adds about a second.
- Follow-ups: add the pgvector service to the GitHub Actions workflow (task 21).

## Links
- Official docs: https://docs.pytest.org/en/stable/how-to/fixtures.html , https://www.psycopg.org/psycopg3/docs/basic/usage.html
- Related ADRs: [0006](0006-migration-tool-plain-sql.md), [0011](0011-connection-per-request.md)
