# 0006. Migration tool: plain SQL files run with psql

- **Status:** Accepted
- **Date:** 2026-12-10 (Asia/Calcutta)
- **Notion task:** Database schema: migrations/001_init.sql (Order 4)
- **Decided by:** Sumanth

## Context
The schema must be applied locally (Docker), on Neon (task 24) and in CI (task 23). The project uses plain SQL with psycopg and no ORM, so there are no models to generate migrations from. The schema is small and will change rarely.

## Options
1. **Plain SQL files run through psql** - numbered files in `backend/migrations/`, written to be re-runnable (`IF NOT EXISTS`). Nothing to install; works the same locally, in CI and on Neon. No history table, so applying order and "already applied" are managed by hand.
2. **Small Python runner** - a script that applies files in order and records them in a table. Tracks what ran, but is extra code to write and test.
3. **Alembic** - full migration framework with versions and downgrades. Powerful, but heavy for three tables and mostly useful with an ORM.

## Decision
Option 1, plain SQL files run through `psql`. It is what `001_init.sql` already expects and is the simplest option.

## Consequences
- Good: no extra dependency or code; same command everywhere; the SQL is the documentation.
- Bad / risks: no applied-migrations table, so later files must be idempotent or run once by hand, and there are no automatic downgrades.
- Follow-ups: CI (task 23) and the Neon setup (task 24) run `psql "$DATABASE_URL" -f backend/migrations/001_init.sql`. If many migrations pile up, supersede this with a runner.

## Links
- Official docs: https://www.postgresql.org/docs/current/app-psql.html
- Related ADRs: [0005](0005-vector-index-hnsw.md)
