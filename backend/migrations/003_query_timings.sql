-- 003_query_timings.sql: per-stage timings, the provider and the attempts for each question (ADR 0040).
-- Additive only: every column is nullable, and rows from before this migration keep NULLs.
-- latency_ms (001) stays the total. ttft_ms is measured at the server, at the first token.
-- Safe to run more than once.
-- Run: docker compose exec -T db psql -U docchat -d docchat < backend/migrations/003_query_timings.sql

BEGIN;

ALTER TABLE queries
    ADD COLUMN IF NOT EXISTS embed_ms integer,
    ADD COLUMN IF NOT EXISTS retrieve_ms integer,
    ADD COLUMN IF NOT EXISTS rerank_ms integer,
    ADD COLUMN IF NOT EXISTS ttft_ms integer,
    ADD COLUMN IF NOT EXISTS llm_ms integer,
    ADD COLUMN IF NOT EXISTS provider text,
    ADD COLUMN IF NOT EXISTS llm_attempts integer,
    ADD COLUMN IF NOT EXISTS llm_fallback boolean;

COMMIT;
