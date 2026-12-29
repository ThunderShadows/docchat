-- 002_hybrid_search.sql: full-text column and GIN index on chunks.content for hybrid search.
-- Additive only and safe to run more than once. The 'english' configuration must match the query.
-- Run: docker compose exec -T db psql -U docchat -d docchat < backend/migrations/002_hybrid_search.sql

BEGIN;

ALTER TABLE chunks
    ADD COLUMN IF NOT EXISTS content_tsv tsvector
    GENERATED ALWAYS AS (to_tsvector('english', content)) STORED;

CREATE INDEX IF NOT EXISTS chunks_content_tsv_idx
    ON chunks USING gin (content_tsv);

COMMIT;
