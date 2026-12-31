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
