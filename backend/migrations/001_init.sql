-- 001_init.sql: documents, chunks (with 768-dim embeddings) and queries.
-- Safe to run more than once (IF NOT EXISTS everywhere).
-- Run: docker compose exec -T db psql -U docchat -d docchat < backend/migrations/001_init.sql

BEGIN;

CREATE EXTENSION IF NOT EXISTS vector;

-- One row per uploaded file. sha256 is unique so the same file is ingested once.
CREATE TABLE IF NOT EXISTS documents (
    id          bigserial PRIMARY KEY,
    filename    text        NOT NULL,
    file_type   text        NOT NULL CHECK (file_type IN ('pdf', 'txt', 'md')),
    page_count  integer     NOT NULL DEFAULT 1 CHECK (page_count >= 1),
    sha256      char(64)    NOT NULL UNIQUE,
    created_at  timestamptz NOT NULL DEFAULT now()
);

-- One row per chunk of text. Deleting a document deletes its chunks.
CREATE TABLE IF NOT EXISTS chunks (
    id           bigserial PRIMARY KEY,
    document_id  bigint      NOT NULL REFERENCES documents (id) ON DELETE CASCADE,
    page         integer     NOT NULL DEFAULT 1 CHECK (page >= 1),
    chunk_index  integer     NOT NULL CHECK (chunk_index >= 0),
    content      text        NOT NULL,
    embedding    vector(768) NOT NULL,
    UNIQUE (document_id, chunk_index)
);

-- No separate index on chunks.document_id: the UNIQUE (document_id, chunk_index)
-- index above starts with document_id, so it already serves lookups by document
-- and the ON DELETE CASCADE from documents. A second index would only add storage
-- and slow down inserts.

-- ADR 0005: HNSW, cosine distance (matches the <=> operator used in retrieval).
CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw_idx
    ON chunks USING hnsw (embedding vector_cosine_ops);

-- One row per question asked; feeds the stats page and feedback.
CREATE TABLE IF NOT EXISTS queries (
    id          bigserial PRIMARY KEY,
    question    text        NOT NULL,
    answer      text,
    latency_ms  integer,
    top_score   real,
    thumbs      smallint    CHECK (thumbs IN (1, -1)),
    created_at  timestamptz NOT NULL DEFAULT now()
);

COMMIT;
