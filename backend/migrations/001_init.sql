BEGIN;

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    id          bigserial PRIMARY KEY,
    filename    text        NOT NULL,
    file_type   text        NOT NULL CHECK (file_type IN ('pdf', 'txt', 'md')),
    page_count  integer     NOT NULL DEFAULT 1 CHECK (page_count >= 1),
    sha256      char(64)    NOT NULL UNIQUE,
    created_at  timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS chunks (
    id           bigserial PRIMARY KEY,
    document_id  bigint      NOT NULL REFERENCES documents (id) ON DELETE CASCADE,
    page         integer     NOT NULL DEFAULT 1 CHECK (page >= 1),
    chunk_index  integer     NOT NULL CHECK (chunk_index >= 0),
    content      text        NOT NULL,
    embedding    vector(768) NOT NULL,
    UNIQUE (document_id, chunk_index)
);

CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw_idx
    ON chunks USING hnsw (embedding vector_cosine_ops);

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
