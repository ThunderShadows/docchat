"""Retrieval: the chunks closest to a question by cosine distance (ADR 0013).

Hybrid mode (ADR 0038) also asks Postgres full-text search, merges the two ranked lists
with reciprocal rank fusion, drops every candidate whose raw cosine is below the minimum
score, and only then keeps the top `k`.
"""

from dataclasses import dataclass
from typing import Literal

import psycopg
from pgvector import Vector

from app.embeddings import Embedder

RetrievalMode = Literal["vector", "hybrid"]

LEXICAL_QUERY_SQL = (
    "NULLIF(replace(plainto_tsquery('english', %(text)s)::text, ' & ', ' | '), '')"
    "::tsquery"
)

HYBRID_SQL = f"""
WITH q AS (
    SELECT {LEXICAL_QUERY_SQL} AS tsq
),
semantic AS (
    SELECT c.id,
           row_number() OVER (ORDER BY c.embedding <=> %(vector)s::vector, c.id) AS rank
    FROM chunks c
    ORDER BY c.embedding <=> %(vector)s::vector, c.id
    LIMIT %(candidates)s
),
lexical AS (
    SELECT c.id,
           row_number() OVER (
               ORDER BY ts_rank_cd(c.content_tsv, q.tsq) DESC, c.id
           ) AS rank
    FROM chunks c, q
    WHERE q.tsq IS NOT NULL AND c.content_tsv @@ q.tsq
    ORDER BY ts_rank_cd(c.content_tsv, q.tsq) DESC, c.id
    LIMIT %(candidates)s
),
fused AS (
    SELECT id, sum(1.0 / (%(rrf_k)s + rank))::float8 AS rrf_score
    FROM (
        SELECT id, rank FROM semantic
        UNION ALL
        SELECT id, rank FROM lexical
    ) ranked
    GROUP BY id
)
SELECT c.id, c.document_id, d.filename, c.page, c.content,
       1 - (c.embedding <=> %(vector)s::vector) AS score, f.rrf_score
FROM fused f
JOIN chunks c ON c.id = f.id
JOIN documents d ON d.id = c.document_id
WHERE %(min_score)s::float8 IS NULL
   OR 1 - (c.embedding <=> %(vector)s::vector) >= %(min_score)s::float8
ORDER BY f.rrf_score DESC, c.id
LIMIT %(k)s
"""


@dataclass(frozen=True)
class Hit:
    chunk_id: int
    document_id: int
    filename: str
    page: int
    text: str
    score: float
    rrf_score: float | None = None
    rerank_score: float | None = None


def retrieve(
    conn: psycopg.Connection,
    embedder: Embedder,
    question: str,
    k: int = 5,
    min_score: float | None = None,
    *,
    mode: RetrievalMode = "vector",
    candidates: int = 20,
    rrf_k: int = 60,
) -> list[Hit]:
    """Return up to `k` chunks for `question`, best first.

    `score` is always the raw cosine similarity. In "vector" mode the chunks are the
    nearest by cosine and `min_score` drops weaker hits after the query. In "hybrid"
    mode the order is the RRF order (`rrf_score`, used only for ordering) and `min_score`
    is applied to the raw cosine of every candidate before the cut to `k`. Either way
    fewer than `k` (even none) can come back; callers must handle an empty list.
    """
    if k < 1:
        raise ValueError("k must be at least 1")
    if mode not in ("vector", "hybrid"):
        raise ValueError(f"unknown retrieval mode {mode!r}")
    if candidates < 1 or rrf_k < 1:
        raise ValueError("candidates and rrf_k must be at least 1")

    query_vector = Vector(embedder.embed_query(question))

    if mode == "hybrid":
        rows = conn.execute(
            HYBRID_SQL,
            {
                "text": question,
                "vector": query_vector,
                "candidates": candidates,
                "rrf_k": rrf_k,
                "min_score": min_score,
                "k": k,
            },
        ).fetchall()
        return [Hit(*row) for row in rows]

    rows = conn.execute(
        """
        SELECT c.id, c.document_id, d.filename, c.page, c.content,
               1 - (c.embedding <=> %s) AS score
        FROM chunks c
        JOIN documents d ON d.id = c.document_id
        ORDER BY c.embedding <=> %s
        LIMIT %s
        """,
        (query_vector, query_vector, k),
    ).fetchall()

    hits = [Hit(*row) for row in rows]
    if min_score is not None:
        hits = [h for h in hits if h.score >= min_score]
    return hits
