"""Retrieval: the chunks closest to a question by cosine distance (ADR 0013)."""

from dataclasses import dataclass

import psycopg
from pgvector import Vector

from app.embeddings import Embedder


@dataclass(frozen=True)
class Hit:
    chunk_id: int
    document_id: int
    filename: str
    page: int
    text: str
    score: float  # cosine similarity, 1 - distance; higher is closer


def retrieve(
    conn: psycopg.Connection,
    embedder: Embedder,
    question: str,
    k: int = 5,
    min_score: float | None = None,
) -> list[Hit]:
    """Return up to `k` chunks nearest to `question`, best first.

    `min_score` drops weaker hits after the query, so fewer than `k` (even
    none) can come back; callers must handle an empty list.
    """
    if k < 1:
        raise ValueError("k must be at least 1")

    query_vector = Vector(embedder.embed_query(question))
    # `<=>` is cosine distance. Ordering by it is what the HNSW index serves.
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
