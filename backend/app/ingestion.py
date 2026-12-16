"""Ingest a document: hash, dedupe, chunk, embed, store (ADR 0010, 0011)."""

import hashlib
from dataclasses import dataclass
from pathlib import PurePath

import psycopg
from pgvector import Vector
from pypdf.errors import PyPdfError

from app.chunking import chunk_pages, extract_pages
from app.embeddings import Embedder


class InvalidDocumentError(ValueError):
    """The file cannot be ingested (unsupported type, unreadable, or no text)."""


@dataclass(frozen=True)
class IngestResult:
    document_id: int
    filename: str
    chunk_count: int
    already_ingested: bool


def _find_existing(conn: psycopg.Connection, digest: str) -> IngestResult | None:
    row = conn.execute(
        """
        SELECT d.id, d.filename, count(c.id)
        FROM documents d LEFT JOIN chunks c ON c.document_id = d.id
        WHERE d.sha256 = %s
        GROUP BY d.id
        """,
        (digest,),
    ).fetchone()
    if row is None:
        return None
    return IngestResult(row[0], row[1], row[2], already_ingested=True)


def ingest_document(
    conn: psycopg.Connection,
    embedder: Embedder,
    filename: str,
    data: bytes,
    chunk_size: int,
    chunk_overlap: int,
) -> IngestResult:
    digest = hashlib.sha256(data).hexdigest()

    # Cheap check first so a repeat upload never spends embedding quota.
    existing = _find_existing(conn, digest)
    if existing is not None:
        return existing

    try:
        pages = extract_pages(filename, data)
    except PyPdfError as exc:
        raise InvalidDocumentError("Could not read this PDF.") from exc
    except ValueError as exc:  # unsupported type or non-UTF-8 text
        raise InvalidDocumentError(str(exc)) from exc

    chunks = chunk_pages(pages, chunk_size, chunk_overlap)
    if not chunks:
        raise InvalidDocumentError("No extractable text found in this file.")

    # Embed BEFORE opening the transaction: a slow or failing Gemini call
    # never holds a transaction open, and a failure saves nothing.
    vectors = embedder.embed_documents([c.text for c in chunks])

    file_type = PurePath(filename).suffix.lower().lstrip(".")
    with conn.transaction():
        row = conn.execute(
            """
            INSERT INTO documents (filename, file_type, page_count, sha256)
            VALUES (%s, %s, %s, %s)
            ON CONFLICT (sha256) DO NOTHING
            RETURNING id
            """,
            (filename, file_type, len(pages), digest),
        ).fetchone()
        if row is None:
            # Another request stored the same file while we were embedding.
            raced = _find_existing(conn, digest)
            assert raced is not None
            return raced
        document_id = row[0]
        with conn.cursor() as cur:
            cur.executemany(
                """
                INSERT INTO chunks (document_id, page, chunk_index, content, embedding)
                VALUES (%s, %s, %s, %s, %s)
                """,
                [
                    (document_id, c.page, c.index, c.text, Vector(v))
                    for c, v in zip(chunks, vectors, strict=True)
                ],
            )
    return IngestResult(document_id, filename, len(chunks), already_ingested=False)


def list_documents(conn: psycopg.Connection) -> list[dict]:
    rows = conn.execute(
        """
        SELECT d.id, d.filename, d.file_type, d.page_count, count(c.id), d.created_at
        FROM documents d LEFT JOIN chunks c ON c.document_id = d.id
        GROUP BY d.id
        ORDER BY d.created_at DESC, d.id DESC
        """
    ).fetchall()
    return [
        {
            "id": r[0],
            "filename": r[1],
            "file_type": r[2],
            "pages": r[3],
            "chunks": r[4],
            "created_at": r[5].isoformat(),
        }
        for r in rows
    ]
