from typing import Annotated

import psycopg
from fastapi import Depends, FastAPI, HTTPException, Response, UploadFile

from app.config import get_settings
from app.db import get_conn
from app.embeddings import Embedder, EmbeddingRateLimitError, get_embedder
from app.ingestion import InvalidDocumentError, ingest_document, list_documents

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB keeps free-tier quota safe

app = FastAPI(title="DocChat API")

Conn = Annotated[psycopg.Connection, Depends(get_conn)]


def embedder_dependency() -> Embedder:
    return get_embedder(get_settings())


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/documents", status_code=201)
def upload_document(
    file: UploadFile,
    response: Response,
    conn: Conn,
    embedder: Annotated[Embedder, Depends(embedder_dependency)],
) -> dict:
    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "File is larger than 10 MB.")
    settings = get_settings()
    try:
        result = ingest_document(
            conn,
            embedder,
            file.filename or "upload",
            data,
            settings.chunk_size,
            settings.chunk_overlap,
        )
    except InvalidDocumentError as exc:
        raise HTTPException(400, str(exc)) from exc
    except EmbeddingRateLimitError as exc:
        raise HTTPException(429, str(exc)) from exc
    if result.already_ingested:
        response.status_code = 200
    return {
        "id": result.document_id,
        "filename": result.filename,
        "chunks": result.chunk_count,
        "status": "already ingested" if result.already_ingested else "ingested",
    }


@app.get("/api/documents")
def get_documents(conn: Conn) -> list[dict]:
    return list_documents(conn)
