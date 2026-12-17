from functools import lru_cache
from typing import Annotated

import psycopg
from fastapi import Depends, FastAPI, HTTPException, Response, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, StringConstraints

from app.ask import start_ask
from app.config import get_settings
from app.db import get_conn
from app.embeddings import Embedder, EmbeddingRateLimitError, get_embedder
from app.ingestion import InvalidDocumentError, ingest_document, list_documents
from app.llm import Llm, LlmUnavailableError, get_llm

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB keeps free-tier quota safe

app = FastAPI(title="DocChat API")

# scope="request": FastAPI closes the connection after the response has been
# sent. A streamed answer reads and writes the database while it streams, so
# the default "function" scope (close before sending) would break it.
Conn = Annotated[psycopg.Connection, Depends(get_conn, scope="request")]


def embedder_dependency() -> Embedder:
    return get_embedder(get_settings())


@lru_cache
def _chat_model() -> Llm:
    return get_llm(get_settings())  # built once, so HTTP clients are reused


def llm_dependency() -> Llm:
    return _chat_model()


class AskRequest(BaseModel):
    question: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)
    ]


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


@app.post("/api/ask")
def ask(
    body: AskRequest,
    conn: Conn,
    embedder: Annotated[Embedder, Depends(embedder_dependency)],
    llm: Annotated[Llm, Depends(llm_dependency)],
) -> StreamingResponse:
    settings = get_settings()
    try:
        stream = start_ask(
            conn,
            embedder,
            llm,
            body.question,
            settings.retrieval_k,
            settings.retrieval_min_score,
        )
    except EmbeddingRateLimitError as exc:
        raise HTTPException(429, str(exc)) from exc
    except LlmUnavailableError as exc:
        raise HTTPException(503, str(exc)) from exc
    return StreamingResponse(
        stream.events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
