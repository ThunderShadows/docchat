import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from functools import lru_cache
from typing import Annotated, Literal

import psycopg
from fastapi import (
    APIRouter,
    Depends,
    FastAPI,
    HTTPException,
    Path,
    Response,
    UploadFile,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, StringConstraints, field_validator

from app.ask import start_ask
from app.auth import require_api_key
from app.config import get_settings
from app.db import get_conn
from app.embeddings import Embedder, EmbeddingRateLimitError, get_embedder
from app.ingestion import InvalidDocumentError, ingest_document, list_documents
from app.llm import Llm, LlmUnavailableError, get_llm
from app.rerank import Reranker, get_reranker
from app.stats import get_stats, set_thumbs
from app.timing import configure_timing_log

MAX_UPLOAD_BYTES = 10 * 1024 * 1024

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    configure_timing_log()
    if get_settings().auth_disabled:
        logger.warning("AUTH_DISABLED is true: the API key check is OFF (dev only)")
    yield


app = FastAPI(title="DocChat API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[get_settings().allowed_origin.rstrip("/")],
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["X-API-Key", "Content-Type"],
    allow_credentials=False,
)

api = APIRouter(prefix="/api", dependencies=[Depends(require_api_key)])

Conn = Annotated[psycopg.Connection, Depends(get_conn, scope="request")]


def embedder_dependency() -> Embedder:
    return get_embedder(get_settings())


@lru_cache
def _chat_model() -> Llm:
    return get_llm(get_settings())


def llm_dependency() -> Llm:
    return _chat_model()


@lru_cache
def _reranker() -> Reranker | None:
    return get_reranker(get_settings())


def reranker_dependency() -> Reranker | None:
    return _reranker()


MAX_BIGINT = 2**63 - 1


class FeedbackRequest(BaseModel):
    thumbs: Literal[1, -1]

    @field_validator("thumbs", mode="before")
    @classmethod
    def _only_real_integers(cls, value: object) -> object:
        if isinstance(value, bool | float):
            raise ValueError("thumbs must be the integer 1 or -1")  # noqa: TRY004
        return value


class AskRequest(BaseModel):
    question: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)
    ]


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@api.post("/documents", status_code=201)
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


@api.get("/documents")
def get_documents(conn: Conn) -> list[dict]:
    return list_documents(conn)


@api.post("/ask")
def ask(
    body: AskRequest,
    conn: Conn,
    embedder: Annotated[Embedder, Depends(embedder_dependency)],
    llm: Annotated[Llm, Depends(llm_dependency)],
    reranker: Annotated[Reranker | None, Depends(reranker_dependency)],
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
            mode=settings.retrieval_mode,
            candidates=settings.hybrid_candidates,
            rrf_k=settings.rrf_k,
            reranker=reranker,
            rerank_candidates=settings.rerank_candidates,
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


@api.post("/queries/{query_id}/feedback")
def post_feedback(
    query_id: Annotated[int, Path(ge=1, le=MAX_BIGINT)],
    body: FeedbackRequest,
    conn: Conn,
) -> dict:
    """Rate an answer; the last vote wins (ADR 0018)."""
    if not set_thumbs(conn, query_id, body.thumbs):
        raise HTTPException(404, "Query not found.")
    return {"id": query_id, "thumbs": body.thumbs}


@api.get("/stats")
def read_stats(conn: Conn) -> dict:
    return get_stats(conn)


app.include_router(api)
