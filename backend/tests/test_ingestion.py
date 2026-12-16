"""Ingestion API tests. Offline: fake embedder, throwaway `docchat_test` database."""

from collections.abc import Iterator

import psycopg
import pytest
from fastapi.testclient import TestClient
from pdf_helpers import make_pdf

from app.embeddings import EmbeddingRateLimitError
from app.main import app, embedder_dependency

DOCUMENTS = "/api/documents"
TEXT = ("Alpha beta gamma delta. " * 120).encode()  # ~2.9k chars -> several chunks


def upload(client: TestClient, name: str, data: bytes):
    return client.post(DOCUMENTS, files={"file": (name, data)})


def count(db: psycopg.Connection, table: str) -> int:
    return db.execute(f"SELECT count(*) FROM {table}").fetchone()[0]


def test_same_file_twice_creates_one_document(
    client: TestClient, db: psycopg.Connection
) -> None:
    first = upload(client, "notes.txt", TEXT)
    second = upload(client, "notes.txt", TEXT)

    assert first.status_code == 201
    assert first.json()["status"] == "ingested"
    assert second.status_code == 200
    assert second.json()["status"] == "already ingested"
    assert second.json()["id"] == first.json()["id"]
    assert count(db, "documents") == 1


def test_same_content_under_another_name_is_a_duplicate(
    client: TestClient, db: psycopg.Connection
) -> None:
    first = upload(client, "a.txt", TEXT)
    second = upload(client, "renamed.md", TEXT)

    assert second.json()["status"] == "already ingested"
    assert second.json()["id"] == first.json()["id"]
    assert count(db, "documents") == 1


def test_chunk_count_in_db_matches_response(
    client: TestClient, db: psycopg.Connection
) -> None:
    body = upload(client, "notes.txt", TEXT).json()

    assert body["chunks"] > 1
    assert count(db, "chunks") == body["chunks"]
    assert upload(client, "notes.txt", TEXT).json()["chunks"] == body["chunks"]
    assert count(db, "chunks") == body["chunks"]  # the repeat added nothing


def test_list_documents_returns_name_type_pages_and_chunks(
    client: TestClient,
) -> None:
    pdf = make_pdf(["Page one about cats.", "Page two about dogs.", "Page three."])
    txt_body = upload(client, "notes.txt", TEXT).json()
    pdf_body = upload(client, "report.pdf", pdf).json()

    response = client.get(DOCUMENTS)

    assert response.status_code == 200
    by_name = {d["filename"]: d for d in response.json()}
    assert set(by_name) == {"notes.txt", "report.pdf"}
    assert by_name["notes.txt"]["file_type"] == "txt"
    assert by_name["notes.txt"]["pages"] == 1
    assert by_name["notes.txt"]["chunks"] == txt_body["chunks"]
    assert by_name["report.pdf"]["file_type"] == "pdf"
    assert by_name["report.pdf"]["pages"] == 3
    assert by_name["report.pdf"]["chunks"] == pdf_body["chunks"]


def test_list_is_empty_before_any_upload(client: TestClient) -> None:
    assert client.get(DOCUMENTS).json() == []


def test_corrupt_pdf_returns_400_and_stores_nothing(
    client: TestClient, db: psycopg.Connection
) -> None:
    response = upload(client, "broken.pdf", b"this is not a pdf")

    assert response.status_code == 400
    assert "PDF" in response.json()["detail"]
    assert count(db, "documents") == 0


def test_unsupported_type_returns_400(client: TestClient) -> None:
    response = upload(client, "letter.docx", b"anything")

    assert response.status_code == 400
    assert "Unsupported" in response.json()["detail"]


def test_file_without_text_returns_400(client: TestClient) -> None:
    response = upload(client, "empty.txt", b"   \n  ")

    assert response.status_code == 400
    assert "No extractable text" in response.json()["detail"]


@pytest.fixture
def rate_limited_embedder() -> Iterator[None]:
    class Limited:
        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            raise EmbeddingRateLimitError("rate-limited, try again in a minute")

        def embed_query(self, text: str) -> list[float]:
            raise EmbeddingRateLimitError("rate-limited, try again in a minute")

    app.dependency_overrides[embedder_dependency] = lambda: Limited()
    yield
    app.dependency_overrides.pop(embedder_dependency, None)


def test_rate_limit_returns_429_and_saves_nothing(
    client: TestClient, db: psycopg.Connection, rate_limited_embedder: None
) -> None:
    response = upload(client, "notes.txt", TEXT)

    assert response.status_code == 429
    assert "rate-limited" in response.json()["detail"]
    assert count(db, "documents") == 0
    assert count(db, "chunks") == 0
