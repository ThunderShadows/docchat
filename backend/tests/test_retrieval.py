"""Retrieval tests. Offline: fake embedder, throwaway `docchat_test` database."""

import psycopg
import pytest

from app.embeddings import FakeEmbedder
from app.ingestion import ingest_document
from app.retrieval import Hit, retrieve

PARAGRAPHS = [
    "Cats sleep for most of the day and hunt at dusk, using whiskers to sense space.",
    "Dogs were domesticated from wolves and read human gestures better than apes do.",
    "Birds migrate along fixed flyways, guided by the sun, stars and magnetic field.",
    "Bees tell hive mates where flowers are with a waggle dance that encodes distance.",
    "Octopuses have three hearts and can squeeze through any gap larger than their beak.",
    "Whales sing songs that travel hundreds of kilometres through the deep ocean.",
]
DOC = "\n\n".join(PARAGRAPHS).encode()


@pytest.fixture
def embedder() -> FakeEmbedder:
    return FakeEmbedder()


@pytest.fixture
def stored(db: psycopg.Connection, embedder: FakeEmbedder) -> list[str]:
    """Ingest one document so that each paragraph becomes exactly one chunk."""
    ingest_document(db, embedder, "animals.txt", DOC, chunk_size=120, chunk_overlap=0)
    rows = db.execute("SELECT content FROM chunks ORDER BY chunk_index").fetchall()
    texts = [r[0] for r in rows]
    assert texts == PARAGRAPHS  # the chunking this test relies on
    return texts


def test_exact_chunk_text_returns_that_chunk_first(
    db: psycopg.Connection, embedder: FakeEmbedder, stored: list[str]
) -> None:
    for target in stored:
        hits = retrieve(db, embedder, target)

        assert hits[0].text == target
        assert hits[0].score == pytest.approx(1.0, abs=1e-6)


def test_returns_hit_with_filename_page_and_ids(
    db: psycopg.Connection, embedder: FakeEmbedder, stored: list[str]
) -> None:
    hit = retrieve(db, embedder, stored[2], k=1)[0]

    assert isinstance(hit, Hit)
    assert hit.filename == "animals.txt"
    assert hit.page == 1
    assert hit.document_id == 1
    chunk_id = db.execute(
        "SELECT id FROM chunks WHERE content = %s", (stored[2],)
    ).fetchone()[0]
    assert hit.chunk_id == chunk_id


def test_default_k_is_five_and_scores_are_descending(
    db: psycopg.Connection, embedder: FakeEmbedder, stored: list[str]
) -> None:
    hits = retrieve(db, embedder, stored[0])

    assert len(hits) == 5  # six chunks stored, default k=5
    scores = [h.score for h in hits]
    assert scores == sorted(scores, reverse=True)


def test_k_limits_the_number_of_hits(
    db: psycopg.Connection, embedder: FakeEmbedder, stored: list[str]
) -> None:
    assert len(retrieve(db, embedder, stored[0], k=2)) == 2
    assert len(retrieve(db, embedder, stored[0], k=50)) == len(stored)


def test_min_score_drops_weaker_hits(
    db: psycopg.Connection, embedder: FakeEmbedder, stored: list[str]
) -> None:
    hits = retrieve(db, embedder, stored[0], min_score=0.99)

    assert [h.text for h in hits] == [stored[0]]  # only the exact match survives


def test_empty_database_returns_no_hits(
    db: psycopg.Connection, embedder: FakeEmbedder
) -> None:
    assert retrieve(db, embedder, "anything") == []


def test_k_below_one_is_rejected(
    db: psycopg.Connection, embedder: FakeEmbedder
) -> None:
    with pytest.raises(ValueError):
        retrieve(db, embedder, "anything", k=0)
