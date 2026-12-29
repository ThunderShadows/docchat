"""Hybrid retrieval tests (ADR 0038). Offline: hand-made vectors, throwaway `docchat_test` database."""

import psycopg
import pytest
from pgvector import Vector

from app.config import get_settings
from app.retrieval import LEXICAL_QUERY_SQL, retrieve

DIM = 768


def unit(index: int) -> list[float]:
    vector = [0.0] * DIM
    vector[index] = 1.0
    return vector


def mix(first: float, second: float) -> list[float]:
    vector = [0.0] * DIM
    vector[0], vector[1] = first, second
    return vector


class FixedEmbedder:
    def __init__(self, vector: list[float]) -> None:
        self.vector = vector

    def embed_query(self, text: str) -> list[float]:
        return self.vector


@pytest.fixture
def chunks(db: psycopg.Connection) -> dict[str, int]:
    """A: cosine 1.0 to e0. B: cosine 0.0 and the only chunk with 'rareterm'. C: cosine 0.8."""
    document_id = db.execute(
        "INSERT INTO documents (filename, file_type, page_count, sha256) "
        "VALUES ('t.txt', 'txt', 1, %s) RETURNING id",
        ("a" * 64,),
    ).fetchone()[0]
    ids: dict[str, int] = {}
    rows = [
        ("A", "plain words about cats", unit(0)),
        ("B", "the rareterm appears only here", unit(1)),
        ("C", "more plain words about dogs", mix(0.8, 0.6)),
    ]
    for index, (name, content, embedding) in enumerate(rows):
        ids[name] = db.execute(
            "INSERT INTO chunks (document_id, page, chunk_index, content, embedding) "
            "VALUES (%s, 1, %s, %s, %s) RETURNING id",
            (document_id, index, content, Vector(embedding)),
        ).fetchone()[0]
    return ids


def lexemes(db: psycopg.Connection, text: str) -> str | None:
    return db.execute(f"SELECT {LEXICAL_QUERY_SQL}::text", {"text": text}).fetchone()[0]


def document_lexemes(db: psycopg.Connection, text: str) -> str:
    return db.execute("SELECT to_tsvector('english', %s)::text", (text,)).fetchone()[0]


def test_default_mode_is_vector() -> None:
    assert get_settings().retrieval_mode == "vector"


def test_offset_and_error_code_tokens_become_the_lexemes_in_adr_0038(
    db: psycopg.Connection,
) -> None:
    assert document_lexemes(db, "-00:00") == "'-00':1 '00':2"
    assert lexemes(db, "-00:00") == "'-00' | '00'"
    assert document_lexemes(db, "E501") == "'e501':1"
    assert lexemes(db, "E501") == "'e501'"


def test_the_query_joins_stopword_stripped_lexemes_with_or(
    db: psycopg.Connection,
) -> None:
    assert lexemes(db, "What does the docstring say about import?") == (
        "'docstr' | 'say' | 'import'"
    )


def test_dunder_and_tag_tokens_have_no_lexemes(db: psycopg.Connection) -> None:
    assert lexemes(db, "__all__") is None
    assert lexemes(db, "<lambda>") is None


def test_a_keyword_hit_outranks_the_nearest_vector_hit(
    db: psycopg.Connection, chunks: dict[str, int]
) -> None:
    embedder = FixedEmbedder(unit(0))

    vector_first = retrieve(db, embedder, "rareterm", k=1)[0]
    hybrid_first = retrieve(db, embedder, "rareterm", k=1, mode="hybrid")[0]

    assert vector_first.chunk_id == chunks["A"]
    assert hybrid_first.chunk_id == chunks["B"]
    assert hybrid_first.score == pytest.approx(0.0, abs=1e-6)
    assert hybrid_first.rrf_score == pytest.approx(1 / 61 + 1 / 63)


def test_vector_mode_hits_have_no_rrf_score(
    db: psycopg.Connection, chunks: dict[str, int]
) -> None:
    hits = retrieve(db, FixedEmbedder(unit(0)), "rareterm", k=3)

    assert [h.rrf_score for h in hits] == [None, None, None]


def test_the_minimum_score_filters_raw_cosine_before_the_cut_to_k(
    db: psycopg.Connection, chunks: dict[str, int]
) -> None:
    """Cut first would give [B, A] and drop B: one source. Filter first keeps two."""
    hits = retrieve(
        db, FixedEmbedder(unit(0)), "rareterm", k=2, min_score=0.55, mode="hybrid"
    )

    assert [h.chunk_id for h in hits] == [chunks["A"], chunks["C"]]
    assert all(h.score >= 0.55 for h in hits)
    assert all(h.rrf_score is not None and h.rrf_score < 0.55 for h in hits)


def test_the_refused_set_is_the_same_as_vector_mode(
    db: psycopg.Connection, chunks: dict[str, int]
) -> None:
    embedder = FixedEmbedder(unit(2))

    vector = retrieve(db, embedder, "rareterm", k=5, min_score=0.55)
    hybrid = retrieve(db, embedder, "rareterm", k=5, min_score=0.55, mode="hybrid")

    assert vector == []
    assert hybrid == []


def test_a_question_with_no_lexemes_falls_back_to_the_vector_order(
    db: psycopg.Connection, chunks: dict[str, int]
) -> None:
    hits = retrieve(db, FixedEmbedder(unit(0)), "the", k=3, mode="hybrid")

    assert [h.chunk_id for h in hits] == [chunks["A"], chunks["C"], chunks["B"]]


def test_special_characters_in_the_question_do_not_break_the_query(
    db: psycopg.Connection, chunks: dict[str, int]
) -> None:
    question = "'; DROP TABLE chunks; -- & | ! ( ) :* <-> \\ rareterm"

    hits = retrieve(db, FixedEmbedder(unit(0)), question, k=3, mode="hybrid")

    assert chunks["B"] in [h.chunk_id for h in hits]
    assert db.execute("SELECT count(*) FROM chunks").fetchone()[0] == 3


def test_bad_arguments_are_refused(db: psycopg.Connection) -> None:
    embedder = FixedEmbedder(unit(0))

    with pytest.raises(ValueError):
        retrieve(db, embedder, "x", mode="semantic")
    with pytest.raises(ValueError):
        retrieve(db, embedder, "x", mode="hybrid", candidates=0)
    with pytest.raises(ValueError):
        retrieve(db, embedder, "x", mode="hybrid", rrf_k=0)
