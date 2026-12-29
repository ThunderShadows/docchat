"""The keyword question files: v1 as first written, v2 with corrected grading keys."""

import json
import os
from pathlib import Path

import pytest
from safety import relevant_chunk_counts

from app.chunking import chunk_pages, extract_pages

EVAL_DIR = Path(__file__).resolve().parents[1]
DOCS_DIR = EVAL_DIR / "docs"
V1 = EVAL_DIR / "golden-keyword-v1.jsonl"
V2 = EVAL_DIR / "golden-keyword-v2.jsonl"
V1_SHA256 = "2bfda4091ede72c5c43f91d70d8f89b60068452a76d9c57349743107286554d7"
V2_SHA256 = "977074253a871df30b749dcd00907e1a3186d797ee0d5dbf33a4979f7d7dff6a"
CHUNKINGS = [(500, 50), (800, 100)]
KEY_FIELDS = {"evidence", "expected_page"}


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def sha256(path: Path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


def chunked(size: int, overlap: int) -> dict[str, list]:
    result = {}
    for name in ("pep-0008.txt", "rfc3339.pdf"):
        path = DOCS_DIR / name
        if not path.exists():
            message = "the evaluation documents are not fetched (eval/fetch_docs.py)"
            if os.environ.get("EVAL_REQUIRE_DOCS") == "1":
                pytest.fail(message)
            pytest.skip(message)
        result[name] = chunk_pages(
            extract_pages(name, path.read_bytes()), size, overlap
        )
    return result


def test_both_files_are_pinned() -> None:
    assert sha256(V1) == V1_SHA256
    assert sha256(V2) == V2_SHA256


def test_v2_changes_only_the_grading_keys_of_the_answerable_questions() -> None:
    first, second = rows(V1), rows(V2)
    assert [q["id"] for q in first] == [q["id"] for q in second]
    for old, new in zip(first, second, strict=True):
        changed = {key for key in old if old[key] != new.get(key)}
        assert set(old) == set(new)
        assert changed <= KEY_FIELDS, old["id"]
        assert old["q"] == new["q"]
        if not old["answerable"]:
            assert old == new


@pytest.mark.parametrize(("size", "overlap"), CHUNKINGS)
def test_every_answerable_v2_question_has_a_relevant_chunk(
    size: int, overlap: int
) -> None:
    counts = relevant_chunk_counts(rows(V2), chunked(size, overlap))
    assert len(counts) == 7
    assert [qid for qid, count in counts if count == 0] == []


@pytest.mark.parametrize(("size", "overlap"), CHUNKINGS)
def test_v1_had_no_relevant_chunk_for_any_answerable_question(
    size: int, overlap: int
) -> None:
    counts = relevant_chunk_counts(rows(V1), chunked(size, overlap))
    assert [count for _, count in counts] == [0] * 7
