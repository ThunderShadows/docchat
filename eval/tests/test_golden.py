"""Content checks for eval/golden.jsonl (evaluation v2).

The shape checks are offline and always run. The document checks need the pinned corpus in
eval/docs (fetched by fetch_docs.py, git-ignored), so they are skipped when it is missing.
"""

import json
import os
import re
from collections import Counter
from pathlib import Path

import pytest
from scoring import UNANSWERABLE_TYPES

from app.chunking import chunk_pages, extract_pages

EVAL_DIR = Path(__file__).resolve().parents[1]
GOLDEN = EVAL_DIR / "golden.jsonl"
DOCS_DIR = EVAL_DIR / "docs"
CHUNKINGS = ((500, 50), (800, 100))


def questions() -> list[dict]:
    return [
        json.loads(line)
        for line in GOLDEN.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def answerable() -> list[dict]:
    return [q for q in questions() if q["answerable"]]


def unanswerable() -> list[dict]:
    return [q for q in questions() if not q["answerable"]]


def test_the_set_has_54_questions_36_answerable_and_18_unanswerable() -> None:
    rows = questions()
    assert [q["id"] for q in rows] == list(range(1, 55))
    assert [q["id"] for q in rows if q["answerable"]] == list(range(1, 37))
    assert [q["id"] for q in rows if not q["answerable"]] == list(range(37, 55))


def test_there_are_six_unanswerable_questions_of_each_type() -> None:
    counts = Counter(q["unanswerable_type"] for q in unanswerable())
    assert counts == {kind: 6 for kind in UNANSWERABLE_TYPES}


def test_every_unanswerable_question_carries_its_own_proof() -> None:
    for q in unanswerable():
        assert set(q) <= {
            "id",
            "q",
            "answerable",
            "unanswerable_type",
            "absent_terms",
            "contradicted_by",
            "contradicted_by_terms",
        }
        assert q["absent_terms"] or q.get("contradicted_by"), q["id"]
        assert ("contradicted_by" in q) == ("contradicted_by_terms" in q), q["id"]
        for item in q.get("contradicted_by_terms", []):
            assert item and all(a.strip() and a == a.lower() for a in item), q["id"]


def test_every_answerable_question_has_a_non_empty_must_include() -> None:
    for q in answerable():
        assert q["must_include"], q["id"]
        for item in q["must_include"]:
            assert item and all(a.strip() and a == a.lower() for a in item), q["id"]


def pages(name: str) -> list[str]:
    path = DOCS_DIR / name
    if not path.exists():
        message = "the evaluation documents are not fetched (eval/fetch_docs.py)"
        if os.environ.get("EVAL_REQUIRE_DOCS") == "1":
            pytest.fail(message)
        pytest.skip(message)
    return extract_pages(name, path.read_bytes())


def contains_term(text: str, term: str) -> bool:
    """Case-insensitive; a term that starts and ends with a word character is whole-word."""
    pattern = re.escape(term)
    if re.match(r"\w", term[0]) and re.match(r"\w", term[-1]):
        pattern = rf"\b{pattern}\b"
    return re.search(pattern, text, re.IGNORECASE) is not None


def test_every_evidence_phrase_is_inside_one_chunk_on_its_page() -> None:
    cache: dict[str, list[str]] = {}
    for q in answerable():
        doc = q["expected_doc"]
        cache.setdefault(doc, pages(doc))
        for size, overlap in CHUNKINGS:
            chunks = chunk_pages(cache[doc], size, overlap)
            found = {c.page for c in chunks if q["evidence"] in c.text}
            assert found, f"question {q['id']}: evidence not in any chunk at {size}"
            if q["expected_page"] is not None:
                assert q["expected_page"] in found, (q["id"], size, found)


def test_no_absent_term_occurs_in_either_document() -> None:
    text = "\n".join(pages("pep-0008.txt") + pages("rfc3339.pdf"))
    for q in unanswerable():
        for term in q.get("absent_terms", []):
            assert not contains_term(text, term), (q["id"], term)


def test_the_term_matcher_is_whole_word_for_words_only() -> None:
    assert not contains_term("an agile, legible text", "GIL")
    assert contains_term("the GIL is a lock", "gil")
    assert contains_term("see HTTP/2 here", "HTTP/2")
    assert contains_term("x := 1", ":=")


def test_the_text_a_false_premise_contradicts_really_is_in_the_document() -> None:
    for q in unanswerable():
        contradicted = q.get("contradicted_by")
        if not contradicted:
            continue
        text = " ".join("\n".join(pages(contradicted["expected_doc"])).split())
        assert " ".join(contradicted["evidence"].split()) in text, q["id"]
