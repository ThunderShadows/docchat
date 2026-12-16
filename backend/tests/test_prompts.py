from app.prompts import SYSTEM_PROMPT, build_prompt, format_sources
from app.retrieval import Hit


def hit(filename: str, page: int, text: str, chunk_id: int = 1) -> Hit:
    return Hit(
        chunk_id=chunk_id,
        document_id=1,
        filename=filename,
        page=page,
        text=text,
        score=0.9,
    )


def test_sources_are_numbered_from_one_as_file_page_text() -> None:
    hits = [hit("file.pdf", 3, "first text", 1), hit("notes.txt", 1, "second text", 2)]

    assert format_sources(hits) == (
        "[1] (file.pdf p.3) first text\n\n[2] (notes.txt p.1) second text"
    )


def test_no_hits_gives_no_sources() -> None:
    assert format_sources([]) == ""


def test_build_prompt_puts_sources_then_the_question_in_the_user_message() -> None:
    system, user = build_prompt("What is X?", [hit("file.pdf", 3, "X is a thing")])

    assert system == SYSTEM_PROMPT
    assert user == ("Sources:\n[1] (file.pdf p.3) X is a thing\n\nQuestion: What is X?")


def test_system_prompt_asks_for_citations_and_no_outside_knowledge() -> None:
    assert "[1]" in SYSTEM_PROMPT
    assert "only" in SYSTEM_PROMPT
    assert "could not find" in SYSTEM_PROMPT
