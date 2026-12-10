import pytest

from app.chunking import chunk_document

PAGE_WORDS = ["alpha", "bravo", "charlie"]


def make_pdf(pages: list[str]) -> bytes:
    """Build a minimal valid PDF with one line of Helvetica text per page."""
    n = len(pages)
    kids = " ".join(f"{4 + 2 * i} 0 R" for i in range(n))
    objects: list[bytes] = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{kids}] /Count {n} >>".encode(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    for i, text in enumerate(pages):
        content_id = 5 + 2 * i
        objects.append(
            (
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                f"/Contents {content_id} 0 R "
                "/Resources << /Font << /F1 3 0 R >> >> >>"
            ).encode()
        )
        stream = f"BT /F1 12 Tf 50 700 Td ({text}) Tj ET".encode()
        objects.append(
            b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream"
        )

    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"
    xref_at = len(out)
    out += f"xref\n0 {len(objects) + 1}\n".encode() + b"0000000000 65535 f \n"
    for offset in offsets:
        out += f"{offset:010d} 00000 n \n".encode()
    out += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref_at}\n%%EOF\n"
    ).encode()
    return bytes(out)


@pytest.fixture
def three_page_pdf() -> bytes:
    # ~1200 characters per page, so each page needs more than one chunk.
    return make_pdf([f"{word} " * 200 for word in PAGE_WORDS])


@pytest.mark.parametrize("chunk_size, chunk_overlap", [(800, 100), (500, 50)])
def test_pdf_chunks_keep_page_numbers_and_size_limit(
    three_page_pdf: bytes, chunk_size: int, chunk_overlap: int
) -> None:
    chunks = chunk_document("sample.pdf", three_page_pdf, chunk_size, chunk_overlap)

    assert {c.page for c in chunks} == {1, 2, 3}
    assert all(len(c.text) <= chunk_size for c in chunks)
    assert [c.index for c in chunks] == list(range(len(chunks)))
    for chunk in chunks:
        own_word = PAGE_WORDS[chunk.page - 1]
        other_words = [w for w in PAGE_WORDS if w != own_word]
        assert own_word in chunk.text
        assert not any(w in chunk.text for w in other_words)
    # every page is long enough to need more than one chunk
    assert all(sum(c.page == p for c in chunks) > 1 for p in (1, 2, 3))


def test_smaller_chunk_size_gives_more_chunks(three_page_pdf: bytes) -> None:
    big = chunk_document("sample.pdf", three_page_pdf, 800, 100)
    small = chunk_document("sample.pdf", three_page_pdf, 500, 50)
    assert len(small) > len(big)


@pytest.mark.parametrize("filename", ["notes.txt", "README.md", "UPPER.TXT"])
def test_text_and_markdown_are_single_page(filename: str) -> None:
    data = ("lorem ipsum dolor sit amet " * 100).encode()

    chunks = chunk_document(filename, data, 800, 100)

    assert len(chunks) > 1
    assert {c.page for c in chunks} == {1}
    assert all(len(c.text) <= 800 for c in chunks)


def test_empty_text_file_gives_no_chunks() -> None:
    assert chunk_document("empty.txt", b"", 800, 100) == []


def test_unsupported_file_type_is_rejected() -> None:
    with pytest.raises(ValueError):
        chunk_document("photo.png", b"data", 800, 100)
