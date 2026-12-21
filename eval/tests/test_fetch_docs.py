"""Offline tests for eval/fetch_docs.py: the hash check, page splitting, the PDF, the flow."""

import re
import socket
import urllib.request
from io import BytesIO
from pathlib import Path

import fetch_docs
import pytest
from fetch_docs import (
    HashMismatch,
    Source,
    build_pdf,
    build_rfc_pdf,
    fetch_all,
    sha256_hex,
    split_rfc_pages,
    verify,
)
from pypdf import PdfReader


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Any real network use makes the test fail loudly."""

    def blocked(*args: object, **kwargs: object) -> None:
        raise AssertionError("network access in an offline test")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(urllib.request, "urlopen", blocked)


def fake_source(name: str, data: bytes) -> Source:
    return Source(
        name=name, url=f"https://example.invalid/{name}", sha256=sha256_hex(data)
    )


def rfc_text(pages: int) -> str:
    """A fake RFC: `pages` pages, each ending in a footer, separated by form feeds."""
    parts = [
        f"Header\nbody of page {n}\nFooter [Page {n}]\n" for n in range(1, pages + 1)
    ]
    return "\f".join(parts) + "\f\n"  # a real RFC ends with a form feed and a newline


def pdf_page_texts(pdf: bytes) -> list[str]:
    return [page.extract_text() for page in PdfReader(BytesIO(pdf)).pages]


# --- the hash check ---------------------------------------------------------------


def test_sha256_known_value() -> None:
    assert sha256_hex(b"abc") == (
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    )


def test_verify_accepts_the_pinned_bytes() -> None:
    data = b"pinned content"
    verify(data, fake_source("a.txt", data))  # no exception


def test_verify_rejects_a_changed_file_and_says_which() -> None:
    source = fake_source("a.txt", b"pinned content")
    with pytest.raises(HashMismatch) as error:
        verify(b"pinned content!", source)  # one byte more
    message = str(error.value)
    assert "a.txt" in message
    assert source.sha256 in message
    assert sha256_hex(b"pinned content!") in message


def test_verify_rejects_empty_data() -> None:
    with pytest.raises(HashMismatch):
        verify(b"", fake_source("a.txt", b"pinned content"))


def test_pinned_sources_are_well_formed() -> None:
    for source in fetch_docs.SOURCES:
        assert re.fullmatch(r"[0-9a-f]{64}", source.sha256), source.name
        assert source.url.startswith("https://"), source.name
    # PEP 8 must be pinned to a commit, not to a branch that can move.
    assert re.search(r"/python/peps/[0-9a-f]{40}/", fetch_docs.PEP8.url)
    assert "/main/" not in fetch_docs.PEP8.url


# --- page splitting ---------------------------------------------------------------


def test_split_pages_on_form_feeds_and_drops_the_trailing_blank() -> None:
    assert split_rfc_pages("one\ftwo\fthree\f\n") == ["one", "two", "three"]


def test_split_pages_keeps_a_blank_page_in_the_middle() -> None:
    assert split_rfc_pages("one\f\fthree") == ["one", "", "three"]


def test_split_pages_without_form_feeds_is_one_page() -> None:
    assert split_rfc_pages("just one page\n") == ["just one page\n"]


@pytest.mark.parametrize("text", ["", "   \n", "\f", "\f\n"])
def test_split_pages_rejects_text_with_no_page(text: str) -> None:
    with pytest.raises(ValueError):
        split_rfc_pages(text)


def test_split_pages_counts_a_fake_rfc() -> None:
    assert len(split_rfc_pages(rfc_text(18))) == 18


# --- the PDF ----------------------------------------------------------------------


def test_pdf_has_one_page_per_rfc_page_and_each_footer_on_its_own_page() -> None:
    texts = pdf_page_texts(build_rfc_pdf(rfc_text(5), expected_pages=5))
    assert len(texts) == 5
    for number, text in enumerate(texts, start=1):
        assert f"Footer [Page {number}]" in text
        assert f"body of page {number}" in text
    assert "Page 2]" not in texts[0]  # no spill-over between pages


def test_pdf_keeps_numbering_around_a_blank_page() -> None:
    texts = pdf_page_texts(build_pdf(["first", "", "third"]))
    assert len(texts) == 3
    assert "first" in texts[0]
    assert texts[1].strip() == ""
    assert "third" in texts[2]


def test_pdf_is_byte_identical_when_built_twice() -> None:
    text = rfc_text(4)
    assert build_rfc_pdf(text, expected_pages=4) == build_rfc_pdf(
        text, expected_pages=4
    )


def test_pdf_build_rejects_the_wrong_page_count() -> None:
    with pytest.raises(ValueError, match="expected 18 RFC pages, found 3"):
        build_rfc_pdf(rfc_text(3))  # default expects the real RFC's 18


# --- the whole flow with a fake downloader ----------------------------------------


def fake_world() -> tuple[tuple[Source, ...], dict[str, bytes]]:
    pep = b"fake pep text\n"
    rfc = rfc_text(3).encode()
    sources = (fake_source("pep.txt", pep), fake_source("rfc.txt", rfc))
    return sources, {s.url: d for s, d in zip(sources, (pep, rfc), strict=True)}


def test_fetch_all_writes_verified_files_and_the_pdf(tmp_path: Path) -> None:
    sources, served = fake_world()
    requested: list[str] = []

    def fetch(url: str) -> bytes:
        requested.append(url)
        return served[url]

    docs = tmp_path / "docs"
    hashes = fetch_all(docs, sources, fetch, rfc_name="rfc.txt", expected_pages=3)

    assert requested == [s.url for s in sources]  # only the pinned URLs, in order
    assert (docs / "pep.txt").read_bytes() == served[sources[0].url]
    assert (docs / "rfc.txt").read_bytes() == served[sources[1].url]
    pdf = (docs / "rfc3339.pdf").read_bytes()
    assert len(pdf_page_texts(pdf)) == 3
    assert hashes == {
        "pep.txt": sha256_hex(served[sources[0].url]),
        "rfc.txt": sha256_hex(served[sources[1].url]),
        "rfc3339.pdf": sha256_hex(pdf),
    }


def test_fetch_all_stops_on_a_mismatch_and_writes_nothing(tmp_path: Path) -> None:
    sources, served = fake_world()
    tampered = dict(served)
    tampered[sources[1].url] = served[sources[1].url] + b"x"  # the second file changed

    docs = tmp_path / "docs"
    with pytest.raises(HashMismatch, match="rfc.txt"):
        fetch_all(
            docs, sources, tampered.__getitem__, rfc_name="rfc.txt", expected_pages=3
        )

    assert (
        not docs.exists()
    )  # not even the folder, and the first (good) file is not kept


def test_fetch_all_writes_nothing_when_the_download_fails(tmp_path: Path) -> None:
    sources, served = fake_world()

    def fetch(url: str) -> bytes:
        if url == sources[1].url:
            raise OSError("connection reset")
        return served[url]

    docs = tmp_path / "docs"
    with pytest.raises(OSError, match="connection reset"):
        fetch_all(docs, sources, fetch, rfc_name="rfc.txt", expected_pages=3)
    assert not docs.exists()


def test_fetch_all_writes_nothing_when_the_rfc_has_the_wrong_page_count(
    tmp_path: Path,
) -> None:
    sources, served = fake_world()  # the fake RFC has 3 pages
    docs = tmp_path / "docs"
    with pytest.raises(ValueError, match="expected 18 RFC pages"):
        fetch_all(docs, sources, served.__getitem__, rfc_name="rfc.txt")
    assert not docs.exists()


# --- the command line -------------------------------------------------------------


def test_main_prints_the_pdf_hash(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    pdf_hash = "ab" * 32
    hashes = {s.name: sha256_hex(s.name.encode()) for s in fetch_docs.SOURCES}
    hashes[fetch_docs.RFC_PDF_NAME] = pdf_hash
    monkeypatch.setattr(fetch_docs, "fetch_all", lambda: hashes)

    assert fetch_docs.main() == 0
    out = capsys.readouterr().out
    assert pdf_hash in out
    assert "18 pages" in out
    assert "differs" in out  # not the recorded hash, so it says so


def test_main_says_when_the_pdf_hash_equals_the_recorded_one(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    hashes = {s.name: sha256_hex(s.name.encode()) for s in fetch_docs.SOURCES}
    hashes[fetch_docs.RFC_PDF_NAME] = fetch_docs.KNOWN_PDF_SHA256
    monkeypatch.setattr(fetch_docs, "fetch_all", lambda: hashes)

    assert fetch_docs.main() == 0
    assert "equals the one recorded" in capsys.readouterr().out


def test_main_exits_1_on_a_mismatch(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def failing() -> dict[str, str]:
        raise HashMismatch("pep-0008.txt: sha256 mismatch")

    monkeypatch.setattr(fetch_docs, "fetch_all", failing)

    assert fetch_docs.main() == 1
    captured = capsys.readouterr()
    assert "nothing written" in captured.err
    assert "pep-0008.txt" in captured.err
    assert captured.out == ""


def test_main_exits_1_on_a_network_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def failing() -> dict[str, str]:
        raise OSError("name resolution failed")

    monkeypatch.setattr(fetch_docs, "fetch_all", failing)

    assert fetch_docs.main() == 1
    assert "download failed, nothing written" in capsys.readouterr().err
