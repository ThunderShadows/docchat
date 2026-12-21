"""Fetch the two evaluation documents, verify their hashes, and build the RFC 3339 PDF.

Run from the repository root with the backend virtualenv (ADR 0024):

    backend/.venv/bin/python eval/fetch_docs.py

Nothing is written unless every download matches its pinned sha256. The files go to
eval/docs/ (git-ignored; we do not redistribute them). The RFC 3339 PDF is built from
the official .txt, one RFC page (the text between form feeds) per PDF page, so the
page numbers match the RFC's own.
"""

from __future__ import annotations

import hashlib
import sys
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from importlib import metadata
from io import BytesIO
from pathlib import Path

DOCS_DIR = Path(__file__).resolve().parent / "docs"

REPORTLAB_VERSION = "5.1.3"  # keep equal to eval/requirements.txt
EXPECTED_RFC_PAGES = 18
# sha256 of the PDF built with REPORTLAB_VERSION (checked 2026-12-21). Informational:
# a different value means another tool version, which each run file records.
KNOWN_PDF_SHA256 = "c54aaadd10c8591729a5f8a4ed20c3710a5dccd6b487cc960373e26b502fc9c0"


@dataclass(frozen=True)
class Source:
    name: str  # file name inside eval/docs/
    url: str
    sha256: str


# PEP 8 is pinned to a commit, not a branch, so the bytes cannot move (public domain).
PEP8 = Source(
    name="pep-0008.txt",
    url=(
        "https://raw.githubusercontent.com/python/peps/"
        "5514795ade79a5bf6f3c08c562b02689d0a9feb2/peps/pep-0008.rst"
    ),
    sha256="6028935c6cb2c674d5f4d512c7ba6ce2923713b1c47ce1a78adc690db817fc5d",
)
# RFCs do not change once published; the copyright notice allows copies and derivatives.
RFC3339 = Source(
    name="rfc3339.txt",
    url="https://www.rfc-editor.org/rfc/rfc3339.txt",
    sha256="9ab2b8864a85dca73a88f49b0927bc7bc85f596926e4fd1890905777924e700a",
)
SOURCES = (PEP8, RFC3339)
RFC_PDF_NAME = "rfc3339.pdf"


class HashMismatch(Exception):
    """A downloaded file is not the file we pinned."""


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def verify(data: bytes, source: Source) -> None:
    actual = sha256_hex(data)
    if actual != source.sha256:
        raise HashMismatch(
            f"{source.name}: sha256 mismatch\n"
            f"  expected {source.sha256}\n"
            f"  got      {actual}"
        )


def download(url: str, timeout: float = 30.0) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "docchat-eval"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def split_rfc_pages(text: str) -> list[str]:
    """Split an RFC .txt into its pages (separated by form feeds).

    A blank piece after the last form feed is not a page. A blank page in the middle is
    kept, so page numbers never shift.
    """
    pages = text.split("\f")
    if pages and not pages[-1].strip():
        pages.pop()
    if not any(page.strip() for page in pages):
        raise ValueError("no pages found in the RFC text")
    return pages


def build_pdf(pages: list[str]) -> bytes:
    """One PDF page per text page, Courier 9 pt on Letter, no timestamps (invariant)."""
    try:
        from reportlab.lib.pagesizes import letter
        from reportlab.pdfgen import canvas
    except ImportError as error:
        raise SystemExit(
            "ReportLab is missing. Run: "
            "backend/.venv/bin/python -m pip install -r eval/requirements.txt"
        ) from error

    buffer = BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=letter, invariant=1, pageCompression=1)
    pdf.setTitle("RFC 3339")
    pdf.setAuthor("IETF (derived from the official .txt)")
    pdf.setCreator("eval")
    for page in pages:
        text = pdf.beginText(54, 750)
        text.setFont("Courier", 9)
        text.setLeading(11.5)
        for line in page.strip("\n").split("\n"):
            text.textLine(line.rstrip())
        pdf.drawText(text)
        pdf.showPage()
    pdf.save()
    return buffer.getvalue()


def build_rfc_pdf(rfc_text: str, expected_pages: int = EXPECTED_RFC_PAGES) -> bytes:
    pages = split_rfc_pages(rfc_text)
    if len(pages) != expected_pages:
        raise ValueError(f"expected {expected_pages} RFC pages, found {len(pages)}")
    return build_pdf(pages)


def fetch_all(
    docs_dir: Path = DOCS_DIR,
    sources: tuple[Source, ...] = SOURCES,
    fetch: Callable[[str], bytes] = download,
    rfc_name: str = RFC3339.name,
    expected_pages: int = EXPECTED_RFC_PAGES,
) -> dict[str, str]:
    """Download and verify every source, then write the files and the PDF.

    Everything is checked before anything is written, so a mismatch leaves no files.
    Returns the sha256 of each file written, including the PDF.
    """
    verified: dict[str, bytes] = {}
    for source in sources:
        data = fetch(source.url)
        verify(data, source)
        verified[source.name] = data
    pdf = build_rfc_pdf(verified[rfc_name].decode("utf-8"), expected_pages)

    docs_dir.mkdir(parents=True, exist_ok=True)
    for name, data in verified.items():
        (docs_dir / name).write_bytes(data)
    (docs_dir / RFC_PDF_NAME).write_bytes(pdf)
    hashes = {name: sha256_hex(data) for name, data in verified.items()}
    hashes[RFC_PDF_NAME] = sha256_hex(pdf)
    return hashes


def main() -> int:
    try:
        hashes = fetch_all()
    except HashMismatch as error:
        print(f"STOPPED, nothing written:\n{error}", file=sys.stderr)
        return 1
    except OSError as error:  # network errors (URLError) are OSError subclasses
        print(f"STOPPED, download failed, nothing written: {error}", file=sys.stderr)
        return 1

    for source in SOURCES:
        print(
            f"{source.name}: matches the pinned sha256 ({hashes[source.name][:12]}...)"
        )
    pdf_hash = hashes[RFC_PDF_NAME]
    print(f"{RFC_PDF_NAME}: {EXPECTED_RFC_PAGES} pages, sha256 {pdf_hash}")
    try:
        installed = metadata.version("reportlab")
    except metadata.PackageNotFoundError:
        installed = "unknown"
    print(f"ReportLab {installed} (pinned {REPORTLAB_VERSION})")
    if pdf_hash == KNOWN_PDF_SHA256:
        print("PDF hash equals the one recorded when ADR 0024 was accepted.")
    else:
        print(
            "PDF hash differs from the recorded one "
            f"({KNOWN_PDF_SHA256[:12]}...): another tool version; "
            "the run file will record this one."
        )
    print(f"Files are in {DOCS_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
