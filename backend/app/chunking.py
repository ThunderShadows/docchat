from dataclasses import dataclass
from io import BytesIO
from pathlib import PurePath

from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

TEXT_SUFFIXES = {".txt", ".md"}


@dataclass(frozen=True)
class Chunk:
    page: int  # 1-based; text and markdown files are a single page
    index: int  # position of the chunk within the document, starting at 0
    text: str


def extract_pages(filename: str, data: bytes) -> list[str]:
    """Return the text of each page. Text and markdown files count as one page."""
    suffix = PurePath(filename).suffix.lower()
    if suffix == ".pdf":
        reader = PdfReader(BytesIO(data))
        return [page.extract_text() or "" for page in reader.pages]
    if suffix in TEXT_SUFFIXES:
        return [data.decode("utf-8")]
    raise ValueError(f"Unsupported file type: {filename!r}")


def chunk_document(
    filename: str, data: bytes, chunk_size: int, chunk_overlap: int
) -> list[Chunk]:
    """Split a document into chunks, one page at a time so no chunk crosses a page."""
    return chunk_pages(extract_pages(filename, data), chunk_size, chunk_overlap)


def chunk_pages(pages: list[str], chunk_size: int, chunk_overlap: int) -> list[Chunk]:
    """Split already-extracted pages (lets callers keep the page count)."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    chunks: list[Chunk] = []
    for page_number, page_text in enumerate(pages, start=1):
        for text in splitter.split_text(page_text):
            chunks.append(Chunk(page=page_number, index=len(chunks), text=text))
    return chunks
