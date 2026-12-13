"""Turn a folder of PDFs into page-tagged text chunks ready for embedding."""

from __future__ import annotations

import hashlib
import logging
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from pypdf.errors import PdfReadError


class _SkipFontToolsHint(logging.Filter):
    """Drop pypdf's "fontTools is required" hint, logged once per page for CFF math fonts.

    Installing fontTools silences it too, but on the course textbook it made extraction about
    3x slower and produced exactly the same text, so the hint is filtered instead.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        return "fontTools is required" not in record.getMessage()


logging.getLogger("pypdf._cmap").addFilter(_SkipFontToolsHint())


@dataclass(frozen=True)
class Page:
    """Extracted text of one PDF page."""

    source: str  # file path relative to the data directory, with forward slashes
    page: int  # 1-based page number inside that file
    text: str


@dataclass(frozen=True)
class Chunk:
    """A piece of a page small enough to embed. ``id`` is its row in the vector index.

    ``chapter`` and ``title`` describe the PDF the chunk came from (see :func:`detect_chapter`).
    """

    id: int
    source: str
    page: int
    text: str
    chapter: int | None = None
    title: str = ""

    @property
    def heading(self) -> str:
        """ "Chapter 8: Queueing Theory", or just the title when no chapter number is known."""
        return f"Chapter {self.chapter}: {self.title}" if self.chapter is not None else self.title


@dataclass(frozen=True)
class SourceFile:
    """One PDF that went into the index, recorded in the index manifest."""

    file: str
    sha256: str
    pages: int
    chapter: int | None = None
    title: str = ""

    @property
    def heading(self) -> str:
        return f"Chapter {self.chapter}: {self.title}" if self.chapter is not None else self.title


def document_order(doc: SourceFile) -> tuple:
    """Sort key: chapters by number, then documents without one (an appendix) by title."""
    return (doc.chapter is None, doc.chapter or 0, doc.title.lower(), doc.file)


@dataclass
class IngestResult:
    chunks: list[Chunk] = field(default_factory=list)
    files: list[SourceFile] = field(default_factory=list)
    skipped: list[tuple[str, str]] = field(default_factory=list)  # (file, reason)


def find_pdfs(data_dir: Path) -> list[Path]:
    """All ``*.pdf`` files under ``data_dir`` (any depth, any case), in a stable order."""
    if not data_dir.is_dir():
        return []
    return sorted(
        (p for p in data_dir.rglob("*") if p.is_file() and p.suffix.lower() == ".pdf"),
        key=lambda p: p.as_posix().lower(),
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def relative_name(path: Path, data_dir: Path) -> str:
    return path.relative_to(data_dir).as_posix()


# A chapter's first section heading, e.g. "8.1 Introduction" or "10.1 Brownian Motion".
_FIRST_SECTION = re.compile(r"^(\d{1,2})\.1\s+\S")
_MAX_TITLE_LINES = 6
_MAX_TITLE_CHARS = 100


def title_from_filename(name: str) -> str:
    """Readable fallback title: "notes/week_3-markov.pdf" -> "week 3 markov"."""
    stem = Path(name).stem
    return re.sub(r"[-_\s]+", " ", stem).strip() or stem


def detect_chapter(first_page_text: str, file_name: str) -> tuple[int | None, str]:
    """Find a chapter's number and title from the text of its first page.

    Textbook chapters open with their title, then the first section heading, for example
    "Queueing Theory\\n8.1 Introduction\\n...". The number comes from that heading and the title
    from the lines above it. Files that do not follow the pattern (an appendix, lecture notes)
    get no chapter number and a title made from the file name.
    """
    lines = [line.strip() for line in first_page_text.splitlines() if line.strip()]
    for index, line in enumerate(lines[: _MAX_TITLE_LINES + 1]):
        match = _FIRST_SECTION.match(line)
        if match and index > 0:
            title = " ".join(lines[:index])
            if len(title) <= _MAX_TITLE_CHARS:
                return int(match.group(1)), title
            break
    return None, title_from_filename(file_name)


def load_pages(path: Path, data_dir: Path) -> tuple[list[Page], int]:
    """Extract text page by page; return the pages that have text and the file's page count.

    Pages with no extractable text (for example scanned images) are dropped.
    """
    reader = PdfReader(path)
    source = relative_name(path, data_dir)
    pages = []
    for number, pdf_page in enumerate(reader.pages, start=1):
        text = (pdf_page.extract_text() or "").strip()
        if text:
            pages.append(Page(source=source, page=number, text=text))
    return pages, len(reader.pages)


def split_pages(
    pages: list[Page],
    chunk_size: int,
    chunk_overlap: int,
    documents: dict[str, SourceFile] | None = None,
) -> list[Chunk]:
    """Split each page on its own, so every chunk maps back to exactly one page for citations.

    ``documents`` maps a page's ``source`` to its file record; its chapter and title are copied
    onto every chunk of that file.
    """
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    documents = documents or {}
    chunks: list[Chunk] = []
    for page in pages:
        doc = documents.get(page.source)
        chapter = doc.chapter if doc else None
        title = doc.title if doc else title_from_filename(page.source)
        for piece in splitter.split_text(page.text):
            chunks.append(
                Chunk(
                    id=len(chunks),
                    source=page.source,
                    page=page.page,
                    text=piece,
                    chapter=chapter,
                    title=title,
                )
            )
    return chunks


def ingest_directory(
    data_dir: Path,
    chunk_size: int,
    chunk_overlap: int,
    on_file: Callable[[int, int, str], None] | None = None,
) -> IngestResult:
    """Read every PDF in ``data_dir``. Unreadable or text-less files are skipped, not fatal.

    ``on_file(number, total, name)`` is called before each file is read (number is 1-based).
    """
    result = IngestResult()
    pages: list[Page] = []
    pdfs = find_pdfs(data_dir)
    for number, path in enumerate(pdfs, start=1):
        name = relative_name(path, data_dir)
        if on_file:
            on_file(number, len(pdfs), name)
        try:
            file_pages, page_count = load_pages(path, data_dir)
        except (PdfReadError, OSError, ValueError) as exc:
            result.skipped.append((name, f"could not read PDF: {exc}"))
            continue
        if not file_pages:
            result.skipped.append((name, "no extractable text (scanned images need OCR first)"))
            continue
        pages.extend(file_pages)
        first_text = file_pages[0].text if file_pages[0].page == 1 else ""
        chapter, title = detect_chapter(first_text, name)
        result.files.append(
            SourceFile(
                file=name,
                sha256=sha256_file(path),
                pages=page_count,
                chapter=chapter,
                title=title,
            )
        )
    documents = {f.file: f for f in result.files}
    result.chunks = split_pages(pages, chunk_size, chunk_overlap, documents)
    return result
