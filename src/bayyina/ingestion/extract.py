"""Text extraction with PyMuPDF."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pymupdf

from bayyina.common.errors import TransientFailure, ValidationFailure
from bayyina.ingestion.normalize import reflow_lines


@dataclass(frozen=True, slots=True)
class ExtractedPage:
    page_number: int
    text: str


def _page_text(page: pymupdf.Page) -> str:
    """Extract a page in natural reading order.

    ``sort=True`` reorders words by x position, which reverses word order in Arabic and
    Hebrew, so it is never used here. MuPDF's own order keeps RTL text in logical order.
    Word-per-line text layers (some OCR engines) are reflowed into paragraphs.
    """
    return reflow_lines(page.get_text("text"))


def content_char_count(text: str) -> int:
    """Characters that carry content: whitespace does not count."""
    return sum(1 for char in text if not char.isspace())


def extract_pages(pdf_path: Path) -> list[ExtractedPage]:
    pages: list[ExtractedPage] = []
    try:
        with pymupdf.open(pdf_path) as document:
            for index, page in enumerate(document, start=1):
                pages.append(ExtractedPage(page_number=index, text=_page_text(page)))
    except RuntimeError as exc:
        raise TransientFailure(f"text extraction failed: {exc}", details={"path": str(pdf_path)}) from exc
    if not pages:
        raise ValidationFailure("the PDF produced no pages", details={"path": str(pdf_path)})
    return pages


def pages_needing_ocr(pages: list[ExtractedPage], *, min_chars: int) -> list[int]:
    return [page.page_number for page in pages if content_char_count(page.text) < min_chars]
