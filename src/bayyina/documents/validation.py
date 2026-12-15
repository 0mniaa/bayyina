"""Upload and PDF validation.

Validation happens before anything touches disk, so a rejected upload never becomes
a row in the database or a file in storage.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pymupdf

from bayyina.common.errors import ValidationFailure

PDF_MAGIC = b"%PDF-"


@dataclass(frozen=True, slots=True)
class PdfInfo:
    page_count: int
    encrypted: bool


def validate_upload(filename: str, content: bytes, *, max_bytes: int) -> None:
    if not filename:
        raise ValidationFailure("a filename is required")
    if not filename.lower().endswith(".pdf"):
        raise ValidationFailure(
            "only PDF documents are accepted", details={"filename": filename}
        )
    if not content:
        raise ValidationFailure("the uploaded file is empty")
    if len(content) > max_bytes:
        raise ValidationFailure(
            "the uploaded file is larger than the configured limit",
            details={"size_bytes": len(content), "max_bytes": max_bytes},
        )
    if not content.startswith(PDF_MAGIC):
        raise ValidationFailure("the uploaded file is not a PDF (missing %PDF- header)")


def inspect_pdf(path: Path, *, max_pages: int) -> PdfInfo:
    if not path.exists():
        raise ValidationFailure("stored document is missing", details={"path": str(path)})
    try:
        with pymupdf.open(path) as document:
            if document.is_encrypted and not document.authenticate(""):
                raise ValidationFailure("the PDF is encrypted and cannot be read")
            page_count = document.page_count
            encrypted = bool(document.is_encrypted)
    except ValidationFailure:
        raise
    except (RuntimeError, ValueError) as exc:
        raise ValidationFailure(f"the PDF could not be opened: {exc}") from exc
    if page_count <= 0:
        raise ValidationFailure("the PDF has no pages")
    if page_count > max_pages:
        raise ValidationFailure(
            "the PDF has more pages than the configured limit",
            details={"page_count": page_count, "max_pages": max_pages},
        )
    return PdfInfo(page_count=page_count, encrypted=encrypted)
