"""Domain records for documents, pages, chunks and ingestion jobs."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class DocumentStatus(str, Enum):
    pending = "pending"
    extracting = "extracting"
    chunking = "chunking"
    chunked = "chunked"
    indexing = "indexing"
    indexed = "indexed"
    failed = "failed"

    @property
    def is_terminal(self) -> bool:
        return self in (DocumentStatus.indexed, DocumentStatus.failed)


class ChunkSource(str, Enum):
    text = "text"
    ocr = "ocr"


class PageSource(str, Enum):
    """Where a page's text came from.

    `ocr_failed` means the page had too little text and OCR was attempted but did not produce
    any: the page keeps whatever text extraction found, and `ocr_error` says what went wrong.
    One unreadable page must never cost the other pages of the document.
    """

    text = "text"
    ocr = "ocr"
    ocr_failed = "ocr_failed"


class DocumentRecord(BaseModel):
    id: str
    filename: str
    content_sha256: str
    size_bytes: int
    media_type: str
    page_count: int | None = None
    status: DocumentStatus
    language: str | None = None
    ocr_pages: int = 0
    error_message: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: str
    updated_at: str


class PageRecord(BaseModel):
    id: str
    document_id: str
    page_number: int
    char_count: int
    source: PageSource
    ocr_used: bool
    text: str
    text_sha256: str
    ocr_error: str | None = None


class ChunkRecord(BaseModel):
    id: str
    document_id: str
    page_number: int
    chunk_index: int
    text: str
    text_normalized: str
    char_count: int
    token_count: int | None = None
    source: ChunkSource
    text_sha256: str
    created_at: str


class IngestionJobRecord(BaseModel):
    id: str
    document_id: str
    status: str
    stage: str
    attempts: int
    error_message: str | None = None
    started_at: str
    finished_at: str | None = None
    detail: dict[str, Any] = Field(default_factory=dict)
