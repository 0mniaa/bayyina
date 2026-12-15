"""API response schemas.

These are the contract with the frontend. Domain records are never returned raw, so
internal fields (storage paths, normalised text) stay internal.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from bayyina.documents.models import ChunkRecord, DocumentRecord, IngestionJobRecord, PageRecord


class DocumentOut(BaseModel):
    id: str
    filename: str
    size_bytes: int
    page_count: int | None
    status: str
    language: str | None
    ocr_pages: int
    error_message: str | None
    content_sha256: str
    created_at: str
    updated_at: str

    @classmethod
    def from_record(cls, record: DocumentRecord) -> DocumentOut:
        return cls(
            id=record.id,
            filename=record.filename,
            size_bytes=record.size_bytes,
            page_count=record.page_count,
            status=record.status.value,
            language=record.language,
            ocr_pages=record.ocr_pages,
            error_message=record.error_message,
            content_sha256=record.content_sha256,
            created_at=record.created_at,
            updated_at=record.updated_at,
        )


class ChunkOut(BaseModel):
    id: str
    document_id: str
    page_number: int
    chunk_index: int
    text: str
    char_count: int
    token_count: int | None
    source: str

    @classmethod
    def from_record(cls, record: ChunkRecord) -> ChunkOut:
        return cls(
            id=record.id,
            document_id=record.document_id,
            page_number=record.page_number,
            chunk_index=record.chunk_index,
            text=record.text,
            char_count=record.char_count,
            token_count=record.token_count,
            source=record.source.value,
        )


class PageOut(BaseModel):
    page_number: int
    char_count: int
    source: str
    ocr_used: bool
    text: str
    error: str | None = None

    @classmethod
    def from_record(cls, record: PageRecord) -> PageOut:
        return cls(
            page_number=record.page_number,
            char_count=record.char_count,
            source=record.source.value,
            ocr_used=record.ocr_used,
            error=record.ocr_error,
            text=record.text,
        )


class JobOut(BaseModel):
    id: str
    status: str
    stage: str
    attempts: int
    error_message: str | None
    started_at: str
    finished_at: str | None
    detail: dict[str, Any]

    @classmethod
    def from_record(cls, record: IngestionJobRecord) -> JobOut:
        return cls(
            id=record.id,
            status=record.status,
            stage=record.stage,
            attempts=record.attempts,
            error_message=record.error_message,
            started_at=record.started_at,
            finished_at=record.finished_at,
            detail=record.detail,
        )


class DocumentListOut(BaseModel):
    items: list[DocumentOut]
    total: int
    limit: int
    offset: int


class UploadOut(BaseModel):
    document: DocumentOut
    deduplicated: bool


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=50)
    document_ids: list[str] | None = None
    languages: list[str] | None = None
    rerank: bool = True


class SearchHitOut(BaseModel):
    chunk_id: str
    document_id: str
    filename: str
    page_number: int
    chunk_index: int
    text: str
    source: str
    score: float
    dense_rank: int | None
    sparse_rank: int | None
    fused_score: float | None
    rerank_score: float | None


class SearchResponse(BaseModel):
    query: str
    sufficient: bool
    reason: str
    # Not float: the sufficiency detail carries a string `signal` ("best_dense_score" or
    # "score") whenever the gate ran without rerank scores. Typed as float, that turned every
    # search request with reranking off into a 500 on the response model, which is the exact
    # configuration the README recommends for a 2 GB host.
    detail: dict[str, Any]
    results: list[SearchHitOut]
    candidates: dict[str, int]
    timings_ms: dict[str, float]


class AnswerRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=20)
    document_ids: list[str] | None = None
    languages: list[str] | None = None
    rerank: bool = True


class CitationOut(BaseModel):
    marker: int
    chunk_id: str
    document_id: str
    filename: str
    page_number: int
    source: str


class AnswerResponse(BaseModel):
    query: str
    answer: str | None
    sufficient: bool
    reason: str
    citations: list[CitationOut]
    invalid_citations: list[int]
    evidence: list[SearchHitOut]
    provider: str | None
    model: str | None
    usage: dict[str, float | int]
    timings_ms: dict[str, float]


class WorkflowRunOut(BaseModel):
    id: str
    workflow: str
    query: str
    status: str
    sufficient: bool
    answer_chars: int
    error_message: str | None
    started_at: str
    finished_at: str | None
    duration_ms: float | None
    detail: dict[str, Any]


class WorkflowEventOut(BaseModel):
    sequence: int
    stage: str
    status: str
    started_at: str
    finished_at: str | None
    duration_ms: float | None
    detail: dict[str, Any]


class WorkflowCitationOut(BaseModel):
    marker: int
    chunk_id: str
    document_id: str
    filename: str
    page_number: int
    source: str


class WorkflowEvidenceOut(BaseModel):
    chunk_id: str
    document_id: str
    filename: str
    page_number: int
    chunk_index: int
    text: str
    source: str
    dense_rank: int | None = None
    sparse_rank: int | None = None
    fused_score: float | None = None
    rerank_score: float | None = None


class WorkflowResultOut(BaseModel):
    """What a run answered, stored on the run so it can be read back by id."""

    answer: str | None = None
    sufficient: bool = False
    reason: str | None = None
    provider: str | None = None
    model: str | None = None
    citations: list[WorkflowCitationOut] = []
    evidence: list[WorkflowEvidenceOut] = []
    timings_ms: dict[str, float] = {}


class WorkflowRunDetailOut(BaseModel):
    run: WorkflowRunOut
    events: list[WorkflowEventOut]
    result: WorkflowResultOut | None = None


class WorkflowStartedOut(BaseModel):
    run_id: str
    status: str


class WorkflowAnswerOut(BaseModel):
    run_id: str
    status: str
    answer: str | None
    sufficient: bool
    reason: str | None
    citations: list[CitationOut]
    invalid_citations: list[int]
    evidence: list[SearchHitOut]
    provider: str | None
    model: str | None
    timings_ms: dict[str, float]
    error: str | None


class HealthOut(BaseModel):
    status: Literal["ok", "degraded"]
    checks: dict[str, Any] = Field(default_factory=dict)
