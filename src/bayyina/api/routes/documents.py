"""Document endpoints: upload, inspect, and read the ingestion record."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, File, Query, UploadFile, status

from bayyina.api.deps import ServicesDep, require_api_key
from bayyina.api.schemas import (
    ChunkOut,
    DocumentListOut,
    DocumentOut,
    JobOut,
    PageOut,
    UploadOut,
)
from bayyina.common.errors import ValidationFailure

router = APIRouter(
    prefix="/api/v1/documents", tags=["documents"], dependencies=[Depends(require_api_key)]
)


async def _read_limited(upload: UploadFile, max_bytes: int) -> bytes:
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await upload.read(1024 * 1024)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise ValidationFailure(
                "the uploaded file is larger than the configured limit",
                details={"max_bytes": max_bytes},
            )
        chunks.append(chunk)
    return b"".join(chunks)


@router.post("", response_model=UploadOut, status_code=status.HTTP_202_ACCEPTED)
async def upload_document(
    services: ServicesDep,
    file: Annotated[UploadFile, File(description="PDF document")],
) -> UploadOut:
    content = await _read_limited(file, services.settings.api.max_upload_bytes)
    result = services.documents.upload(filename=file.filename or "", content=content)
    return UploadOut(
        document=DocumentOut.from_record(result.document), deduplicated=result.deduplicated
    )


@router.get("", response_model=DocumentListOut)
def list_documents(
    services: ServicesDep,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> DocumentListOut:
    items = services.documents.list(limit=limit, offset=offset)
    return DocumentListOut(
        items=[DocumentOut.from_record(item) for item in items],
        total=services.documents.count(),
        limit=limit,
        offset=offset,
    )


@router.get("/{document_id}", response_model=DocumentOut)
def get_document(document_id: str, services: ServicesDep) -> DocumentOut:
    return DocumentOut.from_record(services.documents.get(document_id))


@router.get("/{document_id}/chunks", response_model=list[ChunkOut])
def list_chunks(
    document_id: str,
    services: ServicesDep,
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> list[ChunkOut]:
    chunks = services.documents.chunks(document_id, limit=limit, offset=offset)
    return [ChunkOut.from_record(chunk) for chunk in chunks]


@router.get("/{document_id}/pages", response_model=list[PageOut])
def list_pages(document_id: str, services: ServicesDep) -> list[PageOut]:
    return [PageOut.from_record(page) for page in services.documents.pages(document_id)]


@router.get("/{document_id}/jobs", response_model=list[JobOut])
def list_jobs(document_id: str, services: ServicesDep) -> list[JobOut]:
    return [JobOut.from_record(job) for job in services.documents.jobs(document_id)]


@router.post("/{document_id}/reprocess", response_model=DocumentOut, status_code=202)
def reprocess_document(document_id: str, services: ServicesDep) -> DocumentOut:
    record = services.documents.get(document_id)
    services.scheduler.submit(document_id)
    return DocumentOut.from_record(record)
