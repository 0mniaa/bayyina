"""Document management: upload, lookup, and handing work to the ingestion scheduler."""

from __future__ import annotations

from dataclasses import dataclass

from bayyina.common.errors import NotFound
from bayyina.common.ids import new_id, sha256_hex
from bayyina.common.time import utc_now_iso
from bayyina.config.settings import Settings
from bayyina.db.repositories import (
    ChunkRepository,
    DocumentRepository,
    IngestionJobRepository,
    PageRepository,
)
from bayyina.documents.models import (
    ChunkRecord,
    DocumentRecord,
    DocumentStatus,
    IngestionJobRecord,
    PageRecord,
)
from bayyina.documents.storage import DocumentStorage
from bayyina.documents.validation import validate_upload
from bayyina.ingestion.scheduler import IngestionScheduler
from bayyina.observability.logging import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class UploadResult:
    document: DocumentRecord
    deduplicated: bool


class DocumentService:
    def __init__(
        self,
        *,
        settings: Settings,
        documents: DocumentRepository,
        chunks: ChunkRepository,
        pages: PageRepository,
        jobs: IngestionJobRepository,
        storage: DocumentStorage,
        scheduler: IngestionScheduler | None = None,
    ) -> None:
        self._settings = settings
        self._documents = documents
        self._chunks = chunks
        self._pages = pages
        self._jobs = jobs
        self._storage = storage
        self._scheduler = scheduler

    def upload(self, *, filename: str, content: bytes) -> UploadResult:
        validate_upload(filename, content, max_bytes=self._settings.api.max_upload_bytes)
        content_sha256 = sha256_hex(content)
        existing = self._documents.get_by_hash(content_sha256)
        if existing is not None:
            logger.info(
                "document_deduplicated", document_id=existing.id, content_sha256=content_sha256
            )
            return UploadResult(document=existing, deduplicated=True)

        self._storage.put(content_sha256, content)
        now = utc_now_iso()
        record = DocumentRecord(
            id=new_id("doc"),
            filename=filename,
            content_sha256=content_sha256,
            size_bytes=len(content),
            media_type="application/pdf",
            status=DocumentStatus.pending,
            metadata={},
            created_at=now,
            updated_at=now,
        )
        self._documents.create(record)
        logger.info(
            "document_created",
            document_id=record.id,
            filename=filename,
            size_bytes=len(content),
        )
        if self._scheduler is not None:
            self._scheduler.submit(record.id)
        return UploadResult(document=record, deduplicated=False)

    def get(self, document_id: str) -> DocumentRecord:
        record = self._documents.get(document_id)
        if record is None:
            raise NotFound("document not found", details={"document_id": document_id})
        return record

    def list(self, *, limit: int = 50, offset: int = 0) -> list[DocumentRecord]:
        return self._documents.list(limit=limit, offset=offset)

    def chunks(self, document_id: str, *, limit: int = 100, offset: int = 0) -> list[ChunkRecord]:
        self.get(document_id)
        return self._chunks.list_for_document(document_id, limit=limit, offset=offset)

    def pages(self, document_id: str) -> list[PageRecord]:
        self.get(document_id)
        return self._pages.list_for_document(document_id)

    def jobs(self, document_id: str) -> list[IngestionJobRecord]:
        self.get(document_id)
        return self._jobs.list_for_document(document_id)

    def count(self) -> int:
        return self._documents.count()

    def require_file(self, document_id: str) -> tuple[DocumentRecord, str]:
        record = self.get(document_id)
        self._storage.require(record.content_sha256)
        return record, str(self._storage.path_for(record.content_sha256))
