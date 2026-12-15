"""The ingestion pipeline.

Stages: validate -> extract -> OCR fallback -> normalise -> chunk -> index.

Every stage writes its own state before the next one starts, so a failure leaves the
document in a state that says exactly where it stopped. Errors are logged with a
traceback and stored on the document; nothing is swallowed.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from bayyina.common.errors import BayyinaError, NotFound, TransientFailure
from bayyina.common.ids import new_id, sha256_hex, stable_chunk_id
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
    ChunkSource,
    DocumentRecord,
    DocumentStatus,
    IngestionJobRecord,
    PageRecord,
    PageSource,
)
from bayyina.documents.storage import DocumentStorage
from bayyina.documents.validation import inspect_pdf
from bayyina.ingestion.chunking import chunk_page
from bayyina.ingestion.extract import ExtractedPage, content_char_count, extract_pages, pages_needing_ocr
from bayyina.ingestion.normalize import detect_language
from bayyina.ingestion.ocr import OcrEngine, OcrOutcome, build_ocr_engine
from bayyina.observability import metrics
from bayyina.observability.logging import get_logger

logger = get_logger(__name__)


class DocumentIndexer(Protocol):
    """Anything that can push a document's chunks into the vector index."""

    def index_document(self, document: DocumentRecord, chunks: list[ChunkRecord]) -> None: ...


@dataclass(frozen=True, slots=True)
class IngestionOutcome:
    document_id: str
    status: DocumentStatus
    page_count: int
    chunk_count: int
    ocr_pages: int
    language: str | None
    duration_ms: float
    error: str | None = None
    ocr_failed_pages: list[int] = field(default_factory=list)


class IngestionPipeline:
    def __init__(
        self,
        *,
        settings: Settings,
        documents: DocumentRepository,
        chunks: ChunkRepository,
        pages: PageRepository,
        jobs: IngestionJobRepository,
        storage: DocumentStorage,
        indexer: DocumentIndexer | None = None,
        ocr_engine: OcrEngine | None = None,
    ) -> None:
        self._settings = settings
        self._documents = documents
        self._chunks = chunks
        self._pages = pages
        self._jobs = jobs
        self._storage = storage
        self._indexer = indexer
        self._ocr_engine = ocr_engine

    def run(self, document_id: str) -> IngestionOutcome:
        started = time.perf_counter()
        job = self._jobs.start(
            IngestionJobRecord(
                id=new_id("job"),
                document_id=document_id,
                status="running",
                stage="start",
                attempts=0,
                started_at=utc_now_iso(),
            )
        )
        record = self._documents.get(document_id)
        if record is None:
            message = f"document {document_id} does not exist"
            self._jobs.finish(job.id, status="failed", stage="start", error_message=message)
            raise NotFound(message, details={"document_id": document_id})

        try:
            outcome = self._run_stages(record, job_id=job.id, started=started)
        except BayyinaError as exc:
            logger.warning(
                "ingestion_failed", document_id=document_id, code=exc.code, error=exc.message
            )
            self._fail(record, job.id, exc.message)
            return IngestionOutcome(
                document_id=document_id,
                status=DocumentStatus.failed,
                page_count=record.page_count or 0,
                chunk_count=0,
                ocr_pages=0,
                language=record.language,
                duration_ms=round((time.perf_counter() - started) * 1000, 2),
                error=exc.message,
            )
        except Exception as exc:  # unexpected: log the traceback, record the failure
            logger.exception("ingestion_crashed", document_id=document_id)
            self._fail(record, job.id, f"{type(exc).__name__}: {exc}")
            return IngestionOutcome(
                document_id=document_id,
                status=DocumentStatus.failed,
                page_count=record.page_count or 0,
                chunk_count=0,
                ocr_pages=0,
                language=record.language,
                duration_ms=round((time.perf_counter() - started) * 1000, 2),
                error=f"{type(exc).__name__}: {exc}",
            )
        metrics.DOCUMENTS_PROCESSED.labels(status=outcome.status.value).inc()
        return outcome

    def _run_stages(self, record: DocumentRecord, *, job_id: str, started: float) -> IngestionOutcome:
        path = self._storage.require(record.content_sha256)

        info = inspect_pdf(path, max_pages=self._settings.ingestion.max_pages)
        self._documents.update(
            record.id, status=DocumentStatus.extracting, page_count=info.page_count
        )

        pages = self._extract_with_retry(path)
        ocr_outcome = self._ocr_if_needed(record, path, pages)

        page_records = self._build_page_records(record.id, pages, ocr_outcome)
        self._pages.replace_for_document(record.id, page_records)

        ocr_pages = sum(1 for page in page_records if page.ocr_used)
        ocr_failed = [page.page_number for page in page_records if page.source is PageSource.ocr_failed]
        language = detect_language("\n".join(page.text for page in page_records))
        self._documents.update(
            record.id,
            status=DocumentStatus.chunking,
            language=language,
            ocr_pages=ocr_pages,
        )

        chunk_started = time.perf_counter()
        chunk_records = self._build_chunk_records(record.id, page_records)
        self._chunks.replace_for_document(record.id, chunk_records)
        metrics.INGESTION_STAGE_LATENCY.labels(stage="chunking").observe(
            time.perf_counter() - chunk_started
        )
        self._documents.update(record.id, status=DocumentStatus.chunked)

        if self._indexer is not None and chunk_records:
            self._documents.update(record.id, status=DocumentStatus.indexing)
            index_started = time.perf_counter()
            self._indexer.index_document(record, chunk_records)
            metrics.INGESTION_STAGE_LATENCY.labels(stage="indexing").observe(
                time.perf_counter() - index_started
            )
            self._documents.update(record.id, status=DocumentStatus.indexed)

        duration_ms = round((time.perf_counter() - started) * 1000, 2)
        detail = {
            "page_count": len(page_records),
            "chunk_count": len(chunk_records),
            "ocr_pages": ocr_pages,
            "ocr_failed_pages": ocr_failed,
            "language": language,
            "duration_ms": duration_ms,
        }
        final_status = DocumentStatus.indexed if self._indexer is not None else DocumentStatus.chunked
        self._jobs.finish(job_id, status="succeeded", stage=final_status.value, detail=detail)
        logger.info("ingestion_succeeded", document_id=record.id, **detail)
        return IngestionOutcome(
            document_id=record.id,
            status=final_status,
            page_count=len(page_records),
            chunk_count=len(chunk_records),
            ocr_pages=ocr_pages,
            language=language,
            duration_ms=duration_ms,
            ocr_failed_pages=ocr_failed,
        )

    def _extract_with_retry(self, path: Path) -> list[ExtractedPage]:
        attempts = self._settings.ingestion.retry_attempts
        last_error: Exception | None = None
        for attempt in range(1, attempts + 1):
            stage_started = time.perf_counter()
            try:
                pages = extract_pages(path)
                metrics.INGESTION_STAGE_LATENCY.labels(stage="extract").observe(
                    time.perf_counter() - stage_started
                )
                return pages
            except TransientFailure as exc:
                last_error = exc
                logger.warning(
                    "extraction_retry", attempt=attempt, attempts=attempts, error=exc.message
                )
                if attempt < attempts:
                    time.sleep(self._settings.ingestion.retry_backoff_seconds * attempt)
        raise last_error  # type: ignore[misc]

    def _ocr_if_needed(
        self, record: DocumentRecord, path: Path, pages: list[ExtractedPage]
    ) -> OcrOutcome | None:
        """OCR exactly the pages that need it. A failure here never fails the document.

        Extraction has already produced text for the readable pages. Throwing that away
        because one page would not OCR is the difference between a useful document and a
        failed upload, so an OCR problem is recorded per page and the run continues.
        """
        if not self._settings.ocr.enabled:
            return None
        needing = pages_needing_ocr(pages, min_chars=self._settings.ocr.min_chars_per_page)
        if not needing:
            return None
        try:
            engine = self._ocr_engine or build_ocr_engine(
                self._settings.ocr,
                tessdata_dir=self._settings.tessdata_path,
                output_path=self._storage.derived_path(record.content_sha256, ".ocr.pdf"),
            )
        except BayyinaError as exc:
            metrics.OCR_PAGES.labels(engine="none", status="failed").inc(len(needing))
            logger.warning(
                "ocr_engine_unavailable", document_id=record.id, error=exc.message
            )
            return OcrOutcome(
                engine="none", texts={}, failures={number: exc.message for number in needing}
            )

        stage_started = time.perf_counter()
        try:
            outcome = engine.ocr(path, needing)
        except BayyinaError as exc:
            # an engine may still raise for the whole call (a missing binary, a broken
            # install); that is a failure of those pages, not of the document
            metrics.OCR_PAGES.labels(engine=engine.name, status="failed").inc(len(needing))
            logger.warning(
                "ocr_engine_failed",
                document_id=record.id,
                engine=engine.name,
                requested=len(needing),
                error=exc.message,
            )
            return OcrOutcome(
                engine=engine.name, texts={}, failures={number: exc.message for number in needing}
            )

        usable = {number: text for number, text in outcome.texts.items() if text.strip()}
        failures = dict(outcome.failures)
        for number in needing:
            if number not in usable and number not in failures:
                failures[number] = "OCR returned no text for this page"
        metrics.OCR_PAGES.labels(engine=engine.name, status="ok").inc(len(usable))
        metrics.OCR_PAGES.labels(engine=engine.name, status="failed").inc(len(failures))
        metrics.INGESTION_STAGE_LATENCY.labels(stage="ocr").observe(
            time.perf_counter() - stage_started
        )
        if failures:
            logger.warning(
                "ocr_pages_failed",
                document_id=record.id,
                requested=len(needing),
                read=len(usable),
                failed=sorted(failures),
            )
        return OcrOutcome(engine=engine.name, texts=usable, failures=failures)

    def _build_page_records(
        self, document_id: str, pages: list[ExtractedPage], ocr: OcrOutcome | None
    ) -> list[PageRecord]:
        texts = ocr.texts if ocr else {}
        failures = ocr.failures if ocr else {}
        records: list[PageRecord] = []
        for page in pages:
            ocr_text = texts.get(page.page_number)
            failure = failures.get(page.page_number)
            if ocr_text:
                text, source, ocr_used = ocr_text, PageSource.ocr, True
            elif failure is not None:
                # keep what extraction found; the page is marked, not lost
                text, source, ocr_used = page.text, PageSource.ocr_failed, False
            else:
                text, source, ocr_used = page.text, PageSource.text, False
            records.append(
                PageRecord(
                    id=f"{document_id}_p{page.page_number}",
                    document_id=document_id,
                    page_number=page.page_number,
                    char_count=content_char_count(text),
                    source=source,
                    ocr_used=ocr_used,
                    text=text,
                    text_sha256=sha256_hex(text),
                    ocr_error=failure,
                )
            )
        return records

    def _build_chunk_records(
        self, document_id: str, pages: list[PageRecord]
    ) -> list[ChunkRecord]:
        now = utc_now_iso()
        records: list[ChunkRecord] = []
        for page in pages:
            drafts = chunk_page(
                page.page_number,
                page.text,
                chunk_size_chars=self._settings.chunking.chunk_size_chars,
                chunk_overlap_chars=self._settings.chunking.chunk_overlap_chars,
                min_chunk_chars=self._settings.chunking.min_chunk_chars,
                source=ChunkSource.ocr if page.source is PageSource.ocr else ChunkSource.text,
            )
            for draft in drafts:
                records.append(
                    ChunkRecord(
                        id=stable_chunk_id(
                            document_id, draft.page_number, draft.chunk_index, draft.text_normalized
                        ),
                        document_id=document_id,
                        page_number=draft.page_number,
                        chunk_index=draft.chunk_index,
                        text=draft.text,
                        text_normalized=draft.text_normalized,
                        char_count=draft.char_count,
                        source=draft.source,
                        text_sha256=sha256_hex(draft.text_normalized),
                        created_at=now,
                    )
                )
        return records

    def _fail(self, record: DocumentRecord, job_id: str, message: str) -> None:
        self._documents.update(
            record.id, status=DocumentStatus.failed, error_message=message[:2000]
        )
        self._jobs.finish(job_id, status="failed", stage="failed", error_message=message[:2000])
        metrics.DOCUMENTS_PROCESSED.labels(status=DocumentStatus.failed.value).inc()
