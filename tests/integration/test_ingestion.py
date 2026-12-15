"""End to end ingestion against real PDFs, real OCR and a real SQLite database."""

from __future__ import annotations

from pathlib import Path

import pytest

from bayyina.documents.models import DocumentStatus, PageSource
from bayyina.ingestion.pipeline import IngestionPipeline
from bayyina.ingestion.ocr import OcrMyPdfOcr, TesseractOcr, ocrmypdf_available
from bayyina.services import Services


def _pipeline(services: Services, *, ocr_engine=None) -> IngestionPipeline:
    return IngestionPipeline(
        settings=services.settings,
        documents=services.documents_repo,
        chunks=services.chunks_repo,
        pages=services.pages_repo,
        jobs=services.jobs_repo,
        storage=services.storage,
        ocr_engine=ocr_engine,
    )


def _ingest(services: Services, path: Path):
    from bayyina.documents.service import DocumentService

    documents = DocumentService(
        settings=services.settings,
        documents=services.documents_repo,
        chunks=services.chunks_repo,
        pages=services.pages_repo,
        jobs=services.jobs_repo,
        storage=services.storage,
        scheduler=None,
    )
    upload = documents.upload(filename=path.name, content=path.read_bytes())
    outcome = _pipeline(services).run(upload.document.id)
    return upload.document, outcome


@pytest.mark.slow
@pytest.mark.parametrize("language", ["ar", "en"])
def test_ingestion_extracts_text_chunks_and_ocr(
    services: Services, sample_documents: dict[str, Path], language: str
) -> None:
    path = sample_documents[language]
    document, outcome = _ingest(services, path)

    assert outcome.status == DocumentStatus.chunked
    assert outcome.page_count == 3
    assert outcome.chunk_count > 0
    assert outcome.ocr_pages == 1, "the scanned page must go through OCR"
    assert outcome.language in {"ar", "en"}

    pages = services.pages_repo.list_for_document(document.id)
    assert [page.page_number for page in pages] == [1, 2, 3]
    assert pages[2].ocr_used is True
    assert pages[2].source is PageSource.ocr
    assert pages[0].ocr_used is False

    chunks = services.chunks_repo.list_for_document(document.id)
    assert chunks, "chunks must be persisted"
    assert all(chunk.page_number in {1, 2, 3} for chunk in chunks)
    assert any(chunk.page_number == 3 for chunk in chunks), "the OCR page must produce chunks"

    record = services.documents_repo.get(document.id)
    assert record is not None and record.page_count == 3
    jobs = services.jobs_repo.list_for_document(document.id)
    assert jobs and jobs[0].status == "succeeded"
    assert jobs[0].detail["ocr_pages"] == 1


@pytest.mark.slow
def test_arabic_text_is_extracted_in_logical_order(
    services: Services, sample_documents: dict[str, Path]
) -> None:
    document, _ = _ingest(services, sample_documents["ar"])
    chunks = services.chunks_repo.list_for_document(document.id)
    text = " ".join(chunk.text for chunk in chunks)
    assert "عقد إيجار شقة سكنية" in text
    assert "ثمانية آلاف وخمسمائة" in text
    # the OCR page's clause must be searchable in normalised form
    normalized = " ".join(chunk.text_normalized for chunk in chunks)
    assert "المصعد" in normalized


@pytest.mark.slow
def test_chunk_ids_are_stable_across_reingestion(
    services: Services, sample_documents: dict[str, Path]
) -> None:
    document, _ = _ingest(services, sample_documents["en"])
    first = [chunk.id for chunk in services.chunks_repo.list_for_document(document.id)]
    _pipeline(services).run(document.id)
    second = [chunk.id for chunk in services.chunks_repo.list_for_document(document.id)]
    assert first == second


@pytest.mark.slow
def test_tesseract_engine_reads_the_scanned_page(
    services: Services, sample_documents: dict[str, Path]
) -> None:
    engine = TesseractOcr(services.settings.ocr, tessdata_dir=services.settings.tessdata_path)
    outcome = engine.ocr(sample_documents["ar"], [3])
    assert outcome.engine == "tesseract"
    assert "المصعد" in outcome.texts[3]


@pytest.mark.slow
@pytest.mark.skipif(not ocrmypdf_available(), reason="ocrmypdf is not usable on this host")
def test_ocrmypdf_engine_reads_the_scanned_page(
    services: Services, sample_documents: dict[str, Path]
) -> None:
    engine = OcrMyPdfOcr(
        services.settings.ocr,
        tessdata_dir=services.settings.tessdata_path,
        output_path=services.storage.derived_path("testsha", ".ocr.pdf"),
    )
    outcome = engine.ocr(sample_documents["en"], [3])
    assert outcome.engine == "ocrmypdf"
    assert "generator" in outcome.texts[3].lower()


@pytest.mark.slow
def test_upload_rejects_a_non_pdf(manual_documents) -> None:
    from bayyina.common.errors import ValidationFailure

    with pytest.raises(ValidationFailure):
        manual_documents.upload(filename="notes.txt", content=b"hello")


@pytest.mark.slow
def test_duplicate_upload_is_deduplicated(
    manual_documents, sample_documents: dict[str, Path]
) -> None:
    content = sample_documents["en"].read_bytes()
    first = manual_documents.upload(filename="lease.pdf", content=content)
    second = manual_documents.upload(filename="lease-copy.pdf", content=content)
    assert second.deduplicated is True
    assert second.document.id == first.document.id
    assert manual_documents.count() == 1
