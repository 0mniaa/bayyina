"""A document with one unreadable page is still a useful document.

The defect this covers: a 28 page Arabic PDF with 27 good pages failed entirely because one
blank page was sent to OCR and the OCR engine could not load the language data. Three things
had to change and each has a test here:

1. only the pages that need OCR are sent, with an engine that takes a page list;
2. a page whose OCR fails is marked `ocr_failed` with its own message, and the extracted text
   of every other page survives;
3. OCR failing for the whole call does not fail the document.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from bayyina.common.errors import TransientFailure
from bayyina.documents.models import DocumentStatus, PageSource
from bayyina.ingestion.ocr import OcrEngine, OcrOutcome, TesseractOcr
from bayyina.ingestion.pipeline import IngestionPipeline
from bayyina.services import Services


class RecordingEngine(OcrEngine):
    """Records what it was asked for and answers from a script."""

    name = "recording"

    def __init__(self, *, texts: dict[int, str] | None = None, failures: dict[int, str] | None = None, raises: Exception | None = None) -> None:
        self.requested: list[int] = []
        self._texts = texts or {}
        self._failures = failures or {}
        self._raises = raises

    def ocr(self, pdf_path: Path, page_numbers: list[int]) -> OcrOutcome:
        self.requested = list(page_numbers)
        if self._raises is not None:
            raise self._raises
        return OcrOutcome(engine=self.name, texts=self._texts, failures=self._failures)


def _run(services: Services, documents, path: Path, engine: OcrEngine):
    upload = documents.upload(filename=path.name, content=path.read_bytes())
    pipeline = IngestionPipeline(
        settings=services.settings,
        documents=services.documents_repo,
        chunks=services.chunks_repo,
        pages=services.pages_repo,
        jobs=services.jobs_repo,
        storage=services.storage,
        ocr_engine=engine,
    )
    return upload.document, pipeline.run(upload.document.id)


def test_only_the_pages_that_need_ocr_are_requested(
    services: Services, manual_documents, sample_documents: dict[str, Path]
) -> None:
    engine = RecordingEngine(texts={3: "نص مقروء من الصفحة الممسوحة"})
    document, outcome = _run(services, manual_documents, sample_documents["ar"], engine)

    assert engine.requested == [3], "the two text pages must not be sent to OCR"
    assert outcome.ocr_pages == 1
    assert outcome.ocr_failed_pages == []

    pages = services.pages_repo.list_for_document(document.id)
    assert [page.source for page in pages] == [PageSource.text, PageSource.text, PageSource.ocr]


def test_a_failed_page_does_not_fail_the_document(
    services: Services, manual_documents, sample_documents: dict[str, Path]
) -> None:
    engine = RecordingEngine(
        failures={3: "tesseract could not load language data for ara"}
    )
    document, outcome = _run(services, manual_documents, sample_documents["ar"], engine)

    assert outcome.status == DocumentStatus.chunked
    assert outcome.chunk_count > 0, "the readable pages still produce chunks"
    assert outcome.ocr_failed_pages == [3]

    pages = services.pages_repo.list_for_document(document.id)
    failed = pages[2]
    assert failed.source is PageSource.ocr_failed
    assert failed.ocr_used is False
    assert failed.ocr_error and "ara" in failed.ocr_error
    assert pages[0].source is PageSource.text and pages[0].char_count > 0

    record = services.documents_repo.get(document.id)
    assert record is not None and record.status is DocumentStatus.chunked
    assert record.error_message is None, "the document is not an error"

    jobs = services.jobs_repo.list_for_document(document.id)
    assert jobs[0].status == "succeeded"
    assert jobs[0].detail["ocr_failed_pages"] == [3]


def test_an_engine_that_raises_for_the_whole_call_still_keeps_the_document(
    services: Services, manual_documents, sample_documents: dict[str, Path]
) -> None:
    engine = RecordingEngine(raises=TransientFailure("OCR engine does not have language data"))
    document, outcome = _run(services, manual_documents, sample_documents["en"], engine)

    assert outcome.status == DocumentStatus.chunked
    assert outcome.ocr_failed_pages == [3]
    pages = services.pages_repo.list_for_document(document.id)
    assert pages[2].source is PageSource.ocr_failed
    assert pages[2].ocr_error and "language data" in pages[2].ocr_error
    assert all(page.char_count >= 0 for page in pages)


def test_ocr_disabled_is_unchanged(
    services: Services, manual_documents, sample_documents: dict[str, Path]
) -> None:
    settings = services.settings.model_copy(deep=True)
    settings.ocr.enabled = False
    engine = RecordingEngine(texts={3: "must not be used"})
    upload = manual_documents.upload(
        filename="disabled.pdf", content=sample_documents["en"].read_bytes()
    )
    pipeline = IngestionPipeline(
        settings=settings,
        documents=services.documents_repo,
        chunks=services.chunks_repo,
        pages=services.pages_repo,
        jobs=services.jobs_repo,
        storage=services.storage,
        ocr_engine=engine,
    )
    outcome = pipeline.run(upload.document.id)

    assert engine.requested == [], "OCR must not run when it is disabled"
    assert outcome.status == DocumentStatus.chunked
    pages = services.pages_repo.list_for_document(upload.document.id)
    assert all(page.source is PageSource.text for page in pages)
    assert outcome.ocr_failed_pages == []


def test_tesseract_isolates_a_page_that_fails(
    services: Services, sample_documents: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """One bad page inside the engine must not take the other pages with it."""
    import pytesseract

    calls: list[str] = []
    real = pytesseract.image_to_string

    def fake(image, **kwargs):
        calls.append("call")
        if len(calls) == 2:
            raise pytesseract.TesseractError(1, "Failed loading language 'ara'")
        return real(image, **kwargs)

    monkeypatch.setattr(pytesseract, "image_to_string", fake)

    engine = TesseractOcr(services.settings.ocr, tessdata_dir=services.settings.tessdata_path)
    outcome = engine.ocr(sample_documents["ar"], [1, 2, 3])

    assert sorted(outcome.texts) == [1, 3]
    assert sorted(outcome.failures) == [2]
    assert "fetch_models.py" in outcome.failures[2], "the message must say how to fix it"
    assert outcome.texts[1].strip(), "the page before the failure still has text"


def test_a_page_missing_from_the_outcome_is_reported_not_dropped(
    services: Services, manual_documents, sample_documents: dict[str, Path]
) -> None:
    """An engine that silently skips a page must not look like a clean run."""
    engine = RecordingEngine(texts={})
    document, outcome = _run(services, manual_documents, sample_documents["en"], engine)

    assert outcome.ocr_failed_pages == [3]
    pages = services.pages_repo.list_for_document(document.id)
    assert pages[2].ocr_error == "OCR returned no text for this page"


def test_the_api_surfaces_the_page_error() -> None:
    from bayyina.api.schemas import PageOut
    from bayyina.documents.models import PageRecord

    record = PageRecord(
        id="doc_p7",
        document_id="doc",
        page_number=7,
        char_count=0,
        source=PageSource.ocr_failed,
        ocr_used=False,
        text="",
        text_sha256="0" * 64,
        ocr_error="tesseract could not load language data for ara",
    )
    payload = PageOut.from_record(record)
    assert payload.source == "ocr_failed"
    assert payload.error and "ara" in payload.error
