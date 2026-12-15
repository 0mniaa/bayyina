"""OCR fallback.

Two engines, one interface:

* tesseract (default) renders the pages that were asked for at the configured DPI and reads
  them. It takes a page list, so a document with one unreadable page costs one page of OCR,
  not a rewrite of the whole file.
* ocrmypdf adds a text layer to the whole document. It is kept because it is good at producing
  a searchable PDF, but it is the wrong tool for a partial-page job: it processes the document,
  not the page numbers you hand it, and one missing language file fails all of it.

Both report failures per page rather than as one exception: a page that could not be read is
recorded with its own message and the rest of the document survives.
"""

from __future__ import annotations

import os
import shutil
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import pymupdf
import pytesseract
from PIL import Image

from bayyina.common.errors import TransientFailure
from bayyina.config.settings import OcrSettings
from bayyina.ingestion.extract import extract_pages
from bayyina.observability.logging import get_logger

logger = get_logger(__name__)

# ocrmypdf checks available tesseract languages with the process environment, so the
# tessdata directory has to be set process wide for the duration of the call.
_TESSDATA_LOCK = threading.Lock()


@contextmanager
def _tessdata_environment(path: Path) -> Iterator[dict[str, str]]:
    environment = {"TESSDATA_PREFIX": str(path)}
    with _TESSDATA_LOCK:
        previous = os.environ.get("TESSDATA_PREFIX")
        if path.exists():
            os.environ["TESSDATA_PREFIX"] = str(path)
        try:
            yield environment
        finally:
            if previous is None:
                os.environ.pop("TESSDATA_PREFIX", None)
            else:
                os.environ["TESSDATA_PREFIX"] = previous


@dataclass(frozen=True, slots=True)
class OcrOutcome:
    engine: str
    texts: dict[int, str]
    failures: dict[int, str] = field(default_factory=dict)

    @property
    def pages_read(self) -> int:
        return sum(1 for text in self.texts.values() if text.strip())


def _explain(exc: Exception) -> str:
    """Turn tesseract's message into something a user can act on."""
    message = str(exc).strip()
    lowered = message.lower()
    if "language data" in lowered or "failed loading language" in lowered or "tessdata" in lowered:
        return (
            f"{message} - tesseract cannot find the traineddata for the configured languages. "
            "Run python scripts/fetch_models.py (it downloads ara and eng into models/tessdata), "
            "or set BAYYYINA_OCR__TESSDATA_DIR to a directory that has them."
        )
    return message


class OcrEngine:
    name: str = "base"

    def ocr(self, pdf_path: Path, page_numbers: list[int]) -> OcrOutcome:  # pragma: no cover - interface
        raise NotImplementedError


class TesseractOcr(OcrEngine):
    name = "tesseract"

    def __init__(self, settings: OcrSettings, *, tessdata_dir: Path) -> None:
        self._settings = settings
        self._tessdata_dir = tessdata_dir

    def _config(self) -> str:
        parts = ["--psm 3"]
        if self._tessdata_dir.exists():
            parts.append(f'--tessdata-dir "{self._tessdata_dir}"')
        return " ".join(parts)

    def ocr(self, pdf_path: Path, page_numbers: list[int]) -> OcrOutcome:
        texts: dict[int, str] = {}
        failures: dict[int, str] = {}
        try:
            document = pymupdf.open(pdf_path)
        except (RuntimeError, OSError) as exc:
            # the file itself will not open: every requested page failed, the document is not
            # failed, and the caller keeps whatever text extraction already produced
            message = f"tesseract OCR could not open the PDF: {exc}"
            logger.warning("ocr_pdf_unreadable", engine=self.name, error=str(exc))
            return OcrOutcome(
                engine=self.name, texts={}, failures={number: message for number in page_numbers}
            )

        with document:
            for page_number in page_numbers:
                try:
                    page = document[page_number - 1]
                    pixmap = page.get_pixmap(dpi=self._settings.dpi)
                    image = Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)
                    texts[page_number] = pytesseract.image_to_string(
                        image,
                        lang=self._settings.languages,
                        config=self._config(),
                        timeout=self._settings.timeout_seconds,
                    )
                except (RuntimeError, OSError, pytesseract.TesseractError) as exc:
                    failures[page_number] = _explain(exc)
                    logger.warning(
                        "ocr_page_failed",
                        engine=self.name,
                        page=page_number,
                        error=failures[page_number],
                    )
        logger.info(
            "ocr_completed", engine=self.name, pages=len(texts), failed=len(failures)
        )
        return OcrOutcome(engine=self.name, texts=texts, failures=failures)


class OcrMyPdfOcr(OcrEngine):
    name = "ocrmypdf"

    def __init__(self, settings: OcrSettings, *, tessdata_dir: Path, output_path: Path) -> None:
        self._settings = settings
        self._tessdata_dir = tessdata_dir
        self._output_path = output_path

    def ocr(self, pdf_path: Path, page_numbers: list[int]) -> OcrOutcome:
        import ocrmypdf

        try:
            with _tessdata_environment(self._tessdata_dir) as environment:
                ocrmypdf.ocr(
                    str(pdf_path),
                    str(self._output_path),
                    language=self._settings.languages,
                    skip_text=True,
                    optimize=0,
                    jobs=1,
                    deskew=False,
                    rotate_pages=False,
                    progress_bar=False,
                    tesseract_env=environment,
                )
            searchable = extract_pages(self._output_path)
        except Exception as exc:  # ocrmypdf raises many distinct error types
            message = f"ocrmypdf failed: {_explain(exc)}"
            logger.warning("ocr_document_failed", engine=self.name, error=message)
            return OcrOutcome(
                engine=self.name, texts={}, failures={number: message for number in page_numbers}
            )
        wanted = set(page_numbers)
        texts = {
            page.page_number: page.text
            for page in searchable
            if page.page_number in wanted and page.text.strip()
        }
        missing = {number: "ocrmypdf produced no text for this page" for number in wanted - set(texts)}
        logger.info("ocr_completed", engine=self.name, pages=len(texts), failed=len(missing))
        return OcrOutcome(engine=self.name, texts=texts, failures=missing)


def ocrmypdf_available() -> bool:
    if shutil.which("ocrmypdf") is None and shutil.which("gs") is None:
        return False
    try:
        import ocrmypdf  # noqa: F401
    except Exception:  # pragma: no cover - import guard
        return False
    return True


def build_ocr_engine(
    settings: OcrSettings, *, tessdata_dir: Path, output_path: Path
) -> OcrEngine:
    if settings.engine == "tesseract":
        return TesseractOcr(settings, tessdata_dir=tessdata_dir)
    if settings.engine == "ocrmypdf":
        if not ocrmypdf_available():
            raise TransientFailure(
                "ocr engine is set to ocrmypdf but it is not usable on this host"
            )
        return OcrMyPdfOcr(settings, tessdata_dir=tessdata_dir, output_path=output_path)
    # auto: tesseract, because it OCRs exactly the pages that need it. ocrmypdf stays
    # available by name for someone who wants a searchable PDF, but it is not the default:
    # a 28 page document with one blank page must not become a 28 page OCR job.
    return TesseractOcr(settings, tessdata_dir=tessdata_dir)
