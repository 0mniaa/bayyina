# ADR 0004: OCR strategy

Status: accepted (phase 2). **Superseded in part by ADR 0009**: the default engine is now
tesseract per page, and a page-level OCR failure no longer fails the document.

## Context

Arabic documents are frequently scans. The prompt asks for OCRmyPDF and Tesseract with
Arabic and English support, and warns that a page can be a mix.

## Decision

* A page needs OCR when its extracted text has fewer than `ocr.min_chars_per_page` content
  characters. The threshold is configuration, not a constant in code.
* Default engine is ocrmypdf with `skip_text=True`: it adds a text layer only to pages that
  lack one, so mixed documents cost a single pass and already-good pages are untouched.
* Fallback engine is tesseract per page at `ocr.dpi` (300 default), used when ocrmypdf or
  its ghostscript dependency is unavailable, or when `ocr.engine=tesseract` is set.
* Both engines read languages `ara+eng` from `models/tessdata`, which must also contain
  tesseract's `configs/` directory because ocrmypdf needs the `hocr` config file.

## Consequences

* OCR provenance is recorded per page (`pages.ocr_used`, `pages.source`), and chunks carry
  `source=ocr`, so a citation can say the text came from a scan.
* Arabic OCR quality depends on scan quality; the demo documents read cleanly at 300 DPI.
