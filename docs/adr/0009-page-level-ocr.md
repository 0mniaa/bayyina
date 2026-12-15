# ADR 0009: OCR runs per page, and a page that fails does not fail the document

Status: accepted (supersedes the engine choice in ADR 0004)

## Context

The first real document from the user was 28 pages of Arabic: 27 pages with 1258 to 2695
characters of extracted text, and page 1 blank. Ingestion sent the whole PDF to ocrmypdf,
ocrmypdf failed with "OCR engine does not have language data for ara", the exception
propagated, and the document was marked failed. Twenty-seven readable pages were thrown away
because of one empty one.

Three separate faults produced that:

1. the page list was computed (`pages_needing_ocr` returned `[1]`) and then ignored: the
   engine was handed the document;
2. ocrmypdf rewrites the document, so "one page needs OCR" became "OCR the whole file";
3. an OCR failure was treated as a document failure, even though extraction had already
   produced text for every other page.

## Decision

* The default engine (`ocr.engine=auto`) is **tesseract per page**. It takes the page numbers
  and reads only those, at `ocr.dpi`. ocrmypdf stays selectable by name for someone who wants
  a searchable PDF, and is documented as a whole-document tool.
* Both engines report failures **per page** (`OcrOutcome.failures`) instead of raising for the
  call. Tesseract isolates each page in its own try/except, so a timeout on page 12 does not
  discard pages 1-11 and 13.
* The pipeline never fails a document because of OCR. A page whose OCR produced no text is
  stored with `source=ocr_failed` and `pages.ocr_error` set to the engine's message, keeping
  whatever text extraction found. The document continues to chunking and indexing.
* Pages are visible individually: `GET /api/v1/documents/{id}/pages` returns `source` and
  `error` per page, the UI shows the error under that page, and the ingestion job records
  `ocr_failed_pages` in its detail.

## Consequences

* A document with unreadable pages is indexed from the pages that did read. Retrieval answers
  from them; the pages that failed are visibly missing rather than silently absent.
* Language-data failures name the fix (`scripts/fetch_models.py`, or
  `BAYYINA_OCR__TESSDATA_DIR`) instead of surfacing tesseract's raw message.
* ocrmypdf is no longer on the default path, so its ghostscript dependency is optional. The
  package stays pinned for the searchable-PDF route.
* Cost: a fully scanned 100 page document now runs 100 separate tesseract calls instead of one
  ocrmypdf pass. That is slower per document and the right trade: correctness per page, and a
  failure costs one page.
