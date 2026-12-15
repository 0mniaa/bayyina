# Bayyina architecture

Bayyina is a **single-tenant** application: one deployment serves one organisation. There is
no tenant column, no tenant resolution, no per-tenant isolation and no tenant management
code anywhere in this repository. Multi-tenancy is deliberately out of scope, not deferred.

## Shape

A modular monolith. One process, clear module boundaries, no network hop between modules.

```
                 +-----------------------------+
  HTTP  -------> |  api/  (FastAPI routes)      |
                 +--------------+--------------+
                                |
                 +--------------v--------------+
                 |  documents/  ingestion/      |   document management + pipeline
                 +--------------+--------------+
                                |
        +-----------------------+-----------------------+
        |                       |                       |
+-------v-------+      +--------v--------+     +--------v--------+
| db/  (SQLite) |      | embeddings/     |     | vectorstore/    |
| system of     |      | BGE-M3 int8 ONNX|     | Qdrant: dense + |
| record        |      | 1024 dims       |     | native BM25     |
+---------------+      +-----------------+     +-----------------+
                                |
                       +--------v--------+
                       | retrieval/      |   dense + sparse -> RRF -> rerank -> sufficiency
                       +-----------------+
```

## Modules and responsibilities

| Module | Responsibility | Does not |
| --- | --- | --- |
| `api/` | HTTP surface, request/response schemas, auth, error mapping | contain business rules |
| `config/` | typed settings, validation, path resolution | read the environment anywhere else |
| `documents/` | upload validation, content addressed storage, document lifecycle | extract text |
| `ingestion/` | extract, OCR fallback, normalisation, chunking, pipeline orchestration | know about HTTP |
| `embeddings/` | text to 1024-dim dense vectors (BGE-M3 int8 ONNX) | store anything |
| `vectorstore/` | Qdrant collection lifecycle, manifest, upserts, searches | decide relevance policy |
| `retrieval/` | hybrid retrieval, RRF fusion, reranking, sufficiency | generate answers |
| `db/` | SQLite schema, migrations, repositories | hold vectors |
| `observability/` | structured logging, request context, Prometheus metrics | own configuration |
| `services.py` | composition root: wires the object graph | hide dependencies |

Modules talk through constructor arguments and small protocols (`DocumentIndexer`,
`OcrEngine`), which is what makes them testable without a server, a model or a network.

## Data flow

1. `POST /api/v1/documents` validates the upload (extension, `%PDF-` header, size), hashes
   the bytes, and stores the file under `storage/documents/<sha2>/<sha>.pdf`. Identical
   bytes are deduplicated by content hash.
2. The ingestion pipeline runs on a single background worker and records its state in
   SQLite at every stage: `pending -> extracting -> chunking -> chunked -> indexing -> indexed`
   (or `failed` with the error message).
3. Extraction is block level PyMuPDF. Pages whose text layer is too thin go through OCR
   (ocrmypdf by default, tesseract per page as fallback), configured for `ara+eng`.
4. Pages are normalised and chunked. **Chunks never cross a page boundary**, so every chunk
   is citable to exactly one page. Chunk ids are deterministic: `sha256(document|page|index|text)`.
5. Each chunk is embedded (BGE-M3, 1024 dims) and upserted into Qdrant as a named dense
   vector plus a named sparse BM25 vector (Qdrant's native inference, IDF modifier).
6. Retrieval runs dense and sparse searches in parallel, fuses with RRF (k=60), reranks the
   fused candidates with a cross-encoder, and reports whether the evidence is sufficient.

## The RAG path

`workflows/full_rag.py` is a LlamaIndex Workflow with conditional stages: query analysis,
optional rewriting, retrieval over one or many queries, optional HyDE, fusion, sufficiency,
generation and citation validation. Every stage writes a `workflow_events` row, which is what
the workflow inspector displays. There is one path: the sequential baseline and claim-level
grounding were removed (ADR 0011).

HyDE and multi-query are configuration and are off by default; the prompt says they stay
optional until an evaluation shows they help.

Citation validation checks that every `[2]` exists in the supplied evidence and drops the ones
that do not. It cannot tell whether a sentence is true; nothing in the pipeline claims to
(ADR 0011).

## Storage split

* **SQLite** is the system of record: documents, pages, chunks, ingestion jobs, index
  generation. Deleting Qdrant would lose the index but not the content: the index can be
  rebuilt from SQLite.
* **Qdrant** holds vectors and citation payload. It is derived data.
* **Redis** (phase 8) will cache retrieval and answers; the application must keep working
  when it is down.

## Two texts per chunk

`chunks.text` is the display form (diacritics preserved) and is what a citation shows.
`chunks.text_normalized` is the folded search form (diacritics, tatweel, alef/ya/ta-marbuta
variants and Arabic-Indic digits normalised). Embeddings and BM25 terms are built from the
normalised form, which is why "الإيجار" matches "الايجار".

## Security posture (phases 0-4)

* API key authentication (`X-API-Key`) when configured; required in production.
* Upload validation before anything is written.
* All SQL is parameterised; no string interpolation of user input.
* Retrieved document text is untrusted input by construction: the retrieval layer returns
  evidence objects with provenance, never instructions. Guardrails, PII redaction and
  citation/claim verification arrive in phase 7.
* No destructive vector-store operation runs automatically. A collection whose manifest
  does not match the expected schema is reported and left alone (see ADR 0003).
