# Final acceptance criteria

Her prompt closes with twenty criteria ("The project is not complete until..."). This file
answers each one with the evidence that settles it and, where it is not fully met, what is
missing. Nothing here is rounded up: a partial is written as a partial.

Legend: **PASS** = a command in this repo proves it. **PARTIAL** = it works in some
configuration and not in the one a reader would first try. **NOT MET** = it does not work.

| # | Criterion | Verdict | Evidence | Gap |
|---|-----------|---------|----------|-----|
| 1 | The application starts successfully | PASS | `uvicorn bayyina.main:app` logs `application_started` with the collection and database it bound; `GET /health/live` returns 200 | - |
| 2 | Backend APIs work | PASS | `POST /api/v1/search`, `POST /api/v1/workflows/rag`, `GET /api/v1/documents`, `GET /api/v1/workflows`, `GET /api/v1/workflows/{id}` all answered 200 against the running app | `POST /api/v1/answer` was removed with the simple path (ADR 0011) |
| 3 | Documents can be uploaded and processed | PASS | `POST /api/v1/documents` accepts a PDF and enqueues ingestion; `scripts/e2e_ingest.py` indexes two PDFs (3 pages each) to `status=indexed` | - |
| 4 | Arabic and English extraction work | PASS | `lease_ar.pdf` and `lease_en.pdf` both yield page text; Arabic normalisation (`tests/unit/test_normalize.py`) and page-aware chunking (`tests/unit/test_chunking.py`) pass | - |
| 5 | OCR works where required | PASS | Page 3 of both PDFs is an image; only that page is sent to OCR, tesseract reads it at 300 DPI (`ara+eng`) and it comes back `source=ocr`, with the provenance carried into the citation. A page whose OCR fails is stored `source=ocr_failed` with its own message and the document still indexes (ADR 0009) | - |
| 6 | Embeddings are generated correctly | PASS | BGE-M3 int8 ONNX, 1024-d, CLS + L2; `tests/integration/test_embeddings.py` checks dimension, normalisation and cross-lingual similarity | - |
| 7 | Qdrant stores and retrieves vectors | PASS | Collection `groq_smoke` holds named dense vectors plus the native BM25 sparse vector; dense and sparse search both return scored hits; `scripts/qdrant_status.py` prints the manifest | - |
| 8 | Hybrid retrieval works | PASS | Dense + BM25 fused with RRF (k=60); `tests/unit/test_fusion.py` covers the fusion, and the Sources page shows `dense`, `bm25`, `fused` ranks per hit from the live API | - |
| 9 | Reranking works | PARTIAL | `jina-reranker-v2-base-multilingual` int8 runs in a subprocess worker; `tests/integration/test_rerank.py` and `scripts/e2e_retrieval.py` verify it | The API cannot serve it on this 2 GB host: embedder (~900 MB) + reranker (~780 MB) + Qdrant exceed the limit and the process is SIGKILLed. The review build runs with `retrieval.rerank_enabled=false`, so `rerank` is 0 ms in the UI. See ADR 0006. |
| 10 | Simple RAG works | REMOVED | The simple path was deleted on the user's decision (ADR 0011); the workflow covers the same ground and records more | Nothing is lost: sufficiency, generation and citation validation are all stages of the workflow |
| 11 | Full RAG workflows work | PASS | `workflows/full_rag.py` (LlamaIndex Workflow) records `workflow_runs` and `workflow_events`; `tests/integration/test_workflow.py` (4 tests) passes; the Workflow page renders the real stage graph from those events | - |
| 12 | Answers contain valid citations | PASS | Every marker is validated against the retrieved evidence (`rag/citations.py`); the live answer returned `invalid_citations: []` and `tests/unit/test_citations.py` covers the rejection path | - |
| 13 | Unsupported claims are handled correctly | PARTIAL | The sufficiency gate refuses with a reason instead of answering, and an answer with no valid citation is returned as insufficient (ADR 0010) | Claim-level grounding was removed (ADR 0011): as implemented it measured lexical overlap, scored an Arabic answer over English evidence at 0.037, and could not see a wrong number. What remains catches out-of-document questions, not an in-document question whose answer is missing |
| 14 | Security mechanisms are integrated and tested | PARTIAL | Injection detection (6 tests), Presidio PII with Egyptian mobile/national-ID/IBAN recognisers (6 tests), the security gate (5 tests) and a deterministic NeMo Guardrails rail (2 tests) all pass, and the gate runs inside the request path | Arabic **personal names** are not detected by Presidio out of the box; the gap is documented in `tests/unit/test_pii.py` rather than papered over |
| 15 | Redis caching works with safe failure behavior | PARTIAL | `cache/layer.py` keys on model + prompt + config + index generation, and bypasses to an in-memory cache when Redis is unreachable: the live log shows `cache_unavailable_bypassing ... Error 111 connecting to 127.0.0.1:6379`, and the request still answered | Redis was not running in this environment, so the hit path against a real Redis is covered by unit tests (`test_cache.py`, `test_retrieval_cache.py`) and not by a live Redis instance |
| 16 | Observability is functional | PASS | `/metrics` exposes request, retrieval and stage histograms; OTel spans wrap retrieval and workflow stages (`tests/unit/test_tracing.py`); structured JSON logs carry `request_id` | - |
| 17 | Frontend pages are integrated with real APIs | PASS | All six pages read the live API through same-origin rewrites; `docs/screenshots/` holds 17 screenshots taken against the running backend (real documents, real runs, real hits) | - |
| 18 | RTL and LTR layouts work | PASS | Arabic RTL is the default and English LTR a toggle (`?lang=`); both were inspected at 1280 and 390 px, including mixed Arabic/English answer text and numeric runs | - |
| 19 | Automated tests pass | PASS | 72 unit tests plus integration groups (ingestion+embeddings 13, vectorstore+indexing 7, api 6, rerank 3, e2e 1, workflow 4, guardrails 2) pass, and the 3 new `rerank_enabled` tests pass | The whole suite cannot run in one process on this host (memory); it is run in groups, which `docs/runbooks/` documents |
| 20 | Documentation is complete | PARTIAL | `README.md`, `ARCHITECTURE.md`, `ROADMAP.md`, ADRs 0001-0007, `docs/runbooks/` | No generated API reference, no evaluation guide yet, and the 2 GB operating profile lives in ADR 0006 rather than a runbook |

## Architectural requirement (not in the list, but mandatory)

Single tenant: `rg -i tenant src/` matches one docstring in `api/deps.py` that says the
deployment is single-tenant and has no users to manage. There is no tenant id, no tenant
table, no tenant middleware, no per-tenant storage path. The only other matches are the
word "tenant" inside the sample lease contracts.

## What is not done

- Ragas and Promptfoo are not wired: their dependencies are not installed on this host and
  there was no headroom to install and run them here. `eval/README.md` records the plan.
- Sufficiency thresholds are a first-pass value (`min_rerank_score = -1.5`), not calibrated.
  Calibration needs roughly 30 Arabic and 30 English labelled questions plus 10-15
  unanswerable ones.
- No load test, no rate-limit soak, no long-running ingestion soak.

## Arabic PII scope (measured, not assumed)

The `pii` extra ships `en_core_web_sm` only. The declared entity set is structured
identifiers - email, phone, credit card, IBAN, Egyptian national ID, IP address - which the
analyzer detects in Arabic text after digit transliteration. Person names are outside the
declared set, and adding the English model's PERSON would report an Arabic name as clean,
which is worse than reporting nothing.

`scripts/test_suite.py` therefore reports a case that expects PERSON as
`SKIP: no model configured for ['PERSON']`, distinct from a detector miss. A real Arabic
name detector (CAMeL-Lab camelbert-msa-ner, or an Arabic spaCy pipeline) is a separate
decision with its own model weight; it is not in this extra.
