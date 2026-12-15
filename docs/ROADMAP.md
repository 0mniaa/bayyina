# Implementation roadmap

Her prompt defines eleven phases. This repository is being built in that order, and this
file is the honest status of each one.

| Phase | Scope | Status |
| --- | --- | --- |
| 0 | Architecture, directory structure, module boundaries, configuration, dependency lock, ADRs | **done** |
| 1 | Backend foundation: settings validation, structured logging, error handling, FastAPI skeleton, health endpoints, metrics | **done** |
| 2 | Database and ingestion: SQLite system of record, PDF validation, PyMuPDF extraction, OCR fallback, Arabic normalisation, page-aware chunking, deterministic ids, status and retries | **done** |
| 3 | Embeddings and vector store: BGE-M3 int8 ONNX (1024 dims), Qdrant collection manifest, no automatic destructive operations, migration runbook | **done** |
| 4 | Hybrid retrieval and reranking: dense + native BM25, RRF k=60, cross-encoder rerank, filters, sufficiency assessment | **built, end to end retrieval not verified on this host** |
| 5 | LLM providers (Groq, optional Ollama) and citation validation | **done**; the simple RAG path was later removed (ADR 0011) |
| 6 | Full RAG workflow with LlamaIndex Workflows, claim-level grounding | **done** |
| 7 | Security: NeMo Guardrails, Presidio plus custom Arabic PII recognisers, prompt-injection detection | **done** (deterministic rail; LLM rails not enabled) |
| 8 | Redis caching with safe bypass, OpenTelemetry tracing | **done** (cache wired into retrieval; OTel spans on retrieval and workflow stages; console exporter optional) |
| 9 | Next.js frontend: chat, documents, sources, workflow inspector, evaluation, settings, RTL/LTR | not started |
| 10 | Integration, evaluation (Ragas 0.4.4, Promptfoo), full test suite, documentation | not started |

## Known gaps after phase 5

* **The Groq provider has never been called against the live service.** No key was
  available. Its request building, retry, rate-limit and error handling are covered by a
  mocked transport only. A key is the only missing piece.
* **Reranker model.** Her prompt names BGE-reranker-v2-m3. Its int8 ONNX export is 568 MB,
  which does not fit next to the 568 MB embedder on a 1.9 GiB host. The default is
  `jina-reranker-v2-base-multilingual` int8 (280 MB, 100+ languages including Arabic).
  It is one setting to swap back on a machine with more memory: `BAYYINA_RERANKER__MODEL_DIR`.
* **The reranker now runs out of process** (`bayyina.retrieval.rerank_worker`): it loads on
  demand, answers, and exits when idle. `tests/integration/test_rerank.py` verifies it.
* **Retrieval cannot yet be verified end to end on this host.** Measured here: the BGE-M3
  int8 session is ~900 MB resident after its first run, the reranker worker ~600 MB, Qdrant
  ~97 MB. Ingestion plus embedding inside the test runner peaks at ~1.83 GB and the kernel
  kills the process on a 1.99 GB box. `tests/integration/test_retrieval.py` is written and
  runs only where there is headroom. Options: more RAM (4 GB is plenty), a smaller embedding
  model, or running ingestion and retrieval in separate processes.
* **Sufficiency thresholds** are a first-pass value from the demo set (-1.5 rerank floor),
  not a calibrated one.

## Phases 6-9 as built

* **Phase 6** - `workflows/full_rag.py` (LlamaIndex Workflow, conditional stages, claim
  grounding) with `workflow_runs` / `workflow_events` persistence and
  `fail_orphaned_runs` reconciliation at startup.
* **Phase 7** - injection detection, Presidio PII with Egyptian recognisers, a single
  security gate, and a deterministic NeMo Guardrails rail (ADR 0007).
* **Phase 8** - cache layer keyed on model + prompt + config + index generation, wired into
  `HybridRetriever`, with OTel spans on retrieval and workflow stages.
* **Phase 9** - review UI on the live API: chat with citation navigation, documents, sources,
  workflow inspector, evaluation, settings; Arabic RTL and English LTR; 17 screenshots in
  `docs/screenshots/`. The Groq provider was called for real once (openai/gpt-oss-120b, the
  Arabic lease question): answer "المالك يتحمل مصاريف إصلاح المصعد بالكامل [1]", citation to
  `lease_ar.pdf` p3 `source=ocr`, 800 prompt / 116 completion tokens, 3189 ms wall.

## Phase 10 status

* Acceptance criteria answered item by item in `docs/ACCEPTANCE.md` (20 criteria, 4 partial).
* `retrieval.rerank_enabled` covered by `tests/unit/test_rerank_switch.py`.
* Promptfoo executed against the live API: 5 of 6 assertions pass; the unanswerable question
  is wrongly accepted by the sufficiency gate (see ACCEPTANCE item 13).
* Ragas is specified in `eval/ragas_eval.py` and **not executed**: `ragas` is not installed
  and the host has no headroom. `eval/README.md` says what to run and where.

## Deferred on purpose (the user's call, 15 December)

Two changes were specified and then deliberately postponed. Both are recorded here with the
risk that has to be handled when they are picked up.

### 1. Arabic normalisation via camel-tools or pyarabic

* **What would change**: `ingestion/normalize.py` currently does its own folding (alef/ya/
  ta-marbuta variants, diacritics, Arabic-Indic digits) with Unicode ranges and small
  translation tables. A library would replace that with a maintained implementation, and the
  chunk text handed to the embedder and to BM25 would change.
* **Why deferred**: chunk ids are derived from chunk text, so every chunk id changes, and the
  vector store and the BM25 index both have to be rebuilt. That is a full re-index of every
  document, which is not a change to slip in at the end of a phase.
* **Risk to handle**: the normaliser version must be recorded with the index generation (the
  manifest already carries the embedding model and schema version; it needs a normaliser
  version too), so a change forces a re-index instead of silently mixing old and new chunk ids
  in one collection. Without that, retrieval returns chunks whose ids no longer correspond to
  their text and citations point at the wrong passage.

### 2. A small Arabic prompt-injection classifier as a first-line signal

* **What would change**: `security/injection.py` is six regex rule families (inventory and
  verdicts in the README). A classifier would run before them and score the question; the
  regexes would stay as a cheap pre-filter and for the audit trail.
* **Why deferred**: it adds a model to a host that is already at its memory ceiling, and its
  false-positive rate on legitimate Arabic questions is unknown until it is measured against a
  labelled set.
* **Risk to handle**: false positives refusing valid questions. It needs a threshold that is
  calibrated rather than guessed, every decision logged with its score and the model version,
  and it must never be the only gate: a classifier score alone must not be able to refuse a
  request without the rule layer agreeing or a human-visible reason being recorded. It must
  also stay under roughly 60 ms per question; above that it belongs in a batch job, not the
  request path.
