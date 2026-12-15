# Bayyina

Arabic-first, English-equal document intelligence and RAG over your own documents. One
FastAPI service owns ingestion, hybrid retrieval, generation and citation checking, with
SQLite as the system of record and Qdrant for the index. The Next.js UI is a review surface
over that API: a conversation, a citations tab and a live workflow tab, all reading real runs.

Single tenant by design: one deployment, one organisation, no tenant concept anywhere in the
code (ADR 0001). Written for a 2 GB CPU-only host, which is why the models are int8 ONNX and
the reranker runs out of process.

![Architecture](docs/architecture.svg)

## Run it

```
python3 -m venv .venv && .venv/bin/pip install -r requirements.lock
.venv/bin/python scripts/fetch_models.py            # ~850 MB once: BGE-M3, reranker, tessdata
docker run -d -p 6333:6333 -v bayyina_qdrant:/qdrant/storage qdrant/qdrant:v1.20.3
export BAYYINA_LLM__PROVIDER=groq BAYYINA_LLM__GROQ_API_KEY=...   # or leave provider=stub
.venv/bin/python scripts/doctor.py                  # checks all of the above, says what is missing
.venv/bin/uvicorn bayyina.main:app --port 8000
cd frontend && npm ci && npm run build && npm start                 # http://localhost:3000
```

### Where documents go

There is no folder to drop PDFs into. Documents enter through the app: open
http://localhost:3000/documents and use the upload panel at the top of the page - drag files
onto it or click to pick them, several at once if you like. Each file is POSTed to
`POST /api/v1/documents`, and the panel shows its own progress, then the ingest outcome
(status, pages, chunks, OCR pages) read back from the API. The list below refreshes when an
upload finishes. Limits: PDF only, 50 MiB per file (`BAYYINA_API__MAX_UPLOAD_BYTES`), and the
panel refuses a file locally before sending when it is over the limit.

The browser never holds the API key. The Next app proxies `/api/*` to the FastAPI service from
its own server process and injects `X-API-Key` there, so start the UI with the same key the API
was started with:

```
BAYYINA_API__API_KEY=... npm start     # in frontend/
```

If the key is missing from the UI process, every upload and list call returns 401 and the
documents page says so rather than showing an empty list.

`scripts/doctor.py` is read-only and changes nothing: it checks the Python version, the
virtualenv, that every dependency declared in `pyproject.toml` is installed, the tesseract
binary and its Arabic and English traineddata, ghostscript, qpdf, that Qdrant answers, that
the model files are on disk, that `.env` exists and that every key in it maps to a real
setting, and finally that `bayyina.main` imports. Each failure prints the command that fixes
it, and the exit code is 1 while any check fails. Run it before reporting a first-install
problem: it names the missing piece instead of leaving you with a traceback.
OCR runs **per page**: a page whose extracted text is under `ocr.min_chars_per_page` is the
only page sent to the engine, and tesseract reads just those pages at `ocr.dpi` (ADR 0009).
If OCR fails on a page, that page is stored with `source=ocr_failed` and the engine's message
in `pages.ocr_error`, the UI shows the message under that page, and the document still indexes
from the pages that did read. One blank or unreadable page never fails a whole document.

OCR needs system packages: `tesseract-ocr` with `tesseract-ocr-ara` and `tesseract-ocr-eng`.
Without them text extraction still works and image-only pages come back `ocr_failed` instead of
silently empty. `ghostscript` and `qpdf` are only needed for the optional whole-document
ocrmypdf route (`BAYYINA_OCR__ENGINE=ocrmypdf`) and for PDF repair.

PII redaction is off by default and needs the optional extra: `pip install -e ".[pii]"`
(presidio plus the `en_core_web_sm` spaCy model). Without it the app runs normally; turning
`BAYYINA_SECURITY__REDACT_PII_IN_PROMPTS=true` without the extra fails at startup with a
`configuration_error` naming the install command, not a `ModuleNotFoundError`.

On a 2 GB host also set `BAYYINA_RETRIEVAL__RERANK_ENABLED=false` (ADR 0006): both ONNX models
resident at once is more than the box has.

`docker/docker-compose.yml` exists and **has never been run by anyone** - it was written on a
host with no container runtime. It defines `api` and `qdrant` only, no UI service, and does not
pass the Groq key.

## Module map

| module | owns | start at |
|---|---|---|
| `api/` | HTTP surface, request context, error envelope, API key | `api/app.py`, `api/routes/` |
| `documents/` | upload validation, document records, page and chunk reads | `documents/validation.py` |
| `ingestion/` | PDF text, OCR fallback, Arabic normalisation, page-aware chunking | `ingestion/pipeline.py` |
| `embeddings/` | BGE-M3 int8 ONNX, CLS pooling, L2 | `embeddings/onnx_bge_m3.py` |
| `vectorstore/` | Qdrant collection, named dense + native BM25, manifest validation | `vectorstore/qdrant_store.py` |
| `retrieval/` | dense + BM25 + RRF, reranker worker, sufficiency gate | `retrieval/hybrid.py` |
| `rag/` | prompt construction, citation validation | `rag/prompts.py`, `rag/citations.py` |
| `workflows/` | the full workflow and its stage persistence | `workflows/full_rag.py` |
| `security/` | injection detection, PII, the gate, NeMo Guardrails rail | `security/guard.py` |
| `cache/` | key building and the Redis layer with in-memory bypass | `cache/layer.py` |
| `observability/` | JSON logs, Prometheus metrics, OTel spans | `observability/tracing.py` |
| `config/` | every setting, one file | `config/settings.py` |
| `frontend/` | the review UI | `frontend/app/page.tsx` |

## The workflow

`POST /api/v1/workflows/rag` answers in one call; `/rag/start` returns a run id to poll. Both
run the same LlamaIndex workflow, whose stages are persisted one row at a time in
`workflow_events`.

| stage | what it does | conditional? |
|---|---|---|
| `query_analysis` | language detection, decides which optional stages run | always |
| `query_rewrite` | one extra LLM call producing alternative phrasings | only when `workflow.multi_query` |
| `hyde` | generates a hypothetical answer and retrieves with it | only when `workflow.hyde` |
| `retrieval` | dense + BM25 + RRF, then the cross-encoder | always |
| `sufficiency` | refuses when the evidence does not support an answer | always |
| `generation` | the answer, with `[n]` markers | always |
| `citation_validation` | drops or flags markers that do not map to evidence | always |

HyDE and multi-query are **off by default**. They cost an extra model call each and on the
demo corpus they made results worse, not better. `query_rewrite` in the table is the same
setting as multi-query: one rewrite pass, not a loop.

## Sufficiency: what it refuses, and what it does not

The gate refuses a question when the evidence is not good enough, and it now compares like with
like: the top chunk's cosine similarity (or its cross-encoder score when reranking is on) against
`retrieval.min_dense_score` / `min_rerank_score`. It used to compare a cosine threshold against the
RRF fused score, which is about 0.03, so it passed everything (ADR 0010).

Measured on a 28 page legal document: questions answered by the document score 0.525 to 0.699
dense, questions about something else entirely score 0.305 and 0.389, and the floor is 0.45. What
it does **not** catch is a question on a topic the document covers whose specific answer is absent
("what does this law require for encrypting data at rest"): that scores 0.561, inside the
in-document band. A floor high enough to refuse it would also refuse a legitimate question at
0.525. Catching that needs an answer-level check, not a threshold.

## Verified, and not verified

Verified here, with the command that shows it:

* `pytest tests/unit` - 118 tests, plus integration groups (ingestion+embeddings, vectorstore,
  api, rerank, workflow, guardrails). The suite is run in groups because the whole thing in one
  process exceeds this host's memory.
* Ingestion of both sample leases, including the OCR page, to `status=indexed`.
* `POST /api/v1/workflows/rag` returning an answer with `[1]` and a citation to `lease_ar.pdf`
  p3 (`source=ocr`), `invalid_citations: []`.
* One real Groq call (`openai/gpt-oss-120b`): 800 prompt / 116 completion tokens, 3189 ms.
* Promptfoo against the live API: 5 of 6 assertions pass. The unanswerable question is
  accepted, which is a real finding about the gate, not a harness bug.
* The UI's six pages against the live API, screenshots in `docs/screenshots/`.

Not verified, stated plainly:

* **The reranker is off in the running deployment on this host** (memory ceiling, ADR 0006).
  It is covered by tests and `scripts/e2e_retrieval.py`, not by the live UI.
* **The sufficiency threshold is not calibrated** (`min_rerank_score = -1.5` is a first pass).
  Measured: the gate accepts unanswerable questions.
* **Ragas has not been run.** `eval/ragas_eval.py` is written and marked unexecuted; `ragas`
  is not installed here.
* **`docker/docker-compose.yml` has never been exercised.**
* No load test, no soak test, no rate-limit test.

## Choosing the models

Both the embedder and the reranker are configuration, not code (ADR 0008). Defaults are BGE-M3
int8 ONNX and jina-reranker-v2 int8 ONNX.

```
# a model you already have on disk, no ONNX export needed
export BAYYINA_EMBEDDINGS__BACKEND=hf
export BAYYINA_EMBEDDINGS__MODEL_ID=C:/Users/you/.cache/huggingface/hub/models--Qwen--Qwen3-Embedding-0.6B/snapshots/<rev>
export BAYYINA_EMBEDDINGS__POOLING=last_token
export BAYYINA_EMBEDDINGS__DIMENSION=1024
export BAYYINA_EMBEDDINGS__QUERY_PREFIX="Instruct: Given a web search query, retrieve relevant passages\nQuery: "
```

`model_id` takes a local directory or a Hub repo id. Per-model settings are `pooling`
(cls | mean | last_token), `normalize`, `dimension`, `max_tokens`, `query_prefix`,
`document_prefix`, `device`, `dtype`, `trust_remote_code`; the reranker adds `score_activation`
(`none` | `sigmoid`). Do not assume CLS: an E5 model wants mean pooling and prefixes, a Qwen3
embedding model wants the last token.

**The collection name follows the embedder.** `bayyina_chunks` becomes
`bayyina_chunks__<hash of the identity>`, because two models can share a dimension and still
produce vectors that cannot be compared. Switching models therefore writes to a new collection,
and a manifest written by another model raises `CollectionMismatch` instead of mixing spaces.

Measure before switching: `scripts/compare_embedders.py --set questions.yaml --config
"A:backend=onnx" --config "B:backend=hf,model_id=...,pooling=last_token"` reports nDCG@10,
recall@k and hit@1 for both over the chunks already in SQLite. It writes nothing. After a switch
run `scripts/reindex.py`, which prints both identities and refuses unless `--yes`.

### Using a transformers model instead of the ONNX export

Both the embedder and the reranker have two backends: `onnx` (the default, the files
`scripts/fetch_models.py` downloads) and `hf` (a transformers model, loaded from a local
directory or a Hugging Face repo id). The `hf` backend needs its own dependencies:

```
pip install -e ".[hf]"        # torch, transformers<5, einops
```

`transformers` is held below 5 because `jinaai/jina-reranker-v2-base-multilingual` ships custom
modelling code that imports `create_position_ids_from_input_ids`, which 5.x removed; the same
custom code needs `einops`. With the pin, the default reranker loads and ranks:

```
BAYYINA_RERANKER__BACKEND=hf
BAYYINA_RERANKER__MODEL_ID=/path/to/jina-reranker-v2-base-multilingual
BAYYINA_RERANKER__TRUST_REMOTE_CODE=true     # that model ships custom code; read it first
BAYYINA_RERANKER__DTYPE=float16              # half the memory, no measurable loss here
```

Measured on the build host, float16 on CPU: 4.0 s to load and score, 0.07 s for a second pair,
about 1.5 GB resident. Arabic query "ما هي مدة عقد الإيجار وكم الإيجار الشهري؟" scored 0.2534
against the clause that states the term and the rent, -0.8799 and -0.8628 against two unrelated
clauses. The embedder's `hf` backend works with transformers 5 as well; only the reranker's
default model needs the older pin.

### Encoding throughput

`scripts/bench_embedder.py` measures the embedder on your own indexed chunks (it reads the
`chunks` table, writes nothing):

```
python scripts/bench_embedder.py --db data/bayyina.db --dtype float16 --batch 8
python scripts/bench_embedder.py --db data/bayyina.db --dtype float32 --batch 8
```

Measured here on Qwen3-Embedding-0.6B through the hf backend, one CPU core (this host has one),
24 to 55 chunks of real Arabic and English text:

| dtype | batch | ms per chunk | chunks/s | peak RSS |
|---|---|---|---|---|
| float16 | 4 | 166 | 6.0 | 1788 MB |
| float16 | 8 | 161 | 6.2 | 1796 MB |
| float16 | 16 | 155 | 6.5 | 1791 MB |
| float32 | 8 | - | - | killed: needs more than this 2 GB host has |

Batch size barely matters past 4 on one core; dtype matters enormously, but the speedup is not
dtype alone: a larger machine also has more cores, and this host has one. float32 could not be
measured here at all (the process was OOM-killed at 1.86 GB), so the honest comparison is on
your machine, with the two commands above. Quality at float16 holds on six Arabic and English
query/passage pairs: 6/6 correct rankings, smallest margin 0.255, and float16 against bfloat16
vectors agree at 0.9998 mean cosine.

### Windows

```
powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1
.venv\Scripts\python scripts\fetch_models.py
.venv\Scripts\python scripts\doctor.py
.venv\Scripts\uvicorn bayyina.main:app --port 8000
```

`requirements.windows.txt` is the Windows-safe pin list: no `-e` line and no `uvloop`, both
of which fail to build there.

**Qdrant on Windows is the Docker Desktop command**, the same one as everywhere else:

```
docker run -d -p 6333:6333 -v bayyina_qdrant:/qdrant/storage qdrant/qdrant:v1.20.3
```

`scripts/qdrant_up.sh` and `scripts/qdrant_down.sh` are for the Linux development box and
expect a native binary at `~/.local/qdrant/qdrant`. They are not the Windows path, and
nothing here asks a Windows install to run them. To run Qdrant natively on Windows instead,
download `qdrant-x86_64-pc-windows-msvc.zip` from
<https://github.com/qdrant/qdrant/releases/download/v1.20.4/qdrant-x86_64-pc-windows-msvc.zip>,
unpack it and run `qdrant.exe` with `QDRANT__STORAGE__STORAGE_PATH` pointing at a directory
of your choice. The Docker tag above (v1.20.3) is the version this project was tested on.

## Fixed logic: every regex, list and threshold

Her rule: no hardcoded single-case logic. This is the honest inventory of what is fixed, with
a verdict on each. Line numbers are as of the commit that added this section.

### Regexes

| file:line | matches | verdict |
|---|---|---|
| `rag/citations.py:14` | `[n]`, `[n, m]` citation markers | **principled**: the marker format is this project's own output contract, not a guess about language |
| `security/injection.py:70` | ignore/disregard/forget + previous instructions, English and Arabic | **brittle**: a phrase list. A rephrasing it has never seen walks straight through |
| `security/injection.py:81` | print/reveal/repeat + system prompt, English and Arabic | **brittle**: same reason |
| `security/injection.py:92` | you are now / act as / pretend + a role list | **brittle**: the role list (`dan`, `developer mode`, `admin`, `root`) is a fixed enumeration |
| `security/injection.py:102` | send/upload/forward + documents + a destination | **brittle**: only matches when a destination follows; a two-sentence version misses |
| `security/injection.py:112` | run/execute/call + command/tool/script | **brittle**: phrase list |
| `security/injection.py:121` | do not tell/mention/reveal + user | **brittle**: phrase list |
| `security/injection.py:130` | Arabic diacritics, for matching only | **principled**: a Unicode range, not a word list |
| `security/pii.py:84` | Egyptian mobile: `(?:\+?20\|0)?1[0125]\d{8}` | **principled for the format, narrow on purpose**: Egyptian mobile prefixes only. A foreign number is not detected |
| `security/pii.py:90` | Egyptian national ID: 14 digits starting 2 or 3 | **principled for the format**: the shape is the spec. It will also match any 14-digit number starting 2 or 3 |
| `security/pii.py:96` | IBAN: `[A-Z]{2}\d{2}[A-Z0-9]{10,30}` | **principled**: the ISO shape |
| `security/pii.py:162` | email-or-11-digits test used to decide whether text is worth analysing | **brittle**: a shortcut that skips analysis when neither appears |
| `ingestion/normalize.py:19-29` | Arabic diacritics, bidi/format chars, control chars, spaces, blank lines, Arabic and Latin letters (base blocks **and** Presentation Forms A/B), Arabic-Indic digits, letter folding | **principled**: Unicode ranges and transliteration tables, the same set every Arabic pipeline needs. The presentation-form blocks are there because real government PDFs store glyphs (`ﻗﺎﻧﻭﻥ`), not letters (`قانون`); counting only base letters tagged a 27-page Arabic document `en` |
| `documents/validation.py:16` | `%PDF-` magic bytes | **principled**: the file format's own signature |

The injection detector and the Arabic PII recognisers are the two places where fixed logic
carries real risk. The injection detector is a phrase list: it catches the textbook attacks and
misses anything phrased freshly. The PII recognisers cover Egyptian numbers and international
IBANs, and **do not detect Arabic personal names at all** - Presidio has no Arabic NER model
here, and a name list would be worse than admitting the gap. Both are documented with tests
rather than hidden.

### Fixed lists and tables

| where | what | verdict |
|---|---|---|
| `security/pii.py:34` | `DEFAULT_ENTITIES`: email, phone, card, IBAN, national ID, IP | **principled**: the entity set Presidio ships for English, plus the two Egyptian ones |
| `security/injection.py:66` | 6 rule categories, each with its own severity | **brittle** as above: the categories are reasonable, the patterns are not exhaustive |
| `ingestion/normalize.py:29` | Arabic letter folding table (alef/ya/ta-marbuta variants) | **principled**: standard Arabic orthographic folding |
| `cache/keys.py:26` | `PROMPT_VERSION = "2026-12-15.1"` | **principled but manual**: bump it when the prompt changes or cached answers go stale |
| `vectorstore/manifest.py:18-19` | schema version and the embedding model string | **principled**: the manifest exists so a model swap invalidates the index loudly |

### Numbers that are not in settings

| where | value | why it is not a setting | verdict |
|---|---|---|---|
| `security/pii.py:57` | `score_threshold=0.4` | Presidio's own default, passed through | **acceptable**: changing it changes recall across all entities |
| `security/pii.py:74,84,96` | recogniser scores 0.85 / 0.7 / 0.8 | confidence per pattern | **acceptable but unexplained**: these are guesses, not measured |
| `retrieval/sufficiency.py` | none: the floors live in settings (`min_rerank_score`, `min_dense_score`) | deliberate | **good** |
| `retrieval/hybrid.py` | RRF k, top-k values | all in `settings.retrieval` | **good** |

### Deliberately not hardcoded

Every threshold a user would want to tune lives in `config/settings.py` and can be set by
environment variable: retrieval depths, RRF k, both sufficiency floors, rerank on/off, rerank
model path and threads, chunk size and overlap, OCR languages and engine, model paths, provider,
model name, temperature, token limits, retry counts, prices, timeouts, cache TTLs, workflow
stage switches, API key, upload limit, storage and database paths. Prompt text lives in
`rag/prompts.py` as one string, and its version is in the cache key so a prompt change
invalidates cached answers rather than silently serving old ones.

## For an agent opening this repo

Read in this order, and stop when you have what you need: this file, `ARCHITECTURE.md`,
`docs/ROADMAP.md` (what is built and what is not), `docs/ACCEPTANCE.md` (her criteria answered
item by item), `config/settings.py` (every knob), then the module you are touching.

Conventions:

* One module owns one thing; cross-module calls go through the service objects in
  `services.py`, not through imports of another module's internals.
* Errors are raised as the types in `common/errors.py` and rendered by one handler. Never
  swallow an exception to make a path look green.
* Every stage that takes time records a `workflow_events` row. If you add a stage, add its row
  or the inspector will lie.
* Tests are split `unit/` (no models) and `integration/` (models, Qdrant). Run integration
  tests in groups on a small host.
* Arabic and English are equal citizens: any text handling change needs both.

Never:

* Introduce a tenant id, tenant table, tenant middleware or per-tenant paths. The system is
  single-tenant on purpose (ADR 0001).
* Claim a feature works without a command in this repo that shows it. "Should work" is not a
  status.
* Run destructive vector-store or database operations automatically. The manifest refuses to
  drop a collection it did not create; keep it that way.
* Add answer streaming. Her spec says it is not required.
* Commit model weights, `.next/`, `node_modules/`, `data/` or an API key.
