# ADR 0006: Fit the retrieval stack into a 2 GB host, and say so

Status: accepted (phase 9).

## Context

Bayyina runs on a box with a 1.99 GB memory ceiling. Measured resident sizes after a first
run: BGE-M3 int8 ONNX embedder ~900 MB, jina-reranker-v2 int8 worker ~780 MB, Qdrant ~97 MB,
the FastAPI process ~150 MB. The reranker already runs out of process with an idle exit, but
a single answer request needs both models at once.

Observed failure: an answer request (`POST /api/v1/answer`, since removed in ADR 0011) died with exit 137 (SIGKILL)
at the moment the reranker worker reported ready, on every attempt, while retrieval-only
requests and the split-process scripts were fine.

## Decision

1. Disable the ONNX CPU memory arena in both sessions (`enable_cpu_mem_arena = False`). The
   arena reserves memory the models never touch.
2. Add `retrieval.rerank_enabled` (default `true`). When false, the retriever runs dense +
   native BM25 + RRF and never constructs or calls the cross-encoder; timings report
   `rerank: 0.0` and the sufficiency verdict is computed without a rerank score, so nothing
   claims a rerank it did not do.
3. The review deployment on this host runs with the switch off. Any host with 4 GB should
   leave it on.

## Consequences

- The application is runnable and reviewable on the small host, which is what the UI needs.
- Retrieval quality on that host is fusion-only; the reranker path is verified by tests and
  by `scripts/e2e_retrieval.py`, not by the running UI.
- The switch is covered by `tests/unit/test_rerank_switch.py` (skips the model, reports zero
  rerank time, keeps a fused score, and does not dress a fused verdict up as a rerank one).
- The memory ceiling is a deployment fact, not an architectural one: nothing in the design
  depends on the reranker being absent.
