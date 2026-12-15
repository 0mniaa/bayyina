# ADR 0008: The embedding model and the reranker are configuration, not code

Status: accepted (16 December 2026).

## Context

BGE-M3 (int8 ONNX) and jina-reranker-v2 (int8 ONNX) were wired into the composition root. The
int8 ONNX choice was made for a 2 GB CPU-only build box, not for the architecture. On a normal
machine the weights people already have are PyTorch safetensors, so an ONNX-only path forces an
export or a re-download before any model can be tried.

Two models can also share a dimension and live in unrelated vector spaces. BGE-M3 and
Qwen3-Embedding-0.6B are both 1024-dimensional; writing both into one collection destroys recall
with no error at all.

## Decision

1. `embedding.backend` and `reranker.backend` each select a backend: `onnx` (default) or `hf`.
   `hf` loads a transformers model from a **local directory or a repo id**, so a model already
   on disk is used as-is.
2. What differs per model is configuration: `pooling` (cls | mean | last_token), `normalize`,
   `dimension`, `max_tokens`, `query_prefix`, `document_prefix`, `device`, `dtype`,
   `trust_remote_code`, and for the reranker `score_activation`. CLS is not assumed.
3. `embeddings.identity` names exactly what produced a vector, and the **Qdrant collection name
   is derived from it** (`collection_auto`). A model switch lands in its own collection.
4. The manifest records the identity. A stored manifest with a different identity raises
   `CollectionMismatch` before anything is written, so a same-dimension switch is caught.
5. `scripts/compare_embedders.py` measures two configurations on a question set the user
   supplies (nDCG@10, recall@k, hit@1) without writing to the index.

## Consequences

- BGE-M3 and jina-reranker-v2 remain the defaults; nothing changes for an existing index.
- Changing the embedder forces a re-index, which is the point: `scripts/reindex.py` prints both
  identities and refuses unless `--yes` is passed.
- The ONNX path still exists and is what the 2 GB host uses. The hf path adds torch and
  transformers as runtime dependencies, imported only when that backend is selected.
- Verified on this host: registry dispatch, per-model prefixes, all three pooling modes against
  padded batches, L2 normalisation, collection derivation, manifest identity, and the loud
  failure when `model_id` is missing. **Not verified here: an actual transformers model load.**
  torch and transformers are not installed on the build host, so the `hf` path has never run
  against real weights. That must be exercised on the machine that will use it.
