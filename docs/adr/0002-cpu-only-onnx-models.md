# ADR 0002: CPU-only int8 ONNX models

Status: accepted (phases 3-4)

## Context

Her stack names BGE-M3 (1024 dims) and BGE-reranker-v2-m3. The target host measured here is
1 vCPU, 1.9 GiB RAM, no GPU. Torch fp32 BGE-M3 alone is 2.27 GB of weights and cannot be
loaded at all; the reranker would be a second 2.27 GB.

## Decision

Run both models through `onnxruntime` on CPU with int8 quantised weights:

* embeddings: `Xenova/bge-m3` `model_int8.onnx`, 568 MB, still 1024 dimensions, CLS pooling
  followed by L2 normalisation;
* reranking: `jina-reranker-v2-base-multilingual` `model_int8.onnx`, 280 MB, XLM-R
  cross-encoder covering Arabic and English.

Measured on this host: embedding 4x512 tokens in 1.1 s, 1024-dim vector, reranking 8 pairs
in 0.08 s. Peak RSS with both models loaded: ~1.5 GB.

## Consequences

* No torch, no GPU, no model server. `transformers` is not imported by the application.
* The reranker is a configuration value, not a hard dependency: swapping to
  BGE-reranker-v2-m3 int8 is one setting on a host with more memory.
* int8 quantisation costs a little ranking quality; it is the only way these models run on
  the target envelope.
