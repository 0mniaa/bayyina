# ADR 0003: Qdrant native BM25 and a collection manifest

Status: accepted (phase 3)

## Context

The prompt requires named vectors, dense cosine similarity and native BM25 sparse vectors,
plus a collection manifest with schema validation and a hard rule: never delete or recreate
a collection automatically because of a configuration mismatch.

LlamaIndex's `QdrantVectorStore` still routes sparse vectors through FastEmbed, which would
pull a second inference stack into the process.

## Decision

* Talk to `qdrant-client` directly from `vectorstore/`, not through LlamaIndex.
* One collection with two named vectors: `dense` (1024, Cosine) and `bm25` (sparse, IDF
  modifier). Sparse vectors are produced by Qdrant's own BM25 inference from a `Document`
  payload, so no FastEmbed and no local sparse encoder.
* The expected schema is written to `data/qdrant_manifest.json` and mirrored in SQLite
  (`collection_state`). On startup the store compares the live collection against the
  manifest and raises `CollectionMismatch` with the differences. It never deletes.

## Consequences

* Upgrading vector size or distance is a deliberate, documented operation:
  `docs/runbooks/qdrant-collection.md`.
* The index can always be rebuilt from SQLite, so losing the collection is recoverable,
  which is exactly why automatic recreation is unnecessary.
