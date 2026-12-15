"""Cache keys.

A cached retrieval answer is only valid for the exact world that produced it, so the key is
built from everything that can change the answer:

* the query and the retrieval parameters (top_k, filters);
* the embedding model, so swapping models cannot serve results computed for another one;
* the prompt version, so editing a prompt invalidates what the old prompt produced;
* a configuration fingerprint (retrieval settings, chunking, collection);
* the index generation, so re-indexing invalidates everything indexed before it.

The key is a hash of a canonical dict rather than a hand-built string, because a field left
out of a hand-built key is a bug that only shows up as a wrong answer.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

from bayyina.config.settings import Settings

CACHE_VERSION = "v1"
PROMPT_VERSION = "2026-12-15.1"


def config_fingerprint(settings: Settings) -> str:
    relevant = {
        "retrieval": settings.retrieval.model_dump(),
        "embeddings": {
            "model_dir": str(settings.embeddings.model_dir),
            "onnx_file": settings.embeddings.onnx_file,
            "dimension": settings.embeddings.dimension,
        },
        "collection": settings.vectorstore.collection,
        "reranker": {
            "enabled": settings.reranker.enabled,
            "model_dir": str(settings.reranker.model_dir),
        },
        "chunking": settings.chunking.model_dump(),
    }
    canonical = json.dumps(relevant, sort_keys=True, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True, slots=True)
class CacheKeyParts:
    namespace: str
    query: str
    top_k: int
    document_ids: list[str] | None = None
    languages: list[str] | None = None
    model: str = "bge-m3"
    prompt_version: str = PROMPT_VERSION
    config: str = ""
    index_generation: int = 0

    def payload(self) -> dict[str, Any]:
        return {
            "v": CACHE_VERSION,
            "ns": self.namespace,
            "q": self.query.strip(),
            "k": self.top_k,
            "docs": sorted(self.document_ids or []),
            "langs": sorted(self.languages or []),
            "model": self.model,
            "prompt": self.prompt_version,
            "config": self.config,
            "index": self.index_generation,
        }

    def key(self) -> str:
        canonical = json.dumps(self.payload(), sort_keys=True, ensure_ascii=False)
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:32]
        return f"bayyina:{CACHE_VERSION}:{self.namespace}:{digest}"
