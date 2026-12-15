"""Collection manifest.

The manifest is the contract between the code and the collection: vector names, size,
distance and the sparse modifier. It is written to disk and mirrored in SQLite, and it is
compared against the live collection at startup. A mismatch is reported, never "fixed" by
dropping data.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field, fields
from typing import Any

from bayyina.config.settings import Settings

SCHEMA_VERSION = 1
EMBEDDING_MODEL = "BAAI/bge-m3 (int8 onnx, CLS pooling, L2 normalised)"


@dataclass(frozen=True, slots=True)
class CollectionManifest:
    collection: str
    dense_vector: str
    sparse_vector: str
    dimension: int
    distance: str
    sparse_modifier: str
    schema_version: int = SCHEMA_VERSION
    embedding_model: str = EMBEDDING_MODEL
    embedding_identity: str = ""
    bm25: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_settings(cls, settings: Settings) -> CollectionManifest:
        store = settings.vectorstore
        return cls(
            collection=store.collection,
            dense_vector=store.dense_vector_name,
            sparse_vector=store.sparse_vector_name,
            dimension=settings.embeddings.dimension,
            embedding_identity=settings.embeddings.identity,
            distance="Cosine",
            sparse_modifier="idf",
            bm25={
                "k1": store.bm25_k1,
                "b": store.bm25_b,
                "language": "none",
                "model": "qdrant/bm25",
            },
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True, ensure_ascii=False)

    def fingerprint(self) -> str:
        canonical = json.dumps(self.to_dict(), sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def compare(self, live: dict[str, Any]) -> list[str]:
        """Differences between this manifest and a live collection description."""
        differences: list[str] = []
        if live.get("collection") != self.collection:
            differences.append(
                f"collection name: live={live.get('collection')!r} expected={self.collection!r}"
            )
        dense = live.get("dense_vectors") or {}
        if self.dense_vector not in dense:
            differences.append(
                f"dense vector {self.dense_vector!r} is missing (live: {sorted(dense)})"
            )
        else:
            live_dense = dense[self.dense_vector]
            if int(live_dense.get("size", -1)) != self.dimension:
                differences.append(
                    f"dense size: live={live_dense.get('size')} expected={self.dimension}"
                )
            if str(live_dense.get("distance", "")).lower() != self.distance.lower():
                differences.append(
                    f"dense distance: live={live_dense.get('distance')!r} "
                    f"expected={self.distance!r}"
                )
        sparse = live.get("sparse_vectors") or {}
        if self.sparse_vector not in sparse:
            differences.append(
                f"sparse vector {self.sparse_vector!r} is missing (live: {sorted(sparse)})"
            )
        else:
            live_modifier = str((sparse[self.sparse_vector] or {}).get("modifier") or "none").lower()
            if live_modifier != self.sparse_modifier.lower():
                differences.append(
                    f"sparse modifier: live={live_modifier!r} expected={self.sparse_modifier!r}"
                )
        return differences

    @classmethod
    def read(cls, path: Any) -> CollectionManifest | None:
        """Read the manifest written by a previous run, or None when there is none."""
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        known = {field.name for field in fields(cls)}
        return cls(**{key: value for key, value in payload.items() if key in known})

    def write(self, path: Any) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_json(), encoding="utf-8")
