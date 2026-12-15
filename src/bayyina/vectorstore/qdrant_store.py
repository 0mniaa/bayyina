"""Qdrant vector store.

One collection, two named vectors:

* ``dense`` - 1024 dimensions, cosine, filled by the application;
* ``bm25``  - sparse, produced by Qdrant's own BM25 inference from the chunk text, with
  the IDF modifier so term weights are computed over the collection.

The store talks to ``qdrant-client`` directly rather than through LlamaIndex, whose Qdrant
integration routes sparse vectors through FastEmbed and would pull a second inference
stack into the process.

Nothing here deletes a collection. A schema mismatch raises and stops.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient, models

from bayyina.common.errors import BayyinaError
from bayyina.config.settings import VectorStoreSettings
from bayyina.db.repositories import CollectionStateRepository
from bayyina.observability.logging import get_logger
from bayyina.vectorstore.manifest import CollectionManifest

logger = get_logger(__name__)

POINT_NAMESPACE = uuid.UUID("6f9d1c1e-2f2a-4f4a-9d1f-1a2b3c4d5e6f")


class CollectionMismatch(BayyinaError):
    code = "collection_mismatch"
    status_code = 500


class VectorStoreUnavailable(BayyinaError):
    code = "vector_store_unavailable"
    status_code = 503


@dataclass(frozen=True, slots=True)
class ChunkPoint:
    chunk_id: str
    document_id: str
    page_number: int
    chunk_index: int
    text: str
    text_normalized: str
    filename: str
    language: str | None
    vector: list[float]


@dataclass(frozen=True, slots=True)
class ScoredChunk:
    chunk_id: str
    score: float
    payload: dict[str, Any]


def point_id_for(chunk_id: str) -> str:
    """Qdrant point ids must be UUIDs or integers; chunk ids are stable strings."""
    return str(uuid.uuid5(POINT_NAMESPACE, chunk_id))


class QdrantVectorStore:
    def __init__(
        self,
        settings: VectorStoreSettings,
        manifest: CollectionManifest,
        *,
        manifest_path: Path,
        state: CollectionStateRepository | None = None,
        client: QdrantClient | None = None,
    ) -> None:
        self._settings = settings
        self._manifest = manifest
        self._manifest_path = manifest_path
        self._state = state
        self._client = client
        self._validated = False

    @property
    def manifest(self) -> CollectionManifest:
        return self._manifest

    @property
    def collection(self) -> str:
        return self._manifest.collection

    @property
    def client(self) -> QdrantClient:
        if self._client is None:
            self._client = QdrantClient(
                url=self._settings.url,
                api_key=(
                    self._settings.api_key.get_secret_value() if self._settings.api_key else None
                ),
                timeout=int(self._settings.timeout_seconds),
                prefer_grpc=False,
            )
        return self._client

    # ------------------------------------------------------------------ lifecycle

    def ping(self) -> bool:
        try:
            self.client.get_collections()
            return True
        except Exception:
            logger.exception("qdrant_ping_failed", url=self._settings.url)
            return False

    def describe(self) -> dict[str, Any]:
        try:
            info = self.client.get_collection(self.collection)
        except Exception as exc:
            raise VectorStoreUnavailable(
                f"could not read collection {self.collection!r}: {exc}"
            ) from exc
        params = info.config.params
        dense: dict[str, Any] = {}
        vectors = params.vectors
        if isinstance(vectors, dict):
            for name, config in vectors.items():
                dense[name] = {
                    "size": getattr(config, "size", None),
                    "distance": getattr(getattr(config, "distance", None), "value", None),
                }
        sparse: dict[str, Any] = {}
        if params.sparse_vectors:
            for name, config in params.sparse_vectors.items():
                modifier = getattr(config, "modifier", None)
                sparse[name] = {"modifier": getattr(modifier, "value", modifier)}
        return {
            "collection": self.collection,
            "dense_vectors": dense,
            "sparse_vectors": sparse,
            "points_count": info.points_count,
        }

    def ensure_collection(self, *, force_revalidate: bool = False) -> None:
        """Create the collection if absent; validate it if present. Never recreate."""
        if self._validated and not force_revalidate:
            return
        try:
            exists = self.client.collection_exists(self.collection)
        except Exception as exc:
            raise VectorStoreUnavailable(
                f"could not reach Qdrant at {self._settings.url}: {exc}"
            ) from exc
        if not exists:
            try:
                self.client.create_collection(
                    collection_name=self.collection,
                    vectors_config={
                        self._manifest.dense_vector: models.VectorParams(
                            size=self._manifest.dimension,
                            distance=models.Distance.COSINE,
                        )
                    },
                    sparse_vectors_config={
                        self._manifest.sparse_vector: models.SparseVectorParams(
                            modifier=models.Modifier.IDF
                        )
                    },
                    on_disk_payload=self._settings.on_disk_payload,
                )
            except Exception as exc:
                raise VectorStoreUnavailable(
                    f"could not create collection {self.collection!r}: {exc}"
                ) from exc
            logger.info(
                "collection_created",
                collection=self.collection,
                dimension=self._manifest.dimension,
            )
            self._manifest.write(self._manifest_path)
            if self._state is not None:
                self._state.bump_generation(self.collection, self._manifest.to_dict())
            self._validated = True
            return

        stored = self._manifest.read(self._manifest_path) if self._manifest_path.exists() else None
        if stored is not None and stored.embedding_identity and (
            stored.embedding_identity != self._manifest.embedding_identity
        ):
            raise CollectionMismatch(
                "this collection was built with a different embedding model; nothing was "
                "changed. Re-index into a new collection instead of mixing vector spaces",
                details={
                    "collection": self.collection,
                    "indexed_with": stored.embedding_identity,
                    "configured": self._manifest.embedding_identity,
                },
            )
        live = self.describe()
        differences = self._manifest.compare(live)
        if differences:
            raise CollectionMismatch(
                "the live collection does not match the manifest; nothing was changed. "
                "See docs/runbooks/qdrant-collection.md",
                details={"collection": self.collection, "differences": differences},
            )
        self._manifest.write(self._manifest_path)
        if self._state is not None and self._state.get(self.collection) is None:
            self._state.bump_generation(self.collection, self._manifest.to_dict())
        self._validated = True

    # ------------------------------------------------------------------ writes

    def upsert_chunks(self, points: list[ChunkPoint], *, batch_size: int = 32) -> int:
        if not points:
            return 0
        self.ensure_collection()
        options = dict(self._manifest.bm25)
        options.pop("model", None)
        written = 0
        for start in range(0, len(points), batch_size):
            batch = points[start : start + batch_size]
            structs = [
                models.PointStruct(
                    id=point_id_for(point.chunk_id),
                    vector={
                        self._manifest.dense_vector: point.vector,
                        self._manifest.sparse_vector: models.Document(
                            text=point.text_normalized,
                            model=self._manifest.bm25.get("model", "qdrant/bm25"),
                            options=options,
                        ),
                    },
                    payload={
                        "chunk_id": point.chunk_id,
                        "document_id": point.document_id,
                        "page_number": point.page_number,
                        "chunk_index": point.chunk_index,
                        "filename": point.filename,
                        "language": point.language,
                        "text": point.text,
                    },
                )
                for point in batch
            ]
            try:
                self.client.upsert(self.collection, points=structs, wait=True)
            except Exception as exc:
                raise VectorStoreUnavailable(
                    f"upsert into {self.collection!r} failed: {exc}"
                ) from exc
            written += len(batch)
        logger.info("chunks_indexed", collection=self.collection, chunks=written)
        return written

    def delete_document(self, document_id: str) -> None:
        """Remove one document's points. Used when re-indexing that document only."""
        self.ensure_collection()
        selector = models.FilterSelector(
            filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="document_id", match=models.MatchValue(value=document_id)
                    )
                ]
            )
        )
        try:
            self.client.delete(self.collection, points_selector=selector, wait=True)
        except Exception as exc:
            raise VectorStoreUnavailable(
                f"deleting points for {document_id} failed: {exc}"
            ) from exc

    # ------------------------------------------------------------------ reads

    def search_dense(
        self,
        vector: list[float],
        *,
        limit: int,
        query_filter: models.Filter | None = None,
    ) -> list[ScoredChunk]:
        self.ensure_collection()
        try:
            response = self.client.query_points(
                collection_name=self.collection,
                query=vector,
                using=self._manifest.dense_vector,
                limit=limit,
                with_payload=True,
                query_filter=query_filter,
            )
        except Exception as exc:
            raise VectorStoreUnavailable(f"dense search failed: {exc}") from exc
        return _to_scored(response.points)

    def search_sparse(
        self,
        text: str,
        *,
        limit: int,
        query_filter: models.Filter | None = None,
    ) -> list[ScoredChunk]:
        self.ensure_collection()
        options = dict(self._manifest.bm25)
        model = options.pop("model", "qdrant/bm25")
        try:
            response = self.client.query_points(
                collection_name=self.collection,
                query=models.Document(text=text, model=model, options=options),
                using=self._manifest.sparse_vector,
                limit=limit,
                with_payload=True,
                query_filter=query_filter,
            )
        except Exception as exc:
            raise VectorStoreUnavailable(f"sparse search failed: {exc}") from exc
        return _to_scored(response.points)

    def count(self) -> int:
        self.ensure_collection()
        try:
            return int(self.client.count(self.collection, exact=True).count)
        except Exception as exc:
            raise VectorStoreUnavailable(f"count failed: {exc}") from exc

    def index_generation(self) -> int:
        if self._state is None:
            return 0
        state = self._state.get(self.collection)
        return state[0] if state else 0


def _to_scored(points: list[models.ScoredPoint]) -> list[ScoredChunk]:
    scored: list[ScoredChunk] = []
    for point in points:
        payload = dict(point.payload or {})
        scored.append(
            ScoredChunk(
                chunk_id=str(payload.get("chunk_id", point.id)),
                score=float(point.score),
                payload=payload,
            )
        )
    return scored


def build_filter(
    *, document_ids: list[str] | None = None, languages: list[str] | None = None
) -> models.Filter | None:
    conditions: list[models.Condition] = []
    if document_ids:
        conditions.append(
            models.FieldCondition(key="document_id", match=models.MatchAny(any=document_ids))
        )
    if languages:
        conditions.append(
            models.FieldCondition(key="language", match=models.MatchAny(any=languages))
        )
    return models.Filter(must=conditions) if conditions else None
