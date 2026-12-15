"""Indexing documents into Qdrant."""

from __future__ import annotations

from collections.abc import Callable

from bayyina.common.errors import ConfigurationError
from bayyina.db.repositories import ChunkRepository, CollectionStateRepository
from bayyina.documents.models import ChunkRecord, DocumentRecord
from bayyina.embeddings.base import Embedder
from bayyina.observability import metrics
from bayyina.observability.logging import get_logger
from bayyina.vectorstore.qdrant_store import ChunkPoint, QdrantVectorStore

logger = get_logger(__name__)


class QdrantDocumentIndexer:
    def __init__(
        self,
        *,
        embedder: Embedder,
        store: QdrantVectorStore,
        chunks: ChunkRepository,
        state: CollectionStateRepository,
    ) -> None:
        self._embedder = embedder
        self._store = store
        self._chunks = chunks
        self._state = state

    def index_document(self, document: DocumentRecord, chunks: list[ChunkRecord]) -> None:
        if not chunks:
            logger.warning("index_skipped_no_chunks", document_id=document.id)
            return
        batch = self._embedder.encode_documents([chunk.text_normalized for chunk in chunks])
        if len(batch.vectors) != len(chunks):
            raise ConfigurationError(
                "embedding count does not match chunk count",
                details={"chunks": len(chunks), "vectors": len(batch.vectors)},
            )
        self._chunks.set_token_counts(
            {chunk.id: count for chunk, count in zip(chunks, batch.token_counts, strict=True)}
        )
        self._store.ensure_collection()
        # Re-indexing a document replaces its points; stale points from a previous,
        # longer version of the same document would otherwise survive.
        self._store.delete_document(document.id)
        points = [
            ChunkPoint(
                chunk_id=chunk.id,
                document_id=chunk.document_id,
                page_number=chunk.page_number,
                chunk_index=chunk.chunk_index,
                text=chunk.text,
                text_normalized=chunk.text_normalized,
                filename=document.filename,
                language=document.language,
                vector=vector,
            )
            for chunk, vector in zip(chunks, batch.vectors, strict=True)
        ]
        written = self._store.upsert_chunks(points)
        self._state.bump_generation(self._store.collection, self._store.manifest.to_dict())
        metrics.INDEXED_CHUNKS.set(self._store.count())
        logger.info(
            "document_indexed",
            document_id=document.id,
            chunks=written,
            collection=self._store.collection,
        )


class LazyIndexer:
    """Resolve the indexer on first use.

    Loading the embedding model costs ~570 MB of RSS; the API process should not pay that
    until a document actually needs indexing.
    """

    def __init__(self, factory: Callable[[], QdrantDocumentIndexer]) -> None:
        self._factory = factory
        self._resolved: QdrantDocumentIndexer | None = None

    def index_document(self, document: DocumentRecord, chunks: list[ChunkRecord]) -> None:
        if self._resolved is None:
            self._resolved = self._factory()
        self._resolved.index_document(document, chunks)
