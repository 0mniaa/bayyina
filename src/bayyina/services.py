"""Composition root.

One place wires the application together. Everything else takes its dependencies as
constructor arguments, which is what makes the modules testable in isolation.
"""

from __future__ import annotations

from functools import cached_property

from bayyina.common.errors import ConfigurationError
from bayyina.config.settings import Settings
from bayyina.db.database import Database
from bayyina.db.repositories import (
    ChunkRepository,
    CollectionStateRepository,
    DocumentRepository,
    IngestionJobRepository,
    PageRepository,
)
from bayyina.cache.layer import CacheLayer
from bayyina.documents.service import DocumentService
from bayyina.embeddings.base import Embedder
from bayyina.embeddings.registry import build_embedder
from bayyina.retrieval.rerank_registry import build_reranker
from bayyina.documents.storage import DocumentStorage
from bayyina.ingestion.pipeline import IngestionPipeline
from bayyina.ingestion.scheduler import IngestionScheduler
from bayyina.llm.base import LLMProvider
from bayyina.llm.stub import build_provider
from bayyina.observability.logging import get_logger
from bayyina.workflows.persistence import WorkflowRunRepository
from bayyina.workflows.service import FullRAGService
from bayyina.retrieval.hybrid import HybridRetriever
from bayyina.retrieval.rerank import (
    LazyReranker,
    OnnxCrossEncoderReranker,
    Reranker,
    SubprocessReranker,
)
from bayyina.vectorstore.indexing import LazyIndexer, QdrantDocumentIndexer
from bayyina.vectorstore.manifest import CollectionManifest
from bayyina.vectorstore.qdrant_store import QdrantVectorStore

logger = get_logger(__name__)


class Services:
    def __init__(
        self,
        settings: Settings,
        *,
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
    ) -> None:
        self.settings = settings
        self._embedder_override = embedder
        self._reranker_override = reranker
        settings.ensure_directories()
        self.database = Database(
            settings.database_path, busy_timeout_ms=settings.database.busy_timeout_ms
        )
        self.database.initialize()

        self.documents_repo = DocumentRepository(self.database)
        self.chunks_repo = ChunkRepository(self.database)
        self.pages_repo = PageRepository(self.database)
        self.jobs_repo = IngestionJobRepository(self.database)
        self.collection_state = CollectionStateRepository(self.database)
        self.workflow_runs = WorkflowRunRepository(self.database)
        orphaned = self.workflow_runs.fail_orphaned_runs()
        if orphaned:
            logger.warning("workflow_runs_marked_interrupted", count=orphaned)
        self.storage = DocumentStorage(settings.storage_root)

    @cached_property
    def manifest(self) -> CollectionManifest:
        return CollectionManifest.from_settings(self.settings)

    @cached_property
    def vector_store(self) -> QdrantVectorStore:
        return QdrantVectorStore(
            self.settings.vectorstore,
            self.manifest,
            manifest_path=self.settings.manifest_path,
            state=self.collection_state,
        )

    @cached_property
    def embedder(self) -> Embedder:
        if self._embedder_override is not None:
            return self._embedder_override
        return build_embedder(
            self.settings.embeddings,
            onnx_model_path=self.settings.embedding_model_path,
            onnx_tokenizer_path=self.settings.embedding_tokenizer_path,
        )

    @cached_property
    def indexer(self) -> LazyIndexer:
        return LazyIndexer(
            lambda: QdrantDocumentIndexer(
                embedder=self.embedder,
                store=self.vector_store,
                chunks=self.chunks_repo,
                state=self.collection_state,
            )
        )

    @cached_property
    def reranker(self) -> Reranker | None:
        if self._reranker_override is not None:
            return self._reranker_override
        return build_reranker(
            self.settings.reranker,
            onnx_model_path=self.settings.reranker_model_path,
            onnx_tokenizer_path=self.settings.reranker_tokenizer_path,
        )

    @cached_property
    def cache(self) -> CacheLayer:
        return CacheLayer(self.settings.cache)

    @cached_property
    def retriever(self) -> HybridRetriever:
        return HybridRetriever(
            settings=self.settings,
            embedder=self.embedder,
            store=self.vector_store,
            chunks=self.chunks_repo,
            reranker=self.reranker,
            cache=self.cache,
        )

    @cached_property
    def llm(self) -> LLMProvider:
        return build_provider(self.settings.llm)

    @cached_property
    def full_rag(self) -> FullRAGService:
        return FullRAGService(
            settings=self.settings,
            retriever=self.retriever,
            provider=self.llm,
            runs=self.workflow_runs,
        )

    @cached_property
    def scheduler(self) -> IngestionScheduler:
        return IngestionScheduler(
            self.pipeline, max_workers=self.settings.ingestion.max_concurrent_documents
        )

    @cached_property
    def pipeline(self) -> IngestionPipeline:
        return IngestionPipeline(
            settings=self.settings,
            documents=self.documents_repo,
            chunks=self.chunks_repo,
            pages=self.pages_repo,
            jobs=self.jobs_repo,
            storage=self.storage,
            indexer=self.indexer,
        )

    @cached_property
    def documents(self) -> DocumentService:
        return DocumentService(
            settings=self.settings,
            documents=self.documents_repo,
            chunks=self.chunks_repo,
            pages=self.pages_repo,
            jobs=self.jobs_repo,
            storage=self.storage,
            scheduler=self.scheduler,
        )

    def close(self) -> None:
        reranker = self.__dict__.get("reranker")
        if reranker is not None and hasattr(reranker, "close"):
            reranker.close()
        if "scheduler" in self.__dict__:
            self.scheduler.shutdown(wait=True)
        logger.info("services_closed")
