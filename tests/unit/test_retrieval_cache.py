"""Retrieval caching: hits, misses, and invalidation by index generation."""

from __future__ import annotations

from pathlib import Path

from bayyina.cache.layer import CacheLayer, InMemoryCache
from bayyina.config.settings import CacheSettings, Settings
from bayyina.retrieval.hybrid import HybridRetriever
from bayyina.retrieval.models import RetrievalQuery
from bayyina.vectorstore.qdrant_store import ScoredChunk


class FakeEmbedder:
    dimension = 1024

    def __init__(self) -> None:
        self.calls = 0

    def encode_query(self, text: str) -> list[float]:
        self.calls += 1
        return [0.1] * 1024

    def encode_documents(self, texts):  # pragma: no cover - not used here
        raise NotImplementedError

    def count_tokens(self, texts):  # pragma: no cover - not used here
        return [0] * len(texts)


class FakeStore:
    def __init__(self) -> None:
        self.generation = 1
        self.dense_calls = 0
        self.sparse_calls = 0

    def search_dense(self, vector, *, limit, query_filter=None):
        self.dense_calls += 1
        return [
            ScoredChunk(
                chunk_id="chk_1",
                score=0.9,
                payload={
                    "chunk_id": "chk_1",
                    "document_id": "doc_1",
                    "filename": "lease_ar.pdf",
                    "page_number": 3,
                    "chunk_index": 0,
                    "text": "يتحمل المالك مصاريف إصلاح المصعد بالكامل.",
                    "language": "ar",
                },
            )
        ]

    def search_sparse(self, text, *, limit, query_filter=None):
        self.sparse_calls += 1
        return []

    def index_generation(self) -> int:
        return self.generation

    def ensure_collection(self) -> None:  # pragma: no cover - not used here
        pass


class FakeChunks:
    def get_many(self, ids):
        return {}


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        environment="test",
        base_dir=tmp_path,
        database={"path": tmp_path / "db.sqlite"},
        storage={"root": tmp_path / "storage"},
    )


def _retriever(tmp_path: Path) -> tuple[HybridRetriever, FakeStore, FakeEmbedder]:
    settings = _settings(tmp_path)
    store, embedder = FakeStore(), FakeEmbedder()
    cache = CacheLayer(CacheSettings(), backend=InMemoryCache())
    return (
        HybridRetriever(
            settings=settings, embedder=embedder, store=store, chunks=FakeChunks(), cache=cache
        ),
        store,
        embedder,
    )


def test_second_identical_query_is_served_from_cache(tmp_path: Path) -> None:
    retriever, store, embedder = _retriever(tmp_path)
    first = retriever.retrieve(RetrievalQuery(text="من يتحمل إصلاح المصعد؟"))
    assert store.dense_calls == 1 and store.sparse_calls == 1
    assert "cache" not in first.timings_ms

    second = retriever.retrieve(RetrievalQuery(text="من يتحمل إصلاح المصعد؟"))
    assert store.dense_calls == 1, "the cache must prevent the second search"
    assert embedder.calls == 1, "the query must not be embedded twice"
    assert second.timings_ms["cache"] == 1.0
    assert [chunk.chunk_id for chunk in second.chunks] == ["chk_1"]
    assert second.sufficiency.sufficient == first.sufficiency.sufficient


def test_reindexing_invalidates_the_cache(tmp_path: Path) -> None:
    retriever, store, _ = _retriever(tmp_path)
    retriever.retrieve(RetrievalQuery(text="من يتحمل إصلاح المصعد؟"))
    assert store.dense_calls == 1
    store.generation = 2  # a document was re-indexed
    retriever.retrieve(RetrievalQuery(text="من يتحمل إصلاح المصعد؟"))
    assert store.dense_calls == 2, "a new index generation must miss the cache"


def test_different_filters_do_not_share_a_cache_entry(tmp_path: Path) -> None:
    retriever, store, _ = _retriever(tmp_path)
    retriever.retrieve(RetrievalQuery(text="سؤال"))
    retriever.retrieve(RetrievalQuery(text="سؤال", document_ids=["doc_2"]))
    assert store.dense_calls == 2
