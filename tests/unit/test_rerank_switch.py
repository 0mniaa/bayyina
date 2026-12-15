"""retrieval.rerank_enabled: the switch that lets a small host run without the cross-encoder.

Both ONNX models resident at once do not fit a 2 GB machine, so the retriever must be
able to run dense + BM25 + RRF alone, and it must say so in its timings and in the
sufficiency verdict (a fused score is not a rerank score).
"""

from __future__ import annotations

from pathlib import Path

from bayyina.cache.layer import CacheLayer, InMemoryCache
from bayyina.config.settings import CacheSettings, Settings
from bayyina.retrieval.hybrid import HybridRetriever
from bayyina.retrieval.models import RetrievalQuery
from bayyina.vectorstore.qdrant_store import ScoredChunk


class FakeEmbedder:
    dimension = 1024

    def encode_query(self, text: str) -> list[float]:
        return [0.1] * 1024

    def encode_documents(self, texts):  # pragma: no cover - not used here
        raise NotImplementedError

    def count_tokens(self, texts):  # pragma: no cover - not used here
        return [0] * len(texts)


class FakeStore:
    def search_dense(self, vector, *, limit, query_filter=None):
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
        return []

    def index_generation(self) -> int:
        return 1

    def ensure_collection(self) -> None:  # pragma: no cover - not used here
        pass


class FakeChunks:
    def get_many(self, ids):
        return {}


class RecordingReranker:
    def __init__(self) -> None:
        self.calls = 0

    def score(self, query: str, texts: list[str]) -> list[float]:
        self.calls += 1
        return [1.0 for _ in texts]


def _retriever(tmp_path: Path, *, rerank_enabled: bool) -> tuple[HybridRetriever, RecordingReranker]:
    settings = Settings(
        environment="test",
        base_dir=tmp_path,
        database={"path": tmp_path / "db.sqlite"},
        storage={"root": tmp_path / "storage"},
        retrieval={"rerank_enabled": rerank_enabled},
    )
    reranker = RecordingReranker()
    retriever = HybridRetriever(
        settings=settings,
        embedder=FakeEmbedder(),
        store=FakeStore(),
        chunks=FakeChunks(),
        cache=CacheLayer(CacheSettings(), backend=InMemoryCache()),
        reranker=reranker,
    )
    return retriever, reranker


def test_reranker_runs_when_enabled(tmp_path: Path) -> None:
    retriever, reranker = _retriever(tmp_path, rerank_enabled=True)
    result = retriever.retrieve(RetrievalQuery(text="من يتحمل إصلاح المصعد؟"))
    assert reranker.calls == 1
    assert result.chunks[0].rerank_score == 1.0


def test_reranker_is_skipped_when_disabled(tmp_path: Path) -> None:
    retriever, reranker = _retriever(tmp_path, rerank_enabled=False)
    result = retriever.retrieve(RetrievalQuery(text="من يتحمل إصلاح المصعد؟"))
    assert reranker.calls == 0, "the cross-encoder must not load or score when disabled"
    assert result.timings_ms["rerank"] == 0.0
    assert result.chunks and result.chunks[0].rerank_score is None
    assert result.chunks[0].fused_score is not None, "fusion still decides the order"


def test_disabled_rerank_does_not_hide_behind_a_rerank_verdict(tmp_path: Path) -> None:
    retriever, _ = _retriever(tmp_path, rerank_enabled=False)
    detail = retriever.retrieve(RetrievalQuery(text="من يتحمل إصلاح المصعد؟")).sufficiency.detail
    assert "rerank" not in str(detail).lower(), "sufficiency must not claim a rerank verdict"
