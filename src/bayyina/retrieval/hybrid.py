"""Hybrid retrieval: dense + native BM25, fused with RRF, then reranked.

The pipeline is deliberately explicit and each stage keeps its own ranks, so the API can
show a user why a chunk came back instead of asking them to trust a single number.
"""

from __future__ import annotations

import time
from dataclasses import replace

from bayyina.cache.keys import CacheKeyParts, config_fingerprint
from bayyina.cache.layer import CacheLayer
from bayyina.config.settings import Settings
from bayyina.db.repositories import ChunkRepository
from bayyina.embeddings.base import Embedder
from bayyina.ingestion.normalize import search_text
from bayyina.observability import metrics, tracing
from bayyina.observability.logging import get_logger
from bayyina.retrieval.fusion import reciprocal_rank_fusion
from bayyina.retrieval.models import RetrievalQuery, RetrievalResult, RetrievedChunk
from bayyina.retrieval.rerank import Reranker
from bayyina.retrieval.sufficiency import assess
from bayyina.vectorstore.qdrant_store import QdrantVectorStore, ScoredChunk, build_filter


def _chunk_dict(chunk: RetrievedChunk) -> dict:
    return {
        "chunk_id": chunk.chunk_id,
        "document_id": chunk.document_id,
        "filename": chunk.filename,
        "page_number": chunk.page_number,
        "chunk_index": chunk.chunk_index,
        "text": chunk.text,
        "source": chunk.source,
        "score": chunk.score,
        "dense_rank": chunk.dense_rank,
        "sparse_rank": chunk.sparse_rank,
        "fused_score": chunk.fused_score,
        "rerank_score": chunk.rerank_score,
    }


def _to_cache(result: RetrievalResult) -> dict:
    return {
        "chunks": [_chunk_dict(chunk) for chunk in result.chunks],
        "sufficiency": {
            "sufficient": result.sufficiency.sufficient,
            "reason": result.sufficiency.reason,
            "detail": result.sufficiency.detail,
        },
        "candidates": result.candidates,
        "timings_ms": result.timings_ms,
    }


def _from_cache(payload: dict, query: str) -> RetrievalResult:
    from bayyina.retrieval.models import Sufficiency

    sufficiency = payload["sufficiency"]
    timings = dict(payload.get("timings_ms", {}))
    timings["cache"] = 1.0
    return RetrievalResult(
        query=query,
        chunks=[RetrievedChunk(**chunk) for chunk in payload["chunks"]],
        sufficiency=Sufficiency(
            sufficient=sufficiency["sufficient"],
            reason=sufficiency["reason"],
            detail=sufficiency.get("detail", {}),
        ),
        candidates=payload.get("candidates", {}),
        timings_ms=timings,
    )

logger = get_logger(__name__)


class HybridRetriever:
    def __init__(
        self,
        *,
        settings: Settings,
        embedder: Embedder,
        store: QdrantVectorStore,
        chunks: ChunkRepository,
        reranker: Reranker | None = None,
        cache: CacheLayer | None = None,
    ) -> None:
        self._settings = settings
        self._embedder = embedder
        self._store = store
        self._chunks = chunks
        self._reranker = reranker
        self._cache = cache
        self._config_fingerprint = config_fingerprint(settings)

    def retrieve(self, query: RetrievalQuery) -> RetrievalResult:
        started = time.perf_counter()
        with tracing.span("retrieval", query=query.text):
            return self._retrieve(query, started)

    def _retrieve(self, query: RetrievalQuery, started: float) -> RetrievalResult:
        retrieval = self._settings.retrieval
        final_k = query.top_k or retrieval.final_top_k
        normalized = search_text(query.text)
        if not normalized:
            return RetrievalResult(
                query=query.text,
                chunks=[],
                sufficiency=assess([], retrieval, reranked=False),
                candidates={"dense": 0, "sparse": 0, "fused": 0, "reranked": 0},
                timings_ms={"total": round((time.perf_counter() - started) * 1000, 2)},
            )

        cache_key = self._cache_key(query, final_k)
        if cache_key is not None and self._cache is not None:
            cached = self._cache.get(cache_key)
            if cached is not None:
                logger.info(
                    "retrieval_cache_hit",
                    query=query.text,
                    cache_backend=self._cache.backend_name,
                )
                return _from_cache(cached, query.text)

        query_filter = build_filter(document_ids=query.document_ids, languages=query.languages)

        dense_started = time.perf_counter()
        dense_hits = self._store.search_dense(
            self._embedder.encode_query(normalized),
            limit=retrieval.dense_top_k,
            query_filter=query_filter,
        )
        dense_ms = (time.perf_counter() - dense_started) * 1000

        sparse_started = time.perf_counter()
        sparse_hits = self._store.search_sparse(
            normalized, limit=retrieval.sparse_top_k, query_filter=query_filter
        )
        sparse_ms = (time.perf_counter() - sparse_started) * 1000

        metrics.RETRIEVAL_CANDIDATES.labels(stage="dense").observe(len(dense_hits))
        metrics.RETRIEVAL_CANDIDATES.labels(stage="sparse").observe(len(sparse_hits))

        fused = reciprocal_rank_fusion(
            [[hit.chunk_id for hit in dense_hits], [hit.chunk_id for hit in sparse_hits]],
            k=retrieval.rrf_k,
        )
        metrics.RETRIEVAL_CANDIDATES.labels(stage="fused").observe(len(fused))
        fused = fused[: retrieval.fused_top_k]

        by_id: dict[str, ScoredChunk] = {hit.chunk_id: hit for hit in dense_hits + sparse_hits}
        dense_ranks = {hit.chunk_id: rank for rank, hit in enumerate(dense_hits, start=1)}
        sparse_ranks = {hit.chunk_id: rank for rank, hit in enumerate(sparse_hits, start=1)}
        dense_similarities = {hit.chunk_id: hit.score for hit in dense_hits}

        candidates = [
            RetrievedChunk(
                chunk_id=chunk_id,
                document_id=str(by_id[chunk_id].payload.get("document_id", "")),
                filename=str(by_id[chunk_id].payload.get("filename", "")),
                page_number=int(by_id[chunk_id].payload.get("page_number", 0)),
                chunk_index=int(by_id[chunk_id].payload.get("chunk_index", 0)),
                text=str(by_id[chunk_id].payload.get("text", "")),
                source="",
                score=fused_score,
                dense_rank=dense_ranks.get(chunk_id),
                sparse_rank=sparse_ranks.get(chunk_id),
                fused_score=fused_score,
                dense_score=dense_similarities.get(chunk_id),
            )
            for chunk_id, fused_score in fused
        ]

        reranked = False
        rerank_ms = 0.0
        if self._reranker is not None and query.rerank and retrieval.rerank_enabled and candidates:
            rerank_started = time.perf_counter()
            scores = self._reranker.score(
                query.text, [candidate.text for candidate in candidates[: retrieval.rerank_top_n]]
            )
            rerank_ms = (time.perf_counter() - rerank_started) * 1000
            rescored = [
                replace(candidate, rerank_score=score, score=score)
                for candidate, score in zip(candidates, scores, strict=False)
            ]
            rescored.sort(key=lambda item: item.rerank_score or 0.0, reverse=True)
            candidates = rescored + candidates[len(rescored) :]
            reranked = True
            metrics.RETRIEVAL_CANDIDATES.labels(stage="reranked").observe(len(candidates))

        top = candidates[:final_k]
        top = self._hydrate(top)
        sufficiency = assess(top, retrieval, reranked=reranked)
        total_ms = (time.perf_counter() - started) * 1000
        metrics.RETRIEVAL_LATENCY.labels(mode="hybrid_rerank" if reranked else "hybrid").observe(
            total_ms / 1000
        )
        logger.info(
            "retrieval_completed",
            query=query.text,
            dense=len(dense_hits),
            sparse=len(sparse_hits),
            fused=len(fused),
            returned=len(top),
            sufficient=sufficiency.sufficient,
            reason=sufficiency.reason,
            duration_ms=round(total_ms, 2),
        )
        result = RetrievalResult(
            query=query.text,
            chunks=top,
            sufficiency=sufficiency,
            candidates={
                "dense": len(dense_hits),
                "sparse": len(sparse_hits),
                "fused": len(fused),
                "reranked": len(candidates) if reranked else 0,
            },
            timings_ms={
                "dense": round(dense_ms, 2),
                "sparse": round(sparse_ms, 2),
                "rerank": round(rerank_ms, 2),
                "total": round(total_ms, 2),
            },
        )
        if cache_key is not None and self._cache is not None:
            self._cache.set(cache_key, _to_cache(result))
        return result

    def _cache_key(self, query: RetrievalQuery, final_k: int) -> str | None:
        if self._cache is None or not self._settings.cache.enabled:
            return None
        return CacheKeyParts(
            namespace="retrieval",
            query=query.text,
            top_k=final_k,
            document_ids=query.document_ids,
            languages=query.languages,
            model=self._settings.embeddings.onnx_file,
            config=self._config_fingerprint,
            index_generation=self._store.index_generation(),
        ).key()

    def _hydrate(self, chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
        """Fill in what only SQLite knows: OCR provenance and the canonical chunk text."""
        records = self._chunks.get_many([chunk.chunk_id for chunk in chunks])
        hydrated: list[RetrievedChunk] = []
        for chunk in chunks:
            record = records.get(chunk.chunk_id)
            if record is None:
                # the vector index and the database disagree; keep the payload but say so
                logger.warning("chunk_missing_from_database", chunk_id=chunk.chunk_id)
                hydrated.append(replace(chunk, source="unknown"))
                continue
            hydrated.append(
                replace(
                    chunk,
                    text=record.text,
                    source=record.source.value,
                    document_id=record.document_id,
                    page_number=record.page_number,
                    chunk_index=record.chunk_index,
                )
            )
        return hydrated
