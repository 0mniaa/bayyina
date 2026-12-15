"""The search response must accept the sufficiency detail it is actually handed.

Regression: with reranking off, the gate's detail carries `signal: "best_dense_score"`. The
response model declared `dict[str, float]`, so every search request in that configuration
failed on validation and the endpoint answered 500 - the configuration the README recommends
for a small host.
"""

from __future__ import annotations

from bayyina.api.schemas import SearchHitOut, SearchResponse


def _hit() -> SearchHitOut:
    return SearchHitOut(
        chunk_id="chk_1",
        document_id="doc_1",
        filename="law.pdf",
        page_number=11,
        chunk_index=0,
        text="six working days",
        source="text",
        score=0.0164,
        dense_rank=1,
        sparse_rank=None,
        fused_score=0.0164,
        rerank_score=None,
    )


def test_detail_accepts_the_dense_signal_without_rerank() -> None:
    response = SearchResponse(
        query="q",
        sufficient=True,
        reason="ok",
        detail={"top_similarity": 0.57, "signal": "best_dense_score", "candidates": 5.0},
        results=[_hit()],
        candidates={"dense": 30, "sparse": 0, "fused": 20, "reranked": 0},
        timings_ms={"dense": 12.0, "sparse": 0.5, "rerank": 0.0, "total": 13.0},
    )
    assert response.detail["signal"] == "best_dense_score"


def test_detail_accepts_the_rerank_signal() -> None:
    response = SearchResponse(
        query="q",
        sufficient=True,
        reason="ok",
        detail={"top_rerank_score": -1.2, "candidates": 5.0},
        results=[_hit()],
        candidates={"dense": 30, "sparse": 30, "fused": 20, "reranked": 20},
        timings_ms={"dense": 12.0, "sparse": 0.5, "rerank": 40.0, "total": 53.0},
    )
    assert response.detail["top_rerank_score"] == -1.2


def test_sparse_rank_survives_serialisation() -> None:
    """The bm25 column in the UI reads sparse_rank; it has to be in the payload."""
    hit = _hit().model_copy(update={"sparse_rank": 2})
    payload = SearchResponse(
        query="q",
        sufficient=True,
        reason="ok",
        detail={"top_similarity": 0.6},
        results=[hit],
        candidates={"dense": 30, "sparse": 30, "fused": 20, "reranked": 0},
        timings_ms={"total": 1.0},
    ).model_dump()
    assert payload["results"][0]["sparse_rank"] == 2
