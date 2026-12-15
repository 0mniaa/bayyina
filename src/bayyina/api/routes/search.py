"""Hybrid retrieval endpoint.

No answer text is generated here: this returns evidence, its provenance and a sufficiency
verdict. Generation arrives in phase 5.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends

from bayyina.api.deps import ServicesDep, require_api_key
from bayyina.api.schemas import SearchHitOut, SearchRequest, SearchResponse
from bayyina.retrieval.models import RetrievalQuery

router = APIRouter(prefix="/api/v1/search", tags=["search"], dependencies=[Depends(require_api_key)])


@router.post("", response_model=SearchResponse)
def search(payload: SearchRequest, services: ServicesDep) -> SearchResponse:
    result = services.retriever.retrieve(
        RetrievalQuery(
            text=payload.query,
            top_k=payload.top_k,
            document_ids=payload.document_ids,
            languages=payload.languages,
            rerank=payload.rerank,
        )
    )
    return SearchResponse(
        query=result.query,
        sufficient=result.sufficiency.sufficient,
        reason=result.sufficiency.reason,
        detail=result.sufficiency.detail,
        results=[
            SearchHitOut(
                chunk_id=chunk.chunk_id,
                document_id=chunk.document_id,
                filename=chunk.filename,
                page_number=chunk.page_number,
                chunk_index=chunk.chunk_index,
                text=chunk.text,
                source=chunk.source,
                score=chunk.score,
                dense_rank=chunk.dense_rank,
                sparse_rank=chunk.sparse_rank,
                fused_score=chunk.fused_score,
                rerank_score=chunk.rerank_score,
            )
            for chunk in result.chunks
        ],
        candidates=result.candidates,
        timings_ms=result.timings_ms,
    )
