"""Workflow endpoints: run the full RAG workflow and inspect what it did.

The inspector data is the recorded run, not a template: stage names, statuses and timings
come from workflow_events rows written while the workflow executed.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, BackgroundTasks, Depends, Query

from bayyina.api.deps import ServicesDep, require_api_key
from bayyina.api.schemas import (
    AnswerRequest,
    CitationOut,
    SearchHitOut,
    WorkflowAnswerOut,
    WorkflowEventOut,
    WorkflowRunDetailOut,
    WorkflowResultOut,
    WorkflowRunOut,
    WorkflowStartedOut,
)
from bayyina.common.errors import NotFound
from bayyina.retrieval.models import RetrievalQuery

router = APIRouter(
    prefix="/api/v1/workflows", tags=["workflows"], dependencies=[Depends(require_api_key)]
)


def _run_out(run) -> WorkflowRunOut:
    return WorkflowRunOut(
        id=run.id,
        workflow=run.workflow,
        query=run.query,
        status=run.status,
        sufficient=run.sufficient,
        answer_chars=run.answer_chars,
        error_message=run.error_message,
        started_at=run.started_at,
        finished_at=run.finished_at,
        duration_ms=run.duration_ms,
        detail=run.detail,
    )


@router.post("/rag", response_model=WorkflowAnswerOut)
def run_full_rag(payload: AnswerRequest, services: ServicesDep) -> WorkflowAnswerOut:
    result = services.full_rag.run(
        RetrievalQuery(
            text=payload.query,
            top_k=payload.top_k,
            document_ids=payload.document_ids,
            languages=payload.languages,
            rerank=payload.rerank,
        )
    )
    state = result.state
    return WorkflowAnswerOut(
        run_id=result.run_id,
        status=result.status,
        answer=state.answer,
        sufficient=bool(state.sufficiency and state.sufficiency.sufficient),
        reason=state.sufficiency.reason if state.sufficiency else state.refused_reason,
        citations=[
            CitationOut(
                marker=citation.marker,
                chunk_id=citation.chunk_id,
                document_id=citation.document_id,
                filename=citation.filename,
                page_number=citation.page_number,
                source=citation.source,
            )
            for citation in state.citations
        ],
        invalid_citations=state.citation_report.invalid,
        evidence=[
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
            for chunk in state.evidence
        ],
        provider=state.provider,
        model=state.model,
        timings_ms=result.timings_ms,
        error=result.error,
    )


@router.post("/rag/start", response_model=WorkflowStartedOut, status_code=202)
def start_full_rag(
    payload: AnswerRequest, services: ServicesDep, background: BackgroundTasks
) -> WorkflowStartedOut:
    """Start a full RAG run and return its id at once.

    The run's stage events are written as each stage finishes, so a caller can poll
    `GET /api/v1/workflows/{run_id}` and watch the stages land in order. No token streaming
    is involved and nothing is simulated: an event appears when the stage actually finished.
    """
    query = RetrievalQuery(
        text=payload.query,
        top_k=payload.top_k,
        document_ids=payload.document_ids,
        languages=payload.languages,
        rerank=payload.rerank,
    )
    run_id = services.full_rag.begin(query)
    background.add_task(services.full_rag.execute, run_id, query)
    return WorkflowStartedOut(run_id=run_id, status="running")


@router.get("", response_model=list[WorkflowRunOut])
def list_runs(
    services: ServicesDep,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> list[WorkflowRunOut]:
    return [_run_out(run) for run in services.workflow_runs.list(limit=limit, offset=offset)]


@router.get("/{run_id}", response_model=WorkflowRunDetailOut)
def get_run(run_id: str, services: ServicesDep) -> WorkflowRunDetailOut:
    found = services.workflow_runs.get(run_id)
    if found is None:
        raise NotFound("workflow run not found", details={"run_id": run_id})
    run, events = found
    stored = run.detail.get("result")
    return WorkflowRunDetailOut(
        run=_run_out(run),
        result=WorkflowResultOut(**stored) if stored else None,
        events=[
            WorkflowEventOut(
                sequence=event.sequence,
                stage=event.stage,
                status=event.status,
                started_at=event.started_at,
                finished_at=event.finished_at,
                duration_ms=event.duration_ms,
                detail=event.detail,
            )
            for event in events
        ],
    )
