"""Runs the full RAG workflow and persists the run."""

from __future__ import annotations

import asyncio
import time
from dataclasses import replace

from bayyina.common.ids import new_id
from bayyina.config.settings import Settings
from bayyina.llm.base import LLMProvider
from bayyina.observability.logging import get_logger
from bayyina.retrieval.models import RetrievalQuery
from bayyina.workflows.full_rag import FullRAGWorkflow, WorkflowResult
from bayyina.workflows.persistence import RunRecorder, WorkflowRunRepository

logger = get_logger(__name__)


async def _execute(workflow: FullRAGWorkflow, query: str) -> WorkflowResult:
    """LlamaIndex returns an awaitable handler, not a coroutine, so wrap it."""
    return await workflow.run(query=query)


class FullRAGService:
    def __init__(
        self,
        *,
        settings: Settings,
        retriever,
        provider: LLMProvider,
        runs: WorkflowRunRepository,
    ) -> None:
        self._settings = settings
        self._retriever = retriever
        self._provider = provider
        self._runs = runs

    def begin(self, query: RetrievalQuery) -> str:
        """Create the run row and return its id, so a caller can watch it while it runs."""
        run_id = new_id("run")
        self._runs.start(
            run_id=run_id,
            workflow="full_rag",
            query=query.text,
            detail={
                "multi_query": self._settings.workflow.multi_query,
                "hyde": self._settings.workflow.hyde,
                "provider": self._provider.name,
            },
        )
        return run_id

    def run(self, query: RetrievalQuery) -> WorkflowResult:
        return self.execute(self.begin(query), query)

    def execute(self, run_id: str, query: RetrievalQuery) -> WorkflowResult:
        recorder = RunRecorder(self._runs, run_id)
        workflow = FullRAGWorkflow(
            settings=self._settings,
            retriever=self._retriever,
            provider=self._provider,
            recorder=recorder,
            run_id=run_id,
            timeout=self._settings.workflow.timeout_seconds,
        )
        started = time.perf_counter()
        try:
            result: WorkflowResult = asyncio.run(_execute(workflow, query.text))
        except Exception as exc:  # workflow timeout or a stage that escaped its guard
            logger.exception("workflow_crashed", run_id=run_id)
            self._runs.finish(
                run_id=run_id,
                status="failed",
                sufficient=False,
                answer_chars=0,
                error_message=f"{type(exc).__name__}: {exc}",
                duration_ms=round((time.perf_counter() - started) * 1000, 2),
            )
            from bayyina.workflows.models import RAGState

            return WorkflowResult(
                run_id=run_id,
                status="failed",
                state=RAGState(query=query.text),
                error=f"{type(exc).__name__}: {exc}",
            )

        duration_ms = round((time.perf_counter() - started) * 1000, 2)
        self._runs.finish(
            run_id=run_id,
            status=result.status,
            sufficient=bool(result.state.sufficiency and result.state.sufficiency.sufficient),
            answer_chars=len(result.state.answer or ""),
            error_message=result.error,
            duration_ms=duration_ms,
            detail={
                "citations": len(result.state.citations),
                "invalid_citations": result.state.citation_report.invalid,
                "refused_reason": result.state.refused_reason,
                # a run started through /rag/start is read back by id, so the run row keeps
                # what the answer actually said: the panel and the evidence come from here
                "result": {
                    "answer": result.state.answer,
                    "sufficient": bool(
                        result.state.sufficiency and result.state.sufficiency.sufficient
                    ),
                    "reason": (
                        result.state.sufficiency.reason
                        if result.state.sufficiency
                        else result.state.refused_reason
                    ),
                    "provider": result.state.provider,
                    "model": result.state.model,
                    "citations": [
                        {
                            "marker": citation.marker,
                            "chunk_id": citation.chunk_id,
                            "document_id": citation.document_id,
                            "filename": citation.filename,
                            "page_number": citation.page_number,
                            "source": citation.source,
                        }
                        for citation in result.state.citations
                    ],
                    "evidence": [
                        {
                            "chunk_id": chunk.chunk_id,
                            "document_id": chunk.document_id,
                            "filename": chunk.filename,
                            "page_number": chunk.page_number,
                            "chunk_index": chunk.chunk_index,
                            "text": chunk.text,
                            "source": chunk.source,
                            "dense_rank": chunk.dense_rank,
                            "sparse_rank": chunk.sparse_rank,
                            "fused_score": chunk.fused_score,
                            "rerank_score": chunk.rerank_score,
                        }
                        for chunk in result.state.evidence
                    ],
                    "timings_ms": {**result.state.timings_ms, "total": duration_ms},
                },
            },
        )
        result.timings_ms = {**result.state.timings_ms, "total": duration_ms}
        return result
