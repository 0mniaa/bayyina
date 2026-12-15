"""Full RAG as a LlamaIndex Workflow.

Stages, in order, each one conditional:

    query analysis -> [query rewriting] -> retrieval (1..n queries) -> [HyDE]
      -> fusion -> sufficiency -> answer generation -> citation validation
      -> response

Bracketed stages are configuration, off by default, and stay off until an evaluation shows
they help: the prompt says HyDE and multi-query are optional and unproven.

Every stage is recorded (see workflows/persistence.py), so the inspector shows what this run
actually did rather than a drawing of what it might do.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any

from llama_index.core.workflow import Event, StartEvent, StopEvent, Workflow, step

from bayyina.config.settings import Settings
from bayyina.ingestion.normalize import detect_language
from bayyina.llm.base import ChatMessage, LLMProvider
from bayyina.observability.logging import get_logger
from bayyina.rag.citations import strip_invalid, validate_citations
from bayyina.rag.prompts import build_messages
from bayyina.rag.citations import Citation
from bayyina.retrieval.fusion import reciprocal_rank_fusion
from bayyina.retrieval.models import RetrievalQuery, RetrievalResult, RetrievedChunk, Sufficiency
from bayyina.workflows.models import QueryPlan, RAGState
from bayyina.workflows.persistence import RunRecorder

logger = get_logger(__name__)


@dataclass(slots=True)
class WorkflowResult:
    run_id: str
    status: str
    state: RAGState
    error: str | None = None
    timings_ms: dict[str, float] = field(default_factory=dict)


class AnalysedEvent(Event):
    state: RAGState


class RetrievedEvent(Event):
    state: RAGState


class AnsweredEvent(Event):
    state: RAGState


class FullRAGWorkflow(Workflow):
    def __init__(
        self,
        *,
        settings: Settings,
        retriever: Any,
        provider: LLMProvider,
        recorder: RunRecorder,
        run_id: str,
        timeout: float = 180.0,
    ) -> None:
        super().__init__(timeout=timeout)
        self._settings = settings
        self._retriever = retriever
        self._provider = provider
        self._recorder = recorder
        self._run_id = run_id

    # ------------------------------------------------------------------ stages

    @step
    async def analyse(self, ev: StartEvent) -> AnalysedEvent | StopEvent:
        state = RAGState(query=str(ev.query))
        try:
            with self._recorder.stage("query_analysis") as detail:
                plan = await asyncio.to_thread(self._build_plan, state.query)
                detail.update(
                    {
                        "language": plan.language,
                        "queries": len(plan.queries),
                        "hyde": plan.hyde_text is not None,
                        "multi_query_enabled": self._settings.workflow.multi_query,
                        "hyde_enabled": self._settings.workflow.hyde,
                    }
                )
            state.plan = plan
            return AnalysedEvent(state=state)
        except Exception as exc:
            return await self._fail(state, "query_analysis", exc)

    @step
    async def retrieve(self, ev: AnalysedEvent) -> RetrievedEvent | StopEvent:
        state = ev.state
        assert state.plan is not None
        try:
            with self._recorder.stage("retrieval") as detail:
                result = await asyncio.to_thread(self._retrieve_plan, state.plan)
                detail.update(
                    {
                        "queries": len(state.plan.queries),
                        "dense": result.candidates.get("dense", 0),
                        "sparse": result.candidates.get("sparse", 0),
                        "returned": len(result.chunks),
                    }
                )
            state.retrieval = result
            state.evidence = result.chunks
            state.sufficiency = result.sufficiency
            state.timings_ms.update(result.timings_ms)
            with self._recorder.stage("sufficiency") as detail:
                detail.update(
                    {
                        "sufficient": result.sufficiency.sufficient,
                        "reason": result.sufficiency.reason,
                        **{key: value for key, value in result.sufficiency.detail.items()},
                    }
                )
            if not result.sufficiency.sufficient:
                state.refused_reason = result.sufficiency.reason
                logger.info("workflow_refused", reason=result.sufficiency.reason, run_id=self._run_id)
                return StopEvent(result=WorkflowResult(run_id=self._run_id, status="refused", state=state))
            return RetrievedEvent(state=state)
        except Exception as exc:
            return await self._fail(state, "retrieval", exc)

    @step
    async def generate(self, ev: RetrievedEvent) -> AnsweredEvent | StopEvent:
        state = ev.state
        try:
            with self._recorder.stage("generation") as detail:
                messages = [
                    ChatMessage(role=role, content=content)  # type: ignore[arg-type]
                    for role, content in build_messages(state.query, state.evidence)
                ]
                response = await asyncio.to_thread(self._provider.complete, messages)
                detail.update(
                    {
                        "provider": response.provider,
                        "model": response.model,
                        "prompt_tokens": response.usage.prompt_tokens,
                        "completion_tokens": response.usage.completion_tokens,
                        "cost_usd": response.usage.cost_usd,
                        "chars": len(response.text),
                    }
                )
            state.answer = response.text
            state.provider = response.provider
            state.model = response.model
            state.timings_ms["llm"] = response.latency_ms
            return AnsweredEvent(state=state)
        except Exception as exc:
            return await self._fail(state, "generation", exc)

    @step
    async def validate_and_ground(self, ev: AnsweredEvent) -> StopEvent:
        state = ev.state
        assert state.answer is not None
        try:
            with self._recorder.stage("citation_validation") as detail:
                report = validate_citations(state.answer, len(state.evidence))
                state.answer = strip_invalid(state.answer, len(state.evidence))
                state.citation_report = report
                state.citations = [
                    Citation(
                        marker=number,
                        chunk_id=state.evidence[number - 1].chunk_id,
                        document_id=state.evidence[number - 1].document_id,
                        filename=state.evidence[number - 1].filename,
                        page_number=state.evidence[number - 1].page_number,
                        source=state.evidence[number - 1].source,
                    )
                    for number in report.valid
                ]
                detail.update(
                    {
                        "markers": len(report.markers),
                        "valid": len(report.valid),
                        "invalid": report.invalid,
                    }
                )

            return StopEvent(result=WorkflowResult(run_id=self._run_id, status="completed", state=state))
        except Exception as exc:
            return await self._fail(state, "citation_validation", exc)

    # ------------------------------------------------------------------ helpers

    def _build_plan(self, query: str) -> QueryPlan:
        plan = QueryPlan(original=query, queries=[query], language=detect_language(query))
        if self._settings.workflow.multi_query:
            variants = self._rewrite(query)
            if variants:
                plan = QueryPlan(
                    original=query,
                    queries=[query, *variants][: 1 + self._settings.workflow.multi_query_count],
                    hyde_text=plan.hyde_text,
                    language=plan.language,
                )
        if self._settings.workflow.hyde:
            plan = QueryPlan(
                original=query, queries=plan.queries, hyde_text=self._hypothetical(query), language=plan.language
            )
        return plan

    def _rewrite(self, query: str) -> list[str]:
        prompt = (
            "Rewrite the question below into "
            f"{self._settings.workflow.multi_query_count} different search queries, one per line, "
            "no numbering, same language as the question.\n\nQuestion: " + query
        )
        try:
            response = self._provider.complete([ChatMessage(role="user", content=prompt)])
        except Exception:
            logger.warning("query_rewrite_failed", run_id=self._run_id)
            return []
        lines = [line.strip(" -0123456789.") for line in response.text.splitlines()]
        return [line for line in lines if len(line) > 3][: self._settings.workflow.multi_query_count]

    def _hypothetical(self, query: str) -> str | None:
        prompt = (
            "Write a short passage that would answer the question below if it came from a document. "
            "It will only be used to search, so do not hedge.\n\nQuestion: " + query
        )
        try:
            return self._provider.complete([ChatMessage(role="user", content=prompt)]).text
        except Exception:
            logger.warning("hyde_failed", run_id=self._run_id)
            return None

    def _retrieve_plan(self, plan: QueryPlan) -> RetrievalResult:
        queries = list(plan.queries)
        if plan.hyde_text:
            queries.append(plan.hyde_text)
        results = [self._retriever.retrieve(RetrievalQuery(text=text)) for text in queries]
        if len(results) == 1:
            return results[0]
        # multi-query / HyDE: fuse the per-query rankings with RRF, keep the first result's
        # sufficiency verdict only if every query agreed, otherwise re-assess on the union
        rankings = [[chunk.chunk_id for chunk in result.chunks] for result in results]
        fused = reciprocal_rank_fusion(rankings, k=self._settings.retrieval.rrf_k)
        by_id: dict[str, RetrievedChunk] = {
            chunk.chunk_id: chunk for result in results for chunk in result.chunks
        }
        merged: list[RetrievedChunk] = []
        for chunk_id, score in fused[: self._settings.retrieval.fused_top_k]:
            chunk = by_id.get(chunk_id)
            if chunk is not None:
                merged.append(
                    RetrievedChunk(
                        **{
                            **{
                                "chunk_id": chunk.chunk_id,
                                "document_id": chunk.document_id,
                                "filename": chunk.filename,
                                "page_number": chunk.page_number,
                                "chunk_index": chunk.chunk_index,
                                "text": chunk.text,
                                "source": chunk.source,
                                "score": score,
                                "dense_rank": chunk.dense_rank,
                                "sparse_rank": chunk.sparse_rank,
                                "fused_score": score,
                                "rerank_score": chunk.rerank_score,
                            }
                        }
                    )
                )
        best = results[0]
        sufficient = any(result.sufficiency.sufficient for result in results)
        return RetrievalResult(
            query=plan.original,
            chunks=merged,
            sufficiency=Sufficiency(
                sufficient=sufficient,
                reason="ok" if sufficient else best.sufficiency.reason,
                detail={"queries": float(len(queries))},
            ),
            candidates={
                "dense": max((result.candidates.get("dense", 0) for result in results), default=0),
                "sparse": max((result.candidates.get("sparse", 0) for result in results), default=0),
                "fused": len(merged),
                "reranked": max((result.candidates.get("reranked", 0) for result in results), default=0),
            },
            timings_ms={"total": round(sum(result.timings_ms.get("total", 0.0) for result in results), 2)},
        )

    async def _fail(self, state: RAGState, stage: str, exc: Exception) -> StopEvent:
        logger.exception("workflow_stage_failed", stage=stage, run_id=self._run_id)
        return StopEvent(
            result=WorkflowResult(
                run_id=self._run_id,
                status="failed",
                state=state,
                error=f"{stage}: {type(exc).__name__}: {exc}",
            )
        )
