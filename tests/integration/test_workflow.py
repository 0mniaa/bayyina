"""Full RAG workflow: stages, conditions, persistence and the inspector data.

No models and no network: a fake retriever and the deterministic stub provider. What is
being tested here is the workflow itself, which is where the conditional logic lives.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from bayyina.api.app import create_app
from bayyina.config.settings import Settings
from bayyina.llm.base import LLMResponse, LLMUsage
from bayyina.llm.stub import StubProvider
from bayyina.retrieval.models import (
    RetrievalQuery,
    RetrievalResult,
    RetrievedChunk,
    Sufficiency,
)
from bayyina.services import Services
from bayyina.workflows.service import FullRAGService
from tests.conftest import build_settings


def _chunk(index: int, text: str, page: int = 1, source: str = "text") -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=f"chk_{index}",
        document_id="doc_1",
        filename="lease_ar.pdf",
        page_number=page,
        chunk_index=index,
        text=text,
        source=source,
        score=0.9 - index * 0.1,
        rerank_score=0.7 - index * 0.1,
    )


EVIDENCE = [
    _chunk(1, "يتحمل المالك مصاريف إصلاح المصعد بالكامل خلال الشهر الأول.", page=3, source="ocr"),
    _chunk(2, "يلتزم المستأجر بإخطار المالك كتابة قبل ستين يوما من عدم التجديد.", page=1),
]


class FakeRetriever:
    def __init__(self, result: RetrievalResult) -> None:
        self.result = result
        self.queries: list[str] = []

    def retrieve(self, query: RetrievalQuery) -> RetrievalResult:
        self.queries.append(query.text)
        return self.result


def _result(chunks: list[RetrievedChunk], *, sufficient: bool, reason: str = "ok") -> RetrievalResult:
    return RetrievalResult(
        query="q",
        chunks=chunks,
        sufficiency=Sufficiency(sufficient=sufficient, reason=reason),
        candidates={"dense": 5, "sparse": 4, "fused": 4, "reranked": 4},
        timings_ms={"total": 2.0},
    )


@pytest.fixture
def workflow_service(tmp_path: Path) -> Iterator[tuple[FullRAGService, FakeRetriever, StubProvider]]:
    settings: Settings = build_settings(tmp_path)
    services = Services(settings)
    retriever = FakeRetriever(_result(EVIDENCE, sufficient=True))
    provider = StubProvider(settings.llm)
    service = FullRAGService(
        settings=settings, retriever=retriever, provider=provider, runs=services.workflow_runs
    )
    try:
        yield service, retriever, provider
    finally:
        services.close()


def test_completed_run_records_every_stage_in_order(
    workflow_service: tuple[FullRAGService, FakeRetriever, StubProvider],
) -> None:
    service, _retriever, provider = workflow_service
    result = service.run(RetrievalQuery(text="من يتحمل إصلاح المصعد؟"))

    assert result.status == "completed", result.error
    assert result.state.answer and "[1]" in result.state.answer
    assert result.state.citations and result.state.citations[0].page_number == 3
    assert result.state.citations[0].source == "ocr"
    assert len(provider.calls) == 1

    found = service._runs.get(result.run_id)  # noqa: SLF001 - the point is the stored record
    assert found is not None
    run, events = found
    assert run.status == "completed"
    assert run.sufficient is True
    assert [event.stage for event in events] == [
        "query_analysis",
        "retrieval",
        "sufficiency",
        "generation",
        "citation_validation",
    ]
    assert all(event.status == "succeeded" for event in events)
    assert all(event.duration_ms is not None for event in events)


def test_insufficient_evidence_refuses_without_calling_the_model(tmp_path: Path) -> None:
    settings: Settings = build_settings(tmp_path)
    services = Services(settings)
    provider = StubProvider(settings.llm)
    retriever = FakeRetriever(_result([], sufficient=False, reason="low_confidence"))
    service = FullRAGService(
        settings=settings, retriever=retriever, provider=provider, runs=services.workflow_runs
    )
    try:
        result = service.run(RetrievalQuery(text="ما هي عاصمة اليابان؟"))
        found = service._runs.get(result.run_id)
    finally:
        services.close()

    assert result.status == "refused"
    assert result.state.answer is None
    assert result.state.refused_reason == "low_confidence"
    assert provider.calls == [], "the model must not be called when evidence is insufficient"
    assert found is not None
    run, events = found
    assert run.status == "refused"
    assert [event.stage for event in events] == ["query_analysis", "retrieval", "sufficiency"]


class RewritingProvider(StubProvider):
    """Returns three rewrites on the rewrite prompt, otherwise behaves like the stub."""

    def complete(self, messages, *, max_tokens=None, temperature=None):  # type: ignore[override]
        prompt = messages[-1].content
        if "Rewrite the question" in prompt:
            self.calls.append(list(messages))
            return LLMResponse(
                text="من يصلح المصعد\nمصاريف إصلاح المصعد\nمن المسؤول عن المصعد",
                provider=self.name,
                model=self.model,
                usage=LLMUsage(),
                latency_ms=1.0,
            )
        return super().complete(messages, max_tokens=max_tokens, temperature=temperature)


def test_multi_query_is_off_by_default_and_opt_in(tmp_path: Path) -> None:
    settings: Settings = build_settings(tmp_path)
    services = Services(settings)
    retriever = FakeRetriever(_result(EVIDENCE, sufficient=True))
    service = FullRAGService(
        settings=settings,
        retriever=retriever,
        provider=RewritingProvider(settings.llm),
        runs=services.workflow_runs,
    )
    try:
        service.run(RetrievalQuery(text="من يتحمل إصلاح المصعد؟"))
        assert len(retriever.queries) == 1, "multi-query must be disabled by default"

        enabled = build_settings(tmp_path, workflow={"multi_query": True, "multi_query_count": 3})
        services_enabled = Services(enabled)
        retriever_enabled = FakeRetriever(_result(EVIDENCE, sufficient=True))
        service_enabled = FullRAGService(
            settings=enabled,
            retriever=retriever_enabled,
            provider=RewritingProvider(enabled.llm),
            runs=services_enabled.workflow_runs,
        )
        try:
            service_enabled.run(RetrievalQuery(text="من يتحمل إصلاح المصعد؟"))
            assert len(retriever_enabled.queries) == 4, retriever_enabled.queries
        finally:
            services_enabled.close()
    finally:
        services.close()


def test_workflow_api_runs_and_exposes_the_inspector_data(tmp_path: Path) -> None:
    settings: Settings = build_settings(tmp_path)
    retriever = FakeRetriever(_result(EVIDENCE, sufficient=True))

    def factory(resolved: Settings) -> Services:
        instance = Services(resolved)
        instance.__dict__["retriever"] = retriever
        return instance

    with TestClient(create_app(settings, services_factory=factory)) as client:
        response = client.post("/api/v1/workflows/rag", json={"query": "من يتحمل إصلاح المصعد؟"})
        assert response.status_code == 200, response.text
        payload = response.json()
        assert payload["status"] == "completed"
        assert payload["answer"] and "[1]" in payload["answer"]

        listing = client.get("/api/v1/workflows").json()
        assert listing and listing[0]["id"] == payload["run_id"]

        detail = client.get(f"/api/v1/workflows/{payload['run_id']}").json()
        stages = [event["stage"] for event in detail["events"]]
        assert stages[0] == "query_analysis"
        assert all(event["status"] == "succeeded" for event in detail["events"])


def test_start_endpoint_returns_at_once_and_the_run_becomes_watchable(tmp_path: Path) -> None:
    """The live flow panel polls a run it did not wait for.

    `POST /rag/start` must answer before the workflow finishes, and the run row must be
    readable (and finish) afterwards. This is the contract the frontend depends on.
    """
    import time

    settings: Settings = build_settings(tmp_path)
    retriever = FakeRetriever(_result(EVIDENCE, sufficient=True))

    def factory(resolved: Settings) -> Services:
        instance = Services(resolved)
        instance.__dict__["retriever"] = retriever
        return instance

    with TestClient(create_app(settings, services_factory=factory)) as client:
        response = client.post("/api/v1/workflows/rag/start", json={"query": "من يتحمل إصلاح المصعد؟"})
        assert response.status_code == 202, response.text
        started = response.json()
        assert started["status"] == "running"
        run_id = started["run_id"]

        deadline = time.monotonic() + 30
        detail = None
        while time.monotonic() < deadline:
            detail = client.get(f"/api/v1/workflows/{run_id}").json()
            if detail["run"]["status"] != "running":
                break
            time.sleep(0.05)
        assert detail is not None
        assert detail["run"]["status"] == "completed"
        stages = [event["stage"] for event in detail["events"]]
        assert stages[0] == "query_analysis"
        assert "generation" in stages


def test_a_polled_run_carries_its_own_answer(tmp_path: Path) -> None:
    """The live panel reads the answer from the run it polled, not from a second request."""
    import time

    settings: Settings = build_settings(tmp_path)
    retriever = FakeRetriever(_result(EVIDENCE, sufficient=True))

    def factory(resolved: Settings) -> Services:
        instance = Services(resolved)
        instance.__dict__["retriever"] = retriever
        return instance

    with TestClient(create_app(settings, services_factory=factory)) as client:
        run_id = client.post(
            "/api/v1/workflows/rag/start", json={"query": "من يتحمل إصلاح المصعد؟"}
        ).json()["run_id"]
        deadline = time.monotonic() + 30
        detail = {}
        while time.monotonic() < deadline:
            detail = client.get(f"/api/v1/workflows/{run_id}").json()
            if detail["run"]["status"] != "running":
                break
            time.sleep(0.05)
        result = detail["result"]
        assert result is not None, "a finished run must expose what it answered"
        assert result["answer"] and "[1]" in result["answer"]
        assert result["citations"] and result["citations"][0]["filename"] == "lease_ar.pdf"
        assert result["evidence"] and result["evidence"][0]["text"]
