"""Simple RAG with a fake retriever and the deterministic stub provider."""

from __future__ import annotations

from pathlib import Path

import pytest

from bayyina.config.settings import Settings
from bayyina.llm.stub import StubProvider
from bayyina.rag.simple import SimpleRAG
from bayyina.retrieval.models import (
    RetrievalQuery,
    RetrievalResult,
    RetrievedChunk,
    Sufficiency,
)


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        environment="test",
        base_dir=tmp_path,
        database={"path": tmp_path / "db.sqlite"},
        storage={"root": tmp_path / "storage"},
    )


def _chunk(page: int = 3, source: str = "ocr") -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id="chk_1",
        document_id="doc_1",
        filename="lease_ar.pdf",
        page_number=page,
        chunk_index=0,
        text="يتحمل المالك مصاريف إصلاح المصعد بالكامل خلال الشهر الأول.",
        source=source,
        score=0.9,
        rerank_score=0.7,
    )


class FakeRetriever:
    def __init__(self, result: RetrievalResult) -> None:
        self.result = result
        self.calls = 0

    def retrieve(self, query: RetrievalQuery) -> RetrievalResult:
        self.calls += 1
        return self.result


def _result(chunks: list[RetrievedChunk], *, sufficient: bool, reason: str = "ok") -> RetrievalResult:
    return RetrievalResult(
        query="q",
        chunks=chunks,
        sufficiency=Sufficiency(sufficient=sufficient, reason=reason),
        timings_ms={"total": 1.0},
    )


def test_answer_carries_citations_and_usage(tmp_path: Path) -> None:
    provider = StubProvider(_settings(tmp_path).llm)
    rag = SimpleRAG(
        settings=_settings(tmp_path),
        retriever=FakeRetriever(_result([_chunk()], sufficient=True)),
        provider=provider,
    )
    result = rag.answer(RetrievalQuery(text="من يتحمل إصلاح المصعد؟"))
    assert result.sufficient is True
    assert result.answer is not None and "[1]" in result.answer
    assert [citation.marker for citation in result.citations] == [1]
    assert result.citations[0].page_number == 3
    assert result.citations[0].source == "ocr"
    assert result.usage.total_tokens > 0
    assert result.provider == "stub"
    assert len(provider.calls) == 1


def test_insufficient_evidence_never_calls_the_model(tmp_path: Path) -> None:
    provider = StubProvider(_settings(tmp_path).llm)
    rag = SimpleRAG(
        settings=_settings(tmp_path),
        retriever=FakeRetriever(_result([], sufficient=False, reason="no_matches")),
        provider=provider,
    )
    result = rag.answer(RetrievalQuery(text="ما هي عاصمة اليابان؟"))
    assert result.answer is None
    assert result.sufficient is False
    assert result.sufficiency.reason == "no_matches"
    assert provider.calls == []


class FabricatingProvider(StubProvider):
    def complete(self, messages, *, max_tokens=None, temperature=None):  # type: ignore[override]
        response = super().complete(messages, max_tokens=max_tokens, temperature=temperature)
        from dataclasses import replace

        return replace(response, text=response.text + " ومعلومة أخرى غير مسندة [9]")


def test_fabricated_citation_is_removed_and_reported(tmp_path: Path) -> None:
    rag = SimpleRAG(
        settings=_settings(tmp_path),
        retriever=FakeRetriever(_result([_chunk()], sufficient=True)),
        provider=FabricatingProvider(_settings(tmp_path).llm),
    )
    result = rag.answer(RetrievalQuery(text="سؤال"))
    assert result.answer is not None
    assert "[9]" not in result.answer
    assert result.citation_report.invalid == [9]
    assert result.invalid_citations_removed is True
    assert [citation.marker for citation in result.citations] == [1]
