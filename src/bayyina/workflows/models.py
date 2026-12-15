"""State carried through the workflow stages."""

from __future__ import annotations

from dataclasses import dataclass, field

from bayyina.rag.citations import Citation, CitationReport
from bayyina.retrieval.models import RetrievalResult, RetrievedChunk, Sufficiency


@dataclass(frozen=True, slots=True)
class QueryPlan:
    original: str
    queries: list[str]
    hyde_text: str | None = None
    language: str = "unknown"


@dataclass(slots=True)
class RAGState:
    query: str
    plan: QueryPlan | None = None
    retrieval: RetrievalResult | None = None
    evidence: list[RetrievedChunk] = field(default_factory=list)
    answer: str | None = None
    citations: list[Citation] = field(default_factory=list)
    citation_report: CitationReport = field(default_factory=CitationReport)
    sufficiency: Sufficiency | None = None
    provider: str | None = None
    model: str | None = None
    timings_ms: dict[str, float] = field(default_factory=dict)
    refused_reason: str | None = None
