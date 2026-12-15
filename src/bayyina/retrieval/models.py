"""Retrieval value objects.

A result carries its evidence: which chunk, which document, which page, whether the text
came from a text layer or from OCR, and every score that put it there.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class RetrievalQuery:
    text: str
    top_k: int | None = None
    document_ids: list[str] | None = None
    languages: list[str] | None = None
    rerank: bool = True


@dataclass(frozen=True, slots=True)
class RetrievedChunk:
    chunk_id: str
    document_id: str
    filename: str
    page_number: int
    chunk_index: int
    text: str
    source: str
    score: float
    dense_rank: int | None = None
    sparse_rank: int | None = None
    fused_score: float | None = None
    rerank_score: float | None = None
    # The raw cosine similarity from the dense search. `score` is the fused ranking score,
    # which is 1/(k+rank) and therefore meaningless as a similarity: comparing a threshold
    # meant in cosine units against it can never mean anything.
    dense_score: float | None = None


@dataclass(frozen=True, slots=True)
class Sufficiency:
    sufficient: bool
    reason: str
    detail: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class RetrievalResult:
    query: str
    chunks: list[RetrievedChunk]
    sufficiency: Sufficiency
    candidates: dict[str, int] = field(default_factory=dict)
    timings_ms: dict[str, float] = field(default_factory=dict)

    @property
    def sufficient(self) -> bool:
        return self.sufficiency.sufficient
