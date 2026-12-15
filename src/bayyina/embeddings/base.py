"""Embedding interface.

Keeping this narrow (dimension, encode documents, encode a query, count tokens) is what
lets the RAG pipeline and the indexer be tested without loading a 568 MB model.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True, slots=True)
class EmbeddingBatch:
    vectors: list[list[float]]
    token_counts: list[int]


class Embedder(Protocol):
    dimension: int

    def encode_documents(self, texts: list[str]) -> EmbeddingBatch: ...

    def encode_query(self, text: str) -> list[float]: ...

    def count_tokens(self, texts: list[str]) -> list[int]: ...
