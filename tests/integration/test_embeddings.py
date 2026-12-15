"""Embedding tests against the real int8 ONNX model."""

from __future__ import annotations

import math

import pytest

from bayyina.embeddings.onnx_bge_m3 import OnnxBgeM3Embedder
from bayyina.services import Services


def _embedder(services: Services) -> OnnxBgeM3Embedder:
    """The shared session: one model in memory for the whole test run."""
    return services.embedder  # type: ignore[return-value]


@pytest.mark.models
def test_dimension_is_1024_and_vectors_are_normalised(services: Services) -> None:
    embedder = _embedder(services)
    batch = embedder.encode_documents(["نص عربي للاختبار", "an english sentence"])
    assert len(batch.vectors) == 2
    assert all(len(vector) == 1024 for vector in batch.vectors)
    norms = [math.sqrt(sum(value * value for value in vector)) for vector in batch.vectors]
    assert all(abs(norm - 1.0) < 1e-3 for norm in norms)
    assert all(count > 0 for count in batch.token_counts)


@pytest.mark.models
def test_arabic_query_is_closer_to_the_arabic_evidence(services: Services) -> None:
    embedder = _embedder(services)
    query = embedder.encode_query("ما هي مدة الإيجار؟")
    related, unrelated = embedder.encode_documents(
        [
            "مدة الإيجار سنتان تبدأ من أول ديسمبر وتنتهي في آخر نوفمبر",
            "The tenant shall pay a security deposit of 2,400 US dollars",
        ]
    ).vectors
    related_score = sum(a * b for a, b in zip(query, related, strict=True))
    unrelated_score = sum(a * b for a, b in zip(query, unrelated, strict=True))
    assert related_score > unrelated_score


@pytest.mark.models
def test_batching_preserves_direction(services: Services) -> None:
    """int8 kernels are not bit-identical across padding, so compare direction not bits."""
    embedder = _embedder(services)
    texts = ["الأول", "الثاني", "الثالث", "الرابع", "الخامس"]
    together = embedder.encode_documents(texts).vectors
    alone = [embedder.encode_documents([text]).vectors[0] for text in texts]
    for batch_vector, single_vector in zip(together, alone, strict=True):
        similarity = sum(a * b for a, b in zip(batch_vector, single_vector, strict=True))
        assert similarity > 0.97


@pytest.mark.models
def test_output_order_matches_input_order(services: Services) -> None:
    """Batching sorts by length internally; the caller must still get its own order back."""
    embedder = _embedder(services)
    long_text = "مدة الإيجار سنتان تبدأ من أول ديسمبر وتنتهي في آخر نوفمبر بعد عامين كاملين."
    short_text = "التأمين."
    batch = embedder.encode_documents([long_text, short_text])
    reference_long = embedder.encode_documents([long_text]).vectors[0]
    reference_short = embedder.encode_documents([short_text]).vectors[0]
    assert sum(a * b for a, b in zip(batch.vectors[0], reference_long, strict=True)) > 0.97
    assert sum(a * b for a, b in zip(batch.vectors[1], reference_short, strict=True)) > 0.97


@pytest.mark.models
def test_token_counts_respect_the_maximum(services: Services) -> None:
    embedder = _embedder(services)
    counts = embedder.count_tokens(["كلمة " * 2000])
    assert counts[0] <= services.settings.embeddings.max_tokens
