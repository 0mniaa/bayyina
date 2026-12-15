"""Reranker verification, without the embedder in the same process.

The worker holds ~600 MB and the embedder ~900 MB; this host (1.9 GiB) cannot hold both
plus Qdrant and the test runner. So reranking is verified here on its own, and retrieval
is verified without it in test_retrieval.py. On a larger machine both run together.
"""

from __future__ import annotations

import pytest

from bayyina.retrieval.rerank import SubprocessReranker


@pytest.mark.models
def test_worker_prefers_the_relevant_passage(shared_reranker) -> None:
    assert isinstance(shared_reranker, SubprocessReranker)
    scores = shared_reranker.score(
        "من يتحمل مصاريف إصلاح المصعد؟",
        [
            "يتحمل المالك مصاريف إصلاح المصعد بالكامل خلال الشهر الأول",
            "The weather in Cairo is hot in summer and mild in winter",
        ],
    )
    assert len(scores) == 2
    assert scores[0] > scores[1]


@pytest.mark.models
def test_worker_reorders_candidates(shared_reranker) -> None:
    candidates = [
        "The tenant shall keep the premises insured against fire and public liability.",
        "The tenant shall pay a security deposit of 2,400 US dollars, refundable within 30 days.",
        "Either party may terminate this lease by giving sixty days written notice.",
    ]
    scores = shared_reranker.score("How much is the security deposit?", candidates)
    order = sorted(range(len(scores)), key=lambda index: scores[index], reverse=True)
    assert order[0] == 1, scores


@pytest.mark.models
def test_worker_survives_a_second_request(shared_reranker) -> None:
    first = shared_reranker.score("إيجار", ["عقد إيجار شقة", "lease agreement"])
    second = shared_reranker.score("إيجار", ["عقد إيجار شقة", "lease agreement"])
    assert first == pytest.approx(second)
    assert shared_reranker.is_running is True
