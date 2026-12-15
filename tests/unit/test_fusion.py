from __future__ import annotations

import pytest

from bayyina.retrieval.fusion import reciprocal_rank_fusion


def test_rrf_scores_match_the_formula() -> None:
    fused = dict(reciprocal_rank_fusion([["a", "b"], ["b", "c"]], k=60))
    assert fused["a"] == pytest.approx(1 / 61)
    assert fused["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert fused["c"] == pytest.approx(1 / 62)


def test_agreement_between_retrievers_wins() -> None:
    # a is first in both lists, so it must lead; b is only in one of them
    ranking = reciprocal_rank_fusion([["a", "b"], ["a", "c"]], k=60)
    assert ranking[0][0] == "a"
    assert ranking[1][0] == "b"


def test_order_is_deterministic_for_ties() -> None:
    assert reciprocal_rank_fusion([["a"], ["b"]], k=60) == reciprocal_rank_fusion([["a"], ["b"]], k=60)


def test_empty_rankings() -> None:
    assert reciprocal_rank_fusion([[], []]) == []
    assert reciprocal_rank_fusion([]) == []


def test_k_must_be_positive() -> None:
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([["a"]], k=0)


def test_larger_k_flattens_scores() -> None:
    small_k = dict(reciprocal_rank_fusion([["a", "b"]], k=1))
    large_k = dict(reciprocal_rank_fusion([["a", "b"]], k=100))
    assert small_k["a"] - small_k["b"] > large_k["a"] - large_k["b"]
