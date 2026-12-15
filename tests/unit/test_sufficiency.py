from __future__ import annotations

from pathlib import Path

from bayyina.config.settings import RetrievalSettings, Settings
from bayyina.retrieval.models import RetrievedChunk
from bayyina.retrieval.sufficiency import assess


def _settings(tmp_path: Path, **overrides: object) -> RetrievalSettings:
    values: dict[str, object] = {"min_rerank_score": -8.0, "min_dense_score": 0.0}
    values.update(overrides)
    return Settings(
        environment="test",
        base_dir=tmp_path,
        database={"path": tmp_path / "db.sqlite"},
        storage={"root": tmp_path / "storage"},
        retrieval=values,
    ).retrieval


def _chunk(
    score: float,
    rerank: float | None = None,
    dense: float | None = None,
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id="chk_1",
        document_id="doc_1",
        filename="a.pdf",
        page_number=1,
        chunk_index=0,
        text="نص",
        source="text",
        score=score,
        fused_score=score,
        dense_score=dense,
        rerank_score=rerank,
    )


def test_no_candidates_is_insufficient(tmp_path: Path) -> None:
    result = assess([], _settings(tmp_path), reranked=True)
    assert result.sufficient is False
    assert result.reason == "no_matches"


def test_weak_rerank_score_is_low_confidence(tmp_path: Path) -> None:
    result = assess([_chunk(0.03, rerank=-9.5, dense=0.6)], _settings(tmp_path), reranked=True)
    assert result.sufficient is False
    assert result.reason == "low_confidence"


def test_strong_rerank_score_is_sufficient(tmp_path: Path) -> None:
    result = assess([_chunk(0.03, rerank=-1.0, dense=0.6)], _settings(tmp_path), reranked=True)
    assert result.sufficient is True
    assert result.detail["top_rerank_score"] == -1.0


def test_dense_threshold_applies_when_not_reranked(tmp_path: Path) -> None:
    settings = _settings(tmp_path, min_dense_score=0.5)
    assert assess([_chunk(0.03, dense=0.2)], settings, reranked=False).sufficient is False
    assert assess([_chunk(0.03, dense=0.9)], settings, reranked=False).sufficient is True


def test_the_gate_compares_a_similarity_with_a_similarity(tmp_path: Path) -> None:
    """The defect: top.score is the RRF fused score (~0.03), compared against a cosine floor.

    A fused score of 0.03 against min_dense_score 0.45 must not decide anything; the dense
    cosine is the number that means something.
    """
    settings = _settings(tmp_path, min_dense_score=0.45)

    strong = _chunk(score=0.032, dense=0.62)
    assert assess([strong], settings, reranked=False).sufficient is True

    weak = _chunk(score=0.032, dense=0.28)
    verdict = assess([weak], settings, reranked=False)
    assert verdict.sufficient is False
    assert verdict.reason == "low_confidence"
    assert verdict.detail["signal"] == "best_dense_score"
    assert verdict.detail["top_similarity"] == 0.28


def test_a_high_fused_score_cannot_rescue_a_weak_match(tmp_path: Path) -> None:
    """Before the fix, a fused score above the floor was enough to answer."""
    settings = _settings(tmp_path, min_dense_score=0.45)
    chunk = _chunk(score=0.9, dense=0.10)
    assert assess([chunk], settings, reranked=False).sufficient is False


def test_a_sparse_only_chunk_does_not_count_as_zero_similarity(tmp_path: Path) -> None:
    """Measured: BM25-only chunks have no cosine, and reading that as zero refused good evidence.

    The unanswerable question under hybrid retrieval ranked sparse-only chunks first and the gate
    refused at 0.032, while the same question's dense ranking scored 0.561. Sufficiency asks
    whether any retrieved passage is close enough, so it reads the best cosine among them.
    """
    settings = _settings(tmp_path, min_dense_score=0.45)
    sparse_only = _chunk(score=0.032, dense=None)
    dense_hit = _chunk(score=0.02, dense=0.56)
    verdict = assess([sparse_only, dense_hit], settings, reranked=False)
    assert verdict.sufficient is True
    assert verdict.detail["top_similarity"] == 0.56


def test_a_candidate_set_with_no_cosine_at_all_reports_a_missing_signal(tmp_path: Path) -> None:
    """The residual defect: when every candidate came from BM25 there is no cosine to compare.

    Comparing the fused score (about 0.03) against a cosine floor refuses every one of them for
    the wrong reason and hides the case inside low_confidence. It is a missing signal, so it gets
    its own reason and its own count.
    """
    settings = _settings(tmp_path, min_dense_score=0.45)
    chunks = [_chunk(score=0.032, dense=None), _chunk(score=0.016, dense=None)]
    verdict = assess(chunks, settings, reranked=False)
    assert verdict.sufficient is False
    assert verdict.reason == "no_dense_signal"
    assert verdict.detail["candidates"] == 2.0


def test_reranking_uses_the_cross_encoder_score(tmp_path: Path) -> None:
    settings = _settings(tmp_path, min_rerank_score=-2.0, min_dense_score=0.45)

    outside = _chunk(score=0.03, dense=0.72, rerank=-3.14)
    verdict = assess([outside], settings, reranked=True)
    assert verdict.sufficient is False, "a high dense score must not override a bad rerank"
    assert verdict.detail["top_rerank_score"] == -3.14

    inside = _chunk(score=0.03, dense=0.55, rerank=-0.92)
    assert assess([inside], settings, reranked=True).sufficient is True


def test_the_documented_tradeoff_is_real(tmp_path: Path) -> None:
    """ADR 0010: a floor that rejects the trap also rejects a weak but legitimate question.

    Both sit in the same band, which is why the absolute floor alone cannot separate them.
    """
    settings = _settings(tmp_path, min_rerank_score=-0.5, min_dense_score=0.45)
    trap = _chunk(score=0.03, dense=0.60, rerank=-0.76)
    weak_but_real = _chunk(score=0.03, dense=0.55, rerank=-0.92)
    assert assess([trap], settings, reranked=True).sufficient is False
    assert assess([weak_but_real], settings, reranked=True).sufficient is False





