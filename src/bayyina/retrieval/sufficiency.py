"""Retrieval sufficiency.

The rule from the prompt: do not answer when the retrieved context is not enough. This is
the gate that decides that, before any model is allowed to write prose.

Three signals, in order:

* nothing came back at all;
* with a reranker: the best cross-encoder score is below the configured floor, or it does not
  stand far enough above the rest of the candidates to be a real hit;
* without a reranker: no candidate carries a cosine at all (a missing signal, reported as such),
  or the best cosine is below the configured floor.

Everything is configuration, so an evaluation run can calibrate the floors per language instead
of hard-coding a number that happens to work for one query.
"""

from __future__ import annotations

from bayyina.config.settings import RetrievalSettings
from bayyina.retrieval.models import RetrievedChunk, Sufficiency


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _assess_reranked(chunks: list[RetrievedChunk], settings: RetrievalSettings) -> Sufficiency:
    scores = sorted(
        (chunk.rerank_score for chunk in chunks if chunk.rerank_score is not None),
        reverse=True,
    )
    top = scores[0]
    rest = scores[1:]
    margin = top - _mean(rest) if rest else None
    detail: dict[str, float] = {
        "top_rerank_score": top,
        "min_rerank_score": settings.min_rerank_score,
        "candidates": float(len(chunks)),
    }
    if margin is not None:
        detail["margin"] = margin
        detail["min_rerank_margin"] = settings.min_rerank_margin
    if top < settings.min_rerank_score:
        return Sufficiency(sufficient=False, reason="low_confidence", detail=detail)
    # The second cutoff. A score above the floor still means little if every candidate sits in
    # the same band: one real hit should stand clear of the rest. Disabled at 0.0 so a run can
    # measure the absolute cutoff alone before the margin is calibrated on a labelled set.
    if margin is not None and settings.min_rerank_margin > 0 and margin < settings.min_rerank_margin:
        return Sufficiency(sufficient=False, reason="no_margin", detail=detail)
    return Sufficiency(sufficient=True, reason="ok", detail=detail)


def assess(
    chunks: list[RetrievedChunk], settings: RetrievalSettings, *, reranked: bool
) -> Sufficiency:
    if not chunks:
        return Sufficiency(
            sufficient=False,
            reason="no_matches",
            detail={"candidates": 0.0},
        )
    if reranked and any(chunk.rerank_score is not None for chunk in chunks):
        return _assess_reranked(chunks, settings)

    # Without a reranker the only similarity available is the dense cosine. `top.score` is the
    # fused ranking score (about 0.03 for 1/(60+rank)), so it must never be compared against a
    # threshold expressed in cosine units.
    similarities = [chunk.dense_score for chunk in chunks if chunk.dense_score is not None]
    if not similarities:
        # Every candidate came from BM25 alone, so there is no cosine to judge. That is a
        # missing signal, not a weak one: reading the fused score as a similarity would refuse
        # for the wrong reason and hide the case inside the low_confidence count.
        return Sufficiency(
            sufficient=False,
            reason="no_dense_signal",
            detail={
                "candidates": float(len(chunks)),
                "min_dense_score": settings.min_dense_score,
            },
        )
    similarity = max(similarities)
    detail = {
        "top_similarity": similarity,
        "min_dense_score": settings.min_dense_score,
        "signal": "best_dense_score",
        "candidates": float(len(chunks)),
    }
    if similarity < settings.min_dense_score:
        return Sufficiency(sufficient=False, reason="low_confidence", detail=detail)
    return Sufficiency(sufficient=True, reason="ok", detail=detail)
