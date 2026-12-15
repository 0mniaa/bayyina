"""Reciprocal Rank Fusion.

RRF combines rankings without needing comparable scores: each list contributes
1 / (k + rank). k=60 is the value from the original paper and the default here; it is
configuration so an evaluation run can change it.
"""

from __future__ import annotations


def reciprocal_rank_fusion(
    rankings: list[list[str]], *, k: int = 60
) -> list[tuple[str, float]]:
    """Fuse ordered id lists into one ranking.

    Args:
        rankings: ordered chunk ids, best first, one list per retriever.
        k: RRF constant; larger values flatten the contribution of top ranks.

    Returns:
        (chunk_id, fused_score) sorted by score descending, ties broken by first
        appearance so the result is deterministic.
    """
    if k < 1:
        raise ValueError("k must be at least 1")
    scores: dict[str, float] = {}
    first_seen: dict[str, int] = {}
    for ranking in rankings:
        for position, chunk_id in enumerate(ranking, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + position)
            first_seen.setdefault(chunk_id, len(first_seen))
    return sorted(scores.items(), key=lambda item: (-item[1], first_seen[item[0]]))
