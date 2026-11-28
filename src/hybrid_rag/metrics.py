"""Retrieval metrics. `ranked_ids` is the full ranking (best first); `gold` the relevant ids."""
from __future__ import annotations


def hit_at_k(ranked_ids: list[str], gold: set[str], k: int) -> float:
    """1 if any gold passage is in the top k."""
    return float(any(i in gold for i in ranked_ids[:k]))


def recall_at_k(ranked_ids: list[str], gold: set[str], k: int) -> float:
    """Fraction of gold passages found in the top k."""
    return len(gold.intersection(ranked_ids[:k])) / len(gold)


def reciprocal_rank(ranked_ids: list[str], gold: set[str]) -> float:
    for pos, i in enumerate(ranked_ids, start=1):
        if i in gold:
            return 1.0 / pos
    return 0.0
