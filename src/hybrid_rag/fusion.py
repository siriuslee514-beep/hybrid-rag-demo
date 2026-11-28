"""Score fusion. Convention: `alpha` is the weight on the SPARSE (BM25) score,
so alpha=1 -> pure BM25 and alpha=0 -> pure dense."""
from __future__ import annotations

import numpy as np


def minmax(x: np.ndarray) -> np.ndarray:
    lo, hi = x.min(), x.max()
    if hi - lo < 1e-12:
        return np.zeros_like(x)
    return (x - lo) / (hi - lo)


def weighted_fusion(sparse: np.ndarray, dense: np.ndarray, alpha: float) -> np.ndarray:
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be in [0, 1]")
    return alpha * minmax(sparse) + (1.0 - alpha) * minmax(dense)


def ranks(scores: np.ndarray) -> np.ndarray:
    """1-based rank of every passage (1 = best). Ties broken by index (stable)."""
    order = np.argsort(-scores, kind="stable")
    r = np.empty(len(scores), dtype=np.int64)
    r[order] = np.arange(1, len(scores) + 1)
    return r


def rrf_fusion(sparse: np.ndarray, dense: np.ndarray, k: int = 60) -> np.ndarray:
    """Reciprocal Rank Fusion: sum of 1 / (k + rank) over the two rankings."""
    return 1.0 / (k + ranks(sparse)) + 1.0 / (k + ranks(dense))


def top_k(scores: np.ndarray, k: int) -> np.ndarray:
    return np.argsort(-scores, kind="stable")[:k]
