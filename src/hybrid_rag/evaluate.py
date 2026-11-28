"""Run several retrieval systems over a query set and aggregate metrics."""
from __future__ import annotations

from typing import Callable

import numpy as np

from .data import Passage, Query
from .fusion import rrf_fusion, weighted_fusion
from .metrics import hit_at_k, recall_at_k, reciprocal_rank

KS = (1, 3, 5)


class ScoreCache:
    """Computes sparse/dense score vectors once per query so sweeps stay cheap."""

    def __init__(self, bm25, dense, queries: list[Query]):
        self.sparse = {q.qid: bm25.scores(q.question) for q in queries}
        self.dense = {q.qid: dense.scores(q.question) for q in queries}


def evaluate_system(
    system: Callable[[np.ndarray, np.ndarray], np.ndarray],
    passages: list[Passage],
    queries: list[Query],
    cache: ScoreCache,
    ks: tuple[int, ...] = KS,
) -> dict[str, float]:
    ids = np.array([p.id for p in passages])
    rows: dict[str, list[float]] = {f"hit@{k}": [] for k in ks}
    rows.update({f"recall@{k}": [] for k in ks})
    rows["mrr"] = []
    for q in queries:
        scores = system(cache.sparse[q.qid], cache.dense[q.qid])
        ranked = list(ids[np.argsort(-scores, kind="stable")])
        gold = set(q.gold_ids)
        for k in ks:
            rows[f"hit@{k}"].append(hit_at_k(ranked, gold, k))
            rows[f"recall@{k}"].append(recall_at_k(ranked, gold, k))
        rows["mrr"].append(reciprocal_rank(ranked, gold))
    return {m: float(np.mean(v)) for m, v in rows.items()}


def default_systems(alpha: float = 0.4, rrf_k: int = 60) -> dict[str, Callable]:
    return {
        "bm25": lambda s, d: s,
        "dense": lambda s, d: d,
        f"hybrid(alpha={alpha})": lambda s, d: weighted_fusion(s, d, alpha),
        f"rrf(k={rrf_k})": lambda s, d: rrf_fusion(s, d, rrf_k),
    }


def format_table(results: dict[str, dict[str, float]]) -> str:
    metrics = list(next(iter(results.values())).keys())
    width = max(len(n) for n in results) + 2
    lines = ["system".ljust(width) + "".join(m.rjust(10) for m in metrics)]
    for name, r in results.items():
        lines.append(name.ljust(width) + "".join(f"{r[m]:10.3f}" for m in metrics))
    return "\n".join(lines)
