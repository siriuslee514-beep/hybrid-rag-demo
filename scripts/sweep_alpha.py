"""Sweep the BM25 weight alpha from 0 to 1 and report MRR / hit@k; optionally plot.

Example:
    python scripts/sweep_alpha.py --corpus data/corpus.jsonl --queries data/queries.jsonl --plot results/alpha.png
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hybrid_rag.data import load_corpus, load_queries  # noqa: E402
from hybrid_rag.embedders import get_embedder  # noqa: E402
from hybrid_rag.evaluate import ScoreCache, evaluate_system  # noqa: E402
from hybrid_rag.fusion import weighted_fusion  # noqa: E402
from hybrid_rag.retrievers import BM25Retriever, DenseRetriever  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--queries", required=True)
    ap.add_argument("--embedder", choices=["hashing", "st", "qwen", "dashscope"], default="st")
    ap.add_argument("--model", default=None)
    ap.add_argument("--steps", type=int, default=11)
    ap.add_argument("--csv", default="results/alpha_sweep.csv")
    ap.add_argument("--plot", default=None)
    args = ap.parse_args()

    passages = load_corpus(args.corpus)
    queries = load_queries(args.queries, {p.id for p in passages})
    cache = ScoreCache(
        BM25Retriever(passages),
        DenseRetriever(passages, get_embedder(args.embedder, args.model)),
        queries,
    )

    rows = []
    for a in np.linspace(0, 1, args.steps):
        m = evaluate_system(lambda s, d, a=a: weighted_fusion(s, d, float(a)), passages, queries, cache)
        rows.append({"alpha": round(float(a), 3), **m})
        print(f"alpha={a:.2f}  mrr={m['mrr']:.3f}  hit@1={m['hit@1']:.3f}  hit@3={m['hit@3']:.3f}")

    Path(args.csv).parent.mkdir(parents=True, exist_ok=True)
    with open(args.csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    if args.plot:
        import matplotlib.pyplot as plt

        plt.plot([r["alpha"] for r in rows], [r["mrr"] for r in rows], marker="o", label="MRR")
        plt.plot([r["alpha"] for r in rows], [r["hit@3"] for r in rows], marker="s", label="hit@3")
        plt.xlabel("alpha (weight on BM25; 0 = dense only, 1 = BM25 only)")
        plt.ylabel("score")
        plt.legend()
        plt.grid(alpha=0.3)
        Path(args.plot).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(args.plot, dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    main()
