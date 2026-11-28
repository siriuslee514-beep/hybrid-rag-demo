"""Compare a base and a fine-tuned embedder on the held-out TEST queries (passage-level split).

Two retrieval pools: `full` (all corpus passages, includes passages seen in training as distractors) and
`heldout` (only the test split's gold passages). Reports MRR/hit@1 for dense and hybrid(alpha) systems, plus
paired-bootstrap 95% CIs for the fine-tuned minus base MRR difference.

Example:
    python scripts/eval_finetune.py --corpus data/corpus.jsonl --split-dir data/split --ft models/qwen3-emb-wsh --out results/finetune.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hybrid_rag.data import Query, load_corpus  # noqa: E402
from hybrid_rag.embedders import get_embedder  # noqa: E402
from hybrid_rag.fusion import weighted_fusion  # noqa: E402
from hybrid_rag.retrievers import BM25Retriever, DenseRetriever  # noqa: E402


def rr_and_hit1(scores, ids, gold):
    ranked = ids[np.argsort(-scores, kind="stable")]
    pos = next(k for k, i in enumerate(ranked, 1) if i in gold)
    return 1.0 / pos, float(pos == 1)


def run(passages, queries, embedder, alpha):
    ids = np.array([p.id for p in passages])
    bm25, dense = BM25Retriever(passages), DenseRetriever(passages, embedder)
    out = {"bm25": [], "dense": [], f"hybrid(a={alpha})": []}
    for q in queries:
        s, d = bm25.scores(q.question), dense.scores(q.question)
        for name, sc in zip(out, (s, d, weighted_fusion(s, d, alpha))):
            out[name].append(rr_and_hit1(sc, ids, set(q.gold_ids)))
    return {k: np.array(v) for k, v in out.items()}  # (n, 2): rr, hit1


def ci_diff(a, b, n=5000, seed=0):
    rng = np.random.default_rng(seed)
    d = a - b
    idx = rng.integers(0, len(d), (n, len(d)))
    m = d[idx].mean(axis=1)
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--split-dir", required=True)
    ap.add_argument("--base", default="Qwen/Qwen3-Embedding-0.6B")
    ap.add_argument("--ft", required=True)
    ap.add_argument("--alpha", type=float, default=0.4)
    ap.add_argument("--low-overlap", type=float, default=0.5)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    corpus = load_corpus(args.corpus)
    rows = [json.loads(l) for l in open(Path(args.split_dir) / "queries_test.jsonl", encoding="utf-8")]
    qs = [Query(r["qid"], r["question"], r["gold_ids"]) for r in rows]
    low = np.array([r["overlap"] < args.low_overlap for r in rows])
    gold_pool = {g for r in rows for g in r["gold_ids"]}
    pools = {"full": corpus, "heldout": [p for p in corpus if p.id in gold_pool]}
    print(f"test queries {len(qs)} (low-overlap {low.sum()}), pools: " + ", ".join(f"{k}={len(v)}" for k, v in pools.items()))

    res = {}
    for tag, path in (("base", args.base), ("ft", args.ft)):
        emb = get_embedder("qwen", path)
        for pool, ps in pools.items():
            res[(tag, pool)] = run(ps, qs, emb, args.alpha)
        del emb

    summary = {}
    for pool in pools:
        print(f"\n== pool: {pool} ==")
        print(f"{'system':18}{'subset':>13}{'MRR base':>10}{'MRR ft':>9}{'delta [95% CI]':>26}{'hit@1 base':>12}{'hit@1 ft':>10}")
        for sysname in res[("base", pool)]:
            for sub, mask in (("all", np.ones(len(qs), bool)), ("low-overlap", low)):
                b, f = res[("base", pool)][sysname][mask], res[("ft", pool)][sysname][mask]
                dm, lo, hi = ci_diff(f[:, 0], b[:, 0])
                print(f"{sysname:18}{sub:>13}{b[:,0].mean():10.3f}{f[:,0].mean():9.3f}   {dm:+.3f} [{lo:+.3f},{hi:+.3f}]{b[:,1].mean():12.3f}{f[:,1].mean():10.3f}")
                summary[f"{pool}|{sysname}|{sub}"] = dict(n=int(mask.sum()), mrr_base=b[:, 0].mean(), mrr_ft=f[:, 0].mean(),
                    delta=dm, ci95=[lo, hi], hit1_base=b[:, 1].mean(), hit1_ft=f[:, 1].mean())
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(summary, indent=1, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
