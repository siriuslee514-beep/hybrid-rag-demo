"""Compare BM25 / dense / weighted hybrid / RRF on a corpus + query set.

Example:
    python scripts/run_eval.py --corpus data/corpus.jsonl --queries data/queries.jsonl --embedder st
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hybrid_rag.data import load_corpus, load_queries  # noqa: E402
from hybrid_rag.embedders import get_embedder  # noqa: E402
from hybrid_rag.evaluate import ScoreCache, default_systems, evaluate_system, format_table  # noqa: E402
from hybrid_rag.retrievers import BM25Retriever, DenseRetriever  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--queries", required=True)
    ap.add_argument("--embedder", choices=["hashing", "st", "qwen", "dashscope"], default="st")
    ap.add_argument("--model", default=None, help="sentence-transformers model name")
    ap.add_argument("--alpha", type=float, default=0.4, help="weight on BM25 in weighted fusion")
    ap.add_argument("--rrf-k", type=int, default=60)
    ap.add_argument("--out", default=None, help="optional path to save results as JSON")
    args = ap.parse_args()

    passages = load_corpus(args.corpus)
    queries = load_queries(args.queries, {p.id for p in passages})
    print(f"{len(passages)} passages, {len(queries)} queries")

    bm25 = BM25Retriever(passages)
    dense = DenseRetriever(passages, get_embedder(args.embedder, args.model))
    cache = ScoreCache(bm25, dense, queries)

    results = {
        name: evaluate_system(fn, passages, queries, cache)
        for name, fn in default_systems(args.alpha, args.rrf_k).items()
    }
    print(format_table(results))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
