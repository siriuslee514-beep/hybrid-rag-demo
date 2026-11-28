"""Smoke test: load a local embedding model on GPU, embed the corpus, and show top hits for a few questions.

Example (Windows, keep the model cache off the C drive):
    set HF_HOME=D:\\ClaudeCache\\hf
    python scripts/smoke_qwen.py --corpus data/corpus.jsonl
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch  # noqa: E402

from hybrid_rag.data import load_corpus  # noqa: E402
from hybrid_rag.embedders import get_embedder  # noqa: E402
from hybrid_rag.retrievers import BM25Retriever, DenseRetriever  # noqa: E402

QUESTIONS = [
    "What must be done before a scaffold is used?",
    "Who is responsible for ensuring workers are trained before working at height?",
    "When can the Commissioner issue a stop-work order?",
    "What are the requirements for protecting persons from falling objects at a worksite?",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--embedder", default="qwen")
    ap.add_argument("--model", default=None)
    args = ap.parse_args()

    passages = load_corpus(args.corpus)
    print(f"cuda={torch.cuda.is_available()}  passages={len(passages)}")

    t = time.time()
    emb = get_embedder(args.embedder, args.model)
    print(f"model loaded in {time.time() - t:.1f}s; on device: {getattr(getattr(emb, 'model', None), 'device', 'n/a')}")

    t = time.time()
    dense = DenseRetriever(passages, emb)
    print(f"embedded corpus in {time.time() - t:.1f}s, matrix {dense.matrix.shape}")
    if torch.cuda.is_available():
        print(f"peak GPU memory: {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB")

    bm25 = BM25Retriever(passages)
    for q in QUESTIONS:
        print(f"\nQ: {q}")
        for name, r in (("bm25 ", bm25), ("dense", dense)):
            s = r.scores(q)
            top = s.argsort()[::-1][:3]
            print(f"  {name}: " + " | ".join(passages[i].id.replace("Workplace-Safety-and-Health-", "")[:38] for i in top))


if __name__ == "__main__":
    main()
