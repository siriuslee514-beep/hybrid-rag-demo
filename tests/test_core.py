from pathlib import Path

import numpy as np
import pytest

from hybrid_rag.data import load_corpus, load_queries, split_text
from hybrid_rag.embedders import HashingEmbedder
from hybrid_rag.evaluate import ScoreCache, default_systems, evaluate_system
from hybrid_rag.fusion import minmax, ranks, rrf_fusion, weighted_fusion
from hybrid_rag.metrics import hit_at_k, recall_at_k, reciprocal_rank
from hybrid_rag.retrievers import BM25Retriever, DenseRetriever, tokenize

FIX = Path(__file__).parent / "fixtures"


def test_tokenize_keeps_standard_numbers():
    assert tokenize("ASTM-C33 and 1926.501(b)") == ["astm-c33", "and", "1926.501", "b"]


def test_minmax_constant_vector_is_zero():
    assert np.all(minmax(np.array([2.0, 2.0, 2.0])) == 0)


def test_ranks_and_rrf_prefer_consistently_good_items():
    a = np.array([0.9, 0.5, 0.1])
    b = np.array([0.8, 0.6, 0.2])
    assert list(ranks(a)) == [1, 2, 3]
    assert int(np.argmax(rrf_fusion(a, b))) == 0


def test_weighted_fusion_endpoints():
    s, d = np.array([1.0, 0.0, 0.5]), np.array([0.0, 1.0, 0.5])
    assert int(np.argmax(weighted_fusion(s, d, 1.0))) == 0
    assert int(np.argmax(weighted_fusion(s, d, 0.0))) == 1
    with pytest.raises(ValueError):
        weighted_fusion(s, d, 1.5)


def test_metrics():
    ranked = ["a", "b", "c", "d"]
    assert hit_at_k(ranked, {"c"}, 2) == 0.0 and hit_at_k(ranked, {"c"}, 3) == 1.0
    assert recall_at_k(ranked, {"a", "d"}, 2) == 0.5
    assert reciprocal_rank(ranked, {"b"}) == 0.5
    assert reciprocal_rank(ranked, {"z"}) == 0.0


def test_split_text_respects_size_and_validates():
    text = "\n\n".join(["word " * 30] * 10)
    chunks = split_text(text, chunk_size=400, overlap=50)
    assert all(len(c) <= 400 for c in chunks) and len(chunks) > 1
    with pytest.raises(ValueError):
        split_text("x", chunk_size=100, overlap=100)


def test_end_to_end_on_toy_data():
    passages = load_corpus(FIX / "toy_corpus.jsonl")
    queries = load_queries(FIX / "toy_queries.jsonl", {p.id for p in passages})
    cache = ScoreCache(BM25Retriever(passages), DenseRetriever(passages, HashingEmbedder()), queries)
    results = {n: evaluate_system(f, passages, queries, cache) for n, f in default_systems().items()}
    assert results["bm25"]["hit@3"] == 1.0
    assert all(0.0 <= m <= 1.0 for r in results.values() for m in r.values())


def test_load_queries_rejects_unknown_gold_id(tmp_path):
    q = tmp_path / "q.jsonl"
    q.write_text('{"qid": "q", "question": "x", "gold_ids": ["missing"]}\n', encoding="utf-8")
    with pytest.raises(ValueError):
        load_queries(q, {"p1"})
