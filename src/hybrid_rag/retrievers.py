"""Sparse (BM25) and dense retrievers. Both expose `scores(query) -> np.ndarray` over ALL passages,
so fusion methods can use full score vectors rather than only a top-k candidate list."""
from __future__ import annotations

import re

import numpy as np
from rank_bm25 import BM25Okapi

from .data import Passage

# Keeps standard / section numbers such as "1926.501", "astm-c33", "3-03" as single tokens.
_TOKEN = re.compile(r"[a-z0-9]+(?:[.\-/][a-z0-9]+)*")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class BM25Retriever:
    name = "bm25"

    def __init__(self, passages: list[Passage]):
        self.bm25 = BM25Okapi([tokenize(p.text) for p in passages])

    def scores(self, query: str) -> np.ndarray:
        return np.asarray(self.bm25.get_scores(tokenize(query)), dtype=np.float64)


class DenseRetriever:
    name = "dense"

    def __init__(self, passages: list[Passage], embedder):
        self.embedder = embedder
        self.matrix = embedder.encode([p.text for p in passages])  # (n, d), L2-normalised

    def scores(self, query: str) -> np.ndarray:
        encode_q = getattr(self.embedder, "encode_query", self.embedder.encode)
        q = encode_q([query])[0]
        return (self.matrix @ q).astype(np.float64)  # cosine similarity against every passage
