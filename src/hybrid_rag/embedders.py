"""Text embedders. All return L2-normalised float32 matrices, so dot product == cosine.

Each embedder has `encode(texts)` for documents; an optional `encode_query(texts)` applies a
query-side prompt (Qwen3-Embedding is trained with an instruction on queries).
"""
from __future__ import annotations

import hashlib
import os
import re

import numpy as np

DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"  # use dashscope-intl... outside mainland China


def _normalize(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    return (m / np.maximum(norms, 1e-12)).astype(np.float32)


class HashingEmbedder:
    """Offline, dependency-free baseline: hashed character n-grams.

    Not semantic; exists so tests and smoke runs need no model download.
    """

    def __init__(self, dim: int = 512, ngram: int = 3):
        self.dim, self.ngram = dim, ngram

    def encode(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            t = re.sub(r"\s+", " ", t.lower())
            for j in range(max(1, len(t) - self.ngram + 1)):
                gram = t[j : j + self.ngram]
                h = int(hashlib.md5(gram.encode()).hexdigest(), 16)
                out[i, h % self.dim] += 1.0 if (h >> 64) & 1 else -1.0
        return _normalize(out)


class SentenceTransformerEmbedder:
    """Local sentence-transformers model (lazy import). Works for all-mpnet-base-v2 and Qwen3-Embedding.

    If the model ships a "query" prompt (Qwen3-Embedding does), it is applied by `encode_query`.
    """

    def __init__(self, model_name: str = "sentence-transformers/all-mpnet-base-v2", batch_size: int = 32):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)
        self.batch_size = batch_size
        self.has_query_prompt = "query" in (getattr(self.model, "prompts", None) or {})

    def _encode(self, texts, **kw) -> np.ndarray:
        emb = self.model.encode(
            texts, batch_size=self.batch_size, convert_to_numpy=True, show_progress_bar=False, **kw
        )
        return _normalize(emb)

    def encode(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts)

    def encode_query(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts, prompt_name="query") if self.has_query_prompt else self._encode(texts)


class DashScopeEmbedder:
    """Qwen embeddings through Alibaba Cloud's OpenAI-compatible endpoint (needs DASHSCOPE_API_KEY).

    NOTE: not exercised by the offline tests; check the current model name and per-request batch
    limit in the DashScope docs.
    """

    def __init__(self, model: str = "text-embedding-v3", batch_size: int = 10, base_url: str | None = None):
        from openai import OpenAI

        key = os.environ.get("DASHSCOPE_API_KEY")
        if not key:
            raise RuntimeError("set the DASHSCOPE_API_KEY environment variable")
        self.client = OpenAI(api_key=key, base_url=base_url or os.environ.get("DASHSCOPE_BASE_URL", DEFAULT_BASE_URL))
        self.model, self.batch_size = model, batch_size

    def encode(self, texts: list[str]) -> np.ndarray:
        vecs: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            resp = self.client.embeddings.create(model=self.model, input=texts[i : i + self.batch_size])
            vecs.extend(d.embedding for d in resp.data)
        return _normalize(np.asarray(vecs, dtype=np.float32))


def get_embedder(name: str, model_name: str | None = None):
    if name == "hashing":
        return HashingEmbedder()
    if name == "st":
        return SentenceTransformerEmbedder(model_name) if model_name else SentenceTransformerEmbedder()
    if name == "qwen":  # local Qwen3-Embedding
        return SentenceTransformerEmbedder(model_name or "Qwen/Qwen3-Embedding-0.6B")
    if name == "dashscope":
        return DashScopeEmbedder(model_name) if model_name else DashScopeEmbedder()
    raise ValueError(f"unknown embedder: {name}")
