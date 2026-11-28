"""Data loading and passage splitting."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class Passage:
    id: str
    text: str


@dataclass(frozen=True)
class Query:
    qid: str
    question: str
    gold_ids: tuple[str, ...]


def _read_jsonl(path: str | Path) -> Iterable[dict]:
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def load_corpus(path: str | Path) -> list[Passage]:
    passages = [Passage(r["id"], r["text"]) for r in _read_jsonl(path)]
    ids = [p.id for p in passages]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate passage ids in corpus")
    return passages


def load_queries(path: str | Path, corpus_ids: set[str] | None = None) -> list[Query]:
    queries = [Query(r["qid"], r["question"], tuple(r["gold_ids"])) for r in _read_jsonl(path)]
    if corpus_ids is not None:
        missing = {g for q in queries for g in q.gold_ids} - corpus_ids
        if missing:
            raise ValueError(f"gold ids not found in corpus: {sorted(missing)[:5]}")
    return queries


def split_text(text: str, chunk_size: int = 1000, overlap: int = 100) -> list[str]:
    """Split on paragraph boundaries, packing paragraphs up to `chunk_size` characters.

    Paragraphs longer than `chunk_size` are cut with a character `overlap`.
    Note: sizes are in characters, not tokens.
    """
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")
    chunks: list[str] = []
    buf = ""
    for para in (p.strip() for p in text.split("\n\n")):
        if not para:
            continue
        if len(para) > chunk_size:
            if buf:
                chunks.append(buf)
                buf = ""
            step = chunk_size - overlap
            for i in range(0, len(para), step):
                chunks.append(para[i : i + chunk_size])
                if i + chunk_size >= len(para):
                    break
            continue
        if buf and len(buf) + 2 + len(para) > chunk_size:
            chunks.append(buf)
            buf = para
        else:
            buf = f"{buf}\n\n{para}" if buf else para
    if buf:
        chunks.append(buf)
    return chunks
