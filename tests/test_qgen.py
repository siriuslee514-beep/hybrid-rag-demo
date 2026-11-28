import numpy as np

from hybrid_rag.data import Passage
from hybrid_rag.qgen import build_messages, lexical_overlap, parse_questions
from hybrid_rag.retrievers import DenseRetriever


def test_parse_plain_json_array():
    assert parse_questions('["When is shoring required?", "Which standard applies to aggregate?"]') == [
        "When is shoring required?",
        "Which standard applies to aggregate?",
    ]


def test_parse_code_fence_and_prose_and_duplicates():
    raw = 'Sure!\n```json\n["How deep can a trench be?", "how deep can a trench be?", 42, "ok"]\n```'
    assert parse_questions(raw) == ["How deep can a trench be?"]


def test_parse_garbage_returns_empty():
    assert parse_questions("no json here") == []
    assert parse_questions("[not valid json]") == []


def test_overlap_range():
    assert lexical_overlap("trench depth", "trench depth is limited") == 1.0
    assert lexical_overlap("alpha beta", "gamma delta") == 0.0
    assert lexical_overlap("", "x") == 0.0


def test_prompt_contains_passage_and_count():
    msgs = build_messages("PASSAGE-TEXT", 3)
    assert "PASSAGE-TEXT" in msgs[1]["content"] and "3 questions" in msgs[1]["content"]


def test_dense_retriever_uses_query_encoder_when_available():
    calls = {"q": 0, "d": 0}

    class Fake:
        def encode(self, texts):
            calls["d"] += 1
            return np.tile(np.array([[1.0, 0.0]], dtype=np.float32), (len(texts), 1))

        def encode_query(self, texts):
            calls["q"] += 1
            return np.tile(np.array([[1.0, 0.0]], dtype=np.float32), (len(texts), 1))

    r = DenseRetriever([Passage("a", "x"), Passage("b", "y")], Fake())
    r.scores("q")
    assert calls == {"d": 1, "q": 1}
