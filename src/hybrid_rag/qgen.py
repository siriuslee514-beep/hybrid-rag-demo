"""Helpers for LLM-based question generation (prompting, parsing, lexical-overlap diagnostics)."""
from __future__ import annotations

import json
import re

from .retrievers import tokenize

SYSTEM_PROMPT = "You write evaluation questions for a document-retrieval benchmark."

USER_TEMPLATE = """Below is one passage from a construction regulation or specification.
{source_line}
Write {n} questions that a site engineer might ask and that THIS passage answers.
Rules:
- Each question must be self-contained: never say "the passage", "this section" or "the text".
- Never write "this Act" or "these Regulations" on their own; name the instrument in the question when it is
  needed to identify the topic (e.g. "under the Scaffolds Regulations ...").
- Prefer paraphrasing over copying long phrases from the passage.
- Mix types: who / what / when / how / which standard or reference / numeric limit.
- Do not ask something that any other passage on the same topic would answer equally well.

Return ONLY a JSON array of strings, with no explanation.

Passage:
\"\"\"{passage}\"\"\"
"""


def build_messages(passage: str, n: int, source: str | None = None) -> list[dict]:
    source_line = f"Source document: {source}\n" if source else ""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_TEMPLATE.format(n=n, passage=passage, source_line=source_line)},
    ]


def parse_questions(raw: str) -> list[str]:
    """Extract a list of question strings from a model reply (tolerates code fences / extra prose)."""
    raw = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.MULTILINE).strip()
    start, end = raw.find("["), raw.rfind("]")
    if start == -1 or end <= start:
        return []
    try:
        data = json.loads(raw[start : end + 1])
    except json.JSONDecodeError:
        return []
    out, seen = [], set()
    for q in data:
        if isinstance(q, str):
            q = q.strip()
            if len(q) > 8 and q.lower() not in seen:
                seen.add(q.lower())
                out.append(q)
    return out


def lexical_overlap(question: str, passage: str) -> float:
    """Fraction of question tokens that also occur in the passage (1.0 = fully copied wording).

    LLM-written questions tend to reuse the passage's words, which favours BM25; keep this number
    so you can report results on a low-overlap ("hard") subset too.
    """
    q = set(tokenize(question))
    if not q:
        return 0.0
    return len(q & set(tokenize(passage))) / len(q)
