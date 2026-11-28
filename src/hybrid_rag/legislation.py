"""Split legislation text into one passage per section / regulation.

Heuristic, tuned for plain text extracted from consolidated legislation (heading line, then `24.  text`).

How it works
* Candidate headers are lines starting with a number (optional letter suffix, e.g. `24A`) and a full stop.
* Real headers form an increasing chain (1, 2, 3, 3A, 4, ...). Among all candidates we pick the increasing chain
  that covers the most text (weighted longest-increasing-subsequence). This automatically ignores a table of
  contents (its entries are tiny), numbered list items inside a section, and offence tables.
* The short heading line printed just above a section number is attached to that section.
* Text from a line such as `FIRST SCHEDULE` onwards is not assigned to a section (schedules are excluded by design),
  and trailing "LEGISLATIVE HISTORY" / "COMPARATIVE TABLE" material is cut off.
Always spot-check the output for your own documents.
"""
from __future__ import annotations

import bisect
import re

from .data import split_text

_SECTION = re.compile(r"^[ \t]*(\d{1,4})([A-Z]{0,2})[ \t]*\.(?=\s|—|–|-|\()", re.MULTILINE)
_SCHEDULE = re.compile(r"^[ \t]*(?:[A-Z]+[ \t]+){0,2}SCHEDULES?\b.*$", re.MULTILINE)
_TAIL = re.compile(r"^[ \t]*(LEGISLATIVE HISTORY|COMPARATIVE TABLE)[ \t]*$", re.MULTILINE)
_SPAN_CAP = 5000  # cap per-section weight so one huge section cannot dominate the chain choice


def _looks_like_heading_line(line: str) -> bool:
    if not 4 <= len(line) <= 90 or line.isupper() or line.startswith("(") or _SECTION.match(line):
        return False
    return line[-1] not in ".;:,—–-" or line.endswith("etc.")


def _heading_start(text: str, pos: int) -> int:
    """If the line(s) just above `pos` look like a section heading, return the heading's start offset.

    Handles a heading separated from the number by up to two blank lines, and headings wrapped onto two lines.
    """
    lines = []  # (start_offset, stripped_text), nearest line first
    end = pos
    blanks = 0
    while len(lines) < 2 and end > 0:
        j = text.rfind("\n", 0, end - 1)
        line = text[j + 1 : end].strip()
        if line:
            lines.append((j + 1, line))
        else:
            blanks += 1
            if lines or blanks > 2:
                break
        end = j + 1
        if j < 0:
            break
    if not lines or not _looks_like_heading_line(lines[0][1]):
        return pos
    first_start, first = lines[0]
    if first[0].isupper():
        return first_start
    # wrapped heading: the nearest line is a lower-case continuation of the line above it
    if len(lines) == 2:
        upper = lines[1][1]
        if upper[0].isupper() and len(upper) <= 90 and not upper.isupper() and upper[-1] not in ".;:":
            return lines[1][0]
    return pos


def _trim_trailing_part_headings(body: str) -> str:
    """Drop `PART 4` / `GENERAL DUTIES OF ...` heading lines that sit at the end of a section's text
    (they belong to the next part, not to this section)."""
    lines = body.split("\n")
    while len(lines) > 1 and (not lines[-1].strip() or lines[-1].strip().isupper() or re.match(r"(?i)^\s*part\s+[0-9IVXLC]+\b", lines[-1])):
        lines.pop()
    return "\n".join(lines).strip()


def _best_chain(cands: list[tuple[int, tuple[int, str], str]], weights: list[int]) -> list[int]:
    """Indices of the increasing (by section key) chain with the largest total weight. O(n^2)."""
    n = len(cands)
    best = list(weights)
    prev = [-1] * n
    for i in range(n):
        for j in range(i):
            if cands[j][1] < cands[i][1] and best[j] + weights[i] > best[i]:
                best[i], prev[i] = best[j] + weights[i], j
    if not n:
        return []
    k = max(range(n), key=best.__getitem__)
    chain = []
    while k != -1:
        chain.append(k)
        k = prev[k]
    return chain[::-1]


def split_sections(text: str, max_chars: int = 2500, overlap: int = 150) -> list[tuple[str, str]]:
    """Return [(label, passage_text)]. Labels look like `24` or `24A`; very long sections are cut into
    `24-p1`, `24-p2`, .... Text before the first section is label `front`."""
    tails = [m for m in _TAIL.finditer(text) if m.start() > len(text) * 0.5]
    if tails:
        text = text[: tails[0].start()]

    cands = [(m.start(), (int(m.group(1)), m.group(2)), f"{int(m.group(1))}{m.group(2)}") for m in _SECTION.finditer(text)]
    if not cands:
        return [("front", text.strip())] if text.strip() else []

    sched_pos = [m.start() for m in _SCHEDULE.finditer(text)]
    weights = [
        min((cands[i + 1][0] if i + 1 < len(cands) else len(text)) - cands[i][0], _SPAN_CAP) for i in range(len(cands))
    ]
    chain = [cands[i] for i in _best_chain(cands, weights)]

    starts = [_heading_start(text, pos) for pos, _, _ in chain]
    result: list[tuple[str, str]] = []
    front = text[: starts[0]].strip()
    if front:
        result.append(("front", front))

    for i, (pos, _, label) in enumerate(chain):
        end = starts[i + 1] if i + 1 < len(chain) else len(text)
        k = bisect.bisect_right(sched_pos, pos)  # first schedule marker after this header
        if k < len(sched_pos):
            end = min(end, sched_pos[k])
        body = _trim_trailing_part_headings(text[starts[i] : end].strip())
        if not body:
            continue
        if len(body) <= max_chars:
            result.append((label, body))
        else:
            for j, piece in enumerate(split_text(body, max_chars, overlap), start=1):
                result.append((f"{label}-p{j}", piece))
    return result
