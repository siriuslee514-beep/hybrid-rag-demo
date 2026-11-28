"""Generate retrieval questions for each passage with a Qwen chat model (DashScope, OpenAI-compatible).

Setup:
    set DASHSCOPE_API_KEY=...           (never commit the key)
    set DASHSCOPE_BASE_URL=https://dashscope-intl.aliyuncs.com/compatible-mode/v1   (optional, non-China region)

Example:
    python scripts/gen_questions.py --corpus data/corpus.jsonl --out data/queries_raw.jsonl --n 2 --limit 20

The script is resumable: passages already present in --out are skipped.
Send only passages whose licence lets you send them to a third-party API.
"""
import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hybrid_rag.data import load_corpus  # noqa: E402
from hybrid_rag.embedders import DEFAULT_BASE_URL  # noqa: E402
from hybrid_rag.qgen import build_messages, lexical_overlap, parse_questions  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--out", required=True, help="JSONL: qid, question, gold_ids, source, overlap")
    ap.add_argument("--review-csv", default=None, help="also write a CSV for manual review")
    ap.add_argument("--model", default="qwen-plus")
    ap.add_argument("--n", type=int, default=2, help="questions per passage")
    ap.add_argument("--limit", type=int, default=None, help="only process the first N passages")
    ap.add_argument("--sample", type=int, default=None, help="process a random sample of N passages instead")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-passage-chars", type=int, default=200, help="skip passages shorter than this")
    ap.add_argument("--titles", default=None, help="JSON {id_prefix: document title} to tell the model the source")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--sleep", type=float, default=0.2, help="seconds between calls")
    args = ap.parse_args()

    from openai import OpenAI

    key = os.environ.get("DASHSCOPE_API_KEY")
    if not key:
        sys.exit("set the DASHSCOPE_API_KEY environment variable")
    client = OpenAI(api_key=key, base_url=os.environ.get("DASHSCOPE_BASE_URL", DEFAULT_BASE_URL))

    import random
    import re

    titles = json.loads(Path(args.titles).read_text(encoding="utf-8")) if args.titles else {}

    def source_of(pid: str) -> str | None:
        return titles.get(re.sub(r"-(\d+[A-Z]*)(-p\d+)?$", "", pid))

    passages = [p for p in load_corpus(args.corpus) if len(p.text) >= args.min_passage_chars]
    if args.sample:
        passages = random.Random(args.seed).sample(passages, min(args.sample, len(passages)))
    else:
        passages = passages[: args.limit]
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    done: set[str] = set()
    if out_path.exists():
        with open(out_path, encoding="utf-8") as f:
            done = {json.loads(l)["gold_ids"][0] for l in f if l.strip()}

    counter = len(done) * args.n
    with open(out_path, "a", encoding="utf-8") as out:
        for p in passages:
            if p.id in done:
                continue
            questions: list[str] = []
            for attempt in range(args.retries):
                try:
                    resp = client.chat.completions.create(
                        model=args.model,
                        messages=build_messages(p.text, args.n, source_of(p.id)),
                        temperature=args.temperature,
                    )
                    questions = parse_questions(resp.choices[0].message.content or "")
                    if questions:
                        break
                except Exception as e:  # network / rate limit
                    print(f"[{p.id}] attempt {attempt + 1} failed: {e}", file=sys.stderr)
                    time.sleep(2 ** attempt)
            if not questions:
                print(f"[{p.id}] no questions produced, skipped", file=sys.stderr)
                continue
            for q in questions[: args.n]:
                counter += 1
                rec = {
                    "qid": f"gen{counter:05d}",
                    "question": q,
                    "gold_ids": [p.id],
                    "source": f"llm:{args.model}",
                    "overlap": round(lexical_overlap(q, p.text), 3),
                }
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.flush()
            time.sleep(args.sleep)

    if args.review_csv:
        text = {p.id: p.text for p in load_corpus(args.corpus)}
        with open(out_path, encoding="utf-8") as f, open(args.review_csv, "w", newline="", encoding="utf-8-sig") as g:
            w = csv.writer(g)
            w.writerow(["qid", "keep(1/0)", "question", "overlap", "passage_id", "passage"])
            for line in f:
                r = json.loads(line)
                w.writerow([r["qid"], "", r["question"], r["overlap"], r["gold_ids"][0], text[r["gold_ids"][0]]])
        print(f"review sheet: {args.review_csv} (fill keep=1/0, then run scripts/apply_review.py)")


if __name__ == "__main__":
    main()
