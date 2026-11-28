"""Filter generated questions using the review sheet and report the pass rate.

Two ways to use it:

1. Strict (default): keep only rows you marked keep=1. Rows with an empty keep cell are dropped.
       python scripts/apply_review.py --raw data/queries_raw.jsonl --review data/review_sample.csv --out data/queries.jsonl

2. Estimate-then-trust: review a random sample, then keep EVERY unreviewed question except those you
   marked keep=0. The pass rate measured on the sample estimates the quality of the unreviewed rest;
   report it in your README.
       python scripts/apply_review.py --raw data/queries_raw.jsonl --review data/review_sample.csv --out data/queries.jsonl --include-unreviewed
"""
import argparse
import csv
import json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--review", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--include-unreviewed", action="store_true", help="keep questions that have no verdict")
    args = ap.parse_args()

    with open(args.review, newline="", encoding="utf-8-sig") as f:
        verdict = {r["qid"]: r["keep(1/0)"].strip() for r in csv.DictReader(f)}

    reviewed = kept_reviewed = written = unreviewed = 0
    with open(args.raw, encoding="utf-8") as f, open(args.out, "w", encoding="utf-8") as out:
        for line in f:
            r = json.loads(line)
            v = verdict.get(r["qid"], "")
            if v in {"0", "1"}:
                reviewed += 1
                if v == "1":
                    kept_reviewed += 1
                    out.write(json.dumps({**r, "reviewed": True}, ensure_ascii=False) + "\n")
                    written += 1
            else:
                unreviewed += 1
                if args.include_unreviewed:
                    out.write(json.dumps({**r, "reviewed": False}, ensure_ascii=False) + "\n")
                    written += 1
    rate = kept_reviewed / reviewed if reviewed else 0.0
    print(f"reviewed {reviewed}, kept {kept_reviewed}, pass rate on reviewed rows {rate:.1%}")
    print(f"unreviewed {unreviewed} ({'included' if args.include_unreviewed else 'dropped'}); wrote {written} -> {args.out}")


if __name__ == "__main__":
    main()
