"""Draw a random sample of rows from the full review sheet, so you only have to check ~100 questions.

Example:
    python scripts/sample_review.py --review data/review.csv --out data/review_sample.csv --n 100 --seed 0

Fill the `keep(1/0)` column of the sample, then run apply_review.py on it.
"""
import argparse
import csv
import random


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--review", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--markdown", default=None, help="also write a readable .md version for reviewing")
    args = ap.parse_args()

    with open(args.review, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        fields, rows = reader.fieldnames, list(reader)
    sample = random.Random(args.seed).sample(rows, min(args.n, len(rows)))
    sample.sort(key=lambda r: r["qid"])
    with open(args.out, "w", newline="", encoding="utf-8-sig") as g:
        w = csv.DictWriter(g, fieldnames=fields)
        w.writeheader()
        w.writerows(sample)
    print(f"wrote {len(sample)} of {len(rows)} rows to {args.out}")

    if args.markdown:
        parts = ["# Review sheet (read here, record your 1/0 verdicts in the CSV)\n"]
        for i, r in enumerate(sample, start=1):
            parts.append(
                f"## {i}. {r['qid']}  (overlap {r['overlap']})\n\n"
                f"**Question:** {r['question']}\n\n"
                f"**Source passage `{r['passage_id']}`:**\n\n> " + r["passage"].replace("\n", "\n> ") + "\n"
            )
        with open(args.markdown, "w", encoding="utf-8") as m:
            m.write("\n".join(parts))
        print(f"readable version: {args.markdown}")


if __name__ == "__main__":
    main()
