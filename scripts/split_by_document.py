"""Leave-document-out split: whole legal instruments are held out (stricter than a passage split, because
neighbouring/overlapping sections of the same instrument cannot leak into training).

Example:
    python scripts/split_by_document.py --queries data/queries.jsonl --outdir data/split_doc \
        --test Operation-of-Cranes Work-at-Heights --dev Design-for-Safety
Document names are matched as substrings of the passage id.
"""
import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--test", nargs="+", required=True)
    ap.add_argument("--dev", nargs="+", required=True)
    args = ap.parse_args()
    rows = [json.loads(l) for l in open(args.queries, encoding="utf-8") if l.strip()]

    def which(r):
        gid = r["gold_ids"][0]
        if any(k in gid for k in args.test):
            return "test"
        return "dev" if any(k in gid for k in args.dev) else "train"

    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    for name in ("train", "dev", "test"):
        sel = [r for r in rows if which(r) == name]
        with open(out / f"queries_{name}.jsonl", "w", encoding="utf-8") as f:
            for r in sel:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{name}: {len(sel)} queries")


if __name__ == "__main__":
    main()
