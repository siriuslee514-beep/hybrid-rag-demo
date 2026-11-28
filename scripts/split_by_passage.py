"""Split the query set by GOLD PASSAGE so no passage seen in training is a test target.

All questions about one passage go to the same split. Passages without a kept question are not assigned
(they remain in the corpus as distractors).

Example:
    python scripts/split_by_passage.py --queries data/queries.jsonl --outdir data/split --seed 0
"""
import argparse
import json
import random
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--train", type=float, default=0.6)
    ap.add_argument("--dev", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.queries, encoding="utf-8") if l.strip()]
    pids = sorted({g for r in rows for g in r["gold_ids"]})
    random.Random(args.seed).shuffle(pids)
    n_tr, n_dev = round(len(pids) * args.train), round(len(pids) * args.dev)
    part = {"train": set(pids[:n_tr]), "dev": set(pids[n_tr : n_tr + n_dev]), "test": set(pids[n_tr + n_dev :])}

    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    for name, ps in part.items():
        sel = [r for r in rows if r["gold_ids"][0] in ps]
        assert all(set(r["gold_ids"]) <= ps for r in sel)
        with open(out / f"queries_{name}.jsonl", "w", encoding="utf-8") as f:
            for r in sel:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{name}: {len(ps)} passages, {len(sel)} queries")
    (out / "split.json").write_text(
        json.dumps({k: sorted(v) for k, v in part.items()}, indent=1), encoding="utf-8"
    )
    assert not (part["train"] & part["test"]) and not (part["train"] & part["dev"]) and not (part["dev"] & part["test"])


if __name__ == "__main__":
    main()
