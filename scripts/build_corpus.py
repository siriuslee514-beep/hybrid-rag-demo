"""Split a folder of .txt documents into passages -> corpus.jsonl.

Modes:
  sections  one passage per legislation section (default; see src/hybrid_rag/legislation.py)
  chars     fixed-size character chunks on paragraph boundaries

Example:
    python scripts/build_corpus.py --input-dir data/raw --out data/corpus.jsonl --mode sections
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hybrid_rag.data import split_text  # noqa: E402
from hybrid_rag.legislation import split_sections  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", choices=["sections", "chars"], default="sections")
    ap.add_argument("--chunk-size", type=int, default=1000, help="characters (chars mode)")
    ap.add_argument("--max-chars", type=int, default=2500, help="split sections longer than this (sections mode)")
    ap.add_argument("--overlap", type=int, default=100, help="characters")
    ap.add_argument("--min-chars", type=int, default=50, help="drop passages shorter than this")
    args = ap.parse_args()

    n = 0
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as out:
        for path in sorted(Path(args.input_dir).glob("*.txt")):
            text = path.read_text(encoding="utf-8", errors="ignore")
            if args.mode == "sections":
                pieces = split_sections(text, args.max_chars, args.overlap)
            else:
                pieces = [(f"{i:04d}", c) for i, c in enumerate(split_text(text, args.chunk_size, args.overlap))]
            kept = 0
            for label, chunk in pieces:
                if label == "front" or len(chunk) < args.min_chars:  # front matter / arrangement is noise
                    continue
                out.write(json.dumps({"id": f"{path.stem}-{label}", "text": chunk}, ensure_ascii=False) + "\n")
                n += 1
                kept += 1
            print(f"{path.name}: {kept} passages")
    print(f"wrote {n} passages to {args.out}")


if __name__ == "__main__":
    main()
