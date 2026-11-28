"""Convert PDF / DOCX files in a folder to plain .txt (one per file).

Example:
    python -I scripts/extract_text.py --input-dir data/raw --out-dir data/txt

Treats the inputs as untrusted data: only text is read, nothing is executed.
Scanned PDFs without a text layer will come out empty (needs OCR; not handled here).
"""
import argparse
import re
from pathlib import Path


def pdf_text(path: Path) -> str:
    from pypdf import PdfReader

    return "\n".join((page.extract_text() or "") for page in PdfReader(str(path)).pages)


def docx_text(path: Path) -> str:
    from docx import Document

    from docx.oxml.ns import qn

    doc = Document(str(path))
    # iterate every paragraph in the XML tree (includes tables and content controls that
    # `doc.paragraphs` skips)
    parts = []
    for p in doc.element.body.iter(qn("w:p")):
        parts.append("".join(t.text or "" for t in p.iter(qn("w:t"))))
    return "\n".join(parts)


# Page furniture repeated on every page of consolidated legislation PDFs.
NOISE = re.compile(r"^(Informal Consolidation.*|S \d+/\d{4}\s*\d*|Regulation|Regulations|Section|Page \d+.*)$", re.MULTILINE)


def clean(text: str) -> str:
    text = text.replace("\r", "").replace(" ", " ")
    text = NOISE.sub("", text)
    text = re.sub(r"[ \t]+\n", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for path in sorted(Path(args.input_dir).iterdir()):
        suffix = path.suffix.lower()
        if suffix == ".pdf":
            text = pdf_text(path)
        elif suffix == ".docx":
            text = docx_text(path)
        else:
            continue
        text = clean(text)
        # short, filesystem-safe stem used later as the passage-id prefix
        stem = re.sub(r"[^A-Za-z0-9]+", "-", path.stem).strip("-")[:60]
        (out_dir / f"{stem}.txt").write_text(text, encoding="utf-8")
        print(f"{path.name} -> {stem}.txt ({len(text)} chars)")


if __name__ == "__main__":
    main()
