#!/usr/bin/env python3
"""
Prepare the ScratchLM v0.2 combined English corpus.

Reads the two existing corpus files and writes a NEW combined file plus a
quality report. It never modifies either source corpus or starts training.

Expected inputs in the project root:
  scratchlm_public_domain_corpus.txt
  scratchlm_public_domain_corpus_expansion.txt

Outputs:
  scratchlm_v02_combined_corpus.txt
  scratchlm_v02_corpus_report.json

Run:
  py scripts\\prepare_scratchlm_v02_corpus.py
  py scripts\\prepare_scratchlm_v02_corpus.py --overwrite
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ORIGINAL = ROOT / "scratchlm_public_domain_corpus.txt"
EXPANSION = ROOT / "scratchlm_public_domain_corpus_expansion.txt"
OUTPUT = ROOT / "scratchlm_v02_combined_corpus.txt"
REPORT = ROOT / "scratchlm_v02_corpus_report.json"

MIN_DUPLICATE_PARAGRAPH_CHARS = 200


def read_source(path: Path) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"Required corpus file not found: {path}")
    text = path.read_text(encoding="utf-8-sig")
    if not text.strip():
        raise ValueError(f"Corpus file is empty: {path}")
    return text.replace("\r\n", "\n").replace("\r", "\n")


def normalize_paragraph(paragraph: str) -> str:
    return re.sub(r"\s+", " ", paragraph).strip().casefold()


def inspect_text(text: str) -> dict:
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    long_paragraphs = [
        normalize_paragraph(p)
        for p in paragraphs
        if len(normalize_paragraph(p)) >= MIN_DUPLICATE_PARAGRAPH_CHARS
    ]
    counts = Counter(long_paragraphs)
    repeated = [
        {"occurrences": count, "characters": len(paragraph), "sample": paragraph[:180]}
        for paragraph, count in counts.items()
        if count > 1
    ]
    replacement_count = text.count("\ufffd")
    suspicious_markup = len(re.findall(r"<(?:html|body|div|p|h[1-6])\b", text, re.I))
    control_chars = sum(
        1 for char in text
        if ord(char) < 32 and char not in "\n\t\r"
    )
    nonempty_lines = [line for line in text.splitlines() if line.strip()]

    return {
        "characters": len(text),
        "utf8_bytes": len(text.encode("utf-8")),
        "lines": len(text.splitlines()),
        "nonempty_lines": len(nonempty_lines),
        "paragraphs": len(paragraphs),
        "long_paragraphs_checked_for_exact_duplicates": len(long_paragraphs),
        "repeated_long_paragraph_groups": len(repeated),
        "repeated_long_paragraph_examples": repeated[:10],
        "replacement_characters": replacement_count,
        "possible_unstripped_html_tags": suspicious_markup,
        "unexpected_control_characters": control_chars,
        "first_500_characters": text[:500],
        "last_300_characters": text[-300:],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="replace the combined output and report if they already exist",
    )
    args = parser.parse_args()

    if not args.overwrite and (OUTPUT.exists() or REPORT.exists()):
        print("Output already exists. Nothing was changed.")
        print("If you intentionally want to rebuild it, run with --overwrite.")
        return 2

    try:
        original = read_source(ORIGINAL)
        expansion = read_source(EXPANSION)
    except (OSError, UnicodeError, ValueError) as exc:
        print(f"ERROR: {exc}")
        return 1

    combined = (
        "SCRATCHLM V0.2 COMBINED PUBLIC-DOMAIN ENGLISH CORPUS\n"
        "This file combines two locally collected source corpora. "
        "Source files are preserved separately.\n\n"
        + "=" * 78 + "\n"
        "SOURCE CORPUS 1: ORIGINAL COLLECTION\n"
        + "=" * 78 + "\n\n"
        + original.strip()
        + "\n\n"
        + "=" * 78 + "\n"
        "SOURCE CORPUS 2: STANDARD EBOOKS EXPANSION\n"
        + "=" * 78 + "\n\n"
        + expansion.strip()
        + "\n"
    )

    report = {
        "dataset": "ScratchLM v0.2 combined public-domain English corpus",
        "sources": [
            {
                "path": ORIGINAL.name,
                "characters": len(original),
                "utf8_bytes": len(original.encode("utf-8")),
            },
            {
                "path": EXPANSION.name,
                "characters": len(expansion),
                "utf8_bytes": len(expansion.encode("utf-8")),
            },
        ],
        "combined": inspect_text(combined),
        "notes": [
            "Neither source corpus was modified.",
            "Exact repeated long paragraphs are reported, not automatically removed.",
            "Book titles, author names, chapter headings, and source separators are preserved.",
            "This is a corpus preparation and inspection step only; it does not train a model.",
        ],
        "output": OUTPUT.name,
    }

    OUTPUT.write_text(combined, encoding="utf-8")
    REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    stats = report["combined"]
    print("SCRATCHLM V0.2 CORPUS PREPARED")
    print(f"Original source:  {len(original):,} characters")
    print(f"Expansion source: {len(expansion):,} characters")
    print(f"Combined:         {stats['characters']:,} characters")
    print(f"UTF-8 size:       {stats['utf8_bytes'] / (1024 * 1024):.2f} MiB")
    print(f"Paragraphs:       {stats['paragraphs']:,}")
    print(f"Repeated long paragraph groups: {stats['repeated_long_paragraph_groups']}")
    print(f"Replacement characters:         {stats['replacement_characters']}")
    print(f"Possible HTML tags:              {stats['possible_unstripped_html_tags']}")
    print(f"Combined corpus: {OUTPUT}")
    print(f"Quality report:  {REPORT}")
    print("\nReview the report before importing the combined file into Training Studio.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
