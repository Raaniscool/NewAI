#!/usr/bin/env python3
"""
Build an additional ScratchLM corpus from selected Standard Ebooks source repos.

Downloads only chapter XHTML files, not covers or other assets. The existing
corpus is never overwritten. Output:
  scratchlm_public_domain_corpus_expansion.txt
  scratchlm_public_domain_corpus_expansion_report.json
"""
from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
import zipfile
from html.parser import HTMLParser
from io import BytesIO
from pathlib import Path

BOOKS = [
    ("charlotte-bronte_jane-eyre", "Jane Eyre", "Charlotte Brontë"),
    ("oscar-wilde_the-picture-of-dorian-gray", "The Picture of Dorian Gray", "Oscar Wilde"),
    ("herman-melville_moby-dick", "Moby-Dick", "Herman Melville"),
    ("h-g-wells_the-war-of-the-worlds", "The War of the Worlds", "H. G. Wells"),
    ("l-frank-baum_the-wonderful-wizard-of-oz", "The Wonderful Wizard of Oz", "L. Frank Baum"),
    ("h-g-wells_the-time-machine", "The Time Machine", "H. G. Wells"),
    ("frances-hodgson-burnett_the-secret-garden", "The Secret Garden", "Frances Hodgson Burnett"),
]

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "scratchlm_public_domain_corpus_expansion.txt"
REPORT = ROOT / "scratchlm_public_domain_corpus_expansion_report.json"


class TextExtractor(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []
        self.skip_depth = 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style", "svg"):
            self.skip_depth += 1
        elif not self.skip_depth and tag in ("p", "h1", "h2", "h3", "blockquote", "li", "br"):
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in ("script", "style", "svg") and self.skip_depth:
            self.skip_depth -= 1
        elif not self.skip_depth and tag in ("p", "h1", "h2", "h3", "blockquote", "li"):
            self.parts.append("\n")

    def handle_data(self, data):
        if not self.skip_depth:
            text = re.sub(r"\s+", " ", data).strip()
            if text:
                self.parts.append(text)

    def get_text(self):
        text = "\n".join(part for part in self.parts if part)
        text = re.sub(r"[ \t]+\n", "\n", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()


def chapter_number(path):
    match = re.search(r"chapter-(\d+)\.xhtml$", path, re.I)
    return int(match.group(1)) if match else 10**9


def fetch_book(repo, title, author):
    url = f"https://codeload.github.com/standardebooks/{repo}/zip/refs/heads/master"
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "ScratchLM-Public-Domain-Corpus-Builder/1.0"},
    )
    with urllib.request.urlopen(request, timeout=90) as response:
        archive_bytes = response.read()

    extracted = []
    with zipfile.ZipFile(BytesIO(archive_bytes)) as archive:
        names = [
            name for name in archive.namelist()
            if "/src/epub/text/" in name
            and re.search(r"/chapter-\d+\.xhtml$", name, re.I)
        ]
        names.sort(key=chapter_number)
        for name in names:
            raw = archive.read(name).decode("utf-8", errors="replace")
            parser = TextExtractor()
            parser.feed(raw)
            chapter = parser.get_text()
            if len(chapter) >= 80:
                extracted.append(chapter)

    if not extracted:
        raise RuntimeError("No chapter XHTML files were found in the source archive.")

    body = "\n\n".join(extracted)
    return {
        "repo": repo,
        "title": title,
        "author": author,
        "chapters": len(extracted),
        "characters": len(body),
        "text": body,
    }


def main():
    print("Building an additional public-domain corpus from Standard Ebooks.")
    print("Your existing corpus file will not be changed.\n")

    results = []
    failures = []

    for index, (repo, title, author) in enumerate(BOOKS, 1):
        print(f"[{index}/{len(BOOKS)}] {title} — {author} ...", flush=True)
        try:
            result = fetch_book(repo, title, author)
            results.append(result)
            print(
                f"  OK: {result['chapters']} chapters, "
                f"{result['characters']:,} characters",
                flush=True,
            )
        except (urllib.error.URLError, TimeoutError, zipfile.BadZipFile, OSError, RuntimeError) as exc:
            failures.append({"repo": repo, "title": title, "error": str(exc)})
            print(f"  FAILED: {exc}", flush=True)
        time.sleep(1)

    if not results:
        print("\nNo books downloaded. Check your internet connection and try again.")
        return

    chunks = [
        "SCRATCHLM HUMAN-WRITTEN PUBLIC-DOMAIN ENGLISH CORPUS — EXPANSION",
        "Texts are from Standard Ebooks source editions. Their contributions are dedicated "
        "to the public domain under CC0; the underlying works are believed to be public "
        "domain in the United States. Check local copyright law if using elsewhere.",
        "",
    ]
    for book in results:
        chunks.extend([
            "=" * 72,
            f"TITLE: {book['title']}",
            f"AUTHOR: {book['author']}",
            f"SOURCE: https://github.com/standardebooks/{book['repo']}",
            "=" * 72,
            "",
            book["text"],
            "",
        ])

    OUTPUT.write_text("\n".join(chunks), encoding="utf-8")
    report = {
        "source": "Standard Ebooks GitHub source repositories",
        "output": str(OUTPUT),
        "books_downloaded": len(results),
        "total_characters": sum(book["characters"] for book in results),
        "books": [
            {key: value for key, value in book.items() if key != "text"}
            for book in results
        ],
        "failures": failures,
    }
    REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\nCOMPLETE")
    print(f"Books downloaded: {len(results)}/{len(BOOKS)}")
    print(f"Total characters: {report['total_characters']:,}")
    print(f"Corpus: {OUTPUT}")
    print(f"Report: {REPORT}")
    if failures:
        print("\nSome books failed. The successful books were still saved.")
        for failure in failures:
            print(f"  - {failure['title']}: {failure['error']}")


if __name__ == "__main__":
    main()
