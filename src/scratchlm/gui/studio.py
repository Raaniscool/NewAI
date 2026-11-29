"""ScratchLM Training Studio.

Extends the existing desktop app with a persistent document library and
one-click dataset preparation. Training, checkpoints, evaluation, and
generation continue to use the existing ScratchLM components.
"""
from __future__ import annotations

import csv
import hashlib
import json
import random
import re
import shutil
import uuid
from pathlib import Path
from tkinter import filedialog, messagebox, ttk, scrolledtext

from .app import ScratchLMApp, tk, HAS_TKINTER
from scratchlm.utils.paths import paths
from scratchlm.data.preprocessing import clean_text


SUPPORTED = {".txt", ".md", ".csv", ".jsonl", ".pdf", ".docx", ".epub"}


class ScratchLMTrainingStudio(ScratchLMApp):
    """ScratchLM desktop app plus a persistent dataset library."""

    def __init__(self, root=None):
        super().__init__(root=root)
        if not HAS_TKINTER or self.root is None:
            return
        self.root.title("ScratchLM Training Studio")
        self.root.geometry("1280x900")
        self.library_dir = paths.data_raw / "studio_library"
        self.manifest_path = paths.data_metadata / "studio_library.json"
        self.library_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path.parent.mkdir(parents=True, exist_ok=True)
        self.documents = []
        self._build_dataset_tab()
        self._load_library()

    def _build_dataset_tab(self):
        self.tab_dataset = ttk.Frame(self.notebook, padding=10)
        self.notebook.insert(0, self.tab_dataset, text=" Dataset Library ")
        outer = ttk.PanedWindow(self.tab_dataset, orient=tk.HORIZONTAL)
        outer.pack(fill=tk.BOTH, expand=True)

        left = ttk.Frame(outer, padding=6)
        right = ttk.Frame(outer, padding=6)
        outer.add(left, weight=1)
        outer.add(right, weight=2)

        ttk.Label(left, text="Document Library", style="Header.TLabel").pack(anchor=tk.W)
        ttk.Label(
            left,
            text="Import source documents once, then reuse them for experiments.",
            style="Muted.TLabel",
            wraplength=330,
        ).pack(anchor=tk.W, pady=(2, 8))

        actions = ttk.Frame(left)
        actions.pack(fill=tk.X, pady=(0, 6))
        ttk.Button(actions, text="＋ Add Files", command=self._add_files).pack(side=tk.LEFT, padx=(0, 4))
        ttk.Button(actions, text="Add Folder", command=self._add_folder).pack(side=tk.LEFT)

        self.library_tree = ttk.Treeview(
            left, columns=("type", "size"), show="tree headings", selectmode="extended"
        )
        self.library_tree.heading("#0", text="Document")
        self.library_tree.heading("type", text="Type")
        self.library_tree.heading("size", text="Size")
        self.library_tree.column("#0", width=210)
        self.library_tree.column("type", width=60, anchor=tk.CENTER)
        self.library_tree.column("size", width=70, anchor=tk.E)
        self.library_tree.pack(fill=tk.BOTH, expand=True)

        bottom = ttk.Frame(left)
        bottom.pack(fill=tk.X, pady=6)
        ttk.Button(bottom, text="Remove Selected", command=self._remove_selected).pack(side=tk.LEFT)
        self.library_count = ttk.Label(bottom, text="0 documents", style="Muted.TLabel")
        self.library_count.pack(side=tk.RIGHT)

        ttk.Label(right, text="Dataset Preparation", style="Header.TLabel").pack(anchor=tk.W)
        ttk.Label(
            right,
            text="Extract text, clean it, remove exact duplicates, and create reproducible splits.",
            style="Muted.TLabel",
            wraplength=650,
        ).pack(anchor=tk.W, pady=(2, 10))

        # Keep the preview responsive by showing a navigable window of text
        # instead of inserting an entire multi-megabyte document into Tk.
        self.preview_page_size = 12000
        self.preview_text = ""
        self.preview_offset = 0
        self.preview_page_status = ttk.Label(
            right, text="No document selected", style="Muted.TLabel"
        )
        self.preview_page_status.pack(anchor=tk.W, pady=(0, 4))

        preview_nav = ttk.Frame(right)
        preview_nav.pack(fill=tk.X, pady=(0, 5))
        ttk.Button(
            preview_nav, text="|< Start",
            command=lambda: self._show_preview_page(0),
        ).pack(side=tk.LEFT, padx=(0, 3))
        self.preview_prev_button = ttk.Button(
            preview_nav, text="< Previous", command=self._preview_previous
        )
        self.preview_prev_button.pack(side=tk.LEFT, padx=3)
        ttk.Button(
            preview_nav, text="Middle",
            command=self._preview_middle,
        ).pack(side=tk.LEFT, padx=3)
        self.preview_next_button = ttk.Button(
            preview_nav, text="Next >", command=self._preview_next
        )
        self.preview_next_button.pack(side=tk.LEFT, padx=3)
        ttk.Button(
            preview_nav, text="End >|",
            command=self._preview_end,
        ).pack(side=tk.LEFT, padx=3)

        self.preview = scrolledtext.ScrolledText(
            right, height=13, wrap=tk.WORD, font=("Segoe UI", 9),
            bg=self.input_bg, fg=self.fg_color, insertbackground=self.fg_color,
            relief="flat", bd=4,
        )
        self.preview.pack(fill=tk.BOTH, expand=True, pady=(0, 10))
        self.preview.insert(tk.END, "Select a document to preview its extracted text.")
        self.preview_prev_button.configure(state=tk.DISABLED)
        self.preview_next_button.configure(state=tk.DISABLED)
        self.library_tree.bind("<<TreeviewSelect>>", self._preview_selected)

        settings = ttk.Frame(right, style="Card.TFrame", padding=10)
        settings.pack(fill=tk.X, pady=4)
        row = ttk.Frame(settings, style="Card.TFrame")
        row.pack(fill=tk.X)
        ttk.Label(row, text="Validation split (%):").pack(side=tk.LEFT)
        self.val_percent = ttk.Spinbox(row, from_=0, to=40, increment=5, width=6)
        self.val_percent.set("10")
        self.val_percent.pack(side=tk.LEFT, padx=6)
        ttk.Label(row, text="Random seed:").pack(side=tk.LEFT, padx=(18, 0))
        self.split_seed = ttk.Entry(row, width=8)
        self.split_seed.insert(0, "42")
        self.split_seed.pack(side=tk.LEFT, padx=6)
        ttk.Button(
            settings, text="Prepare Dataset", style="Primary.TButton",
            command=self._prepare_dataset,
        ).pack(anchor=tk.W, pady=(10, 2))

        self.dataset_status = ttk.Label(
            right, text="Import documents to begin.", style="Status.TLabel", wraplength=650
        )
        self.dataset_status.pack(anchor=tk.W, pady=8)
        ttk.Label(
            right,
            text="Supported: TXT, Markdown, CSV, JSONL, PDF, DOCX, EPUB. "
                 "PDF/DOCX/EPUB support uses optional packages listed in requirements-importers.txt.",
            style="Muted.TLabel", wraplength=650,
        ).pack(anchor=tk.W, pady=(4, 0))

    def _save_library(self):
        self.manifest_path.write_text(
            json.dumps(self.documents, indent=2), encoding="utf-8"
        )

    def _load_library(self):
        if self.manifest_path.exists():
            try:
                raw = json.loads(self.manifest_path.read_text(encoding="utf-8"))
                self.documents = [
                    item for item in raw
                    if isinstance(item, dict) and Path(item.get("path", "")).exists()
                ]
            except (OSError, ValueError, TypeError):
                self.documents = []
        self._refresh_library()

    def _refresh_library(self):
        for item in self.library_tree.get_children():
            self.library_tree.delete(item)
        for doc in self.documents:
            size = Path(doc["path"]).stat().st_size
            self.library_tree.insert(
                "", tk.END, iid=doc["id"], text=doc["name"],
                values=(Path(doc["path"]).suffix.upper().lstrip("."), self._format_size(size)),
            )
        self.library_count.config(text=f"{len(self.documents)} documents")

    @staticmethod
    def _format_size(size):
        if size < 1024:
            return f"{size} B"
        if size < 1024 * 1024:
            return f"{size / 1024:.1f} KB"
        return f"{size / (1024 * 1024):.1f} MB"

    def _add_files(self):
        chosen = filedialog.askopenfilenames(
            title="Import source documents",
            filetypes=[
                ("Supported documents", "*.txt *.md *.csv *.jsonl *.pdf *.docx *.epub"),
                ("All files", "*.*"),
            ],
        )
        self._import_paths(chosen)

    def _add_folder(self):
        folder = filedialog.askdirectory(title="Import a folder of documents")
        if folder:
            candidates = [
                p for p in Path(folder).rglob("*")
                if p.is_file() and p.suffix.lower() in SUPPORTED
            ]
            self._import_paths([str(p) for p in candidates])

    def _import_paths(self, file_paths):
        known = {item.get("sha256") for item in self.documents}
        added = 0
        for source_name in file_paths:
            source = Path(source_name)
            if not source.is_file() or source.suffix.lower() not in SUPPORTED:
                continue
            digest = hashlib.sha256(source.read_bytes()).hexdigest()
            if digest in known:
                continue
            stored = self.library_dir / f"{uuid.uuid4().hex[:10]}_{source.name}"
            shutil.copy2(source, stored)
            self.documents.append({
                "id": uuid.uuid4().hex,
                "name": source.name,
                "path": str(stored.resolve()),
                "sha256": digest,
                "size": stored.stat().st_size,
            })
            known.add(digest)
            added += 1
        self._save_library()
        self._refresh_library()
        self.dataset_status.config(
            text=f"Imported {added} new document(s). {len(self.documents)} in the library."
        )

    def _extract_document(self, path):
        suffix = path.suffix.lower()
        if suffix in {".txt", ".md"}:
            return path.read_text(encoding="utf-8-sig", errors="replace")
        if suffix == ".csv":
            with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as handle:
                rows = csv.reader(handle)
                return "\n".join(" | ".join(cell.strip() for cell in row if cell.strip()) for row in rows)
        if suffix == ".jsonl":
            chunks = []
            with path.open("r", encoding="utf-8-sig", errors="replace") as handle:
                for line in handle:
                    try:
                        value = json.loads(line)
                    except ValueError:
                        continue
                    if isinstance(value, str):
                        chunks.append(value)
                    elif isinstance(value, dict):
                        for key in ("text", "content", "body", "document"):
                            if isinstance(value.get(key), str):
                                chunks.append(value[key])
                                break
            return "\n\n".join(chunks)
        if suffix == ".pdf":
            try:
                from pypdf import PdfReader
            except ImportError as exc:
                raise RuntimeError("PDF import requires pypdf. Install requirements-importers.txt.") from exc
            reader = PdfReader(str(path))
            return "\n\n".join(page.extract_text() or "" for page in reader.pages)
        if suffix == ".docx":
            try:
                from docx import Document
            except ImportError as exc:
                raise RuntimeError("DOCX import requires python-docx. Install requirements-importers.txt.") from exc
            doc = Document(str(path))
            return "\n\n".join(p.text for p in doc.paragraphs if p.text.strip())
        if suffix == ".epub":
            try:
                from ebooklib import epub, ITEM_DOCUMENT
                from bs4 import BeautifulSoup
            except ImportError as exc:
                raise RuntimeError("EPUB import requires ebooklib and beautifulsoup4. Install requirements-importers.txt.") from exc
            book = epub.read_epub(str(path))
            parts = []
            for item in book.get_items():
                if item.get_type() == ITEM_DOCUMENT:
                    soup = BeautifulSoup(item.get_content(), "html.parser")
                    parts.append(soup.get_text(" ", strip=True))
            return "\n\n".join(parts)
        raise ValueError(f"Unsupported file type: {suffix}")

    def _preview_selected(self, _event=None):
        selected = self.library_tree.selection()
        if not selected:
            return
        doc = next((d for d in self.documents if d["id"] == selected[0]), None)
        if not doc:
            return
        try:
            self.preview_text = self._extract_document(Path(doc["path"]))
            self._show_preview_page(0)
        except Exception as exc:
            self.preview_text = ""
            self.preview_offset = 0
            self.preview.delete("1.0", tk.END)
            self.preview.insert(tk.END, f"Preview failed:\n{exc}")
            self.preview_page_status.config(text="Preview unavailable")
            self.preview_prev_button.configure(state=tk.DISABLED)
            self.preview_next_button.configure(state=tk.DISABLED)

    def _show_preview_page(self, offset):
        """Display one bounded section of the selected document."""
        total = len(self.preview_text)
        if not total:
            self.preview_offset = 0
            page = "[No extractable text found.]"
            end = 0
        else:
            max_offset = max(0, total - self.preview_page_size)
            self.preview_offset = max(0, min(int(offset), max_offset))
            end = min(total, self.preview_offset + self.preview_page_size)
            page = self.preview_text[self.preview_offset:end]

        self.preview.delete("1.0", tk.END)
        self.preview.insert(tk.END, page)
        if total:
            self.preview_page_status.config(
                text=f"Characters {self.preview_offset + 1:,}–{end:,} of {total:,}"
            )
        else:
            self.preview_page_status.config(text="Empty document")
        self.preview_prev_button.configure(
            state=tk.NORMAL if self.preview_offset > 0 else tk.DISABLED
        )
        self.preview_next_button.configure(
            state=tk.NORMAL if end < total else tk.DISABLED
        )

    def _preview_previous(self):
        self._show_preview_page(self.preview_offset - self.preview_page_size)

    def _preview_next(self):
        self._show_preview_page(self.preview_offset + self.preview_page_size)

    def _preview_middle(self):
        middle = max(0, (len(self.preview_text) - self.preview_page_size) // 2)
        self._show_preview_page(middle)

    def _preview_end(self):
        self._show_preview_page(len(self.preview_text) - self.preview_page_size)

    def _remove_selected(self):
        selected = set(self.library_tree.selection())
        if not selected:
            return
        if not messagebox.askyesno(
            "Remove documents", f"Remove {len(selected)} selected document(s) from the library?"
        ):
            return
        remaining = []
        for doc in self.documents:
            if doc["id"] in selected:
                try:
                    Path(doc["path"]).unlink(missing_ok=True)
                except OSError:
                    pass
            else:
                remaining.append(doc)
        self.documents = remaining
        self._save_library()
        self._refresh_library()
        self.preview.delete("1.0", tk.END)
        self.dataset_status.config(text="Selected documents removed.")

    def _prepare_dataset(self):
        if not self.documents:
            messagebox.showwarning("No documents", "Import at least one document first.")
            return
        try:
            validation_percent = int(self.val_percent.get())
            seed = int(self.split_seed.get())
            if not 0 <= validation_percent <= 40:
                raise ValueError("Validation split must be between 0 and 40 percent.")
            segments = []
            failures = []
            for doc in self.documents:
                try:
                    raw = self._extract_document(Path(doc["path"]))
                    paragraphs = re.split(r"\n\s*\n+", raw)
                    if len(paragraphs) == 1:
                        paragraphs = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", raw)
                    for paragraph in paragraphs:
                        paragraph = re.sub(r"\s+", " ", paragraph).strip()
                        if len(paragraph) > 10000:
                            for start in range(0, len(paragraph), 8000):
                                part = paragraph[start:start + 8000]
                                cleaned = clean_text(part)
                                if cleaned:
                                    segments.append(cleaned)
                        else:
                            cleaned = clean_text(paragraph)
                            if cleaned:
                                segments.append(cleaned)
                except Exception as exc:
                    failures.append(f"{doc['name']}: {exc}")

            unique = []
            seen = set()
            for text in segments:
                key = re.sub(r"\W+", " ", text.casefold()).strip()
                if key and key not in seen:
                    seen.add(key)
                    unique.append(text)

            if len(unique) < 2:
                raise ValueError(
                    f"Only {len(unique)} usable unique text segment(s) were extracted. "
                    "Add more text or use longer documents."
                )

            rng = random.Random(seed)
            rng.shuffle(unique)
            val_count = max(1, round(len(unique) * validation_percent / 100)) if validation_percent else 0
            if validation_percent and len(unique) > 1:
                val_count = min(val_count, len(unique) - 1)
            val_texts = unique[:val_count]
            train_texts = unique[val_count:]

            output_dir = paths.data_processed / "studio"
            output_dir.mkdir(parents=True, exist_ok=True)
            train_path = output_dir / "train.txt"
            val_path = output_dir / "val.txt"
            train_path.write_text("\n".join(train_texts) + "\n", encoding="utf-8")
            if val_texts:
                val_path.write_text("\n".join(val_texts) + "\n", encoding="utf-8")
            elif val_path.exists():
                val_path.unlink()

            self.txt_train_data.delete(0, tk.END)
            self.txt_train_data.insert(0, str(train_path))
            self.txt_val_data.delete(0, tk.END)
            if val_texts:
                self.txt_val_data.insert(0, str(val_path))

            word_count = sum(len(item.split()) for item in unique)
            status = (
                f"Prepared successfully: {len(train_texts):,} train segments, "
                f"{len(val_texts):,} validation segments, {word_count:,} words. "
                f"Duplicates removed: {len(segments) - len(unique)}."
            )
            if failures:
                status += f" {len(failures)} document(s) could not be read."
            self.dataset_status.config(text=status)
            self.notebook.select(self.tab_train)
            messagebox.showinfo("Dataset ready", status)
        except Exception as exc:
            messagebox.showerror("Dataset preparation failed", str(exc))


def main():
    """Launch the Training Studio window."""
    if not HAS_TKINTER:
        raise SystemExit("Tkinter is required for ScratchLM Training Studio.")
    app = ScratchLMTrainingStudio()
    app.run()


if __name__ == "__main__":
    main()
