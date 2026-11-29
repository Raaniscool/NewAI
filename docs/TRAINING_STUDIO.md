# ScratchLM Training Studio

The Training Studio is an additive desktop launcher built on the existing ScratchLM GUI and training engine.

## Launch

From the repository root:

```bash
python src/scripts/run_studio.py
```

The original `python src/scripts/run_gui.py` launcher remains unchanged.

## Dataset Library

- Import TXT, Markdown, CSV, and JSONL without extra packages.
- Optional PDF, DOCX, and EPUB extraction is available after installing:
  `python -m pip install -r requirements-importers.txt`.
- Imported source files are copied into `data/raw/studio_library/`; a manifest is stored in `data/metadata/studio_library.json`.
- Prepare a deterministic train/validation split. The resulting files are written to `data/processed/studio/` and automatically selected in the existing Training tab.

## Existing ScratchLM features

Training, progress callbacks, loss charts, checkpoint saving, evaluation, and generation are inherited from the existing app. This first Studio increment does not add pause/resume; the existing safe-stop-at-batch-boundary behavior remains in place.
