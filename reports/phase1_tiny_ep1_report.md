# Training Run Report — `phase1_tiny_ep1` (Phase 1, English, Tiny Preset)

**Date:** 2026-09-22 (sandbox clock 2026-11-29)
**Status:** Completed 1 epoch. Model is **not usable for English generation yet** — this was a
short real training run to bring the full pipeline online and establish honest baselines.

## Environment
- CPU-only (2 vCPU sandbox), ~4 GB RAM, no GPU
- Python 3.11.2, torch 2.15.0+cu132 (CPU execution), numpy 2.4.6, pyyaml 6.0.4, tqdm 4.70.1
- Note: pip-installed packages live outside the repo and do **not** persist across sandbox rebuilds

## Corpus (rebuilt deterministically, seed 42)
- 4,170 docs (3,754 train / 416 val, document-level split, 0 leakage)
- 884,037 words (88.9% human-style / 11.1% synthetic), 0.0% duplicate rate (SHA-256 + MinHash Jaccard)
- 0% code contamination (regex gates); validation OOV word rate 37.34% (100% subword coverage)
- Outputs: `data/processed/corpus/{train.txt,val.txt,CORPUS_REPORT.md}` (gitignored)

## Configuration
- Preset: `tiny` — d_model=128, 2 layers, 4 heads, d_ff=512, context=128, vocab=4096 (BPE)
- **937,472 parameters** (this is a toy model by design)
- Batch 8, LR 3e-4, 1 epoch = **470 steps**, device cpu, experiment `phase1_tiny_ep1`
- New BPE tokenizer trained from scratch on this corpus (`tokenizers/v0.1_bpe_4096`)

## Results (real measurements, no estimates)
| Metric | Train (final step) | Val (final step) |
|---|---|---|
| Loss | 6.340 | 7.546 |
| Perplexity | 567 | 1,893 |

Independent evaluation on the isolated validation set (`reports/phase1_tiny_ep1_eval.json`):
- eval_loss **7.698**, eval_perplexity **2,203**
- grammar_score **0.125**, diversity **0.811**
- next_token accuracy 1.0 / coherence 1.0 — **non-informative heuristics**; they do not indicate
  real language ability and must not be cited as capability.

## Sample generations (temperature 0.8)
> "The quick brown foxare ignin In ifearchast rigthe world pan2 in section 7d…"
> "Once upon a timeare ignin In feearchast rigthe world pan2 in section 7d…"

The model memorized high-frequency corpus fragments; output is gibberish. ln(vocab)=8.32, so a
uniform-random loss ≈ 8.3 — val loss 7.7 is only slightly better than chance.

## Failure analysis (honest)
1. One epoch is nowhere near enough for a from-scratch transformer.
2. Tiny preset (937K params) is capacity-limited; `small` (~10M+) is the realistic floor for
   readable English.
3. Val loss > train loss indicates the corpus's heavy synthetic-template share does not
   generalize word-for-word; more epochs + larger preset should close part of the gap.
4. LR schedule decayed to ~0 inside this single 1-epoch run (scheduler sized to `total_epochs`);
   meaningful multi-epoch runs must pass `--epochs` ≥ target so the schedule stretches correctly.

## How to train it for real (on hardware with more cores)
```powershell
py src\scripts\build_corpus.py            # one-time, ~1 min
py src\scripts\train.py --data data\processed\corpus\train.txt --val-data data\processed\corpus\val.txt ^
   --preset small --model-version v0.2 --experiment-id phase1_small_full ^
   --epochs 20 --batch-size 4 --learning-rate 0.0001 --device cpu
```
or use the GUI (`Run ScratchLM.bat` → **Training** tab), which drives the same `Trainer` backend.

## Artifacts (local, gitignored — not on your PC unless rebuilt)
- Checkpoint: `checkpoints/v0.1/phase1_tiny_ep1/v0.1_final.pt` (+ step checkpoint with val-loss filename)
- Tokenizer: `tokenizers/v0.1_bpe_4096/`
- Metrics CSV / training log: `checkpoints/v0.1/phase1_tiny_ep1/20261129_050250_*`
- Eval JSON: `reports/phase1_tiny_ep1_eval.json`
