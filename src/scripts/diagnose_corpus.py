#!/usr/bin/env python3
"""Validate ScratchLM corpus boundaries and fresh-tokenizer round trips.

This is diagnostic-only: it does not modify corpus files, tokenizers, or checkpoints.
"""

import argparse
import sys
from pathlib import Path

# Add src to path for direct execution from the repository root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scratchlm.data.loader import load_data
from scratchlm.model.config import get_config_preset
from scratchlm.tokenizer.bpe import BPETokenizer


def load_corpus(path: Path, min_length: int, max_length: int):
    if not path.exists():
        return None
    return load_data(
        [path],
        min_length=min_length,
        max_length=max_length,
        deduplicate=False,
    )


def first_difference(left: str, right: str):
    limit = min(len(left), len(right))
    for index in range(limit):
        if left[index] != right[index]:
            return index
    if len(left) != len(right):
        return limit
    return None


def inspect_split(name: str, texts: list[str], tokenizer: BPETokenizer):
    total_chars = sum(len(text) for text in texts)
    total_newlines = sum(text.count("\n") for text in texts)
    total_tokens = 0
    unknown_tokens = 0
    round_trip_failures = 0
    first_failure = None

    for doc_index, text in enumerate(texts):
        token_ids = tokenizer.encode(text, add_special_tokens=False)
        decoded = tokenizer.decode(token_ids, skip_special_tokens=False)
        total_tokens += len(token_ids)
        unknown_tokens += sum(token_id == tokenizer.unk_token_id for token_id in token_ids)

        if decoded != text:
            round_trip_failures += 1
            if first_failure is None:
                offset = first_difference(text, decoded)
                first_failure = (doc_index, offset, text, decoded)

    unknown_rate = (unknown_tokens / total_tokens * 100) if total_tokens else 0.0
    print(f"\n{name}")
    print(f"  Documents:       {len(texts):,}")
    print(f"  Characters:      {total_chars:,}")
    print(f"  Internal newlines: {total_newlines:,}")
    print(f"  BPE tokens:      {total_tokens:,}")
    print(f"  Unknown tokens:  {unknown_tokens:,} ({unknown_rate:.4f}%)")
    print(f"  Round-trip:      {'PASS' if round_trip_failures == 0 else 'FAIL'}")
    print(f"  Failed documents: {round_trip_failures:,}")

    if first_failure is not None:
        doc_index, offset, original, decoded = first_failure
        start = max(0, offset - 35)
        end = offset + 55
        print(f"  First mismatch: document {doc_index}, character {offset}")
        print(f"  Original: {original[start:end]!r}")
        print(f"  Decoded:  {decoded[start:end]!r}")

    return round_trip_failures == 0 and unknown_tokens == 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", default="data/processed/corpus/train.txt")
    parser.add_argument("--val", default="data/processed/corpus/val.txt")
    parser.add_argument("--min-length", type=int, default=10)
    parser.add_argument("--max-length", type=int, default=10000)
    args = parser.parse_args()

    train_path = Path(args.train)
    val_path = Path(args.val)

    print("ScratchLM corpus and tokenizer diagnostic")
    print(f"Training file:   {train_path}")
    print(f"Validation file: {val_path}")
    print(f"Length filter:   {args.min_length}..{args.max_length} characters")

    train_texts = load_corpus(train_path, args.min_length, args.max_length)
    val_texts = load_corpus(val_path, args.min_length, args.max_length)

    if train_texts is None:
        print(f"ERROR: training file not found: {train_path}")
        return 2
    if val_texts is None:
        print(f"ERROR: validation file not found: {val_path}")
        return 2
    if not train_texts:
        print("ERROR: no training documents survived loading and length filtering.")
        print("The text file may still use the old one-document-per-line format.")
        print("Do not start training. The corpus needs to be re-exported with blank lines between documents.")
        return 2
    if not val_texts:
        print("ERROR: no validation documents survived loading and length filtering.")
        print("Do not start training until the validation split is corrected.")
        return 2

    model_config, training_config, tokenizer_config = get_config_preset("tiny")
    tokenizer = BPETokenizer(
        vocab_size=tokenizer_config.vocab_size,
        pad_token=tokenizer_config.pad_token,
        unk_token=tokenizer_config.unk_token,
        bos_token=tokenizer_config.bos_token,
        eos_token=tokenizer_config.eos_token,
        min_frequency=tokenizer_config.min_frequency,
    )

    print(f"\nTraining a temporary BPE tokenizer on {len(train_texts):,} training documents...")
    tokenizer.train(train_texts, show_progress=False)
    print(f"Temporary vocabulary size: {tokenizer.vocab_size:,}")

    train_ok = inspect_split("TRAIN SPLIT", train_texts, tokenizer)
    val_ok = inspect_split("VALIDATION SPLIT", val_texts, tokenizer)

    # Mirror Trainer.prepare_data() exactly, without creating a model or training.
    from scratchlm.data.dataset import SlidingWindowDataset

    context_length = model_config.context_length
    stride = max(1, context_length - 1)
    train_ids = [tokenizer.encode(text, add_special_tokens=False) for text in train_texts]
    val_ids = [tokenizer.encode(text, add_special_tokens=False) for text in val_texts]
    train_dataset = SlidingWindowDataset(
        token_ids_list=train_ids,
        context_length=context_length,
        stride=stride,
        pad_token_id=tokenizer.pad_token_id,
    )
    val_dataset = SlidingWindowDataset(
        token_ids_list=val_ids,
        context_length=context_length,
        stride=stride,
        pad_token_id=tokenizer.pad_token_id,
    )

    train_target_tokens = sum(max(0, len(ids) - 1) for ids in train_ids)
    val_target_tokens = sum(max(0, len(ids) - 1) for ids in val_ids)
    print("\\nTRAINING DATASET PREFLIGHT")
    print(f"  Model preset:       tiny")
    print(f"  Context length:    {context_length}")
    print(f"  Window stride:     {stride}")
    print(f"  Model vocab size:  {tokenizer.vocab_size}")
    print(f"  Train windows:     {len(train_dataset):,}")
    print(f"  Validation windows: {len(val_dataset):,}")
    print(f"  Train next-token targets: {train_target_tokens:,}")
    print(f"  Validation next-token targets: {val_target_tokens:,}")

    dataset_ok = (
        len(train_dataset) > 0
        and len(val_dataset) > 0
        and train_target_tokens > 0
        and val_target_tokens > 0
        and tokenizer.vocab_size == model_config.vocab_size
    )

    print("\\nRESULT")
    if train_ok and val_ok and dataset_ok:
        print("PASS: both splits round-trip exactly with zero unknown tokens.")
        print("PASS: training and validation windows are created using the trainer's settings.")
        print("This is a data/tokenizer preflight only. No model training was performed.")
        return 0

    print("FAIL: corpus/tokenizer round-trip or dataset preflight failed.")
    print("Do not start model training yet.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
