"""Regression tests for preserving text structure and tokenizer identity."""

import tempfile
import unittest
from pathlib import Path

import torch

from scratchlm.training.checkpoint import CheckpointManager
from scratchlm.utils.checkpoint_io import safe_torch_load

from scratchlm.data.loader import load_text_file, save_processed_text, load_data
from scratchlm.data.preprocessing import TextCleaner
from scratchlm.tokenizer.bpe import BPETokenizer
from scratchlm.tokenizer.utils import load_tokenizer, tokenizer_fingerprint


class TestTextBoundaryPreservation(unittest.TestCase):
    def test_loader_preserves_line_breaks_and_splits_blank_line_documents(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "corpus.txt"
            path.write_text(
                "First line\nSecond line\n\nThird line\nFourth line\n",
                encoding="utf-8",
            )

            self.assertEqual(
                load_text_file(path),
                ["First line\nSecond line", "Third line\nFourth line"],
            )

    def test_processed_text_writer_round_trips_separate_documents(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "processed.txt"
            documents = ["First line\\nSecond line", "A separate document"]
            save_processed_text(documents, path)

            self.assertEqual(load_text_file(path), documents)
            self.assertEqual(
                load_data([path], min_length=1, max_length=100),
                documents,
            )

    def test_cleaner_preserves_single_and_paragraph_newlines(self):
        cleaner = TextCleaner(min_length=1, max_length=1000)
        cleaned = cleaner("  First line  \nSecond line\n\nThird line  ")

        self.assertEqual(cleaned, "First line\nSecond line\n\nThird line")

    def test_bpe_round_trips_newlines_and_validation_only_ascii_punctuation(self):
        tokenizer = BPETokenizer(vocab_size=256, min_frequency=2)
        tokenizer.train(
            ["alpha beta\ngamma delta", "alpha beta\nepsilon delta"],
            show_progress=False,
        )

        sample = "alpha beta\ngamma * delta"
        token_ids = tokenizer.encode(sample, add_special_tokens=False)

        self.assertNotIn(tokenizer.unk_token_id, token_ids)
        self.assertEqual(tokenizer.decode(token_ids), sample)

    def test_checkpoint_records_tokenizer_fingerprint(self):
        tokenizer = BPETokenizer(vocab_size=256, min_frequency=2)
        tokenizer.train(["checkpoint tokenizer", "checkpoint tokenizer"], show_progress=False)
        fingerprint = tokenizer_fingerprint(tokenizer)

        with tempfile.TemporaryDirectory() as tmp:
            manager = CheckpointManager(
                checkpoint_dir=Path(tmp) / "checkpoints",
                model_version="v_test",
                experiment_id="tokenizer_provenance",
                tokenizer_metadata=fingerprint,
            )
            saved = manager.save_checkpoint(
                torch.nn.Linear(2, 2),
                save_optimizer=False,
            )
            checkpoint = safe_torch_load(saved)

        self.assertEqual(checkpoint["tokenizer"]["sha256"], fingerprint["sha256"])

    def test_tokenizer_fingerprint_survives_save_and_load(self):
        tokenizer = BPETokenizer(vocab_size=256, min_frequency=2)
        tokenizer.train(["repeat this text", "repeat this text"], show_progress=False)

        with tempfile.TemporaryDirectory() as tmp:
            tokenizer.save(Path(tmp))
            restored = load_tokenizer(tmp)

        self.assertEqual(
            tokenizer_fingerprint(tokenizer)["sha256"],
            tokenizer_fingerprint(restored)["sha256"],
        )


if __name__ == "__main__":
    unittest.main()
