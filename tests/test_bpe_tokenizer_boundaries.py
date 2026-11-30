"""Regression tests for BPE pre-token boundaries and merge size limits."""

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from scratchlm.tokenizer.bpe import BPETokenizer


class TestBPETokenizerBoundaries(unittest.TestCase):
    def test_bpe_does_not_merge_across_word_boundaries(self):
        sentence = (
            "The small blue robot reads a book in the quiet library. "
            "The robot learns new words every day."
        )
        texts = [f"{sentence} Example {index:04d}." for index in range(30)]

        tokenizer = BPETokenizer(
            vocab_size=512,
            min_frequency=2,
            max_token_length=16,
        )
        tokenizer.train(texts, show_progress=False)

        encoded = tokenizer.encode(sentence, add_special_tokens=False)
        pieces = tokenizer.convert_ids_to_tokens(encoded)

        self.assertGreater(len(encoded), 2)
        self.assertEqual(tokenizer.decode(encoded), sentence)
        self.assertTrue(all(len(piece) <= 16 for piece in pieces))
        # Tokens may be words, punctuation runs, or whitespace runs, but
        # never a sentence-sized combination spanning those boundaries.
        self.assertTrue(all(
            not (any(char.isspace() for char in piece)
                 and any(not char.isspace() for char in piece))
            for piece in pieces
        ))

    def test_bpe_round_trip_and_limits_survive_save_load(self):
        texts = [
            "A repeated sentence with several words. " * 3 + f"Record {index:03d}!"
            for index in range(12)
        ]
        tokenizer = BPETokenizer(
            vocab_size=256,
            min_frequency=2,
            max_token_length=12,
        )
        tokenizer.train(texts, show_progress=False)

        with tempfile.TemporaryDirectory() as temp_dir:
            tokenizer.save(Path(temp_dir))
            loaded = BPETokenizer.load(Path(temp_dir))

        sample = "A repeated sentence with several words. Record 004!"
        ids = loaded.encode(sample, add_special_tokens=False)
        tokens = loaded.convert_ids_to_tokens(ids)

        self.assertEqual(loaded.decode(ids), sample)
        self.assertTrue(all(len(token) <= 12 for token in tokens))
        self.assertEqual(loaded.max_token_length, 12)


if __name__ == "__main__":
    unittest.main()
