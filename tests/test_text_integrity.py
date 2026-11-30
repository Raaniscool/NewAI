"""Regression tests for tokenizer text integrity and long-document coverage."""

import tempfile
import unittest
from pathlib import Path

from scratchlm.data.dataset import SlidingWindowDataset
from scratchlm.tokenizer.bpe import BPETokenizer


class TestTokenizerTextIntegrity(unittest.TestCase):
    def test_base_tokens_preserve_every_character_in_order(self):
        tokenizer = BPETokenizer(vocab_size=128, min_frequency=1)
        samples = [
            "Hello, world!",
            "It's 2026.\nNext line\twith spacing.",
            "Wait... really?! (yes) — café 🌍",
            "  leading and trailing spaces  ",
        ]

        for text in samples:
            with self.subTest(text=text):
                self.assertEqual("".join(tokenizer._split_into_base_tokens(text)), text)

    def test_encode_decode_round_trip_before_and_after_save(self):
        samples = [
            "Hello, world! It's a test.",
            "Punctuation: commas, periods... and dashes — stay put.",
            "Unicode: café, naïve, 🌍\nTabs\tand spaces.",
        ]
        tokenizer = BPETokenizer(vocab_size=256, min_frequency=1)
        tokenizer.train(samples, show_progress=False)

        for text in samples:
            ids = tokenizer.encode(text, add_special_tokens=False)
            self.assertEqual(tokenizer.decode(ids), text)

        with tempfile.TemporaryDirectory() as tmp:
            tokenizer.save(Path(tmp))
            loaded = BPETokenizer.load(Path(tmp))
            self.assertEqual(loaded.get_vocab(), tokenizer.get_vocab())
            self.assertEqual(loaded._merges, tokenizer._merges)
            for text in samples:
                ids = loaded.encode(text, add_special_tokens=False)
                self.assertEqual(loaded.decode(ids), text)


class TestSlidingWindowCoverage(unittest.TestCase):
    def test_windows_cover_tail_of_long_sequences(self):
        # With context 5 and stride 4, windows overlap by one token so every
        # token after the first is represented as a next-token label.
        sequence = list(range(13))
        dataset = SlidingWindowDataset(
            [sequence], context_length=5, stride=4, pad_token_id=0
        )

        observed_targets = []
        for _, labels, _ in dataset:
            observed_targets.extend(int(token) for token in labels if token != 0)

        self.assertEqual(observed_targets, sequence[1:])

    def test_final_partial_window_masks_padding(self):
        dataset = SlidingWindowDataset(
            [[10, 11, 12, 13, 14, 15]], context_length=5, stride=4, pad_token_id=0
        )

        self.assertEqual(len(dataset), 2)
        _, labels, mask = dataset[1]
        self.assertEqual(int(labels[0]), 15)
        self.assertEqual(int(mask[-1]), 0)

    def test_too_short_sequences_do_not_create_empty_training_examples(self):
        dataset = SlidingWindowDataset(
            [[], [42]], context_length=5, stride=4, pad_token_id=0
        )
        self.assertEqual(len(dataset), 0)


if __name__ == "__main__":
    unittest.main()
