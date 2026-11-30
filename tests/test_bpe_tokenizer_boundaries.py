"""Regression tests for BPE pre-token boundaries and merge size limits."""

from scratchlm.tokenizer.bpe import BPETokenizer


def test_bpe_does_not_merge_across_word_boundaries():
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

    assert len(encoded) > 2
    assert tokenizer.decode(encoded) == sentence
    assert all(len(piece) <= 16 for piece in pieces)
    # A token may be a word, punctuation run, or whitespace run, but never
    # a sentence-sized combination spanning those boundaries.
    assert all(not (any(char.isspace() for char in piece)
                    and any(not char.isspace() for char in piece))
               for piece in pieces)


def test_bpe_round_trip_and_limits_survive_save_load(tmp_path):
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
    tokenizer.save(tmp_path)

    loaded = BPETokenizer.load(tmp_path)
    sample = "A repeated sentence with several words. Record 004!"

    ids = loaded.encode(sample, add_special_tokens=False)
    tokens = loaded.convert_ids_to_tokens(ids)

    assert loaded.decode(ids) == sample
    assert all(len(token) <= 12 for token in tokens)
    assert loaded.max_token_length == 12
