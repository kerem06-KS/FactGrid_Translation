"""The one word-count definition used across the AKT pipeline (cleaning
thresholds, alignment weights and scores, reported counts)."""


def word_count(text: str) -> int:
    """Number of whitespace-separated tokens. Punctuation attached to a
    word is part of it; "no. 75" is 2 words, "1-5." is 1, "( 1868)" is 2."""
    return len(text.split())
