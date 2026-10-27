"""Shared preprocessing applied identically to every model's input,
for a fair comparison.

Number masking (mask_numbers / unmask_numbers) is OPTIONAL and
OFF by default. It replaces digit sequences with placeholders
before translation and restores them afterward, as in the starter
notebook. Phase 1 tests whether this helps or hurts quality (it can
break Turkish number suffixes, e.g. "9'da" -> if the digit becomes a
placeholder, the suffix "'da" may not attach correctly). Do not
confuse this with scoring-time number *normalization* (ftmt/scoring.py),
which only changes how outputs are compared to references.
"""
from __future__ import annotations

import re
import unicodedata

_NUMBER_RE = re.compile(r"\d+")


def normalize_unicode(text: str) -> str:
    """NFC-normalize text (consistent precomposed accented characters)."""
    return unicodedata.normalize("NFC", text)


def mask_numbers(text: str) -> tuple[str, list[str]]:
    """Replace each run of digits with a placeholder token, return the
    masked text and the list of original number strings in order."""
    numbers: list[str] = []

    def _repl(match: re.Match) -> str:
        numbers.append(match.group(0))
        return f"__N{len(numbers) - 1}__"

    masked = _NUMBER_RE.sub(_repl, text)
    return masked, numbers


def unmask_numbers(translated_text: str, numbers: list[str]) -> str:
    """Restore original numbers into a translated, masked string."""
    result = translated_text
    for i, num in enumerate(numbers):
        pattern = re.compile(rf"__\s*N{i}\s*__", re.IGNORECASE)
        result = pattern.sub(num, result)
    return result


def preprocess_batch(texts: list[str], use_number_masking: bool = False) -> tuple[list[str], list[list[str]]]:
    """Apply identical preprocessing to a batch of input texts.
    Returns (prepared_texts, numbers_per_text) -- numbers_per_text is
    empty lists when masking is off, and is needed by the caller to
    unmask afterward when it's on.
    """
    normalized = [normalize_unicode(t) for t in texts]
    if not use_number_masking:
        return normalized, [[] for _ in normalized]
    masked_and_numbers = [mask_numbers(t) for t in normalized]
    masked = [m for m, _ in masked_and_numbers]
    numbers = [n for _, n in masked_and_numbers]
    return masked, numbers
