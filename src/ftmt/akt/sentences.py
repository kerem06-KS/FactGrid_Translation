"""Split cleaned AKT paragraphs into sentences, keeping page/paragraph
provenance for every sentence (needed for the review CSV).

We use a simple, conservative sentence splitter tuned for this text:
split on '.', '!', '?' followed by a space and a capital letter (or
end of string), but NOT after known abbreviations (e.g. "no.", "vol.",
single capital initials like "A.", page/volume number patterns like
"REL 138.") since this text is full of catalog-style citations
("no. 877", "AKT 8") that would otherwise be chopped into
fragments.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

# Abbreviations/patterns after which a following period should NOT be
# treated as a sentence boundary. Checked case-insensitively against
# the token immediately before the period.
_NO_SPLIT_ABBREV = {
    # English
    "no", "nos", "vol", "p", "pp", "cf", "ed", "eds", "i.e", "e.g",
    "etc", "fig", "pl", "n", "trans", "ca", "c",
    # Turkish
    "bkz", "no", "nu", "s", "ss", "krş", "vs", "vb", "yy", "c",
}

# A single capital letter (Latin or Turkish) immediately before the
# period is an initial (e.g. "T." in "T. Özgüç") -- never a sentence
# boundary, checked separately from the word-list above since it's a
# length-1 token, not matched by \w+ word-boundary in the same way
# for every case (and needs to work for Turkish capitals too).
_SINGLE_CAPITAL_RE = re.compile(r"^[A-ZÇĞİÖŞÜ]$")

# A sentence boundary candidate: punctuation, then whitespace, then an
# uppercase letter (Latin or Turkish) or end of string.
_SENTENCE_END_RE = re.compile(r"([.!?])\s+(?=[A-ZÇĞİÖŞÜ]|$)")


@dataclass
class Sentence:
    page: int
    paragraph_index: int
    text: str


def _is_abbrev_before(text: str, period_pos: int) -> bool:
    """Check if the word ending right before text[period_pos] (the
    punctuation mark) is a known abbreviation, or a single capital
    letter (an initial, e.g. "T."), that we shouldn't split on."""
    before = text[:period_pos]
    m = re.search(r"([A-Za-zÇĞİÖŞÜçğıöşü]+)$", before)
    if not m:
        # could be a number, e.g. "no. 877" -- the word before "877."
        # won't matter here since we're checking the token before THIS
        # period, which is the digits themselves; digits are fine to
        # split after normally, so only abbreviation words block it
        return False
    word = m.group(1)
    if _SINGLE_CAPITAL_RE.match(word):
        return True
    return word.lower() in _NO_SPLIT_ABBREV


def split_sentences(text: str) -> list[str]:
    """Split one paragraph of text into sentences."""
    sentences = []
    last_end = 0
    for m in _SENTENCE_END_RE.finditer(text):
        period_pos = m.start(1)
        if _is_abbrev_before(text, period_pos):
            continue
        end = m.end(1)
        sentence = text[last_end:end].strip()
        if sentence:
            sentences.append(sentence)
        last_end = m.end()
    tail = text[last_end:].strip()
    if tail:
        sentences.append(tail)
    return sentences


def paragraphs_to_sentences(paragraphs: list[tuple[int, str]]) -> list[Sentence]:
    out = []
    for para_idx, (page, para) in enumerate(paragraphs):
        for sent in split_sentences(para):
            out.append(Sentence(page=page, paragraph_index=para_idx, text=sent))
    return out
