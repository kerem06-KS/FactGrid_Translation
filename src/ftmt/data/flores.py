"""Load FLORES-200 dev/devtest sentence files.

Files live in data/raw/flores/{lang}.{dev,devtest} -- plain text,
one sentence per line, line-aligned across languages. Downloaded
directly from Meta (dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz),
CC-BY-SA-4.0. The split is used to choose non-default model settings
(e.g. number masking on/off); devtest is the held-out evaluation set
and must never be used for tuning.
"""
from __future__ import annotations

from pathlib import Path

FLORES_DIR = Path(__file__).resolve().parents[3] / "data" / "raw" / "flores"

LANG_FILE = {"en": "eng_Latn", "tr": "tur_Latn"}


def load_split(lang: str, split: str) -> list[str]:
    """split is 'dev' or 'devtest'."""
    assert split in ("dev", "devtest")
    path = FLORES_DIR / f"{LANG_FILE[lang]}.{split}"
    return path.read_text(encoding="utf-8").splitlines()


def load_pairs(split: str) -> tuple[list[str], list[str]]:
    """Returns (english_sentences, turkish_sentences), line-aligned."""
    return load_split("en", split), load_split("tr", split)
