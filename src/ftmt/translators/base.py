"""Common interface every translator backend implements.

Keeping every model behind this one interface means the rest of the
pipeline (smoke tests, evaluation, scoring) never needs to know which
model it's calling -- it just calls .translate(...) the same way
every time, with explicit source and target language codes. We never
auto-detect the source language.
"""
from __future__ import annotations

from abc import ABC, abstractmethod


class Translator(ABC):
    #: short machine-readable name used in result files and the cache key
    name: str

    @abstractmethod
    def translate(self, texts: list[str], src_lang: str, tgt_lang: str) -> list[str]:
        """Translate a batch of strings from src_lang to tgt_lang.

        src_lang / tgt_lang are ISO 639-1 codes ("tr", "en"), always
        explicit -- callers must never pass "auto".
        """
        raise NotImplementedError

    def settings(self) -> dict:
        """Return this translator's final decoding/config settings,
        for the results/model_settings.csv record. Override in subclasses."""
        return {}
