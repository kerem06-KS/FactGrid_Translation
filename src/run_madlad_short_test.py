"""Short MADLAD-400 3B test before using it in the full smoke test.

Downloads the model (first run only, ~11GB, cached by Hugging Face
under ~/.cache/huggingface) and translates a handful of sentences
each direction in bfloat16, reporting wall-clock time and peak
memory. If this fails twice or is clearly too slow for 50-sentence
smoke tests / hundreds of evaluation sentences, MADLAD gets dropped.
"""
from __future__ import annotations

import resource
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import torch

from ftmt.cache import TranslationCache
from ftmt.translators.hf import HFTranslator, HFTranslatorConfig

SAMPLE_TR = [
    "Merhaba dünya, bugün hava çok güzel.",
    "Tablet Kayseri yakınlarındaki bir kazıda bulundu.",
    "Bu belge on iki yıl önce yazılmıştır.",
]
SAMPLE_EN = [
    "Hello world, the weather is very nice today.",
    "The tablet was found at an excavation near Kayseri.",
    "This document was written twelve years ago.",
]


def main() -> None:
    config = HFTranslatorConfig(
        model_id="google/madlad400-3b-mt",
        family="madlad",
        batch_size=4,
        torch_dtype=torch.bfloat16,
        settings_reason="short test before full smoke run; bfloat16 to fit 16GB RAM",
    )
    cache = TranslationCache()
    translator = HFTranslator(config, cache=cache)

    t0 = time.time()
    tr_out = translator.translate(SAMPLE_TR, "tr", "en")
    dt_tr = time.time() - t0
    peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024  # bytes->KB->MB on macOS (ru_maxrss is bytes on mac)
    print(f"\ntr->en: {len(SAMPLE_TR)} sentences in {dt_tr:.1f}s ({dt_tr/len(SAMPLE_TR):.1f}s/sentence)")
    for src, out in zip(SAMPLE_TR, tr_out):
        print(f"  SRC: {src}\n  OUT: {out}")

    t0 = time.time()
    en_out = translator.translate(SAMPLE_EN, "en", "tr")
    dt_en = time.time() - t0
    print(f"\nen->tr: {len(SAMPLE_EN)} sentences in {dt_en:.1f}s ({dt_en/len(SAMPLE_EN):.1f}s/sentence)")
    for src, out in zip(SAMPLE_EN, en_out):
        print(f"  SRC: {src}\n  OUT: {out}")

    peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)  # macOS ru_maxrss is in bytes
    print(f"\nPeak RSS (this process): {peak_mb:.0f} MB")
    print(f"Device used: {translator.device}")
    cache.close()


if __name__ == "__main__":
    main()
