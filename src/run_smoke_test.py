"""Phase 1 smoke test: run every model on ~50 invented sentences each
direction, to confirm the pipeline works end to end on this machine.

These are pipeline checks only -- NOT evaluation results. No scores
are computed or reported here; see Phase 3 for real scoring on the
FLORES and AKT test sets.

Usage:
    .venv/bin/python src/run_smoke_test.py
"""
from __future__ import annotations

import asyncio
import logging
import sys
import time
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).parent))

from ftmt.cache import TranslationCache
from ftmt.data.smoke_sentences import ENGLISH_SENTENCES, TURKISH_SENTENCES
from ftmt.translators.google_free import diagnose_single
from ftmt.translators.hf import HFTranslator, HFTranslatorConfig

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("smoke_test")

RESULTS_DIR = Path(__file__).parent.parent / "results" / "smoke"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

HF_MODELS = [
    (
        HFTranslatorConfig(
            model_id="Helsinki-NLP/opus-mt-tr-en",
            family="marian",
            settings_reason="documented Marian/OPUS-MT beam=5 default",
        ),
        {"tr-en"},
    ),
    (
        HFTranslatorConfig(
            model_id="Helsinki-NLP/opus-mt-tc-big-tr-en",
            family="marian",
            settings_reason="same generation as the en-tr tc-big model, for direction symmetry",
        ),
        {"tr-en"},
    ),
    (
        HFTranslatorConfig(
            model_id="Helsinki-NLP/opus-mt-tc-big-en-tr",
            family="marian",
            settings_reason="multi-target model; requires >>tur<< prefix (added automatically)",
        ),
        {"en-tr"},
    ),
    (
        HFTranslatorConfig(
            model_id="facebook/nllb-200-distilled-600M",
            family="nllb",
            settings_reason="forced_bos_token_id required by architecture to select output language",
        ),
        {"tr-en", "en-tr"},
    ),
    (
        HFTranslatorConfig(
            model_id="google/madlad400-3b-mt",
            family="madlad",
            batch_size=4,
            torch_dtype=torch.bfloat16,
            settings_reason="requires <2xx> prefix token; bfloat16 to fit 16GB RAM (tested in short test, ~4.4GB peak RSS)",
        ),
        {"tr-en", "en-tr"},
    ),
]


def run_hf_model(config: HFTranslatorConfig, directions: set[str], cache: TranslationCache) -> None:
    translator = HFTranslator(config, cache=cache)
    rows = []

    if "tr-en" in directions:
        t0 = time.time()
        en_out = translator.translate(TURKISH_SENTENCES, "tr", "en")
        dt_tr_en = time.time() - t0
        for tr, en in zip(TURKISH_SENTENCES, en_out):
            rows.append({"direction": "tr-en", "source": tr, "translation": en})
        logger.info("%s tr->en: %d sentences in %.1fs", config.model_id, len(TURKISH_SENTENCES), dt_tr_en)

    if "en-tr" in directions:
        t0 = time.time()
        tr_out = translator.translate(ENGLISH_SENTENCES, "en", "tr")
        dt_en_tr = time.time() - t0
        for en, tr in zip(ENGLISH_SENTENCES, tr_out):
            rows.append({"direction": "en-tr", "source": en, "translation": tr})
        logger.info("%s en->tr: %d sentences in %.1fs", config.model_id, len(ENGLISH_SENTENCES), dt_en_tr)

    df = pd.DataFrame(rows)
    out_path = RESULTS_DIR / f"{config.model_id.replace('/', '_')}.csv"
    df.to_csv(out_path, index=False)
    logger.info("Wrote %s (truncated inputs: %d)", out_path, translator.truncated_count)


def run_google_free_smoke() -> None:
    """A handful of invented sentences through the googletrans backend,
    just to confirm it's still working -- not a full 50-sentence run,
    to stay polite to the free endpoint."""
    rows = []
    sample_tr = TURKISH_SENTENCES[:10]
    sample_en = ENGLISH_SENTENCES[:10]
    for tr in sample_tr:
        out = diagnose_single(tr, "tr", "en")
        rows.append({"direction": "tr-en", "source": tr, "translation": out["result"], "ok": out["ok"], "error": out["error_type"]})
        time.sleep(1.0)
    for en in sample_en:
        out = diagnose_single(en, "en", "tr")
        rows.append({"direction": "en-tr", "source": en, "translation": out["result"], "ok": out["ok"], "error": out["error_type"]})
        time.sleep(1.0)
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "google_free_smoke.csv", index=False)
    n_ok = df["ok"].sum()
    logger.info("Google free endpoint (googletrans): %d/%d succeeded", n_ok, len(df))


def main() -> None:
    cache = TranslationCache()
    for config, directions in HF_MODELS:
        try:
            run_hf_model(config, directions, cache)
        except Exception as exc:  # noqa: BLE001
            logger.error("Model %s failed: %s", config.model_id, exc)
    run_google_free_smoke()
    cache.close()


if __name__ == "__main__":
    main()
