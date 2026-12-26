"""The local models under evaluation, with their settings.

Settings are exactly those used in the Phase 1 smoke test and recorded in
results/model_settings.csv / config/models.yaml. Do not change them after
scoring has started (docs/model_scoring_rubric.md).
"""
from __future__ import annotations

import torch

from ftmt.translators.hf import HFTranslatorConfig

# key -> (config, directions)
LOCAL_MODELS: dict[str, tuple[HFTranslatorConfig, tuple[str, ...]]] = {
    "helsinki_tr_en": (
        HFTranslatorConfig(
            model_id="Helsinki-NLP/opus-mt-tr-en",
            family="marian",
            settings_reason="documented Marian/OPUS-MT beam=5 default",
        ),
        ("tr-en",),
    ),
    "helsinki_tc_big": (
        HFTranslatorConfig(
            model_id="Helsinki-NLP/opus-mt-tc-big-tr-en",
            family="marian",
            settings_reason="same generation as the en-tr tc-big model, for direction symmetry",
        ),
        ("tr-en",),
    ),
    "helsinki_tc_big_en_tr": (
        HFTranslatorConfig(
            model_id="Helsinki-NLP/opus-mt-tc-big-en-tr",
            family="marian",
            settings_reason="multi-target model; requires >>tur<< prefix (added automatically)",
        ),
        ("en-tr",),
    ),
    "nllb_600m": (
        HFTranslatorConfig(
            model_id="facebook/nllb-200-distilled-600M",
            family="nllb",
            settings_reason="forced_bos_token_id required by architecture to select output language",
        ),
        ("tr-en", "en-tr"),
    ),
    "madlad400_3b": (
        HFTranslatorConfig(
            model_id="google/madlad400-3b-mt",
            family="madlad",
            batch_size=4,
            torch_dtype=torch.bfloat16,
            settings_reason="requires <2xx> prefix token; bfloat16 to fit 16GB RAM (tested in short test, ~4.4GB peak RSS)",
        ),
        ("tr-en", "en-tr"),
    ),
}

# Display names for tables. The two Helsinki tc-big models are one
# "model generation" shown as one row family across directions.
DISPLAY_NAME = {
    "helsinki_tr_en": "Helsinki opus-mt-tr-en",
    "helsinki_tc_big": "Helsinki tc-big",
    "helsinki_tc_big_en_tr": "Helsinki tc-big",
    "nllb_600m": "NLLB-200 600M",
    "madlad400_3b": "MADLAD-400 3B",
    "google_cloud": "Google Translate (Cloud API v2)",  # not local; run by src/run_google_eval.py
}
