"""Hugging Face seq2seq translator backend: Helsinki-NLP (Marian), NLLB, MADLAD.

Uses AutoTokenizer + AutoModelForSeq2SeqLM + .generate() directly --
transformers v5 removed the pipeline("translation") shortcut.

Each model family needs slightly different handling to produce a
correct translation (this is NOT score-tuning, it's just what the
model architecture requires to run at all):
  - Marian (Helsinki) bilingual models: no special tokens needed.
    The tc-big "multi-target" models need a ">>xxx<<" language-code
    prefix on the input text to select the target language.
  - NLLB: needs the tokenizer's source language set, and
    forced_bos_token_id set to the target language's special token.
  - MADLAD: needs a "<2xx>" target-language token prepended to the
    input text (handled by the tokenizer when src_lang is set, but
    MADLAD's convention is a literal prefix token, so we prepend it
    ourselves to be explicit and documented).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import torch
from tqdm import tqdm
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from ftmt.cache import TranslationCache
from ftmt.translators.base import Translator

logger = logging.getLogger(__name__)

# NLLB language codes (FLORES-200 style) for the two languages we use.
NLLB_LANG_CODE = {"en": "eng_Latn", "tr": "tur_Latn"}

# MADLAD-400 target-language prefix tokens for the two languages we use.
MADLAD_LANG_TOKEN = {"en": "<2en>", "tr": "<2tr>"}

# Helsinki-NLP opus-mt-tc-big-en-tr needs a ">>tur<<" prefix to pick
# the Turkish target out of its multi-target vocabulary. Confirmed
# from the model card on Hugging Face.
MARIAN_TARGET_PREFIX = {
    "Helsinki-NLP/opus-mt-tc-big-en-tr": {"tr": ">>tur<< "},
}


def pick_device() -> str:
    """Prefer Apple Silicon MPS, fall back to CPU. No CUDA on this machine,
    but checked for completeness in case this ever runs elsewhere."""
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


@dataclass
class HFTranslatorConfig:
    model_id: str
    family: str  # "marian" | "nllb" | "madlad"
    max_input_tokens: int = 512
    num_beams: int = 5
    batch_size: int = 16
    extra_generate_kwargs: dict = field(default_factory=dict)
    settings_reason: str = ""
    # Load weights in this torch dtype (e.g. torch.bfloat16) to cut memory
    # use roughly in half vs. the default float32. Does not change the
    # model's decoding settings/scores in any meaningful way -- this is a
    # memory/speed choice, not a quality-tuning choice. Used for MADLAD-400
    # 3B on this 16GB machine; smaller models keep the float32 default.
    torch_dtype: "torch.dtype | None" = None


class HFTranslator(Translator):
    def __init__(self, config: HFTranslatorConfig, cache: TranslationCache | None = None, device: str | None = None):
        self.config = config
        self.name = config.model_id
        self.cache = cache
        self.device = device or pick_device()
        self._tokenizer = None
        self._model = None
        self.truncated_count = 0

    def _load(self) -> None:
        if self._model is not None:
            return
        logger.info("Loading %s on device=%s", self.config.model_id, self.device)
        self._tokenizer = AutoTokenizer.from_pretrained(self.config.model_id)
        load_kwargs = {}
        if self.config.torch_dtype is not None:
            load_kwargs["dtype"] = self.config.torch_dtype
        self._model = AutoModelForSeq2SeqLM.from_pretrained(self.config.model_id, **load_kwargs)
        try:
            self._model = self._model.to(self.device)
        except (RuntimeError, NotImplementedError) as exc:
            logger.warning("Device %s failed (%s), falling back to cpu", self.device, exc)
            self.device = "cpu"
            self._model = self._model.to("cpu")
        self._model.eval()

    def settings(self) -> dict:
        return {
            "model_id": self.config.model_id,
            "family": self.config.family,
            "num_beams": self.config.num_beams,
            "max_input_tokens": self.config.max_input_tokens,
            "device": self.device,
            "torch_dtype": str(self.config.torch_dtype) if self.config.torch_dtype else "default(float32)",
            "extra_generate_kwargs": self.config.extra_generate_kwargs,
            "reason": self.config.settings_reason,
        }

    def _prepare_inputs(self, texts: list[str], src_lang: str, tgt_lang: str) -> list[str]:
        if self.config.family == "marian":
            prefix_map = MARIAN_TARGET_PREFIX.get(self.config.model_id, {})
            prefix = prefix_map.get(tgt_lang, "")
            return [prefix + t for t in texts]
        if self.config.family == "madlad":
            token = MADLAD_LANG_TOKEN[tgt_lang]
            return [f"{token} {t}" for t in texts]
        # nllb: no text-level prefix, handled via tokenizer src_lang + forced_bos_token_id
        return list(texts)

    def _generate_kwargs(self, tgt_lang: str) -> dict:
        kwargs = dict(num_beams=self.config.num_beams, max_new_tokens=self.config.max_input_tokens)
        kwargs.update(self.config.extra_generate_kwargs)
        if self.config.family == "nllb":
            lang_code = NLLB_LANG_CODE[tgt_lang]
            kwargs["forced_bos_token_id"] = self._tokenizer.convert_tokens_to_ids(lang_code)
        return kwargs

    def translate(self, texts: list[str], src_lang: str, tgt_lang: str) -> list[str]:
        self._load()
        if self.config.family == "nllb":
            self._tokenizer.src_lang = NLLB_LANG_CODE[src_lang]

        results: list[str | None] = [None] * len(texts)
        to_run_idx: list[int] = []
        to_run_text: list[str] = []

        settings = self.settings()
        for i, t in enumerate(texts):
            cached = self.cache.get(self.name, settings, src_lang, tgt_lang, t) if self.cache else None
            if cached is not None:
                results[i] = cached
            else:
                to_run_idx.append(i)
                to_run_text.append(t)

        prepared = self._prepare_inputs(to_run_text, src_lang, tgt_lang)
        bs = self.config.batch_size
        for start in tqdm(range(0, len(prepared), bs), desc=f"{self.name} {src_lang}->{tgt_lang}", disable=len(prepared) == 0):
            batch = prepared[start : start + bs]
            enc = self._tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=self.config.max_input_tokens,
            )
            # warn if any input was truncated
            for j, ids in enumerate(enc["input_ids"]):
                non_pad = (ids != self._tokenizer.pad_token_id).sum().item() if self._tokenizer.pad_token_id is not None else len(ids)
                if non_pad >= self.config.max_input_tokens:
                    self.truncated_count += 1
                    logger.warning(
                        "%s: input truncated at %d tokens (idx %d): %.80s...",
                        self.name, self.config.max_input_tokens, start + j, batch[j],
                    )
            enc = {k: v.to(self.device) for k, v in enc.items()}
            with torch.no_grad():
                out_ids = self._model.generate(**enc, **self._generate_kwargs(tgt_lang))
            decoded = self._tokenizer.batch_decode(out_ids, skip_special_tokens=True)
            for j, text_out in enumerate(decoded):
                orig_idx = to_run_idx[start + j]
                results[orig_idx] = text_out
                if self.cache:
                    self.cache.set(self.name, settings, src_lang, tgt_lang, to_run_text[start + j], text_out)

        return [r if r is not None else "" for r in results]
