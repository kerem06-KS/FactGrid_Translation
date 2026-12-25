"""Scoring per docs/model_scoring_rubric.md.

- chrF++ (sacrebleu CHRF, word_order=2): main measure, decides the winner.
- BLEU (sacrebleu defaults, 13a tokenizer): supporting.
- Paired bootstrap: resample the same sentence indices for both systems,
  1000 times, seed 42; 95% percentile range of (top - other).
- Secondary (never the main result): number-normalized and
  diacritic/name-folded scores. Both hypothesis and reference get the same
  normalization. Name folding uses only config/name_equivalences.csv
  (user-approved); if the file does not exist no names are folded.
"""
from __future__ import annotations

import csv
import re
import unicodedata
from pathlib import Path

import numpy as np
from sacrebleu.metrics import BLEU, CHRF

ROOT = Path(__file__).resolve().parents[2]
NAME_EQUIV = ROOT / "config" / "name_equivalences.csv"

N_BOOTSTRAP = 1000
SEED = 42


def chrf_metric() -> CHRF:
    return CHRF(word_order=2)


def bleu_metric() -> BLEU:
    return BLEU()


def corpus_stats(metric, hyps: list[str], refs: list[str]) -> np.ndarray:
    return np.asarray(metric._extract_corpus_statistics(hyps, [refs]), dtype=np.int64)


def score_from_stats(metric, stats: np.ndarray) -> float:
    return float(metric._compute_score_from_stats(stats.sum(axis=0).tolist()).score)


def corpus_score(metric, hyps: list[str], refs: list[str]) -> float:
    return float(metric.corpus_score(hyps, [refs]).score)


def sentence_chrf(hyps: list[str], refs: list[str]) -> list[float]:
    m = chrf_metric()
    return [m.sentence_score(h, [r]).score for h, r in zip(hyps, refs)]


def bootstrap_indices(n: int) -> np.ndarray:
    """Same 1000 resamples (seed 42) for every comparison on a set of size n."""
    rng = np.random.default_rng(SEED)
    return rng.integers(0, n, size=(N_BOOTSTRAP, n))


def paired_bootstrap(metric, stats_top: np.ndarray, stats_other: np.ndarray) -> dict:
    idx = bootstrap_indices(len(stats_top))
    diffs = np.array([
        score_from_stats(metric, stats_top[i]) - score_from_stats(metric, stats_other[i]) for i in idx
    ])
    return {
        "diff": score_from_stats(metric, stats_top) - score_from_stats(metric, stats_other),
        "ci_low": float(np.percentile(diffs, 2.5)),
        "ci_high": float(np.percentile(diffs, 97.5)),
    }


def paired_bootstrap_mean(seg_top: np.ndarray, seg_other: np.ndarray) -> dict:
    """Paired bootstrap for a segment-averaged metric (COMET): same
    resampled indices (seed 42, 1000) as the chrF++/BLEU bootstrap."""
    idx = bootstrap_indices(len(seg_top))
    diffs = seg_top[idx].mean(axis=1) - seg_other[idx].mean(axis=1)
    return {
        "diff": float(seg_top.mean() - seg_other.mean()),
        "ci_low": float(np.percentile(diffs, 2.5)),
        "ci_high": float(np.percentile(diffs, 97.5)),
    }


# ---- secondary normalizations -------------------------------------------

_THOUSANDS_RE = re.compile(r"(?<![\d.,])(\d{1,3})((?:[.,\u202f\u00a0]\d{3})+)(?![\d]|[.,]\d)")
_DECIMAL_COMMA_RE = re.compile(r"(?<=\d),(?=\d{1,2}(?!\d))")
_TR_PERCENT_RE = re.compile(r"%\s?(\d+(?:[.,]\d+)?)")


def normalize_numbers(text: str) -> str:
    """Number formatting only: drop thousands separators (1,000 / 1.000 ->
    1000), decimal comma -> point (3,5 -> 3.5), Turkish %50 -> 50%."""
    text = _TR_PERCENT_RE.sub(r"\1%", text)
    text = _THOUSANDS_RE.sub(lambda m: m.group(1) + re.sub(r"[.,\u202f\u00a0]", "", m.group(2)), text)
    text = _DECIMAL_COMMA_RE.sub(".", text)
    return text


def _load_name_equivalences() -> list[tuple[str, str]]:
    if not NAME_EQUIV.exists():
        return []
    with NAME_EQUIV.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    # expected columns: variant, canonical (user-approved only)
    return sorted(((r["variant"], r["canonical"]) for r in rows), key=lambda p: -len(p[0]))


_NAMES = _load_name_equivalences()


def fold_diacritics_and_names(text: str) -> str:
    """Remove diacritics (Turkish dotless i -> i, İ -> I, ş -> s, š -> s,
    ...) and apply approved name equivalences. Case is kept."""
    for variant, canonical in _NAMES:
        text = re.sub(rf"\b{re.escape(variant)}\b", canonical, text)
    text = text.replace("ı", "i").replace("İ", "I")
    text = unicodedata.normalize("NFD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    return unicodedata.normalize("NFC", text)


def names_folded_count() -> int:
    return len(_NAMES)
