"""Align AKT 6e English and Turkish sentences using LaBSE embeddings.

One monotonic pass over all sentences of the introduction (it reads
straight through in both languages). A group is 1-1, 1-2 or 2-1, or a
single sentence left unmatched; nothing is forced into a 1-1 shape.

Scoring: a matched group earns (similarity - baseline) x words, where
words = word_count of the group's EN text + TR text (ftmt.akt.words)
and baseline = chance_baseline(...). An unmatched sentence scores 0.
So a pair no better than chance costs points and is left unmatched,
and because the score grows with the text covered, a genuine second
sentence gets merged instead of dropped, while splitting a good merge
into two weaker pairs doesn't pay. (Earlier versions summed raw
similarity per group, which rewarded making many groups and gave no
credit for coverage; a separate paragraph pass shifted windows.)

Every output pair carries a confidence (its similarity) and an
alignment_type for manual review.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sentence_transformers import SentenceTransformer

_MODEL: SentenceTransformer | None = None


def _get_model() -> SentenceTransformer:
    global _MODEL
    if _MODEL is None:
        _MODEL = SentenceTransformer("sentence-transformers/LaBSE")
    return _MODEL


def embed(texts: list[str]) -> np.ndarray:
    model = _get_model()
    return model.encode(texts, show_progress_bar=False, normalize_embeddings=True)


def cosine_sim_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a, b are already L2-normalized (normalize_embeddings=True), so
    cosine similarity is just the dot product."""
    return a @ b.T


@dataclass
class AlignedGroup:
    en_indices: list[int]
    tr_indices: list[int]
    confidence: float

    @property
    def alignment_type(self) -> str:
        n_en, n_tr = len(self.en_indices), len(self.tr_indices)
        if n_en == 0 or n_tr == 0:
            return "unmatched"
        if n_en == 1 and n_tr == 1:
            return "1-1"
        if n_en == 1 and n_tr == 2:
            return "1-2"
        if n_en == 2 and n_tr == 1:
            return "2-1"
        return "other"


def _relative_positions(word_counts: list[int]) -> np.ndarray:
    """Midpoint of each item as a fraction of the whole text's words."""
    w = np.asarray(word_counts, dtype=float)
    return (np.cumsum(w) - w / 2) / w.sum()


CHANCE_MIN_GAP = 0.2
CHANCE_PERCENTILE = 95


def chance_baseline(
    en_embeddings: np.ndarray,
    tr_embeddings: np.ndarray,
    en_word_counts: list[int],
    tr_word_counts: list[int],
) -> float:
    """The similarity that unrelated EN/TR sentences reach by chance:
    the 95th percentile over pairs sitting more than 20% of the text
    apart (by word position), which can't be translations of each
    other since the introduction runs in the same order in both."""
    pe = _relative_positions(en_word_counts)
    pt = _relative_positions(tr_word_counts)
    sims = cosine_sim_matrix(en_embeddings, tr_embeddings)
    far = np.abs(pe[:, None] - pt[None, :]) > CHANCE_MIN_GAP
    return float(np.percentile(sims[far], CHANCE_PERCENTILE))


def _merged_embeddings(embeddings: np.ndarray, words: np.ndarray, k: int) -> np.ndarray:
    """Row i = word-count-weighted mean of items i..i+k-1, re-normalized."""
    n = len(embeddings)
    out = np.zeros((max(n - k + 1, 0), embeddings.shape[1]))
    for i in range(n - k + 1):
        w = words[i : i + k]
        m = (embeddings[i : i + k] * w[:, None]).sum(axis=0) / w.sum()
        out[i] = m / (np.linalg.norm(m) + 1e-12)
    return out


def monotonic_align(
    en_embeddings: np.ndarray,
    tr_embeddings: np.ndarray,
    en_words: list[int],
    tr_words: list[int],
    baseline: float,
    max_merge: int = 2,
) -> list[AlignedGroup]:
    """Best monotonic sequence of 1-k / k-1 groups (k <= max_merge) and
    single unmatched items, maximizing the sum over matched groups of
    (similarity - baseline) x (EN words + TR words)."""
    n_en, n_tr = len(en_embeddings), len(tr_embeddings)
    ew = np.maximum(np.asarray(en_words, dtype=float), 1.0)
    tw = np.maximum(np.asarray(tr_words, dtype=float), 1.0)
    ecum = np.concatenate([[0.0], np.cumsum(ew)])
    tcum = np.concatenate([[0.0], np.cumsum(tw)])

    shapes = [(1, 1)] + [(1, k) for k in range(2, max_merge + 1)] + [(k, 1) for k in range(2, max_merge + 1)]
    e_m = {k: _merged_embeddings(en_embeddings, ew, k) for k in range(1, max_merge + 1)}
    t_m = {k: _merged_embeddings(tr_embeddings, tw, k) for k in range(1, max_merge + 1)}
    sims = {(a, b): cosine_sim_matrix(e_m[a], t_m[b]) for a, b in shapes}

    NEG_INF = float("-inf")
    dp = np.full((n_en + 1, n_tr + 1), NEG_INF)
    dp[0, 0] = 0.0
    choice: dict[tuple[int, int], tuple[int, int]] = {}
    for i in range(n_en + 1):
        for j in range(n_tr + 1):
            cur = dp[i, j]
            if cur == NEG_INF:
                continue
            for a, b in shapes:
                if i + a > n_en or j + b > n_tr:
                    continue
                words = (ecum[i + a] - ecum[i]) + (tcum[j + b] - tcum[j])
                score = cur + (sims[(a, b)][i, j] - baseline) * words
                if score > dp[i + a, j + b]:
                    dp[i + a, j + b] = score
                    choice[(i + a, j + b)] = (a, b)
            for a, b in ((1, 0), (0, 1)):
                if i + a <= n_en and j + b <= n_tr and cur > dp[i + a, j + b]:
                    dp[i + a, j + b] = cur
                    choice[(i + a, j + b)] = (a, b)

    groups: list[AlignedGroup] = []
    i, j = n_en, n_tr
    while i > 0 or j > 0:
        a, b = choice[(i, j)]
        conf = float(sims[(a, b)][i - a, j - b]) if a and b else 0.0
        groups.append(AlignedGroup(list(range(i - a, i)), list(range(j - b, j)), conf))
        i -= a
        j -= b
    groups.reverse()
    return groups
