"""Align AKT 6e English and Turkish sentences using LaBSE embeddings.

Two passes, neither forcing a strict 1-1 match:
  1. Paragraph-level: match EN paragraphs to TR paragraphs in order
     (monotonic -- the introduction reads straight through in both
     languages), allowing a paragraph on one side to correspond to
     1 or 2 paragraphs on the other side (merges), using a simple
     dynamic-programming alignment over paragraph-embedding
     similarity (mean of the paragraph's sentence embeddings).
  2. Sentence-level: within each matched paragraph group, align
     sentences the same way (monotonic DP over sentence similarity),
     again allowing merges in either direction.

Every output pair carries a confidence score and an alignment_type
("1-1", "1-2", "2-1", "other") so non-1-1 and low-confidence pairs
can be flagged for manual review, per the approved change -- nothing
here is forced into a clean 1-1 shape.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sentence_transformers import SentenceTransformer

from ftmt.akt.sentences import Sentence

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
    """A matched group of EN items to TR items (sentences or
    paragraphs), 1 or more on each side, monotonic with the rest of
    the alignment."""
    en_indices: list[int]
    tr_indices: list[int]
    confidence: float

    @property
    def alignment_type(self) -> str:
        n_en, n_tr = len(self.en_indices), len(self.tr_indices)
        if n_en == 0 or n_tr == 0:
            return "unmatched"  # one side has no counterpart at all -- excluded from pairs, not a reviewable pair
        if n_en == 1 and n_tr == 1:
            return "1-1"
        if n_en == 1 and n_tr == 2:
            return "1-2"
        if n_en == 2 and n_tr == 1:
            return "2-1"
        return "other"


def _merge_adjacent_embeddings(embeddings: np.ndarray, group_sizes: list[int]) -> np.ndarray:
    """Given per-item embeddings and a partition into consecutive
    groups, return one embedding per group (mean, re-normalized)."""
    out = []
    i = 0
    for size in group_sizes:
        chunk = embeddings[i : i + size]
        mean = chunk.mean(axis=0)
        mean = mean / (np.linalg.norm(mean) + 1e-12)
        out.append(mean)
        i += size
    return np.stack(out)


def monotonic_align(
    en_embeddings: np.ndarray,
    tr_embeddings: np.ndarray,
    max_merge: int = 2,
) -> list[AlignedGroup]:
    """Monotonic alignment allowing up to `max_merge` consecutive
    items on one side to merge with 1 item on the other side (1-1,
    1-2, 2-1, ..., 1-max_merge, max_merge-1) -- the standard
    Gale-Church-style move set, EXCLUDING N-to-M merges for N,M>1 to
    keep this simple and inspectable. Also allows a 1-to-0 or 0-to-1
    "skip" move (an unmatched item on one side) with a fixed penalty,
    so the DP always has a valid path to (n_en, n_tr) even when the
    two sides have very different lengths -- without skips, a large
    length mismatch has no legal move sequence under a bounded
    max_merge and the DP gets stuck (this was a real bug: lopsided
    paragraph counts, e.g. 83 EN vs 207 TR, produced "empty" merged
    groups during backtracking).

    Dynamic programming over all (en, tr) prefix lengths, maximizing
    total similarity minus penalties for merges and skips.
    """
    n_en, n_tr = len(en_embeddings), len(tr_embeddings)
    NEG_INF = float("-inf")
    dp = [[NEG_INF] * (n_tr + 1) for _ in range(n_en + 1)]
    dp[0][0] = 0.0
    choice: dict[tuple[int, int], tuple[int, int]] = {}  # (i,j) -> (en_group_size, tr_group_size)

    MERGE_PENALTY = 0.02  # small penalty per extra merged item beyond 1-1
    SKIP_PENALTY = 0.3  # larger penalty for leaving an item unmatched -- only taken when no decent match exists

    for i in range(n_en + 1):
        for j in range(n_tr + 1):
            if dp[i][j] == NEG_INF:
                continue
            moves: list[tuple[int, int, float]] = []  # (en_take, tr_take, penalty)
            if i < n_en and j < n_tr:
                for en_take in range(1, max_merge + 1):
                    if i + en_take > n_en:
                        break
                    for tr_take in range(1, max_merge + 1):
                        if j + tr_take > n_tr:
                            break
                        if en_take > 1 and tr_take > 1:
                            continue
                        moves.append((en_take, tr_take, MERGE_PENALTY * (en_take + tr_take - 2)))
            if i < n_en:
                moves.append((1, 0, SKIP_PENALTY))  # unmatched EN item
            if j < n_tr:
                moves.append((0, 1, SKIP_PENALTY))  # unmatched TR item

            for en_take, tr_take, penalty in moves:
                if en_take == 0 and tr_take == 0:
                    continue
                if en_take > 0 and tr_take > 0:
                    en_emb = _merge_adjacent_embeddings(en_embeddings[i : i + en_take], [en_take])[0]
                    tr_emb = _merge_adjacent_embeddings(tr_embeddings[j : j + tr_take], [tr_take])[0]
                    sim = float(np.dot(en_emb, tr_emb))
                else:
                    sim = 0.0  # a skip move has no similarity term, only its penalty
                score = dp[i][j] + sim - penalty
                if score > dp[i + en_take][j + tr_take]:
                    dp[i + en_take][j + tr_take] = score
                    choice[(i + en_take, j + tr_take)] = (en_take, tr_take)

    # backtrack from (n_en, n_tr)
    groups: list[AlignedGroup] = []
    i, j = n_en, n_tr
    while i > 0 or j > 0:
        if (i, j) not in choice:
            raise RuntimeError(
                f"Alignment DP has no path to ({i}, {j}) -- this should not happen "
                f"since skip moves make every (i,j) reachable from (i-1,j) or (i,j-1); "
                f"this indicates a bug in monotonic_align, not an unusual input."
            )
        en_take, tr_take = choice[(i, j)]
        en_idx = list(range(i - en_take, i))
        tr_idx = list(range(j - tr_take, j))
        if en_take > 0 and tr_take > 0:
            en_emb = _merge_adjacent_embeddings(en_embeddings[i - en_take : i], [en_take])[0]
            tr_emb = _merge_adjacent_embeddings(tr_embeddings[j - tr_take : j], [tr_take])[0]
            conf = float(np.dot(en_emb, tr_emb))
        else:
            conf = 0.0  # unmatched item -- no counterpart to compare against
        groups.append(AlignedGroup(en_indices=en_idx, tr_indices=tr_idx, confidence=conf))
        i -= en_take
        j -= tr_take

    groups.reverse()
    return groups
