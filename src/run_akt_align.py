"""Phase 2 step: align AKT 6e EN/TR sentences in one monotonic pass
over the whole introduction, and write a stratified ~100-pair pilot
review CSV for the user to verify.

Usage:
    .venv/bin/python src/run_akt_align.py [--skip-pilot]
"""
from __future__ import annotations

import csv
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np

from ftmt.akt.align import AlignedGroup, chance_baseline, embed, monotonic_align
from ftmt.akt.sentences import Sentence
from ftmt.akt.words import word_count

INTERIM_DIR = Path(__file__).parent.parent / "data" / "interim"
REVIEW_DIR = Path(__file__).parent.parent / "data" / "review"
REVIEW_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42


def load_sentences(path: Path) -> list[Sentence]:
    out = []
    with open(path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            out.append(Sentence(page=int(row["page"]), paragraph_index=int(row["paragraph_index"]), text=row["text"]))
    return out


def paragraph_groups(sentences: list[Sentence]) -> list[list[int]]:
    """Return, for each paragraph_index in order of first appearance,
    the list of sentence indices belonging to it."""
    groups: dict[int, list[int]] = defaultdict(list)
    order: list[int] = []
    for idx, s in enumerate(sentences):
        if s.paragraph_index not in groups:
            order.append(s.paragraph_index)
        groups[s.paragraph_index].append(idx)
    return [groups[p] for p in order]


def main() -> None:
    en_sents = load_sentences(INTERIM_DIR / "akt6e_en_sentences.csv")
    tr_sents = load_sentences(INTERIM_DIR / "akt6e_tr_sentences.csv")
    print(f"Loaded {len(en_sents)} EN sentences, {len(tr_sents)} TR sentences")

    print("Embedding sentences...")
    en_embs = embed([s.text for s in en_sents])
    tr_embs = embed([s.text for s in tr_sents])
    en_words = [word_count(s.text) for s in en_sents]
    tr_words = [word_count(s.text) for s in tr_sents]

    baseline = chance_baseline(en_embs, tr_embs, en_words, tr_words)
    print(f"Chance baseline (sentence): {baseline:.3f}")

    print("Aligning all sentences in one pass...")
    alignment = monotonic_align(en_embs, tr_embs, en_words, tr_words, baseline, max_merge=2)
    all_sentence_groups = [(g, g.en_indices, g.tr_indices) for g in alignment if g.alignment_type != "unmatched"]
    n_un_en = sum(len(g.en_indices) for g in alignment if g.alignment_type == "unmatched")
    n_un_tr = sum(len(g.tr_indices) for g in alignment if g.alignment_type == "unmatched")
    print(f"Pairs: {len(all_sentence_groups)}; unmatched sentences: EN {n_un_en}, TR {n_un_tr}")
    from collections import Counter

    type_counts = Counter(sg.alignment_type for sg, _, _ in all_sentence_groups)
    print(f"Alignment types: {dict(type_counts)}")

    # Paragraph map derived from the sentence pairs (for review only):
    # which TR paragraphs each EN paragraph's sentences were paired into.
    para_map: dict[int, list] = defaultdict(lambda: [set(), []])
    for sg, en_idx, tr_idx in all_sentence_groups:
        for k in en_idx:
            entry = para_map[en_sents[k].paragraph_index]
            entry[0].update(tr_sents[m].paragraph_index for m in tr_idx)
            entry[1].append(sg.confidence)
    para_path = INTERIM_DIR / "akt6e_paragraph_map.csv"
    with open(para_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["en_paragraph", "tr_paragraphs", "n_pairs", "mean_confidence", "english_start", "turkish_start"])
        en_paras = paragraph_groups(en_sents)
        tr_first = {}
        for s in tr_sents:
            tr_first.setdefault(s.paragraph_index, s.text)
        for p_idx in sorted({s.paragraph_index for s in en_sents}):
            trs, confs = para_map.get(p_idx, [set(), []])
            first_en = next(s.text for s in en_sents if s.paragraph_index == p_idx)
            first_tr = tr_first[min(trs)] if trs else ""
            writer.writerow([p_idx, ",".join(map(str, sorted(trs))), len(confs),
                             round(float(np.mean(confs)), 4) if confs else "", first_en, first_tr])
    print(f"Wrote paragraph map to {para_path}")

    # Build full candidate pair table.
    rows = []
    for i, (sg, en_idx, tr_idx) in enumerate(all_sentence_groups):
        en_text = " ".join(en_sents[k].text for k in en_idx)
        tr_text = " ".join(tr_sents[k].text for k in tr_idx)
        en_pages = sorted(set(en_sents[k].page for k in en_idx))
        tr_pages = sorted(set(tr_sents[k].page for k in tr_idx))
        n_en_words = word_count(en_text)
        length_bucket = "short" if n_en_words < 10 else ("long" if n_en_words > 30 else "medium")
        has_name = any(
            w[0].isupper() for w in (en_text + " " + tr_text).split() if len(w) > 2
        )  # rough heuristic, refined only for stratification sampling below
        rows.append(
            {
                "id": f"akt6e_{i:04d}",
                "page_en": ",".join(map(str, en_pages)),
                "page_tr": ",".join(map(str, tr_pages)),
                "turkish": tr_text,
                "english": en_text,
                "confidence": round(sg.confidence, 4),
                "alignment_type": sg.alignment_type,
                "length_bucket": length_bucket,
                "has_name": has_name,
                "verified": "",
                "corrected_turkish": "",
                "corrected_english": "",
            }
        )

    full_path = INTERIM_DIR / "akt6e_candidate_pairs.csv"
    with open(full_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote all {len(rows)} candidate pairs to {full_path}")

    if "--skip-pilot" in sys.argv:
        print("--skip-pilot: pilot review CSV left unchanged")
        return

    # Stratified pilot sample (~100 pairs): spread across intro
    # thirds (by EN page), length buckets, with/without names.
    random.seed(SEED)
    max_page = max(int(r["page_en"].split(",")[0]) for r in rows)
    min_page = min(int(r["page_en"].split(",")[0]) for r in rows)

    def third(r):
        p = int(r["page_en"].split(",")[0])
        span = (max_page - min_page + 1) / 3
        return min(2, int((p - min_page) / span))

    strata = defaultdict(list)
    for r in rows:
        key = (third(r), r["length_bucket"], r["has_name"])
        strata[key].append(r)

    target_total = 100
    n_strata = len(strata)
    per_stratum = max(1, target_total // n_strata)
    pilot_rows = []
    for key, items in strata.items():
        random.shuffle(items)
        pilot_rows.extend(items[:per_stratum])
    # top up to ~100 if under, from remaining unused rows, prioritizing
    # non-1-1 alignment types so the user sees some of those too
    if len(pilot_rows) < target_total:
        used_ids = {r["id"] for r in pilot_rows}
        remaining = [r for r in rows if r["id"] not in used_ids]
        random.shuffle(remaining)
        pilot_rows.extend(remaining[: target_total - len(pilot_rows)])
    pilot_rows = pilot_rows[:target_total]
    pilot_rows.sort(key=lambda r: r["id"])

    non_11_in_pilot = sum(1 for r in pilot_rows if r["alignment_type"] != "1-1")
    print(f"Pilot sample: {len(pilot_rows)} pairs, {non_11_in_pilot} non-1-1 alignment type (flagged for your review)")

    pilot_path = REVIEW_DIR / "akt6e_pilot_review.csv"
    with open(pilot_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(pilot_rows[0].keys()))
        writer.writeheader()
        writer.writerows(pilot_rows)
    print(f"Wrote pilot review CSV to {pilot_path}")


if __name__ == "__main__":
    main()
