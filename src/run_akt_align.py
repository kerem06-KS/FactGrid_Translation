"""Phase 2 step: align AKT 6e EN/TR sentences (paragraph pass, then
sentence pass within each matched paragraph group), and write a
stratified ~100-pair pilot review CSV for the user to verify.

Usage:
    .venv/bin/python src/run_akt_align.py
"""
from __future__ import annotations

import csv
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from ftmt.akt.align import AlignedGroup, embed, monotonic_align
from ftmt.akt.sentences import Sentence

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

    en_para_groups = paragraph_groups(en_sents)
    tr_para_groups = paragraph_groups(tr_sents)
    print(f"EN paragraphs: {len(en_para_groups)}, TR paragraphs: {len(tr_para_groups)}")

    # Paragraph-level embeddings: mean of each paragraph's sentence embeddings.
    print("Embedding sentences for paragraph-level alignment...")
    en_sent_embs_for_para = embed([en_sents[i].text for i in range(len(en_sents))])
    tr_sent_embs_for_para = embed([tr_sents[i].text for i in range(len(tr_sents))])

    import numpy as np

    en_para_embs = np.stack(
        [en_sent_embs_for_para[idxs].mean(axis=0) for idxs in en_para_groups]
    )
    en_para_embs /= np.linalg.norm(en_para_embs, axis=1, keepdims=True)
    tr_para_embs = np.stack(
        [tr_sent_embs_for_para[idxs].mean(axis=0) for idxs in tr_para_groups]
    )
    tr_para_embs /= np.linalg.norm(tr_para_embs, axis=1, keepdims=True)

    print("Aligning paragraphs...")
    para_alignment = monotonic_align(en_para_embs, tr_para_embs, max_merge=3)
    n_unmatched_para = sum(1 for g in para_alignment if g.alignment_type == "unmatched")
    matched_para_alignment = [g for g in para_alignment if g.alignment_type != "unmatched"]
    print(
        f"Paragraph alignment: {len(para_alignment)} groups total, "
        f"{n_unmatched_para} unmatched (dropped), {len(matched_para_alignment)} usable"
    )
    low_conf_para = [g for g in matched_para_alignment if g.confidence < 0.5]
    print(f"  {len(low_conf_para)} matched paragraph groups with confidence < 0.5 (weak match)")

    # Sentence-level alignment within each matched paragraph group.
    all_sentence_groups: list[tuple[AlignedGroup, list[int], list[int]]] = []  # (group, en_sent_idx, tr_sent_idx)
    for para_group in matched_para_alignment:
        en_sent_idx: list[int] = []
        for p_idx in para_group.en_indices:
            en_sent_idx.extend(en_para_groups[p_idx])
        tr_sent_idx: list[int] = []
        for p_idx in para_group.tr_indices:
            tr_sent_idx.extend(tr_para_groups[p_idx])

        en_local_embs = en_sent_embs_for_para[en_sent_idx]
        tr_local_embs = tr_sent_embs_for_para[tr_sent_idx]
        sent_alignment = monotonic_align(en_local_embs, tr_local_embs, max_merge=2)
        for sg in sent_alignment:
            if sg.alignment_type == "unmatched":
                continue  # a sentence with no counterpart within this paragraph group -- not a pair
            global_en = [en_sent_idx[k] for k in sg.en_indices]
            global_tr = [tr_sent_idx[k] for k in sg.tr_indices]
            all_sentence_groups.append((sg, global_en, global_tr))

    print(f"Sentence-level alignment: {len(all_sentence_groups)} pairs total")
    from collections import Counter

    type_counts = Counter(sg.alignment_type for sg, _, _ in all_sentence_groups)
    print(f"Alignment types: {dict(type_counts)}")

    # Build full candidate pair table.
    rows = []
    for i, (sg, en_idx, tr_idx) in enumerate(all_sentence_groups):
        en_text = " ".join(en_sents[k].text for k in en_idx)
        tr_text = " ".join(tr_sents[k].text for k in tr_idx)
        en_pages = sorted(set(en_sents[k].page for k in en_idx))
        tr_pages = sorted(set(tr_sents[k].page for k in tr_idx))
        length_bucket = "short" if len(en_text.split()) < 10 else ("long" if len(en_text.split()) > 30 else "medium")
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
