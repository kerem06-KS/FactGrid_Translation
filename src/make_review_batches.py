"""Split the AKT 6e candidate pairs not in the pilot into review files.

Takes every pair in data/interim/akt6e_candidate_pairs.csv whose id is
not in the 100-pair pilot (data/review/akt6e_pilot_review.csv), shuffles
them with seed 42 and writes files of up to 100 rows with the pilot's
columns: data/review/akt6e_review_batch_NN.csv. Review columns
(verified, corrected_turkish, corrected_english) are left empty. No
translation, no model output, nothing sent anywhere.

The pilot and data/processed/test_set.csv are not touched. Refuses to
overwrite an existing batch file (it may already hold review work).

Usage:
    .venv/bin/python src/make_review_batches.py [--size 100] [--seed 42]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CANDIDATES = ROOT / "data" / "interim" / "akt6e_candidate_pairs.csv"
PILOT = ROOT / "data" / "review" / "akt6e_pilot_review.csv"
OUT_DIR = ROOT / "data" / "review"
REVIEW_COLS = ["verified", "corrected_turkish", "corrected_english"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    cand = pd.read_csv(CANDIDATES, dtype=str, keep_default_na=False)
    pilot = pd.read_csv(PILOT, dtype=str, keep_default_na=False)
    assert cand["id"].is_unique
    assert list(cand.columns) == list(pilot.columns), "candidate and pilot columns differ"
    assert pilot["id"].isin(cand["id"]).all(), "pilot has ids not in the candidate list"

    rest = cand[~cand["id"].isin(pilot["id"])].copy()
    for c in REVIEW_COLS:
        rest[c] = ""
    rest = rest.sample(frac=1, random_state=args.seed).reset_index(drop=True)

    batches = [rest.iloc[i:i + args.size] for i in range(0, len(rest), args.size)]
    paths = [OUT_DIR / f"akt6e_review_batch_{n:02d}.csv" for n in range(1, len(batches) + 1)]
    existing = [p for p in paths if p.exists()]
    if existing:
        raise SystemExit(f"refusing to overwrite existing review files: {[p.name for p in existing]}")
    for b, p in zip(batches, paths):
        b.to_csv(p, index=False)
        print(f"{p.relative_to(ROOT)}: {len(b)} pairs, types {b['alignment_type'].value_counts().to_dict()}")
    print(f"{len(rest)} pairs not in the pilot -> {len(batches)} files (seed {args.seed})")


if __name__ == "__main__":
    main()
