"""Build data/processed/test_set.csv from the user-verified AKT pilot.

Takes only rows where verified == "Yes". For each side, the user's
corrected_ text is used when filled, the original aligned text otherwise.
Nothing is generated or changed here beyond NFC normalization.

Usage:
    .venv/bin/python src/build_test_set.py [--expected 98]
"""
from __future__ import annotations

import argparse
import sys
import unicodedata
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REVIEW = ROOT / "data" / "review" / "akt6e_pilot_review.csv"
OUT = ROOT / "data" / "processed" / "test_set.csv"


def pick(original: str, corrected: str) -> tuple[str, bool]:
    corrected = corrected.strip()
    if corrected:
        return unicodedata.normalize("NFC", corrected), True
    return unicodedata.normalize("NFC", original.strip()), False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--expected", type=int, default=98)
    args = ap.parse_args()

    df = pd.read_csv(REVIEW, dtype=str, keep_default_na=False)
    verified = df[df["verified"].str.strip().str.lower() == "yes"]
    if len(verified) != args.expected:
        print(f"STOP: {len(verified)} verified rows, expected {args.expected}")
        return 1

    rows = []
    for r in verified.itertuples(index=False):
        tr, tr_fixed = pick(r.turkish, r.corrected_turkish)
        en, en_fixed = pick(r.english, r.corrected_english)
        if not tr or not en:
            print(f"STOP: empty text in {r.id}")
            return 1
        rows.append({
            "id": r.id, "page_en": r.page_en, "page_tr": r.page_tr,
            "turkish": tr, "english": en, "alignment_type": r.alignment_type,
            "turkish_corrected": tr_fixed, "english_corrected": en_fixed,
        })
    out = pd.DataFrame(rows)
    if out["id"].duplicated().any():
        print("STOP: duplicate ids")
        return 1
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)
    print(f"Wrote {OUT} ({len(out)} pairs; corrected TR {out.turkish_corrected.sum()}, "
          f"corrected EN {out.english_corrected.sum()})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
