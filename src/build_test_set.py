"""Build data/processed/test_set.csv from the user-verified AKT review files.

Sources, in this order (the output keeps this order, so the first rows
are always the original pilot pairs, unchanged):
  1. data/review/akt6e_pilot_review.csv (the 100-pair pilot)
  2. data/review/akt6e_review_batch_NN_completed.xlsx (the user's completed
     review batches), read with the stdlib reader in ftmt/xlsx.py

Only rows where verified == "Yes" are taken ("No" and "Needs review" are
left out). config/akt_review_overrides.csv lists ids the user decided to
treat as No regardless of the file; it wins over the file. For each side
the user's corrected_ text is used when filled, the original aligned text
otherwise. Nothing is generated or changed beyond NFC normalization and
trimming surrounding whitespace.

Safety checks (stop on any failure):
  - each completed batch has exactly the ids of its blank batch file
    (data/review/akt6e_review_batch_NN.csv), and its original columns
    (turkish, english, pages, alignment_type) are unchanged from the blank;
  - no id appears twice across pilot and batches; every override id exists;
  - verified values are only Yes / No / Needs review (batches);
  - pilot and total counts match --expected-pilot / --expected.

Usage:
    .venv/bin/python src/build_test_set.py [--expected-pilot 98] [--expected 359]
"""
from __future__ import annotations

import argparse
import sys
import unicodedata
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

from ftmt.xlsx import read_xlsx

ROOT = Path(__file__).resolve().parents[1]
REVIEW_DIR = ROOT / "data" / "review"
PILOT = REVIEW_DIR / "akt6e_pilot_review.csv"
BATCHES = ["01", "02", "03"]
OVERRIDES = ROOT / "config" / "akt_review_overrides.csv"
OUT = ROOT / "data" / "processed" / "test_set.csv"
ORIGINAL_COLS = ["turkish", "english", "page_en", "page_tr", "alignment_type"]
BATCH_STATUSES = {"yes", "no", "needs review"}


class Stop(Exception):
    pass


def pick(original: str, corrected: str) -> tuple[str, bool]:
    corrected = corrected.strip()
    if corrected:
        return unicodedata.normalize("NFC", corrected), True
    return unicodedata.normalize("NFC", original.strip()), False


def to_rows(df: pd.DataFrame) -> list[dict]:
    rows = []
    for r in df.itertuples(index=False):
        tr, tr_fixed = pick(r.turkish, r.corrected_turkish)
        en, en_fixed = pick(r.english, r.corrected_english)
        if not tr or not en:
            raise Stop(f"empty text in {r.id}")
        # "corrected" = the reviewer's text differs from the original (a batch
        # reviewer may have copied unchanged text into the corrected_ column)
        rows.append({
            "id": r.id, "page_en": r.page_en, "page_tr": r.page_tr,
            "turkish": tr, "english": en, "alignment_type": r.alignment_type,
            "turkish_corrected": tr_fixed and tr != unicodedata.normalize("NFC", r.turkish.strip()),
            "english_corrected": en_fixed and en != unicodedata.normalize("NFC", r.english.strip()),
        })
    return rows


def is_yes(s: pd.Series) -> pd.Series:
    return s.str.strip().str.lower() == "yes"


def load_batch(n: str) -> pd.DataFrame:
    done = read_xlsx(REVIEW_DIR / f"akt6e_review_batch_{n}_completed.xlsx")
    blank = pd.read_csv(REVIEW_DIR / f"akt6e_review_batch_{n}.csv", dtype=str, keep_default_na=False)
    if sorted(done["id"]) != sorted(blank["id"]):
        raise Stop(f"batch {n}: ids differ from the blank batch file")
    m = done.merge(blank, on="id", suffixes=("", "_blank"))
    for c in ORIGINAL_COLS:
        diff = m.loc[m[c] != m[c + "_blank"], "id"].tolist()
        if diff:
            raise Stop(f"batch {n}: original column {c} changed in {diff[:5]}")
    bad = set(done["verified"].str.strip().str.lower()) - BATCH_STATUSES
    if bad:
        raise Stop(f"batch {n}: unexpected verified values {bad}")
    return done


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--expected-pilot", type=int, default=98)
    ap.add_argument("--expected", type=int, default=359)
    args = ap.parse_args()
    try:
        pilot = pd.read_csv(PILOT, dtype=str, keep_default_na=False)
        pilot_yes = pilot[is_yes(pilot["verified"])]
        if len(pilot_yes) != args.expected_pilot:
            raise Stop(f"{len(pilot_yes)} verified pilot rows, expected {args.expected_pilot}")

        batches = pd.concat([load_batch(n) for n in BATCHES], ignore_index=True)
        overrides = pd.read_csv(OVERRIDES, dtype=str, keep_default_na=False)
        no_ids = set(overrides.loc[overrides["decision"].str.strip().str.lower() == "no", "id"])
        all_ids = pd.concat([pilot["id"], batches["id"]])
        if all_ids.duplicated().any():
            raise Stop(f"duplicate ids: {all_ids[all_ids.duplicated()].tolist()[:5]}")
        missing = no_ids - set(all_ids)
        if missing:
            raise Stop(f"override ids not found: {sorted(missing)}")
        if no_ids & set(pilot["id"]):
            raise Stop("an override would change the original pilot pairs")
        batch_yes = batches[is_yes(batches["verified"]) & ~batches["id"].isin(no_ids)]

        out = pd.DataFrame(to_rows(pilot_yes) + to_rows(batch_yes))
        if len(out) != args.expected:
            raise Stop(f"{len(out)} pairs, expected {args.expected}")
    except Stop as exc:
        print(f"STOP: {exc}")
        return 1

    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)
    n_over = int((is_yes(batches["verified"]) & batches["id"].isin(no_ids)).sum())
    print(f"Wrote {OUT} ({len(out)} pairs = pilot {len(pilot_yes)} + batches {len(batch_yes)}; "
          f"batch rows set to No by overrides: {n_over}; "
          f"corrected TR {int(out.turkish_corrected.sum())}, corrected EN {int(out.english_corrected.sum())})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
