"""Evaluation sets: FLORES-200 devtest (general) and verified AKT pairs
(archaeology). Kept separate; never mixed or used for tuning."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from ftmt.data.flores import load_pairs

ROOT = Path(__file__).resolve().parents[2]
AKT_TEST_SET = ROOT / "data" / "processed" / "test_set.csv"

SETS = ("general", "archaeology")
DIRECTIONS = ("tr-en", "en-tr")


def load_set(name: str) -> pd.DataFrame:
    """Columns: id, en, tr."""
    if name == "general":
        en, tr = load_pairs("devtest")
        assert len(en) == len(tr) == 1012
        return pd.DataFrame({"id": [f"flores_{i:04d}" for i in range(len(en))], "en": en, "tr": tr})
    if name == "archaeology":
        d = pd.read_csv(AKT_TEST_SET, dtype=str, keep_default_na=False)
        return pd.DataFrame({"id": d["id"], "en": d["english"], "tr": d["turkish"]})
    raise ValueError(name)


def source_and_reference(df: pd.DataFrame, direction: str) -> tuple[list[str], list[str]]:
    src, tgt = direction.split("-")
    return df[src].tolist(), df[tgt].tolist()
