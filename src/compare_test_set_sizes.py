"""Compare archaeology results between two runs of run_score.py
(here: the 98-pair pilot test set vs the 359-pair expanded set).

Reads two scores.csv / bootstrap.csv pairs, writes
results/archaeology_98_vs_359.csv (scores, ranks, verdicts side by side;
no book text) and prints a markdown table.

Usage:
    .venv/bin/python src/compare_test_set_sizes.py OLD_RESULTS_DIR [NEW_RESULTS_DIR]
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def load(d: Path) -> pd.DataFrame:
    s = pd.read_csv(d / "scores.csv")
    s = s[s["set"] == "archaeology"].copy()
    s["rank"] = s.groupby("direction")["chrfpp"].rank(ascending=False, method="min").astype(int)
    b = pd.read_csv(d / "bootstrap.csv")
    b = b[b["set"] == "archaeology"]
    # chrF++ gap to the top model with its 95% range (top model: blank)
    gap = {(r.direction, r.other_model): f"{-r.chrfpp_diff:.2f} [{-r.chrfpp_ci_high:.2f}, {-r.chrfpp_ci_low:.2f}]"
           for r in b.itertuples()}
    s["gap_to_top"] = [gap.get((d, m), "top") for d, m in zip(s.direction, s.model)]
    return s[["direction", "model", "model_name", "n", "chrfpp", "bleu", "comet", "rank", "gap_to_top", "verdict"]]


def main() -> None:
    old_dir = Path(sys.argv[1])
    new_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "results"
    m = load(old_dir).merge(load(new_dir), on=["direction", "model", "model_name"], suffixes=("_old", "_new"))
    for k in ["chrfpp", "bleu", "comet"]:
        m[f"{k}_change"] = (m[f"{k}_new"] - m[f"{k}_old"]).round(2)
    m = m.sort_values(["direction", "rank_new"], ascending=[False, True])
    m.round(2).to_csv(ROOT / "results" / "archaeology_98_vs_359.csv", index=False)
    n_old, n_new = int(m["n_old"].iloc[0]), int(m["n_new"].iloc[0])
    print(f"| Direction | Model | chrF++ {n_old} -> {n_new} | BLEU {n_old} -> {n_new} | COMET {n_old} -> {n_new} | "
          f"Rank | Gap to top ({n_new}) | Verdict {n_old} -> {n_new} |")
    print("|---|---|---|---|---|---|---|---|")
    for r in m.itertuples():
        print(f"| {r.direction} | {r.model_name} | {r.chrfpp_old:.1f} -> {r.chrfpp_new:.1f} ({r.chrfpp_change:+.1f}) | "
              f"{r.bleu_old:.1f} -> {r.bleu_new:.1f} ({r.bleu_change:+.1f}) | {r.comet_old:.1f} -> {r.comet_new:.1f} ({r.comet_change:+.1f}) | "
              f"{r.rank_old} -> {r.rank_new} | {r.gap_to_top_new} | {r.verdict_old} -> {r.verdict_new} |")


if __name__ == "__main__":
    main()
