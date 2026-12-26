"""Score translations and build the results table (docs/model_scoring_rubric.md).

Reads data/outputs/translations/{set}/{model}_{direction}.csv,
results/speed_memory.csv (local models) and results/google_network_time.csv
(Google: network round-trip time, reported separately; the rubric does not
measure Google's speed or memory). General and archaeology sets are scored and
reported separately, never averaged.

Writes (no book text in these):
  results/scores.csv             raw chrF++/BLEU + secondary scores, failure counts
  results/bootstrap.csv          paired bootstrap: top model vs each other model
  results/results_table.md       the rubric's results table + verdicts
Writes (git-ignored, contains book text):
  data/outputs/worst_translations.csv   lowest sentence chrF++ per model/set/direction

Usage:
    .venv/bin/python src/run_score.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

from ftmt.eval_data import DIRECTIONS, SETS
from ftmt.models import DISPLAY_NAME, LOCAL_MODELS
from ftmt.scoring import (
    bleu_metric, chrf_metric, corpus_score, corpus_stats, fold_diacritics_and_names,
    names_folded_count, normalize_numbers, paired_bootstrap, paired_bootstrap_mean, score_from_stats, sentence_chrf,
)

ROOT = Path(__file__).resolve().parents[1]
GOOGLE = "google_cloud"
GOOGLE_ID = "Cloud Translation API v2 (Basic)"
TRANS = ROOT / "data" / "outputs" / "translations"
COMET_DIR = ROOT / "data" / "outputs" / "comet"  # from src/run_comet.py (.venv-comet)
RESULTS = ROOT / "results"
SET_LABEL = {"general": "General (FLORES-200 devtest)", "archaeology": "Archaeology (AKT 6e)"}


def model_directions(key: str) -> tuple[str, ...]:
    return DIRECTIONS if key == GOOGLE else LOCAL_MODELS[key][1]


def model_id(key: str) -> str:
    return GOOGLE_ID if key == GOOGLE else LOCAL_MODELS[key][0].model_id


def all_models() -> list[str]:
    """Local models plus Google when its outputs exist."""
    google_done = all((TRANS / s / f"{GOOGLE}_{d}.csv").exists() for s in SETS for d in DIRECTIONS)
    return list(LOCAL_MODELS) + ([GOOGLE] if google_done else [])


def load_runs(models: list[str]) -> dict:
    runs = {}
    for s in SETS:
        for key in models:
            for d in model_directions(key):
                p = TRANS / s / f"{key}_{d}.csv"
                if not p.exists():
                    raise SystemExit(f"missing {p}; run src/run_translate_eval.py first")
                df = pd.read_csv(p, dtype={"translation": str}, keep_default_na=False)
                df["failed"] = df["failed"].astype(str).str.lower() == "true"
                runs[(s, d, key)] = df
    return runs


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    full = all_models()
    ap.add_argument("--models", nargs="*", default=full,
                    help="score only these models (partial report; default all)")
    args = ap.parse_args()
    partial = set(args.models) != set(full)
    has_google = GOOGLE in args.models
    runs = load_runs(args.models)
    speed = pd.read_csv(RESULTS / "speed_memory.csv")
    chrf, bleu = chrf_metric(), bleu_metric()

    score_rows, boot_rows, worst_rows = [], [], []
    for (s, d, key), df in runs.items():
        hyps, refs = df["translation"].tolist(), df["reference"].tolist()
        src = df["source"].tolist()
        n_empty = sum(1 for h in hyps if not h.strip())
        ratio = [len(h) / max(len(x), 1) for h, x in zip(hyps, src)]
        nh = [normalize_numbers(h) for h in hyps]
        nr = [normalize_numbers(r) for r in refs]
        fh = [fold_diacritics_and_names(h) for h in hyps]
        fr = [fold_diacritics_and_names(r) for r in refs]
        score_rows.append({
            "set": s, "direction": d, "model": key, "model_name": DISPLAY_NAME[key],
            "model_id": model_id(key), "n": len(df),
            "chrfpp": corpus_score(chrf, hyps, refs), "bleu": corpus_score(bleu, hyps, refs),
            "chrfpp_numbers_normalized": corpus_score(chrf, nh, nr),
            "chrfpp_diacritics_names_folded": corpus_score(chrf, fh, fr),
            "failed": int(df["failed"].sum()), "empty": n_empty,
            "very_short_outputs": sum(r < 0.3 for r in ratio),
            "very_long_outputs": sum(r > 3.0 for r in ratio),
        })
        sc = sentence_chrf(hyps, refs)
        tmp = df.assign(sentence_chrfpp=sc, set=s, direction=d, model=key).nsmallest(5, "sentence_chrfpp")
        worst_rows.append(tmp)

    scores = pd.DataFrame(score_rows)
    # COMET (supporting): system score = mean segment score, shown x100
    comet_seg = {}
    for (s, d, key), df in runs.items():
        p = COMET_DIR / s / f"{key}_{d}.csv"
        if p.exists():
            c = pd.read_csv(p)
            assert c["id"].tolist() == df["id"].tolist(), p
            comet_seg[(s, d, key)] = c["comet"].to_numpy() * 100
    has_comet = len(comet_seg) == len(runs)
    scores["comet"] = [comet_seg[(s, d, m)].mean() if has_comet else float("nan")
                       for s, d, m in zip(scores.set, scores.direction, scores.model)]
    sp = speed.set_index(["model", "direction"])
    for col in ["batch_size", "n_repeats",
                "seconds_per_sentence_median", "seconds_per_sentence_min", "seconds_per_sentence_max",
                "peak_memory_gb_median", "peak_memory_gb_min", "peak_memory_gb_max"]:
        scores[col] = [sp.loc[(m, d), col] if (m, d) in sp.index else float("nan")
                       for m, d in zip(scores.model, scores.direction)]
    gnet = pd.read_csv(RESULTS / "google_network_time.csv") if has_google else None

    # sacrebleu metric signatures (exact metric configuration + version)
    signatures = pd.DataFrame([
        {"metric": "chrF++", "signature": str(chrf.get_signature())},
        {"metric": "BLEU", "signature": str(bleu.get_signature())},
    ])
    versions = pd.read_csv(RESULTS / "model_versions.csv")

    # verdicts per set x direction
    verdicts = {}
    for s in SETS:
        for d in DIRECTIONS:
            grp = scores[(scores.set == s) & (scores.direction == d)].sort_values("chrfpp", ascending=False)
            top = grp.iloc[0]["model"]
            ref_df = runs[(s, d, top)]
            refs = ref_df["reference"].tolist()
            st_c = {m: corpus_stats(chrf, runs[(s, d, m)]["translation"].tolist(), refs) for m in grp.model}
            st_b = {m: corpus_stats(bleu, runs[(s, d, m)]["translation"].tolist(), refs) for m in grp.model}
            # sanity: stats-based score equals sacrebleu corpus score
            assert abs(score_from_stats(chrf, st_c[top]) - grp.iloc[0]["chrfpp"]) < 1e-6
            not_separated = []
            for m in grp.model[1:]:
                bc = paired_bootstrap(chrf, st_c[top], st_c[m])
                bb = paired_bootstrap(bleu, st_b[top], st_b[m])
                bm = (paired_bootstrap_mean(comet_seg[(s, d, top)], comet_seg[(s, d, m)]) if has_comet
                      else {"diff": float("nan"), "ci_low": float("nan"), "ci_high": float("nan")})
                sep = bc["ci_low"] > 0
                if not sep:
                    not_separated.append(m)
                boot_rows.append({
                    "set": s, "direction": d, "top_model": top, "other_model": m,
                    "chrfpp_diff": bc["diff"], "chrfpp_ci_low": bc["ci_low"], "chrfpp_ci_high": bc["ci_high"],
                    "bleu_diff": bb["diff"], "bleu_ci_low": bb["ci_low"], "bleu_ci_high": bb["ci_high"],
                    "comet_diff": bm["diff"], "comet_ci_low": bm["ci_low"], "comet_ci_high": bm["ci_high"],
                    "comet_separated": bm["ci_low"] > 0 if has_comet else None,
                    "separated": sep,
                })
                verdicts[(s, d, m)] = "not separable from top" if not sep else "below top"
            if not_separated:
                verdicts[(s, d, top)] = "top, no clear winner"
            else:
                verdicts[(s, d, top)] = "winner"
            bleu_order = grp.sort_values("bleu", ascending=False).model.tolist()
            verdicts[(s, d, "_bleu_same")] = bleu_order == grp.model.tolist()
            verdicts[(s, d, "_bleu_top")] = bleu_order[0]
            comet_order = grp.sort_values("comet", ascending=False).model.tolist()
            verdicts[(s, d, "_comet_same")] = comet_order == grp.model.tolist()
            verdicts[(s, d, "_comet_order")] = comet_order
    scores["verdict"] = [verdicts[(s, d, m)] for s, d, m in zip(scores.set, scores.direction, scores.model)]
    scores = scores.sort_values(["set", "direction", "chrfpp"], ascending=[False, False, False])
    # partial reports go to git-ignored data/outputs/partial_* so results/ only ever holds the full run
    out_dir = ROOT / "data" / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = "partial_" if partial else ""
    res_dir = out_dir if partial else RESULTS
    scores.round(2).to_csv(res_dir / f"{prefix}scores.csv", index=False)
    pd.DataFrame(boot_rows).round(2).to_csv(res_dir / f"{prefix}bootstrap.csv", index=False)
    pd.concat(worst_rows).to_csv(out_dir / f"{prefix}worst_translations.csv", index=False)

    google_note = (f" Google = {GOOGLE_ID}, translations collected {gnet['date'].max()}; Google's speed and memory are not measured "
                   "(rubric) -- network time is shown separately below." if has_google else " Google not run in this round.")
    lines = ["# Results" + (" -- PARTIAL: " + ", ".join(args.models) if partial else ""), "",
             "Raw scores. chrF++ decides the winner; BLEU and COMET are supporting. " + ("COMET = Unbabel/wmt22-comet-da, mean segment score x100." if has_comet else "COMET not run.") + google_note,
             f"Speed: seconds per sentence, cache off, same 50 FLORES devtest sentences, median of {int(speed['n_repeats'].min())} runs [min-max], "
             f"each run a fresh process with one model at a time, {speed['machine'].iloc[0]}, {speed['date'].iloc[0]}. "
             "Batch = sentences per batch (unchanged from Phase 1). Peak memory = process peak memory footprint (incl. GPU/MPS, incl. loading), median [min-max].",
             "", "| Set | Direction | Model | chrF++ | BLEU | COMET | Sec/sentence | Batch | Peak memory | Verdict |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in scores.itertuples():
        if pd.isna(r.seconds_per_sentence_median):
            speed_cells = "not measured | - | not measured"
        else:
            speed_cells = (f"{r.seconds_per_sentence_median:.2f} [{r.seconds_per_sentence_min:.2f}-{r.seconds_per_sentence_max:.2f}] | {int(r.batch_size)} | "
                           f"{r.peak_memory_gb_median:.1f} GB [{r.peak_memory_gb_min:.1f}-{r.peak_memory_gb_max:.1f}]")
        lines.append(f"| {SET_LABEL[r.set]} | {r.direction} | {r.model_name} | {r.chrfpp:.1f} | {r.bleu:.1f} | " + (f"{r.comet:.1f}" if has_comet else "-") + " | "
                     f"{speed_cells} | {r.verdict} |")
    if has_google:
        lines += ["", "## Google network time (separate from local speed; not comparable)",
                  "Wall-clock seconds per request, one sentence per request, measured only when the text was actually sent "
                  "(cache hits excluded). Includes internet round trip and Google's queueing; depends on the network and the day, "
                  f"so it is not a speed measurement in the rubric's sense. Collected {gnet['date'].max()}.", "",
                  "| Set | Direction | Requests | Median s | Mean s | 10th-90th percentile s | Total s |", "|---|---|---|---|---|---|---|"]
        for g in gnet.itertuples():
            lines.append(f"| {SET_LABEL[g.set]} | {g.direction} | {g.n_requests} | {g.network_seconds_per_sentence_median:.2f} | "
                         f"{g.network_seconds_per_sentence_mean:.2f} | {g.network_seconds_p10:.2f}-{g.network_seconds_p90:.2f} | {g.network_seconds_total:.0f} |")
    lines += ["", "## Ranking agreement (BLEU and COMET vs chrF++)"]
    for s in SETS:
        for d in DIRECTIONS:
            same = verdicts[(s, d, "_bleu_same")]
            lines.append(f"- {SET_LABEL[s]}, {d}: " + ("BLEU ranks the models the same way." if same else
                         f"BLEU ranks them differently (BLEU top: {DISPLAY_NAME[verdicts[(s, d, '_bleu_top')]]})."))
            if has_comet:
                same_c = verdicts[(s, d, "_comet_same")]
                order = " > ".join(DISPLAY_NAME[m] for m in verdicts[(s, d, "_comet_order")])
                lines.append(f"- {SET_LABEL[s]}, {d}: " + ("COMET ranks the models the same way." if same_c else
                             f"COMET ranks them differently ({order})."))
    lines += ["", "## Secondary scores (chrF++, not the main result)",
              f"Name equivalences applied: {names_folded_count()} (only user-approved entries in config/name_equivalences.csv).", "",
              "| Set | Direction | Model | Raw | Numbers normalized | Diacritics/names folded |", "|---|---|---|---|---|---|"]
    for r in scores.itertuples():
        lines.append(f"| {SET_LABEL[r.set]} | {r.direction} | {r.model_name} | {r.chrfpp:.1f} | "
                     f"{r.chrfpp_numbers_normalized:.1f} | {r.chrfpp_diacritics_names_folded:.1f} |")
    lines += ["", "## Notes",
              f"- The archaeology set is one author, one book and one type of writing ({int(scores.loc[scores.set == 'archaeology', 'n'].max())} verified pairs).",
              "- Turkish was translated from English in both sets.",
              "- Helsinki tc-big is two separate checkpoints (tr-en and en-tr); opus-mt-tr-en is tr-en only.",
              "- Paired bootstrap: 1,000 resamples, seed 42, 95% range of (top − other); details in results/bootstrap.csv."]
    if has_google:
        lines += [f"- Google: official {GOOGLE_ID} (REST, format=text, explicit source/target), collected {gnet['date'].max()}. "
                  "Google does not publish a model version for v2, so the date is the only version record; a rerun on another day may differ."]
    lines += ["", "## Metric signatures (sacrebleu)"] + [f"- {r.metric}: `{r.signature}`" for r in signatures.itertuples()]
    lines += ["- COMET: Unbabel/wmt22-comet-da (revision below), unbabel-comet 2.2.7, mean segment score x100."]
    lines += ["", "## Model versions (Hugging Face commit hashes; results/model_versions.csv)",
              "| Model | Model ID | Config/tokenizer revision | Weights revision |", "|---|---|---|---|"]
    for v in versions.itertuples():
        wref = "" if v.weights_ref == "main" else f" ({v.weights_ref}, safetensors conversion; tensors identical to main's .bin)"
        lines.append(f"| {v.model} | {v.model_id} | `{v.config_tokenizer_revision}` | `{v.weights_revision}`{wref} |")
    if partial:
        print("(partial run: files not written to results/)")
        print("\n".join(lines))
        return
    signatures.to_csv(RESULTS / "metric_signatures.csv", index=False)
    (RESULTS / "results_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print()
    print(scores[["set", "direction", "model", "failed", "empty", "very_short_outputs", "very_long_outputs"]].to_string(index=False))


if __name__ == "__main__":
    main()
