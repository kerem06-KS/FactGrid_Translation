"""Speed and peak-memory test, translation cache OFF.

Same 50 sentences for every model: a fixed random sample (seed 42) of
FLORES-200 devtest line numbers; each direction uses that line's source
side. Each model runs in its own fresh process under macOS
`/usr/bin/time -l`, which reports the process's "peak memory footprint"
(includes memory the GPU/MPS uses on Apple Silicon's shared memory;
includes model loading). Seconds/sentence = wall time to translate the 50
sentences after loading and one untimed warm-up sentence from the FLORES
dev split, divided by 50. Same batch sizes as the main run.

Repeated --repeats times (default 3) in rounds (all models once, then
again), always one model process at a time, offline (HF_HUB_OFFLINE=1).
Swap in use before each run is recorded, since heavy swapping slows models.
Reports median and range (min-max) per model and direction.

Usage:
    .venv/bin/python src/run_speed_test.py [--repeats 3]
    .venv/bin/python src/run_speed_test.py --worker KEY   # internal
Writes results/speed_memory.csv (summary) and results/speed_memory_runs.csv (each run).
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import random
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "speed_memory.csv"            # summary: median and range
RUNS_OUT = ROOT / "results" / "speed_memory_runs.csv"  # every individual run
N_SENTENCES = 50
SEED = 42


def sample_ids() -> list[int]:
    return sorted(random.Random(SEED).sample(range(1012), N_SENTENCES))


def worker(key: str) -> None:
    import torch

    from ftmt.data.flores import load_pairs
    from ftmt.models import LOCAL_MODELS
    from ftmt.preprocess import preprocess_batch
    from ftmt.translators.hf import HFTranslator

    config, directions = LOCAL_MODELS[key]
    en, tr = load_pairs("devtest")
    dev_en, dev_tr = load_pairs("dev")
    ids = sample_ids()
    t_load = time.time()
    translator = HFTranslator(config, cache=None)
    translator._load()
    load_s = time.time() - t_load
    for direction in directions:
        src_lang, tgt_lang = direction.split("-")
        pool = {"en": en, "tr": tr}[src_lang]
        warm = {"en": dev_en, "tr": dev_tr}[src_lang][0]
        texts, _ = preprocess_batch([pool[i] for i in ids])
        translator.translate([warm], src_lang, tgt_lang)
        if translator.device == "mps":
            torch.mps.synchronize()
        t0 = time.time()
        out = translator.translate(texts, src_lang, tgt_lang)
        if translator.device == "mps":
            torch.mps.synchronize()
        dt = time.time() - t0
        print("RESULT " + json.dumps({
            "model": key, "model_id": config.model_id, "direction": direction,
            "n_sentences": len(texts), "seconds_total": round(dt, 2),
            "seconds_per_sentence": round(dt / len(texts), 3),
            "load_seconds": round(load_s, 1), "device": translator.device,
            "batch_size": config.batch_size, "empty_outputs": sum(1 for o in out if not o.strip()),
        }), flush=True)


def swap_used_gb() -> float | None:
    out = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
    m = re.search(r"used = ([\d.]+)M", out)
    return round(float(m.group(1)) / 1024, 2) if m else None


def run_once(key: str, repeat: int) -> list[dict]:
    swap_before = swap_used_gb()
    proc = subprocess.run(
        ["/usr/bin/time", "-l", sys.executable, __file__, "--worker", key],
        capture_output=True, text=True, env={**os.environ, "HF_HUB_OFFLINE": "1"},
    )
    if proc.returncode != 0:
        print(proc.stderr[-3000:])
        raise SystemExit(f"{key} failed (repeat {repeat})")
    m = re.search(r"(\d+)\s+peak memory footprint", proc.stderr)
    r = re.search(r"(\d+)\s+maximum resident set size", proc.stderr)
    rows = []
    for line in proc.stdout.splitlines():
        if line.startswith("RESULT "):
            row = {"repeat": repeat, **json.loads(line[7:])}
            row["peak_memory_footprint_gb"] = round(int(m.group(1)) / 1e9, 2) if m else None
            row["max_rss_gb"] = round(int(r.group(1)) / 1e9, 2) if r else None
            row["swap_used_before_gb"] = swap_before
            rows.append(row)
            print(row, flush=True)
    return rows


def main(repeats: int) -> None:
    import pandas as pd

    from ftmt.models import LOCAL_MODELS

    rows = []
    # Rounds: every model once, then again -- one model process at a time.
    for rep in range(1, repeats + 1):
        for key in LOCAL_MODELS:
            rows.extend(run_once(key, rep))
    runs = pd.DataFrame(rows)
    runs["machine"] = f"{platform.machine()} macOS {platform.mac_ver()[0]}"
    runs["date"] = time.strftime("%Y-%m-%d")
    runs.to_csv(RUNS_OUT, index=False)

    g = runs.groupby(["model", "model_id", "direction"], sort=False)
    summary = g.agg(
        n_repeats=("repeat", "count"), n_sentences=("n_sentences", "first"),
        batch_size=("batch_size", "first"), device=("device", "first"),
        seconds_per_sentence_median=("seconds_per_sentence", "median"),
        seconds_per_sentence_min=("seconds_per_sentence", "min"),
        seconds_per_sentence_max=("seconds_per_sentence", "max"),
        peak_memory_gb_median=("peak_memory_footprint_gb", "median"),
        peak_memory_gb_min=("peak_memory_footprint_gb", "min"),
        peak_memory_gb_max=("peak_memory_footprint_gb", "max"),
        swap_used_before_gb_max=("swap_used_before_gb", "max"),
        empty_outputs_max=("empty_outputs", "max"),
    ).reset_index()
    summary["machine"] = runs["machine"].iloc[0]
    summary["date"] = runs["date"].iloc[0]
    summary["sentence_line_numbers"] = ",".join(map(str, sample_ids()))
    summary.to_csv(OUT, index=False)
    print(summary.drop(columns=["sentence_line_numbers"]).to_string(index=False))
    print(f"Wrote {OUT} and {RUNS_OUT}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker")
    ap.add_argument("--repeats", type=int, default=3)
    a = ap.parse_args()
    worker(a.worker) if a.worker else main(a.repeats)
