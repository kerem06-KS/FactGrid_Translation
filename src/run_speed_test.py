"""Speed and peak-memory test, translation cache OFF.

Same 50 sentences for every model: a fixed random sample (seed 42) of
FLORES-200 devtest line numbers; each direction uses that line's source
side. Each model runs in its own fresh process under macOS
`/usr/bin/time -l`, which reports the process's "peak memory footprint"
(includes memory the GPU/MPS uses on Apple Silicon's shared memory;
includes model loading). Seconds/sentence = wall time to translate the 50
sentences after loading and one untimed warm-up sentence from the FLORES
dev split, divided by 50. Same batch sizes as the main run.

Usage:
    .venv/bin/python src/run_speed_test.py            # all models
    .venv/bin/python src/run_speed_test.py --worker KEY   # internal
Writes results/speed_memory.csv.
"""
from __future__ import annotations

import argparse
import json
import platform
import random
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "speed_memory.csv"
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


def main() -> None:
    import pandas as pd

    from ftmt.models import LOCAL_MODELS

    rows = []
    for key in LOCAL_MODELS:
        proc = subprocess.run(
            ["/usr/bin/time", "-l", sys.executable, __file__, "--worker", key],
            capture_output=True, text=True,
        )
        if proc.returncode != 0:
            print(proc.stderr[-3000:])
            raise SystemExit(f"{key} failed")
        m = re.search(r"(\d+)\s+peak memory footprint", proc.stderr)
        r = re.search(r"(\d+)\s+maximum resident set size", proc.stderr)
        peak = int(m.group(1)) if m else None
        rss = int(r.group(1)) if r else None
        for line in proc.stdout.splitlines():
            if line.startswith("RESULT "):
                row = json.loads(line[7:])
                row["peak_memory_footprint_gb"] = round(peak / 1e9, 2) if peak else None
                row["max_rss_gb"] = round(rss / 1e9, 2) if rss else None
                rows.append(row)
                print(row, flush=True)
    df = pd.DataFrame(rows)
    df["machine"] = f"{platform.machine()} {platform.mac_ver()[0]}"
    df["date"] = time.strftime("%Y-%m-%d")
    df["sentence_line_numbers"] = ",".join(map(str, sample_ids()))
    df.to_csv(OUT, index=False)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker")
    a = ap.parse_args()
    worker(a.worker) if a.worker else main()
