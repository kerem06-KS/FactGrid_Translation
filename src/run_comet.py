"""COMET (Unbabel/wmt22-comet-da) segment scores for the saved translations.

Runs in the separate COMET environment (requirements-comet.txt):
    .venv-comet/bin/python src/run_comet.py [--device mps|cpu] [--check N]

Scores existing files in data/outputs/translations/{set}/*.csv only --
nothing is re-translated. Runs fully offline (HF_HUB_OFFLINE=1) after the
one-time model download; no text leaves this machine.
Writes data/outputs/comet/{set}/{model}_{direction}.csv (id, comet), skipping files already done.
--check N: score the first N segments of one file on both MPS and CPU and
compare (sanity check), then exit.
"""
from __future__ import annotations

import argparse
import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from pathlib import Path  # noqa: E402

import pandas as pd  # noqa: E402
from comet import download_model, load_from_checkpoint  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TRANS = ROOT / "data" / "outputs" / "translations"
OUT = ROOT / "data" / "outputs" / "comet"
MODEL = "Unbabel/wmt22-comet-da"
BATCH = 16


def samples(df: pd.DataFrame) -> list[dict]:
    return [{"src": s, "mt": m, "ref": r} for s, m, r in zip(df.source, df.translation, df.reference)]


def predict(model, data, device):
    acc = "mps" if device == "mps" else "cpu"
    return model.predict(data, batch_size=BATCH, gpus=1, accelerator=acc, progress_bar=False).scores


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="mps")
    ap.add_argument("--check", type=int, default=0)
    a = ap.parse_args()
    model = load_from_checkpoint(download_model(MODEL))
    files = sorted(TRANS.glob("*/*.csv"))
    dfs = {f: pd.read_csv(f, keep_default_na=False) for f in files}
    total = sum(len(d) for d in dfs.values())
    print(f"{len(files)} files, {total} segments")

    if a.check:
        f = files[0]
        d = samples(dfs[f].head(a.check))
        s_mps, s_cpu = predict(model, d, "mps"), predict(model, d, "cpu")
        diff = max(abs(x - y) for x, y in zip(s_mps, s_cpu))
        print(f"check {f.name} n={a.check}: max |mps-cpu| = {diff:.5f}")
        return

    for f in files:
        out = OUT / f.parent.name / f.name
        if out.exists():
            continue
        df = dfs[f]
        scores = predict(model, samples(df), a.device)
        out.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"id": df.id, "comet": scores}).to_csv(out, index=False)
        print(f"{f.parent.name}/{f.name}: n={len(df)} mean={sum(scores) / len(scores):.4f}", flush=True)


if __name__ == "__main__":
    main()
