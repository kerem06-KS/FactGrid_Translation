"""Record the exact Hugging Face revisions (commit hashes) of every model used.

Reads only the local Hugging Face cache (no network). For each model:
  - config/tokenizer revision = the cached `main` commit;
  - weights revision: when `main` has only pytorch_model.bin, transformers
    loads the automatic safetensors conversion from a refs/pr/N revision
    instead (verified 2026-12-25: tensors identical to the .bin; only tied
    embedding copies differ). Both are recorded.
  - weights_sha256 = the blob name of the weights file (LFS sha256).
Writes results/model_versions.csv.

Usage: .venv/bin/python src/record_versions.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

ROOT = Path(__file__).resolve().parents[1]
HUB = Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache" / "huggingface" / "hub"))
OUT = ROOT / "results" / "model_versions.csv"
COMET_MODEL = "Unbabel/wmt22-comet-da"


def resolve(model_id: str) -> dict:
    repo = HUB / f"models--{model_id.replace('/', '--')}"
    main = (repo / "refs" / "main").read_text().strip()
    main_snap = repo / "snapshots" / main
    weights_rev, weights_file, weights_ref = main, None, "main"
    for name in ("model.safetensors", "checkpoints/model.ckpt"):
        if (main_snap / name).exists():
            weights_file = name
            break
    if weights_file is None:
        for ref in sorted((repo / "refs" / "refs" / "pr").glob("*")) if (repo / "refs" / "refs" / "pr").exists() else []:
            rev = ref.read_text().strip()
            if (repo / "snapshots" / rev / "model.safetensors").exists():
                weights_rev, weights_file, weights_ref = rev, "model.safetensors", f"refs/pr/{ref.name}"
                break
    if weights_file is None and (main_snap / "pytorch_model.bin").exists():
        weights_file = "pytorch_model.bin"
    blob = os.readlink(repo / "snapshots" / weights_rev / weights_file)
    return {
        "model_id": model_id, "config_tokenizer_revision": main,
        "weights_revision": weights_rev, "weights_ref": weights_ref,
        "weights_file": weights_file, "weights_sha256": Path(blob).name,
    }


def main() -> None:
    import torch
    import transformers

    from ftmt.models import LOCAL_MODELS

    rows = []
    for key, (cfg, _) in LOCAL_MODELS.items():
        rows.append({"model": key, "role": "translation", **resolve(cfg.model_id),
                     "library": f"transformers {transformers.__version__}, torch {torch.__version__}"})
    rows.append({"model": "comet", "role": "metric (COMET)", **resolve(COMET_MODEL),
                 "library": "unbabel-comet 2.2.7 (.venv-comet, requirements-comet.txt)"})
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print(pd.DataFrame(rows)[["model", "config_tokenizer_revision", "weights_ref", "weights_revision"]].to_string(index=False))
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
