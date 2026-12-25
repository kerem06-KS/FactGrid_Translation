"""Translate both evaluation sets in both directions with every local model.

Resumable: every finished sentence is stored in the SQLite translation
cache (data/cache/translations.sqlite3) as soon as its batch finishes, and
each finished (model, set, direction) writes its output CSV. Rerunning
the same command skips finished files and cached sentences, so an
interrupted run continues where it stopped. Batches are fixed slices of
the full sentence list, so a resumed run feeds the model the same batches
as an uninterrupted one.

Nothing is sent to any outside service. Model settings come from
ftmt/models.py (unchanged since Phase 1).

A batch that raises is retried one sentence at a time; a sentence that
still fails is written as an empty translation with failed=True and is
NOT cached (it counts against the model in scoring).

Outputs (git-ignored, contain book text): data/outputs/translations/{set}/{model}_{direction}.csv

Usage:
    .venv/bin/python src/run_translate_eval.py [--models KEY ...] [--sets general archaeology]
"""
from __future__ import annotations

import argparse
import gc
import logging
import sys
import time
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).parent))

from ftmt.cache import TranslationCache
from ftmt.eval_data import SETS, load_set, source_and_reference
from ftmt.models import LOCAL_MODELS
from ftmt.preprocess import preprocess_batch
from ftmt.translators.hf import HFTranslator

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "outputs" / "translations"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)
logger = logging.getLogger("translate_eval")


def out_path(set_name: str, model_key: str, direction: str) -> Path:
    return OUT_DIR / set_name / f"{model_key}_{direction}.csv"


def translate_all(tr: HFTranslator, texts: list[str], src: str, tgt: str) -> tuple[list[str], list[bool]]:
    bs = tr.config.batch_size
    outputs: list[str] = []
    failed: list[bool] = []
    for start in range(0, len(texts), bs):
        chunk = texts[start:start + bs]
        try:
            res = tr.translate(chunk, src, tgt)
            outputs.extend(res)
            failed.extend([False] * len(res))
        except Exception as exc:  # noqa: BLE001
            logger.error("batch %d failed (%s); retrying one by one", start, exc)
            for t in chunk:
                try:
                    outputs.append(tr.translate([t], src, tgt)[0])
                    failed.append(False)
                except Exception as exc2:  # noqa: BLE001
                    logger.error("sentence failed (%s): %.60s", exc2, t)
                    outputs.append("")
                    failed.append(True)
        done = min(start + bs, len(texts))
        if done % (bs * 10) < bs or done == len(texts):
            logger.info("  %d/%d", done, len(texts))
    return outputs, failed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=list(LOCAL_MODELS))
    ap.add_argument("--sets", nargs="*", default=list(SETS))
    args = ap.parse_args()

    cache = TranslationCache()
    data = {s: load_set(s) for s in args.sets}
    for key in args.models:
        config, directions = LOCAL_MODELS[key]
        todo = [(s, d) for s in args.sets for d in directions if not out_path(s, key, d).exists()]
        if not todo:
            logger.info("%s: all outputs present, skipping", key)
            continue
        translator = HFTranslator(config, cache=cache)
        for set_name, direction in todo:
            src_lang, tgt_lang = direction.split("-")
            sources, refs = source_and_reference(data[set_name], direction)
            prepared, _ = preprocess_batch(sources, use_number_masking=False)
            logger.info("%s %s %s: %d sentences", key, set_name, direction, len(prepared))
            t0 = time.time()
            hyps, failed = translate_all(translator, prepared, src_lang, tgt_lang)
            logger.info("%s %s %s done in %.0fs", key, set_name, direction, time.time() - t0)
            df = pd.DataFrame({
                "id": data[set_name]["id"], "source": prepared, "reference": refs,
                "translation": hyps, "failed": failed,
            })
            p = out_path(set_name, key, direction)
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_suffix(".tmp")
            df.to_csv(tmp, index=False)
            tmp.replace(p)
        logger.info("%s truncated inputs: %d", key, translator.truncated_count)
        del translator
        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
    cache.close()


if __name__ == "__main__":
    main()
