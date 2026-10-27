"""Phase 1 step: test whether number masking helps or hurts quality.

Runs the FLORES *dev* split (never devtest -- that's the held-out
evaluation set) through one model with masking off and on, and
compares chrF++ against the dev split's own reference translations.
Only a subset of sentences that actually contain digits is used,
since masking can't change anything otherwise.

This determines the project-wide default for number masking
(currently off); it does not evaluate any model for the main
experiment.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import sacrebleu

from ftmt.cache import TranslationCache
from ftmt.data.flores import load_pairs
from ftmt.preprocess import mask_numbers, unmask_numbers
from ftmt.translators.hf import HFTranslator, HFTranslatorConfig

HAS_DIGIT = re.compile(r"\d")


def main() -> None:
    en_dev, tr_dev = load_pairs("dev")
    # Keep only sentences where the TR source contains a digit (tr->en
    # direction is where the suffix-attachment risk is, e.g. "9'da").
    idx = [i for i, t in enumerate(tr_dev) if HAS_DIGIT.search(t)]
    print(f"{len(idx)} / {len(tr_dev)} dev sentences contain a digit")
    sample_idx = idx[:40]
    tr_src = [tr_dev[i] for i in sample_idx]
    en_ref = [en_dev[i] for i in sample_idx]

    cache = TranslationCache()
    config = HFTranslatorConfig(
        model_id="Helsinki-NLP/opus-mt-tc-big-tr-en",
        family="marian",
        settings_reason="number masking dev-split test",
    )
    translator = HFTranslator(config, cache=cache)

    # Unmasked (preprocessing as normal, masking off)
    unmasked_out = translator.translate(tr_src, "tr", "en")

    # Masked
    masked_inputs = []
    numbers_list = []
    for t in tr_src:
        m, n = mask_numbers(t)
        masked_inputs.append(m)
        numbers_list.append(n)
    masked_raw_out = translator.translate(masked_inputs, "tr", "en")
    masked_out = [unmask_numbers(o, n) for o, n in zip(masked_raw_out, numbers_list)]

    chrf = sacrebleu.CHRF(word_order=2)
    score_unmasked = chrf.corpus_score(unmasked_out, [en_ref])
    score_masked = chrf.corpus_score(masked_out, [en_ref])

    print(f"\nModel: {config.model_id}, {len(tr_src)} sentences with digits (FLORES dev split)")
    print(f"chrF++ WITHOUT number masking: {score_unmasked.score:.2f}")
    print(f"chrF++ WITH number masking:    {score_masked.score:.2f}")

    print("\nExamples (source | unmasked output | masked output | reference):")
    for i in range(min(8, len(tr_src))):
        print(f"- SRC: {tr_src[i]}")
        print(f"  UNMASKED: {unmasked_out[i]}")
        print(f"  MASKED:   {masked_out[i]}")
        print(f"  REF:      {en_ref[i]}")
        print()

    cache.close()


if __name__ == "__main__":
    main()
