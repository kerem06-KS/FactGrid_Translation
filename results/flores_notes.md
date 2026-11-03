# FLORES-200 general evaluation set — notes

**Source:** Meta's FLORES-200 devtest split, downloaded directly from
`dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz` (not the Hugging
Face copies, which are gated). License: CC-BY-SA-4.0.

**Size:** 1,012 line-aligned English/Turkish sentence pairs (`eng_Latn.devtest`,
`tur_Latn.devtest`). A separate 997-pair `dev` split exists and is used only
for choosing non-default model settings (e.g. the number-masking test in
Phase 1), never for scoring.

**Alignment check:** 20 randomly sampled devtest pairs were read side by side
and all correctly correspond to the same sentence (see Phase 1 conversation
log). No systematic misalignment found.

**Direction limitation (recorded for research question 3):** FLORES
sentences were originally written in English and translated into Turkish by
professional translators. This means:
- en→tr translates from original English text.
- tr→en translates from Turkish that is itself a translation (translationese), which is generally an easier task than translating original Turkish. Any tr→en advantage on this set may partly reflect this, not just model quality.

**Contamination notes** (whether a model may have trained on this exact
benchmark):
- **NLLB-200** (`facebook/nllb-200-distilled-600M`): FLORES-200 is NLLB's own
  published benchmark; the *devtest* split is explicitly held out by Meta
  for evaluation and excluded from NLLB training data, per Meta's released
  documentation. Best effort to avoid contamination, but cannot be
  independently verified for certain from outside Meta.
- **MADLAD-400** (`google/madlad400-3b-mt`): Google's MADLAD paper reports
  FLORES devtest scores as a benchmark; same caveat as above.
- **Helsinki-NLP OPUS-MT models**: trained on OPUS parallel corpora; no
  published claim of using FLORES devtest specifically, but genuinely
  unknown without auditing the exact training data dump.
- **Google Translate** (official API): closed model, training data not
  published. Contamination status: **unknown** (this is an acceptable
  answer per the project rules, not a gap to fix).

None of this changes how FLORES is used here — it's still the general
benchmark for research questions 1 and 3 — but it's a caveat for how
confidently we can compare scores against each model's own published
numbers.
