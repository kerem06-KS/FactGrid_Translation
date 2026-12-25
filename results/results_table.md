# Results (local models)

Raw scores. chrF++ decides the winner; BLEU and COMET are supporting. COMET = Unbabel/wmt22-comet-da, mean segment score x100. Google not run in this round.
Speed: seconds per sentence, cache off, same 50 FLORES devtest sentences, arm64 26.6.2, 2026-12-24. Peak memory = process peak memory footprint (incl. GPU/MPS, incl. loading).

| Set | Direction | Model | chrF++ | BLEU | COMET | Sec/sentence | Peak memory | Verdict |
|---|---|---|---|---|---|---|---|---|
| General (FLORES-200 devtest) | tr-en | MADLAD-400 3B | 62.5 | 39.1 | 89.5 | 4.76 | 9.6 GB | top, no clear winner |
| General (FLORES-200 devtest) | tr-en | Helsinki tc-big | 62.2 | 37.6 | 88.6 | 0.37 | 1.6 GB | not separable from top |
| General (FLORES-200 devtest) | tr-en | NLLB-200 600M | 60.4 | 36.7 | 88.1 | 1.56 | 6.2 GB | below top |
| General (FLORES-200 devtest) | tr-en | Helsinki opus-mt-tr-en | 57.1 | 31.6 | 87.0 | 0.26 | 2.0 GB | below top |
| General (FLORES-200 devtest) | en-tr | Helsinki tc-big | 59.5 | 31.5 | 88.9 | 0.38 | 1.6 GB | winner |
| General (FLORES-200 devtest) | en-tr | MADLAD-400 3B | 57.1 | 26.7 | 89.9 | 5.03 | 9.6 GB | below top |
| General (FLORES-200 devtest) | en-tr | NLLB-200 600M | 53.0 | 23.7 | 87.5 | 1.51 | 6.2 GB | below top |
| Archaeology (AKT 6e) | tr-en | MADLAD-400 3B | 57.3 | 33.3 | 85.3 | 4.76 | 9.6 GB | top, no clear winner |
| Archaeology (AKT 6e) | tr-en | Helsinki tc-big | 57.2 | 33.7 | 84.4 | 0.37 | 1.6 GB | not separable from top |
| Archaeology (AKT 6e) | tr-en | NLLB-200 600M | 56.9 | 33.5 | 84.4 | 1.56 | 6.2 GB | not separable from top |
| Archaeology (AKT 6e) | tr-en | Helsinki opus-mt-tr-en | 53.2 | 28.4 | 82.7 | 0.26 | 2.0 GB | below top |
| Archaeology (AKT 6e) | en-tr | Helsinki tc-big | 53.2 | 25.6 | 83.3 | 0.38 | 1.6 GB | top, no clear winner |
| Archaeology (AKT 6e) | en-tr | MADLAD-400 3B | 51.9 | 20.0 | 84.6 | 5.03 | 9.6 GB | not separable from top |
| Archaeology (AKT 6e) | en-tr | NLLB-200 600M | 48.2 | 18.9 | 82.9 | 1.51 | 6.2 GB | below top |

## Ranking agreement (BLEU and COMET vs chrF++)
- General (FLORES-200 devtest), tr-en: BLEU ranks the models the same way.
- General (FLORES-200 devtest), tr-en: COMET ranks the models the same way.
- General (FLORES-200 devtest), en-tr: BLEU ranks the models the same way.
- General (FLORES-200 devtest), en-tr: COMET ranks them differently (MADLAD-400 3B > Helsinki tc-big > NLLB-200 600M).
- Archaeology (AKT 6e), tr-en: BLEU ranks them differently (BLEU top: Helsinki tc-big).
- Archaeology (AKT 6e), tr-en: COMET ranks the models the same way.
- Archaeology (AKT 6e), en-tr: BLEU ranks the models the same way.
- Archaeology (AKT 6e), en-tr: COMET ranks them differently (MADLAD-400 3B > Helsinki tc-big > NLLB-200 600M).

## Secondary scores (chrF++, not the main result)
Name equivalences applied: 0 (only user-approved entries in config/name_equivalences.csv).

| Set | Direction | Model | Raw | Numbers normalized | Diacritics/names folded |
|---|---|---|---|---|---|
| General (FLORES-200 devtest) | tr-en | MADLAD-400 3B | 62.5 | 62.5 | 62.5 |
| General (FLORES-200 devtest) | tr-en | Helsinki tc-big | 62.2 | 62.2 | 62.2 |
| General (FLORES-200 devtest) | tr-en | NLLB-200 600M | 60.4 | 60.4 | 60.4 |
| General (FLORES-200 devtest) | tr-en | Helsinki opus-mt-tr-en | 57.1 | 57.1 | 57.1 |
| General (FLORES-200 devtest) | en-tr | Helsinki tc-big | 59.5 | 59.5 | 60.1 |
| General (FLORES-200 devtest) | en-tr | MADLAD-400 3B | 57.1 | 57.1 | 57.9 |
| General (FLORES-200 devtest) | en-tr | NLLB-200 600M | 53.0 | 53.0 | 53.8 |
| Archaeology (AKT 6e) | tr-en | MADLAD-400 3B | 57.3 | 57.3 | 57.3 |
| Archaeology (AKT 6e) | tr-en | Helsinki tc-big | 57.2 | 57.2 | 57.2 |
| Archaeology (AKT 6e) | tr-en | NLLB-200 600M | 56.9 | 56.9 | 57.0 |
| Archaeology (AKT 6e) | tr-en | Helsinki opus-mt-tr-en | 53.2 | 53.2 | 53.2 |
| Archaeology (AKT 6e) | en-tr | Helsinki tc-big | 53.2 | 53.2 | 54.5 |
| Archaeology (AKT 6e) | en-tr | MADLAD-400 3B | 51.9 | 51.9 | 53.6 |
| Archaeology (AKT 6e) | en-tr | NLLB-200 600M | 48.2 | 48.2 | 49.9 |

## Notes
- The archaeology set is one author, one book and one type of writing (98 verified pairs).
- Turkish was translated from English in both sets.
- Helsinki tc-big is two separate checkpoints (tr-en and en-tr); opus-mt-tr-en is tr-en only.
- Paired bootstrap: 1,000 resamples, seed 42, 95% range of (top − other); details in results/bootstrap.csv.
