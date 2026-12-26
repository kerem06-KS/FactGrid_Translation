# Results

Raw scores. chrF++ decides the winner; BLEU and COMET are supporting. COMET = Unbabel/wmt22-comet-da, mean segment score x100. Google = Cloud Translation API v2 (Basic), translations collected 2026-12-25; Google's speed and memory are not measured (rubric) -- network time is shown separately below.
Speed: seconds per sentence, cache off, same 50 FLORES devtest sentences, median of 3 runs [min-max], each run a fresh process with one model at a time, arm64 macOS 26.6.2, 2026-12-25. Batch = sentences per batch (unchanged from Phase 1). Peak memory = process peak memory footprint (incl. GPU/MPS, incl. loading), median [min-max].

| Set | Direction | Model | chrF++ | BLEU | COMET | Sec/sentence | Batch | Peak memory | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| General (FLORES-200 devtest) | tr-en | Google Translate (Cloud API v2) | 64.5 | 41.0 | 90.4 | not measured | - | not measured | winner |
| General (FLORES-200 devtest) | tr-en | MADLAD-400 3B | 62.5 | 39.1 | 89.5 | 3.98 [3.75-4.10] | 4 | 9.6 GB [9.6-9.6] | below top |
| General (FLORES-200 devtest) | tr-en | Helsinki tc-big | 62.2 | 37.6 | 88.6 | 0.39 [0.37-0.40] | 16 | 1.6 GB [1.6-1.6] | below top |
| General (FLORES-200 devtest) | tr-en | NLLB-200 600M | 60.4 | 36.7 | 88.1 | 1.57 [1.55-1.61] | 16 | 6.2 GB [6.2-6.2] | below top |
| General (FLORES-200 devtest) | tr-en | Helsinki opus-mt-tr-en | 57.1 | 31.6 | 87.0 | 0.27 [0.27-0.30] | 16 | 2.0 GB [2.0-2.0] | below top |
| General (FLORES-200 devtest) | en-tr | Helsinki tc-big | 59.5 | 31.5 | 88.9 | 0.36 [0.36-0.37] | 16 | 1.6 GB [1.6-1.6] | top, no clear winner |
| General (FLORES-200 devtest) | en-tr | Google Translate (Cloud API v2) | 59.0 | 29.1 | 91.7 | not measured | - | not measured | not separable from top |
| General (FLORES-200 devtest) | en-tr | MADLAD-400 3B | 57.1 | 26.7 | 89.9 | 4.42 [4.25-4.50] | 4 | 9.6 GB [9.6-9.6] | below top |
| General (FLORES-200 devtest) | en-tr | NLLB-200 600M | 53.0 | 23.7 | 87.5 | 1.65 [1.61-1.68] | 16 | 6.2 GB [6.2-6.2] | below top |
| Archaeology (AKT 6e) | tr-en | Google Translate (Cloud API v2) | 59.8 | 35.7 | 86.4 | not measured | - | not measured | winner |
| Archaeology (AKT 6e) | tr-en | MADLAD-400 3B | 57.3 | 33.3 | 85.3 | 3.98 [3.75-4.10] | 4 | 9.6 GB [9.6-9.6] | below top |
| Archaeology (AKT 6e) | tr-en | Helsinki tc-big | 57.2 | 33.7 | 84.4 | 0.39 [0.37-0.40] | 16 | 1.6 GB [1.6-1.6] | below top |
| Archaeology (AKT 6e) | tr-en | NLLB-200 600M | 56.9 | 33.5 | 84.4 | 1.57 [1.55-1.61] | 16 | 6.2 GB [6.2-6.2] | below top |
| Archaeology (AKT 6e) | tr-en | Helsinki opus-mt-tr-en | 53.2 | 28.4 | 82.7 | 0.27 [0.27-0.30] | 16 | 2.0 GB [2.0-2.0] | below top |
| Archaeology (AKT 6e) | en-tr | Helsinki tc-big | 53.2 | 25.6 | 83.3 | 0.36 [0.36-0.37] | 16 | 1.6 GB [1.6-1.6] | top, no clear winner |
| Archaeology (AKT 6e) | en-tr | Google Translate (Cloud API v2) | 53.0 | 25.1 | 87.5 | not measured | - | not measured | not separable from top |
| Archaeology (AKT 6e) | en-tr | MADLAD-400 3B | 51.9 | 20.0 | 84.6 | 4.42 [4.25-4.50] | 4 | 9.6 GB [9.6-9.6] | not separable from top |
| Archaeology (AKT 6e) | en-tr | NLLB-200 600M | 48.2 | 18.9 | 82.9 | 1.65 [1.61-1.68] | 16 | 6.2 GB [6.2-6.2] | below top |

## Google network time (separate from local speed; not comparable)
Wall-clock seconds per request, one sentence per request, measured only when the text was actually sent (cache hits excluded). Includes internet round trip and Google's queueing; depends on the network and the day, so it is not a speed measurement in the rubric's sense. Collected 2026-12-25.

| Set | Direction | Requests | Median s | Mean s | 10th-90th percentile s | Total s |
|---|---|---|---|---|---|---|
| General (FLORES-200 devtest) | tr-en | 1012 | 0.17 | 0.17 | 0.15-0.20 | 177 |
| General (FLORES-200 devtest) | en-tr | 1012 | 0.17 | 0.18 | 0.14-0.21 | 178 |
| Archaeology (AKT 6e) | tr-en | 98 | 0.17 | 0.18 | 0.16-0.20 | 18 |
| Archaeology (AKT 6e) | en-tr | 98 | 0.17 | 0.19 | 0.16-0.23 | 18 |

## Ranking agreement (BLEU and COMET vs chrF++)
- General (FLORES-200 devtest), tr-en: BLEU ranks the models the same way.
- General (FLORES-200 devtest), tr-en: COMET ranks the models the same way.
- General (FLORES-200 devtest), en-tr: BLEU ranks the models the same way.
- General (FLORES-200 devtest), en-tr: COMET ranks them differently (Google Translate (Cloud API v2) > MADLAD-400 3B > Helsinki tc-big > NLLB-200 600M).
- Archaeology (AKT 6e), tr-en: BLEU ranks them differently (BLEU top: Google Translate (Cloud API v2)).
- Archaeology (AKT 6e), tr-en: COMET ranks the models the same way.
- Archaeology (AKT 6e), en-tr: BLEU ranks the models the same way.
- Archaeology (AKT 6e), en-tr: COMET ranks them differently (Google Translate (Cloud API v2) > MADLAD-400 3B > Helsinki tc-big > NLLB-200 600M).

## Secondary scores (chrF++, not the main result)
Name equivalences applied: 0 (only user-approved entries in config/name_equivalences.csv).

| Set | Direction | Model | Raw | Numbers normalized | Diacritics/names folded |
|---|---|---|---|---|---|
| General (FLORES-200 devtest) | tr-en | Google Translate (Cloud API v2) | 64.5 | 64.5 | 64.6 |
| General (FLORES-200 devtest) | tr-en | MADLAD-400 3B | 62.5 | 62.5 | 62.5 |
| General (FLORES-200 devtest) | tr-en | Helsinki tc-big | 62.2 | 62.2 | 62.2 |
| General (FLORES-200 devtest) | tr-en | NLLB-200 600M | 60.4 | 60.4 | 60.4 |
| General (FLORES-200 devtest) | tr-en | Helsinki opus-mt-tr-en | 57.1 | 57.1 | 57.1 |
| General (FLORES-200 devtest) | en-tr | Helsinki tc-big | 59.5 | 59.5 | 60.1 |
| General (FLORES-200 devtest) | en-tr | Google Translate (Cloud API v2) | 59.0 | 59.0 | 59.8 |
| General (FLORES-200 devtest) | en-tr | MADLAD-400 3B | 57.1 | 57.1 | 57.9 |
| General (FLORES-200 devtest) | en-tr | NLLB-200 600M | 53.0 | 53.0 | 53.8 |
| Archaeology (AKT 6e) | tr-en | Google Translate (Cloud API v2) | 59.8 | 59.8 | 59.9 |
| Archaeology (AKT 6e) | tr-en | MADLAD-400 3B | 57.3 | 57.3 | 57.3 |
| Archaeology (AKT 6e) | tr-en | Helsinki tc-big | 57.2 | 57.2 | 57.2 |
| Archaeology (AKT 6e) | tr-en | NLLB-200 600M | 56.9 | 56.9 | 57.0 |
| Archaeology (AKT 6e) | tr-en | Helsinki opus-mt-tr-en | 53.2 | 53.2 | 53.2 |
| Archaeology (AKT 6e) | en-tr | Helsinki tc-big | 53.2 | 53.2 | 54.5 |
| Archaeology (AKT 6e) | en-tr | Google Translate (Cloud API v2) | 53.0 | 53.0 | 54.3 |
| Archaeology (AKT 6e) | en-tr | MADLAD-400 3B | 51.9 | 51.9 | 53.6 |
| Archaeology (AKT 6e) | en-tr | NLLB-200 600M | 48.2 | 48.2 | 49.9 |

## Notes
- The archaeology set is one author, one book and one type of writing (98 verified pairs).
- Turkish was translated from English in both sets.
- Helsinki tc-big is two separate checkpoints (tr-en and en-tr); opus-mt-tr-en is tr-en only.
- Paired bootstrap: 1,000 resamples, seed 42, 95% range of (top − other); details in results/bootstrap.csv.
- Google: official Cloud Translation API v2 (Basic) (REST, format=text, explicit source/target), collected 2026-12-25. Google does not publish a model version for v2, so the date is the only version record; a rerun on another day may differ.

## Metric signatures (sacrebleu)
- chrF++: `nrefs:1|case:mixed|eff:yes|nc:6|nw:2|space:no|version:2.6.0`
- BLEU: `nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp|version:2.6.0`
- COMET: Unbabel/wmt22-comet-da (revision below), unbabel-comet 2.2.7, mean segment score x100.

## Model versions (Hugging Face commit hashes; results/model_versions.csv)
| Model | Model ID | Config/tokenizer revision | Weights revision |
|---|---|---|---|
| helsinki_tr_en | Helsinki-NLP/opus-mt-tr-en | `19c65427cc2af5f191337d4899e0348c4af25902` | `a01ed04b0bd6624fb4f699e3a8d8880a7004e00f` (refs/pr/3, safetensors conversion; tensors identical to main's .bin) |
| helsinki_tc_big | Helsinki-NLP/opus-mt-tc-big-tr-en | `2261c8fc7b1af59caee87f8ff0ecf3fbccfe8391` | `2261c8fc7b1af59caee87f8ff0ecf3fbccfe8391` |
| helsinki_tc_big_en_tr | Helsinki-NLP/opus-mt-tc-big-en-tr | `e539fc16a8a1a0ea5950eb339b595bfcce990e90` | `a6e22c148f5f9af9d3fff02f1c3ec1e89f7032d2` (refs/pr/10, safetensors conversion; tensors identical to main's .bin) |
| nllb_600m | facebook/nllb-200-distilled-600M | `f8d333a098d19b4fd9a8b18f94170487ad3f821d` | `a3e77be725cf30383f1faeb8d2f0b0ea98ac554e` (refs/pr/45, safetensors conversion; tensors identical to main's .bin) |
| madlad400_3b | google/madlad400-3b-mt | `fa184c675da0b5c9e1c8694fccd4e12e2d422094` | `fa184c675da0b5c9e1c8694fccd4e12e2d422094` |
| comet | Unbabel/wmt22-comet-da | `2760a223ac957f30acfb18c8aa649b01cf1d75f2` | `2760a223ac957f30acfb18c8aa649b01cf1d75f2` |
