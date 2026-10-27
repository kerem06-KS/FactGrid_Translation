# CLAUDE.md — project context

Turkish ↔ English machine-translation comparison for FactGrid cuneiform research.
Google Translate is the required baseline; open local models are compared against it.

## Research questions (the main experiment — nothing else gets built)
1. Best model on general Turkish–English text?
2. Best model on specialized archaeological text?
3. Does the winner change with direction (tr→en vs en→tr)?
Every table/chart: model × domain (general, archaeological) × direction. Extras → FUTURE.md only.

## Working rules
- Work phase by phase; stop after each phase with a short summary (done, key numbers, problems, needs). Push at end of each approved phase. Small commits.
- Explain steps in plain language; define terms on first use; ask at most a few questions at a time.
- Use `.venv/bin/python` / `.venv/bin/pip` explicitly (conda base also auto-activates).
- Ask before installing system tools (poppler approved; tesseract NOT approved).
- Same error twice → stop and report.
- Never delete: move to `_to_delete/` and tell the user.
- Never commit data, model weights, keys, credentials. `data/` is git-ignored.
- Read-only outside the repo: never touch the team Google Sheet, Drive, or FactGrid. Never run the starter notebook against the sheet.
- README: short, factual, no personal names, no plan/status sections; setup + run steps.
- Reproducibility: pinned versions, fixed seeds, every result regenerable by a documented command (Makefile).

## Data rules
- Never fabricate reference translations; machine output is never ground truth.
- AKT pairs enter `data/processed/test_set.csv` only after the user verifies them.
- Text from the user's documents (incl. AKT 6e) may go to an external service only as evaluation sentences (few hundred max), only via Google's **official Cloud Translation API** — never the free endpoint, never whole files. Local models send nothing. FLORES and invented sentences: no restriction.
- General (FLORES) and archaeological (AKT) sets stay completely separate; neither is used for training or prompt/setting tuning. Settings come from model docs or the FLORES **dev** split.

## Fairness
- Input preprocessing identical for all models (cleaning, optional number masking — off by default, casing).
- Decoding settings may differ when architecture/docs require; start from documented defaults. Record every setting + reason in `results/model_settings.csv` and README summary.
- Always explicit source/target (tr/en), never auto-detect.

## Decisions (approved)
- General set: FLORES-200 devtest (1012 sents, CC-BY-SA-4.0), from Meta tarball `dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz` (HF copies are gated). Limitation: originally English, so tr→en translates translationese.
- Models: Google (Cloud Translation API v2 if free endpoint stays blocked); Helsinki-NLP/opus-mt-tc-big-tr-en + opus-mt-tc-big-en-tr; Helsinki-NLP/opus-mt-tr-en (extra tr→en row); facebook/nllb-200-distilled-600M; google/madlad400-3b-mt (report size/memory/speed and short test before full use; drop if fails twice or too slow).
- transformers v5: no pipeline("translation"); use AutoTokenizer + AutoModelForSeq2SeqLM + generate.
- Scoring: chrF++ main, BLEU, optional COMET (Unbabel/wmt22-comet-da). Raw scores are PRIMARY; number-normalized and diacritic/name-folded are secondary. Name equivalences only via user-approved `config/name_equivalences.csv` — no automatic equality.
- Paired bootstrap CIs for model differences; never claim significance without support; say plainly when no winner is established.
- Alignment: LaBSE, paragraph then sentence; don't force 1-1. Review CSV has `alignment_type` (1-1, 1-2, 2-1, other); non-1-1 flagged; unresolved excluded.
- Target ~300 verified AKT pairs (pilot ~100 first). Report actual sentence count after cleaning, before the pilot.
- Google: free-endpoint troubleshooting capped at ~30 min active work (24h wait in background, one hotspot test, one try each of googletrans and translators). Cloud API setup at END of Phase 1; user checks with team before billing. Give user a checklist of what to verify with Google (free allowance, billing, quota) — don't assume 500k chars free. Budget guard default 350,000 chars/month (configurable); budget alert + daily quota cap; key in env var `GOOGLE_TRANSLATE_API_KEY` (git-ignored `.env`). No CAPTCHA bypass, proxies, IP rotation.

## Google 429 diagnosis — RESOLVED for now (2026-10-27)
- translate.google.com/m → 302 to google.com/sorry/ (IP blocked); translate.googleapis.com gtx endpoint (used by deep_translator and the `translators` pkg) → 429. ISP Verizon Business (AS5650); no VPN.
- **Fix found:** `googletrans==4.0.2` works reliably (tested 20/20 + more). It replays the full webapp token-signing protocol against translate.google.com instead of the simplified `?client=gtx` endpoint that's blocked. `src/ftmt/translators/google_free.py` now wraps googletrans, not deep_translator.
- Still only for diagnostics/invented sentences, never AKT text (data rule). Official Cloud API (google_cloud.py) stays the plan for the real Google baseline — this free-endpoint fix just means Phase 1 wasn't blocked waiting on it, and gives a second comparison point if useful.
- deep-translator kept installed/pinned (for the diagnosis record) but is no longer the active free-endpoint backend.

## Phase 1 status (2026-10-27)
- Package `src/ftmt/` built: translators/{base,hf,google_free,google_cloud}.py, cache.py (SQLite), preprocess.py, data/{flores,smoke_sentences}.py.
- `config/models.yaml` holds every model's settings + reason.
- Smoke test (`src/run_smoke_test.py`): 50 invented sentences each direction through all 5 models (Helsinki tr-en, Helsinki tc-big x2, NLLB-600M, MADLAD-3B) + Google free (googletrans). All ran successfully, fluent output. Results in `results/smoke/*.csv` — NOT evaluation scores.
- Number masking test (`src/run_number_masking_test.py`) on FLORES **dev** split (40 digit-containing sentences, Helsinki tc-big-tr-en): chrF++ 65.36 unmasked vs 59.40 masked — **masking hurts** (placeholder tokens like `__N0__` get split across subwords and fail to unmask cleanly). Default stays OFF, confirmed.
- MADLAD-400 3B: ~11GB download (float32 safetensors, only format available), loaded in **bfloat16** to fit 16GB RAM — peak RSS ~4.4GB. Inference ~6s/sentence on MPS (comparable to NLLB). Short test passed on first try, no need to drop it.
- FLORES-200 downloaded from Meta's tarball (dev: 997 lines, devtest: 1012 lines, en/tr line-aligned). Spot-checked 20 random devtest pairs — all correctly aligned.
- `results/model_settings.csv` written with every model's settings + reason.
- Old `src/test_translate.py` and `results/test_translations.csv` moved to `_to_delete/` (superseded by `run_smoke_test.py`).
- **Remaining for Phase 1:** Google Cloud API setup (moved to end per approved change — needs user's team check-in before billing; see README checklist once written), then Phase 1 commit/push.

## AKT 6e (data/raw/akt/AKT_6e.pdf) — PDF page numbers (printed = PDF − 14)
Larsen, Kültepe Tabletleri VI-e, vol. 5, TTK Ankara 2021, 460 pp, text layer (Adobe Paper Capture 2022).
- 13/14 Preface / Ön Söz (small parallel, optional)
- EN intro prose 15–34, 37–38, part 39; tables 35–36, part 39; corrections list 40 (exclude); sealer index 42–53 (exclude)
- TR GİRİŞ prose 55–75, 77–79, part 80; tables 76, part 80; corrections 81 (exclude); sealer index 83–95 (exclude)
- 99–280 catalog (Akkadian + English only; NOT an eval set); 285–410 indices; 413–460 photos
- EN p.20 ≈ TR p.60 (pages slightly offset; align by paragraph)
- Text-layer flaws: line-end hyphens (TR 135, EN 22 on main pages); dropped diacritics (š ṭ ā â î û all absent); "1 O"/"201 O" digit errors (TR 9); split digits "87 5 'e"; space before apostrophe "Kanis 'ten"; garbled transliterations "!fibat fuppim"; running headers; footnotes. Turkish ı ş ğ ç ö ü İ preserved. Name spellings differ across sides (EN "Kanesh", TR "Kanis"); TR adds bits (e.g. "(AKT 6-d)").
- Limitations to state: one author, one translator, one genre (modern scholarly prose); TR is a translation of EN (tr→en from translationese). No claims about archaeological text in general.
- Other AKT volumes: none yet. Check structure before using; Turkish translations of tablets would be the most valuable addition.

## Open questions for the user
1. OK to send AKT 6e evaluation sentences to Google official API? Is it inside Everything_OA?
2. Is Everything_OA the only reusable subset?
3. How does TokenWorks add projects?
4. Is the starter notebook's author OK with copying? (Until yes: reimplement ideas, don't copy code.)

## Status
- Plan approved 2026-10-27. Current phase: 0 (inventory & setup).
