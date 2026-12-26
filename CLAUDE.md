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
- Google: free-endpoint troubleshooting capped at ~30 min active work (24h wait in background, one hotspot test, one try each of googletrans and translators). Cloud API setup at END of Phase 1. (2026-12-25: user set up the Cloud API and approved billing; independent project, no team check needed.) Give user a checklist of what to verify with Google (free allowance, billing, quota) — don't assume 500k chars free. Budget guard default 350,000 chars/month (configurable); budget alert + daily quota cap; key in env var `GOOGLE_TRANSLATE_API_KEY` (git-ignored `.env`). No CAPTCHA bypass, proxies, IP rotation.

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
- Phase 1 Google Cloud API setup: done by the user 2026-12-25 (see Phase 3 Google lines).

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

## Phase 2 status (2026-11-03)
- `src/ftmt/akt/{extract,clean,sentences}.py` built: extract.py pulls the confirmed EN (pp.15-34,37-39) and TR (pp.55-75,77-80) prose page ranges via `pdftotext` (normal mode); clean.py strips running headers, drops table rows and the "Errata and further comments"/"düzeltmeler ve ek yorumlar" tail sections (these run mid-paragraph with no blank-line separator from real prose -- had to search within paragraphs, not just at paragraph starts), rejoins line-end hyphens, fixes the space-before-apostrophe OCR artifact, NFC-normalizes; sentences.py splits on sentence-ending punctuation with an abbreviation exception list (no., vol., cf., etc.) so catalog citations don't get chopped.
- **Important correction from Phase 0's plan**: the "digit+O" OCR error ("1 O" -> "10") is NOT safely auto-fixable. Found a real case on TR p.70: "bahsedilmişti. 95 O ve kardeşi Enna-Suen'e" where "O" is the Turkish pronoun "he" (confirmed against the EN original: "He and his brother Enna-Suen were ordered..."), not a digit -- auto-fixing would have corrupted it to "950 ve kardeşi...". Several genuinely-correct cases ("REL 11 O civarında" -> "REL 110 civarında") have the exact same surface shape (digit, space, O, space, lowercase word), so no safe regex can tell them apart. **Changed to flag-only**: all 11 occurrences are logged as `flag_possible_digit_o_error` in `data/interim/cleaning_log.csv` for manual review during pair verification, none are auto-changed.
- Extraction/cleaning result: EN 23 pages -> 83 prose paragraphs -> **491 sentences**; TR 25 pages -> 207 prose paragraphs -> **642 sentences** (sentence counts differ by language due to splitting granularity, not 1-1; alignment handles this). Cleaned word counts: EN 12916, TR 10245 (close to Phase 0's rough estimates of ~12000/~9200).
- Known unresolved OCR issue, left untouched (too ambiguous): split-digit errors like "87 5'e" (should be "875'e") -- only ~9 instances total, mix of real splits and legitimate measurement notation ("2 t 14 1/2 m" = weight units, not an error), not reliably distinguishable by regex. Will surface during pair verification.
- `src/run_akt_extract_clean.py` runs the full extract+clean+split pipeline, writes `data/interim/akt6e_{en,tr}_sentences.csv` and `data/interim/cleaning_log.csv`.
- **Alignment done**: `src/ftmt/akt/align.py` (LaBSE embeddings, custom monotonic DP aligner with 1-1/1-2/2-1 merges plus explicit "skip" moves for unmatched items -- the skip moves were a necessary bug fix: without them the DP had no valid path when EN/TR paragraph counts were very different (83 vs 207) and silently produced broken empty-sentence groups during backtracking). `src/run_akt_align.py` runs paragraph-level alignment first (83 EN paragraphs -> 23 TR paragraphs dropped as unmatched, 83 matched groups), then sentence-level alignment within each matched paragraph group.
- Result: **392 candidate sentence pairs** (`data/interim/akt6e_candidate_pairs.csv`), types {1-1: 229, 1-2: 107, 2-1: 56}, confidence mean 0.63 (range 0.03-1.00). Spot-checked: high-confidence pairs are correct; low-confidence pairs (<0.3) are mostly leftover table-row/heading fragments that survived cleaning without a blank-line separator (same class of issue as the errata-boundary bug, not re-chased further -- the low confidence score already flags them for manual review, which is the intended safety net per the approved alignment_type/confidence review process).
- **Pilot sample written**: `data/review/akt6e_pilot_review.csv`, 100 pairs stratified by intro third x length bucket x has_name, columns id/page_en/page_tr/turkish/english/confidence/alignment_type/length_bucket/has_name/verified/corrected_turkish/corrected_english. 42/100 are non-1-1 (flagged per the approved change) for the user's manual review/approval; unresolved ones get excluded, not auto-merged.
- **Segmentation fix round (2026-11-03, after user spot-check)**: user found real corruption in the pilot (headings glued into sentences, footnote markers/text left in body, citation-only lines leaking through, EN/TR paragraph counts too far apart). Rewrote clean.py to work at the LINE level first (not paragraph level), since several patterns are only distinguishable by position relative to blank lines on the same page:
  - **Footnote blocks are real and common** (21 of 48 pages have them) -- initially missed because early spot-checked pages happened to have none. Pattern: a run of bare small-integer "marker" lines near the page bottom (blank lines tolerated inside the run), followed by footnote text running to the end of the page. Bug found and fixed: assumed one footnote = one text line, but a footnote's text can wrap across several physical lines (e.g. footnote 2's text spans 3 lines) -- undercounting left the last footnote's text (e.g. "T. Özgüç 2001: 370.") behind as if it were body prose. Fixed by taking everything from the marker run to end of page (verified true for every footnote block in the document).
  - Inline footnote-marker digits (e.g. "...Nimet Ozgii<;. 2 I have included..." where "2" is a marker) are now stripped from prose, but ONLY for exact marker numbers seen in that page's own footnote block -- never a blanket "strip lone digits" rule.
  - **Section/subsection headings** ("Contracts", "Mektuplar", "The Oldest Members of the Family") are now detected and dropped as standalone paragraphs, distinguished from table-name rows (e.g. "Aluwa", "Su-Nunu") by blank-line position: a heading is preceded by a blank OR a sentence-ending line and NOT followed by a blank; a table-name row has blanks on both sides. One real edge case fixed: "Letters" on p.15 has no blank line on EITHER side (sandwiched directly between two prose lines) -- required also triggering on "previous line ends with sentence punctuation", not just "previous line blank".
  - **Table rows extended**: a goods/measurement table ("10 t c. 4 d", "2 1/2 t lula'um, 9 pots acorn") was leaking through because it doesn't match the name/number-ref row shape. Added a closed-whitelist measurement-cell detector (unit words t/m/s/b/c/d/k/e/g/sa/tek/mk/maskunu + commodity names collected from the actual document, never an open "any short word" rule, to avoid matching real sentences that start with a number).
  - Citation-only lines (e.g. "T. Özgüç 2001: 370.") are now caught both by the footnote-block fix above and a dedicated regex safety net for any that appear outside a detected block.
  - Cross-page sentence joining added: a paragraph with no terminal punctuation followed by the next page's paragraph starting lowercase gets joined (pdftotext split a sentence across the page break).
  - Sentence splitter: added Turkish abbreviations (bkz., no., nu., vs., vb., krş.) and a general single-capital-letter-initial rule (so "T. Özgüç" never splits after "T.").
  - **Result**: EN 23 pages -> 44 paragraphs -> 428 sentences; TR 25 pages -> 76 paragraphs -> 475 sentences. Paragraph ratio improved from 2.5x (83 vs 207, original) to **1.73x** (44 vs 76) -- still not 1:1 (expected: TR naturally splits into more/shorter paragraphs in this printing), but much closer, and the user's specific two reported failures (the "General Comments..." heading corruption and the "T. Özgüç 2001: 370." leak) are both confirmed fixed.
  - Realignment: **0 unmatched paragraphs** (down from 23), **329 candidate pairs** (222 1-1, 60 1-2, 47 2-1), confidence mean 0.64. Pilot CSV regenerated: 100 pairs, **35 non-1-1** flagged for review (down from 45, since cleaner input needs fewer awkward merges).
- **Cleaning + alignment rework (2026-12-23/24, three user-approved rounds; final)**. Trigger: the 10 lowest-confidence pilot rows were all mismatched; 7 paragraph matches < 0.5, all in EN pp.34-38 / TR pp.75-79 (shipment tables), where the alignment slipped one paragraph and stayed off.
  - **Causes found**: shipment-table cells on prose pages passed every table rule; TR footnotes 100-103 use a different layout (one line per footnote starting with its number) and the marker detector only accepted 1-2 digit runs of 2+ markers (single-footnote pages and OCR-garbled markers like "6l"/"IO" were also missed); a table-caption prefix check deleted a real TR p.78 paragraph; the aligner summed raw similarity, so any pair earned points and junk got absorbed into merges.
  - **clean.py**: footnotes follow each language's own numbering sequence (EN 1-51, TR 53-103): a marker counts only within +3 of the last footnote number (any length, so table/tablet numbers can't pass), OCR l/I->1, O/o->0 read only when the sequence confirms it; second layout (numbered footnote line) accepted only near page bottom and if the same number appears in-text above; sequence gaps' in-text markers stripped too. New closed-list table-cell rules (number lists, text:line refs, number+destination, "+ partner" cells, glued number+unit tokens, TR commodity words; quantity rows up to 12 words). Short unpunctuated paragraphs dropped as headings. Table-caption rule requires a short unpunctuated paragraph. Paragraph joins: across a "no."-type abbreviation followed by a number, and when a paragraph longer than 8 words ends without closing punctuation (even if the next starts uppercase). Every dropped line is logged in full in `cleaning_log.csv`; inline marker stripping in sorted order (reproducible log).
  - **Footnote audit**: removal unchanged on every page that already worked; newly removed: EN pp.22, 25; TR pp.62, 70 (in-text marker only), 71, 75, 77, 78 -- all verified as footnote text or its in-text marker (the stray TR p.62 line is the tail of footnote 60).
  - **Word count** = number of whitespace-separated tokens of the cleaned text (`src/ftmt/akt/words.py`), used everywhere (cleaner thresholds, aligner weights/scores, baseline positions, reported counts, pilot length buckets).
  - **align.py (rewritten)**: no paragraph pass. One monotonic pass over all sentences; groups 1-1/1-2/2-1 or a single unmatched sentence. Matched group score = (similarity - baseline) x (EN words + TR words); unmatched = 0; no merge or skip penalties. Baseline = 95th percentile of LaBSE similarity over EN/TR sentence pairs > 20% of the text apart (by word position) -- rule fixed before seeing results, not tuned; value 0.455. Merged embeddings are word-count-weighted means. Rejected along the way (and why): baseline at paragraph level (0.749, above some true matches, dropped 18% of TR words); paragraph pass without baseline (re-created one-paragraph shifts in 4 places); free skips without word weighting (dropped second halves of merges, 23-24% unmatched).
  - `src/run_akt_align.py [--skip-pilot]` writes `akt6e_candidate_pairs.csv` and a derived `akt6e_paragraph_map.csv` (old `akt6e_paragraph_alignment.csv` moved to `_to_delete/`).
  - **Result**: EN 32 paragraphs / 416 sentences, TR 48 / 450; **397 candidate pairs** (333 1-1, 45 1-2, 19 2-1); 0 below 0.5, 2 below 0.6, 320 at >= 0.8 (original run: 134). Unmatched words: EN 0.0%, TR 1.0% (8 sentences) vs original 12.0% / 18.3%. Of the original run's 134 pairs >= 0.8: 121 identical, 10 changed (5 better, 5 now carry extra content on one side), 3 gone (footnote text, correctly removed). Random sample 10/10 correct; among the 10 most length-mismatched pairs 3 correct / 7 partial; among the 10 lowest-confidence 7 correct / 3 partial or corrupted.
  - **Remaining problems (accepted, no further tuning -- user's decision; handle in manual review)**:
    1. The short-line classifier drops 3 real prose lines (EN p.25; TR p.75, two lines) as heading/table-name rows -- pre-existing; leaves pairs 0362 incomplete and 0363 corrupted.
    2. Sentence boundaries that cross between languages (needs 2-2/2-3, not allowed) put the leftover piece into a neighbouring pair: 0002/0003, 0005/0006, 0009, 0147/0148, 0193.
    3. Word-weighted scoring sometimes absorbs a neighbouring sentence or a heading into a pair (0169, 0183, 0000). Rare in random samples, common among extremes.
    4. Sentence splitter does not protect "i.e." (0147/0148) and splits a roman numeral off as its own sentence (TR).
    5. Footnote markers glued to a word (EN p.22, TR p.61) are not removed.
    6. Side effect of the new join: three TR p.78 table cells survive as one paragraph (unmatched, in no pair, but junk in the sentence file).
    7. OCR errors stay in the text by design (digit/O, split digits, garbled transliterations); fix in the corrected_ columns.
  - Pilot IDs from before this rework refer to the old candidate list; old pilot kept as a copy in `data/review/`, pilot regenerated from the 397 new pairs.
- Pilot review done by the user (2026-12-24): 98 of 100 pairs verified (0148 and 0386 rejected) -> `data/processed/test_set.csv` (`make test-set`, 29 TR / 23 EN sides use the user's corrections). This is the archaeology test set for now (~300 target deferred).
- Test-set expansion started (2026-12-25): the 297 candidate pairs not in the pilot split into `data/review/akt6e_review_batch_01..03.csv` (100/100/97; random order, seed 42; pilot columns; review columns empty; `make review-batches`, `src/make_review_batches.py`, refuses to overwrite). Existing 98 pairs unchanged. Awaiting user review; `build_test_set.py` still reads only the pilot.

## Scoring rubric — APPROVED (2026-12-24)
- `docs/model_scoring_rubric.md` is the approved scoring standard, including speed (seconds/sentence, cache off, same 50 sentences for every model) and peak memory as trade-off columns (not quality). Follow it for every results table.

## Phase 3 status (2026-12-24) — local-model evaluation
- Code: `src/ftmt/models.py` (local model list, settings identical to Phase 1), `src/ftmt/eval_data.py`, `src/ftmt/scoring.py`, `src/run_translate_eval.py` (resumable via SQLite cache + per-run CSV), `src/run_speed_test.py`, `src/run_score.py`, `Makefile` (`make eval`).
- Translations in `data/outputs/` (git-ignored; contain book text). Scores/tables in `results/` (no book text).
- Google: run 2026-12-25 on the official Cloud Translation API v2 (Basic) only, `src/run_google_eval.py` (`make google-count`, `make google`; billed, so not in `make eval`). The google-cloud-translate v2 client ignores API keys and demands ADC, so the script POSTs to the official REST endpoint `translation.googleapis.com/language/translate/v2` with the key in the `X-Goog-Api-Key` header (never in a URL/log; errors are redacted). format=text, explicit source/target, one sentence per request, same NFC preprocessing as local models. Every result cached (SQLite) on arrival; reruns send nothing already done. Budget guard 350,000 chars/month: check 1,602 (5 FLORES dev sentences x2 directions) + full run 298,693 = 300,295 used in 2026-12; no retries, no failures. Google exposes no model version for v2, so the collection date is the version record. Speed/memory not measured (rubric); network time per request reported separately (`results/google_network_time.csv`, median ~0.17 s).
- COMET (Unbabel/wmt22-comet-da, supporting only): separate env `.venv-comet` from `requirements-comet.txt` (unbabel-comet 2.2.7 needs transformers 4.x / numpy 1.x; setuptools pinned 80.9.0 for pkg_resources). `src/run_comet.py` scores the saved translations offline (no re-translation); 7,770 segments = 7 runs x (1,012 + 98). MPS and CPU scores identical on a 48-segment check. `run_score.py` picks the scores up automatically; same paired bootstrap (mean segment score).
- Run note: one long process for all models grew to 13 GB and the Mac swapped heavily (other apps open too); restarted MADLAD alone in a fresh process from the cache. **Run each model in its own process** (`--models KEY`). Speed/memory numbers come only from `run_speed_test.py` (fresh process per model, cache off), not from the long run.
- Results (raw chrF++; `results/results_table.md`, `results/bootstrap.csv`):
  - General tr-en: MADLAD 62.5, tc-big 62.2, NLLB 60.4, opus-mt-tr-en 57.1 -> no clear winner (MADLAD vs tc-big not separated).
  - General en-tr: tc-big 59.5, MADLAD 57.1, NLLB 53.0 -> **tc-big winner**.
  - Archaeology tr-en: MADLAD 57.3, tc-big 57.2, NLLB 56.9, opus-mt-tr-en 53.2 -> no clear winner (top three not separated; BLEU puts tc-big first).
  - Archaeology en-tr: tc-big 53.2, MADLAD 51.9, NLLB 48.2 -> no clear winner (tc-big vs MADLAD not separated; tc-big beats NLLB).
  - Speed (s/sentence, median of 3 fresh-process runs, cache off, one model at a time; batch size) / peak memory: opus-mt-tr-en 0.27 (16) / 2.0 GB; tc-big 0.36-0.39 (16) / 1.65 GB; NLLB 1.57-1.65 (16) / 6.25 GB; MADLAD 3.98-4.42 (4) / 9.55 GB (Apple M3, 16 GB). Run-to-run range <=10%; memory identical across runs. Every run in `results/speed_memory_runs.csv` (incl. swap in use before each run, 9-11 GB from other open apps).
  - Reproducibility record: `results/model_versions.csv` (`src/record_versions.py`, reads local HF cache only) -- HF commit hashes; for opus-mt-tr-en, tc-big en-tr and NLLB the weights load from the automatic safetensors-conversion revision (refs/pr/3, /10, /45), checked tensor-identical to main's .bin. `results/metric_signatures.csv`: sacrebleu signatures for chrF++ and BLEU.
  - COMET (x100) agrees with chrF++ on the top model for tr-en in both sets (MADLAD) and, unlike chrF++, separates MADLAD from the others there. For en-tr COMET puts MADLAD first (general 89.9 vs tc-big 88.9, separated the other way; archaeology 84.6 vs 83.3, not separated) -- chrF++ still decides, so verdicts unchanged.
  - **With Google added (2026-12-25; local numbers unchanged, verdicts now include Google):** general tr-en Google 64.5 -> **Google winner** (beats MADLAD by 2.1 [1.4, 2.8]); general en-tr tc-big 59.5, Google 59.0 -> no clear winner (tc-big vs Google not separated; tc-big beats MADLAD/NLLB); archaeology tr-en Google 59.8 -> **Google winner** (beats MADLAD by 2.5 [0.6, 4.7]); archaeology en-tr tc-big 53.2, Google 53.0, MADLAD 51.9 -> no clear winner. COMET puts Google first in all four (en-tr: separated from tc-big, i.e. opposite order to chrF++). So: tr-en Google wins both sets; en-tr tc-big ties Google -- the direction changes the picture.
  - Google COMET segments: 4 more files (2,220), total now 9,990.
  - No failed or empty translations (Google included). A few degenerate outputs kept and scored as-is: MADLAD 3 with a junk "footnote-letter" tail + word loops, NLLB 1 word loop (all hit the 512-token limit).

## Open questions for the user
1. ~~OK to send AKT 6e evaluation sentences to Google official API?~~ Yes (user, 2026-12-25). Still open: is it inside Everything_OA?
2. Is Everything_OA the only reusable subset?
3. How does TokenWorks add projects?
4. Is the starter notebook's author OK with copying? (Until yes: reimplement ideas, don't copy code.)

## Status
- Plan approved 2026-10-27. Current phase: 3 (evaluation: local models + Google Cloud API scored on FLORES devtest + 98 verified AKT pairs; awaiting user review). Phase 2 done (pilot verified). Scoring rubric approved.
