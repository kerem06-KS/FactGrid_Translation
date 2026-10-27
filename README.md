# FactGrid Translation

Turkish ↔ English machine translation comparison for FactGrid cuneiform
research. Google Translate is the required baseline; several open local
models are compared against it on general text (FLORES-200) and on
archaeological text (the parallel introduction of AKT 6e).

## Folders
- `data/` — raw PDFs, FLORES data, sentence pairs, cache (git-ignored)
- `notebooks/` — starter Colab notebooks
- `src/ftmt/` — reusable package (translators, preprocessing, scoring)
- `src/` — top-level runnable scripts
- `config/` — model settings (`models.yaml`)
- `results/` — CSVs, charts, settings records, summaries
- `_to_delete/` — files removed from active use, kept for review

## Setup
Requires a system `pdftotext`/`pdfinfo` (poppler) for the AKT 6e extraction:
```bash
brew install poppler
```
Then the Python environment:
```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## FLORES-200 data
Downloaded directly from Meta (not via Hugging Face, whose copies are
gated), CC-BY-SA-4.0:
```bash
curl -sL "https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz" -o /tmp/flores.tar.gz
tar -xzf /tmp/flores.tar.gz -C /tmp
cp /tmp/flores200_dataset/dev/{eng_Latn.dev,tur_Latn.dev} data/raw/flores/
cp /tmp/flores200_dataset/devtest/{eng_Latn.devtest,tur_Latn.devtest} data/raw/flores/
```

## Run

Pipeline smoke test (not an evaluation — just confirms every model loads
and runs on ~50 invented sentences each direction):
```bash
.venv/bin/python src/run_smoke_test.py
```

Number-masking on/off comparison (used only to decide the project default,
run on the FLORES *dev* split, never the evaluation sets):
```bash
.venv/bin/python src/run_number_masking_test.py
```

## Models compared
Helsinki-NLP opus-mt-tr-en, Helsinki-NLP opus-mt-tc-big-tr-en /
opus-mt-tc-big-en-tr, facebook/nllb-200-distilled-600M,
google/madlad400-3b-mt, and Google Translate (official Cloud Translation
API; the free endpoint is normally blocked on this network — see
`results/google_cloud_checklist.md`). Every model's final settings and the
reason for each difference are recorded in `results/model_settings.csv`.

Number masking (replacing digits with placeholders before translation) is
tested but **off by default** — it measurably hurt quality in testing
(chrF++ dropped from 65.4 to 59.4 on a 40-sentence digit-containing sample),
because the placeholder tokens don't always survive subword tokenization
intact.

## Reproducibility
All package versions are pinned in `requirements.txt`. Every cached
translation is keyed by model + exact settings + input text, so reruns
never silently use stale settings. Google Cloud API usage is capped by a
configurable monthly character budget (default 350,000/month) enforced in
code, independent of whatever quota is set in the Cloud Console.
