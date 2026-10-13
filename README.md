# FactGrid Translation

Turkish <-> English machine translation and an assessment of available
translators, as part of FactGrid cuneiform research. Google Translate
(via deep_translator) is the baseline for comparison.

## Folders
- data/       raw PDFs, OCR output, sentence pairs (not tracked by Git)
- notebooks/  Colab / Jupyter notebooks
- src/        reusable code
- results/    translations and scores

## Setup
```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
