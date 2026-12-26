PY := .venv/bin/python

.PHONY: akt-clean akt-align review-batches test-set translate google-count google speed versions comet-env comet score eval

akt-clean:
	$(PY) src/run_akt_extract_clean.py

akt-align:
	$(PY) src/run_akt_align.py --skip-pilot

# Candidate pairs not in the pilot -> data/review/akt6e_review_batch_NN.csv (100 each, seed 42; never overwrites)
review-batches:
	$(PY) src/make_review_batches.py

# Verified pilot + completed review batches -> data/processed/test_set.csv (stops unless 98 pilot + 359 total)
test-set:
	$(PY) src/build_test_set.py --expected-pilot 98 --expected 359

# All local models, both sets, both directions. Resumable: rerun to continue.
translate:
	$(PY) src/run_translate_eval.py

# Google baseline: official Cloud Translation API v2 only; key in .env (GOOGLE_TRANSLATE_API_KEY).
# Billed and sends text to Google, so NOT part of `eval`. Cached: a rerun sends only what is missing.
# Monthly guard 350,000 characters (data/cache/google_usage.json). Run google-count first.
google-count:
	$(PY) src/run_google_eval.py --count

google:
	$(PY) src/run_google_eval.py

# Speed (cache off, same 50 sentences, 3 runs, one model at a time) and peak memory -> results/speed_memory*.csv
speed:
	$(PY) src/run_speed_test.py --repeats 3

# HF commit hashes of every model, from the local cache -> results/model_versions.csv
versions:
	HF_HUB_OFFLINE=1 $(PY) src/record_versions.py

# COMET in its own env (pinned; does not touch .venv). Scores saved translations offline.
comet-env:
	/opt/homebrew/bin/python3.12 -m venv .venv-comet && .venv-comet/bin/pip install --no-deps -r requirements-comet.txt

comet:
	.venv-comet/bin/python src/run_comet.py

# Scores, bootstrap, results table -> results/ (includes Google if its outputs exist)
score:
	$(PY) src/run_score.py

eval: test-set translate speed versions comet score
