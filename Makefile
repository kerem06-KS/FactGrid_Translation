PY := .venv/bin/python

.PHONY: akt-clean akt-align test-set translate speed comet-env comet score eval

akt-clean:
	$(PY) src/run_akt_extract_clean.py

akt-align:
	$(PY) src/run_akt_align.py --skip-pilot

# Verified pilot -> data/processed/test_set.csv (stops unless 98 pairs)
test-set:
	$(PY) src/build_test_set.py --expected 98

# All local models, both sets, both directions. Resumable: rerun to continue.
translate:
	$(PY) src/run_translate_eval.py

# Speed (cache off, same 50 sentences) and peak memory -> results/speed_memory.csv
speed:
	$(PY) src/run_speed_test.py

# COMET in its own env (pinned; does not touch .venv). Scores saved translations offline.
comet-env:
	/opt/homebrew/bin/python3.12 -m venv .venv-comet && .venv-comet/bin/pip install --no-deps -r requirements-comet.txt

comet:
	.venv-comet/bin/python src/run_comet.py

# Scores, bootstrap, results table -> results/
score:
	$(PY) src/run_score.py

eval: test-set translate speed comet score
