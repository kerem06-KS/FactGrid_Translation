"""Google baseline: official Cloud Translation API v2 (Basic) only.

The API key is read from GOOGLE_TRANSLATE_API_KEY (git-ignored .env or the
shell). It is never printed: every error message and traceback is passed
through a redaction step first (v2 puts the key in the request URL).

Nothing is sent twice: each sentence's result goes into the SQLite
translation cache as soon as it arrives; reruns read from the cache and
send only what is missing. Before each request the monthly budget guard
(data/cache/google_usage.json, default 350,000 characters) reserves the
characters and refuses the request if the month's total would go over.

Inputs get the same preprocessing as the local models (NFC, no number
masking). Source and target languages are always explicit.

Network time: wall-clock seconds per request (one sentence per request),
measured only for sentences actually sent, never for cache hits. It is
round-trip time over the internet, not comparable to local compute time.

Requests go straight to the official REST endpoint
(translation.googleapis.com/language/translate/v2) with the key in a
header; see V2RestClient for why not the client library.

Usage:
    .venv/bin/python src/run_google_eval.py --check 5      # 5 FLORES dev sentences, both directions
    .venv/bin/python src/run_google_eval.py --count        # characters still to send, nothing sent
    .venv/bin/python src/run_google_eval.py                # full run (devtest + archaeology, both directions)

Outputs (git-ignored): data/outputs/translations/{set}/google_cloud_{direction}.csv,
data/outputs/google_network_time/{set}_{direction}.csv (id, seconds; no text).
Summary (no text): results/google_network_time.csv.
"""
from __future__ import annotations

import argparse
import datetime as dt
import logging
import os
import sys
import time
import traceback
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

from ftmt.cache import TranslationCache
from ftmt.data.flores import load_pairs
from ftmt.eval_data import SETS, load_set, source_and_reference
from ftmt.preprocess import preprocess_batch
from ftmt.translators.google_cloud import DEFAULT_MONTHLY_CHAR_BUDGET, MonthlyBudgetGuard

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "outputs" / "translations"
TIME_DIR = ROOT / "data" / "outputs" / "google_network_time"
RESULTS = ROOT / "results"

MODEL_KEY = "google_cloud"
CACHE_MODEL = "google_cloud_v2"
# Cache-key settings. Basic v2 has no decoding options; format=text stops
# HTML-escaping of quotes/apostrophes in the output.
SETTINGS = {"api": "Cloud Translation API v2 (Basic)", "format": "text", "model": "default (nmt)"}
DIRECTIONS = ("tr-en", "en-tr")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
for noisy in ("urllib3", "google", "google.auth", "requests"):
    logging.getLogger(noisy).setLevel(logging.WARNING)
logger = logging.getLogger("google_eval")


def load_key() -> str:
    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env", override=False)
    except ImportError:
        pass
    key = os.environ.get("GOOGLE_TRANSLATE_API_KEY", "").strip()
    if not key:
        sys.exit("GOOGLE_TRANSLATE_API_KEY is not set (.env or shell).")
    return key


class Redactor:
    def __init__(self, key: str):
        self.key = key

    def __call__(self, text: str) -> str:
        return text.replace(self.key, "[REDACTED]") if self.key else text


V2_ENDPOINT = "https://translation.googleapis.com/language/translate/v2"


class V2RestClient:
    """Direct call to the official Cloud Translation v2 REST endpoint.

    The google-cloud-translate v2 client ignores client_options api_key
    and demands Application Default Credentials, so we call the same
    endpoint ourselves. The key goes in the X-Goog-Api-Key header, so it
    never appears in a URL, log line or error message.
    """

    def __init__(self, key: str):
        import requests
        self._session = requests.Session()
        self._session.headers.update({"X-Goog-Api-Key": key})

    def translate(self, text: str, source_language: str, target_language: str, format_: str = "text") -> dict:
        r = self._session.post(V2_ENDPOINT, timeout=60, data={
            "q": text, "source": source_language, "target": target_language, "format": format_})
        if r.status_code != 200:
            raise RuntimeError(f"HTTP {r.status_code}: {r.text[:500]}")
        return r.json()["data"]["translations"][0]


def make_client(key: str):
    return V2RestClient(key)


def out_path(set_name: str, direction: str) -> Path:
    return OUT_DIR / set_name / f"{MODEL_KEY}_{direction}.csv"


def jobs(sets: list[str]):
    for s in sets:
        df = load_set(s)
        for d in DIRECTIONS:
            sources, refs = source_and_reference(df, d)
            prepared, _ = preprocess_batch(sources, use_number_masking=False)
            yield s, d, df["id"].tolist(), prepared, refs


def uncached_chars(cache: TranslationCache, texts: list[str], d: str) -> tuple[int, int]:
    src, tgt = d.split("-")
    missing = [t for t in texts if cache.get(CACHE_MODEL, SETTINGS, src, tgt, t) is None]
    return len(missing), sum(len(t) for t in missing)


def translate_texts(client, guard, cache, texts, d, redact) -> tuple[list[str], list[float | None]]:
    src, tgt = d.split("-")
    outs: list[str] = []
    secs: list[float | None] = []
    for i, t in enumerate(texts):
        hit = cache.get(CACHE_MODEL, SETTINGS, src, tgt, t)
        if hit is not None:
            outs.append(hit)
            secs.append(None)
            continue
        last_err = None
        for attempt in (1, 2):
            guard.check_and_reserve(len(t))  # raises BudgetExceeded; counts retries too
            try:
                t0 = time.perf_counter()
                resp = client.translate(t, source_language=src, target_language=tgt, format_="text")
                elapsed = time.perf_counter() - t0
                break
            except Exception as exc:  # noqa: BLE001
                last_err = redact(f"{type(exc).__name__}: {exc}")
                logger.error("request failed (attempt %d): %s", attempt, last_err)
                if attempt == 1:
                    time.sleep(5)
        else:
            raise RuntimeError(f"same request failed twice, stopping: {last_err}")
        text_out = resp["translatedText"]
        cache.set(CACHE_MODEL, SETTINGS, src, tgt, t, text_out)
        outs.append(text_out)
        secs.append(elapsed)
        if (i + 1) % 100 == 0:
            logger.info("  %d/%d", i + 1, len(texts))
    return outs, secs


def run_check(n: int, client, guard, cache, redact) -> None:
    en, tr = load_pairs("dev")
    rows = {"en": en[:n], "tr": tr[:n]}
    for d in DIRECTIONS:
        src = d.split("-")[0]
        texts, _ = preprocess_batch(rows[src], use_number_masking=False)
        outs, secs = translate_texts(client, guard, cache, texts, d, redact)
        print(f"\n== FLORES dev, first {n} sentences, {d} ==")
        for t, o, s in zip(texts, outs, secs):
            tag = "cached" if s is None else f"{s:.2f}s"
            print(f"[{tag}] {t}\n   -> {o}")
    print(f"\nCharacters used this month (guard ledger): {guard.used_this_month():,} of {guard.monthly_char_budget:,}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", type=int, metavar="N", help="translate the first N FLORES dev sentences, both directions")
    ap.add_argument("--count", action="store_true", help="report characters still to send; send nothing")
    ap.add_argument("--sets", nargs="*", default=list(SETS))
    ap.add_argument("--budget", type=int, default=DEFAULT_MONTHLY_CHAR_BUDGET)
    args = ap.parse_args()

    cache = TranslationCache()
    guard = MonthlyBudgetGuard(args.budget)

    if args.count:
        total = 0
        for s, d, _, texts, _ in jobs(args.sets):
            n, c = uncached_chars(cache, texts, d)
            total += c
            print(f"{s:12s} {d}: {len(texts):5d} sentences, {n:5d} not cached, {c:8,d} characters to send")
        print(f"Total to send: {total:,} characters. Used this month: {guard.used_this_month():,}; "
              f"budget {guard.monthly_char_budget:,}; remaining {guard.remaining_this_month():,}.")
        return

    key = load_key()
    redact = Redactor(key)
    try:
        client = make_client(key)
        if args.check:
            run_check(args.check, client, guard, cache, redact)
            return
        run_date = dt.date.today().isoformat()
        summary = []
        for s, d, ids, texts, refs in jobs(args.sets):
            logger.info("google %s %s: %d sentences", s, d, len(texts))
            outs, secs = translate_texts(client, guard, cache, texts, d, redact)
            df = pd.DataFrame({"id": ids, "source": texts, "reference": refs,
                               "translation": outs, "failed": [o.strip() == "" for o in outs]})
            p = out_path(s, d)
            p.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(p.with_suffix(".tmp"), index=False)
            p.with_suffix(".tmp").replace(p)
            tp = TIME_DIR / f"{s}_{d}.csv"
            tp.parent.mkdir(parents=True, exist_ok=True)
            sent = [x for x in secs if x is not None]
            if sent:  # keep timings from the run that actually sent the text; add to earlier runs' timings
                new_t = pd.DataFrame({"id": ids, "seconds": secs}).dropna()
                if tp.exists():
                    old_t = pd.read_csv(tp)
                    new_t = pd.concat([old_t[~old_t["id"].isin(new_t["id"])], new_t], ignore_index=True)
                new_t.to_csv(tp, index=False)
                summary.append({"set": s, "direction": d, "date": run_date, "n_requests": len(sent)})
        if summary:
            write_summary()
        logger.info("Characters used this month: %d of %d", guard.used_this_month(), guard.monthly_char_budget)
    except Exception as exc:  # noqa: BLE001
        msg = redact("".join(traceback.format_exception(exc)))
        sys.exit(msg)
    finally:
        cache.close()


def write_summary() -> None:
    rows = []
    for s in SETS:
        for d in DIRECTIONS:
            tp = TIME_DIR / f"{s}_{d}.csv"
            if not tp.exists():
                continue
            t = pd.read_csv(tp)["seconds"]
            rows.append({"model": MODEL_KEY, "set": s, "direction": d, "n_requests": len(t),
                         "sentences_per_request": 1,
                         "network_seconds_per_sentence_median": round(t.median(), 3),
                         "network_seconds_per_sentence_mean": round(t.mean(), 3),
                         "network_seconds_p10": round(t.quantile(0.1), 3),
                         "network_seconds_p90": round(t.quantile(0.9), 3),
                         "network_seconds_total": round(t.sum(), 1),
                         "date": dt.datetime.fromtimestamp(tp.stat().st_mtime).date().isoformat()})
    pd.DataFrame(rows).to_csv(RESULTS / "google_network_time.csv", index=False)


if __name__ == "__main__":
    main()
