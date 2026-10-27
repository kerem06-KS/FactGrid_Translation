"""SQLite cache for translation calls.

Every translation is cached by (model, a hash of its settings, source
language, target language, and the exact input text). This means:
  - rerunning a script never re-translates text it has already seen
  - Google Cloud API calls are never sent twice for the same text,
    which keeps us under the monthly character budget
  - results are reproducible: the same inputs always produce the same
    cached outputs
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any

DEFAULT_CACHE_PATH = Path(__file__).resolve().parents[2] / "data" / "cache" / "translations.sqlite3"


class TranslationCache:
    def __init__(self, path: Path | str = DEFAULT_CACHE_PATH):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.path)
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS translations (
                cache_key TEXT PRIMARY KEY,
                model TEXT NOT NULL,
                settings_json TEXT NOT NULL,
                src_lang TEXT NOT NULL,
                tgt_lang TEXT NOT NULL,
                source_text TEXT NOT NULL,
                translated_text TEXT NOT NULL,
                char_count INTEGER NOT NULL
            )
            """
        )
        self._conn.commit()

    @staticmethod
    def _settings_fingerprint(settings: dict[str, Any]) -> str:
        return json.dumps(settings, sort_keys=True, default=str)

    def _key(self, model: str, settings: dict[str, Any], src_lang: str, tgt_lang: str, text: str) -> str:
        settings_str = self._settings_fingerprint(settings)
        raw = f"{model}|{settings_str}|{src_lang}|{tgt_lang}|{text}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def get(self, model: str, settings: dict[str, Any], src_lang: str, tgt_lang: str, text: str) -> str | None:
        key = self._key(model, settings, src_lang, tgt_lang, text)
        row = self._conn.execute(
            "SELECT translated_text FROM translations WHERE cache_key = ?", (key,)
        ).fetchone()
        return row[0] if row else None

    def set(
        self,
        model: str,
        settings: dict[str, Any],
        src_lang: str,
        tgt_lang: str,
        text: str,
        translated_text: str,
    ) -> None:
        key = self._key(model, settings, src_lang, tgt_lang, text)
        self._conn.execute(
            """
            INSERT OR REPLACE INTO translations
                (cache_key, model, settings_json, src_lang, tgt_lang, source_text, translated_text, char_count)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                key,
                model,
                self._settings_fingerprint(settings),
                src_lang,
                tgt_lang,
                text,
                translated_text,
                len(text),
            ),
        )
        self._conn.commit()

    def chars_sent_this_month(self, model: str, year_month: str) -> int:
        """Sum of character counts for cache rows written this calendar month.

        Note: this is an approximation based on cache *content*, not a
        timestamped ledger (the cache table has no insert time). The
        Google budget guard keeps its own month ledger separately
        (see translators/google_cloud.py) -- this method exists for
        inspection/debugging only.
        """
        raise NotImplementedError(
            "Cache does not timestamp rows; use the Google client's own "
            "monthly usage ledger (data/cache/google_usage.json) instead."
        )

    def close(self) -> None:
        self._conn.close()
