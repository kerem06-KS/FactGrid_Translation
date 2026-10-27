"""Google Cloud Translation API v2 (Basic) backend -- the official,
billed route for the Google baseline. Used only when the free
endpoint stays blocked.

Setup (done once, by the user, outside this code):
  1. Create/select a Google Cloud project.
  2. Enable billing on it (required even to stay in the free tier).
  3. Enable the "Cloud Translation API".
  4. Create an API key, restrict it to the Cloud Translation API.
  5. Set GOOGLE_TRANSLATE_API_KEY in a git-ignored .env file (or the
     shell environment). Never commit the key.
  6. Set a budget alert and a daily quota cap in the Cloud Console
     (see README "Google Cloud setup" section for exact steps).

This module adds its OWN budget guard on top of whatever is set in
the Cloud Console, because console-side budget alerts are
notifications, not hard stops -- they can arrive after the spend
already happened. The guard here refuses to send a request that
would push this calendar month's character count over the
configured limit, and persists its running count to a local JSON
ledger so it survives across script runs.

Default monthly budget: 350,000 characters (conservative; the
actual free-tier allowance should be confirmed with Google billing
docs before relying on it -- see README).
"""
from __future__ import annotations

import datetime as dt
import json
import logging
import os
from pathlib import Path

logger = logging.getLogger(__name__)

USAGE_LEDGER_PATH = Path(__file__).resolve().parents[3] / "data" / "cache" / "google_usage.json"
DEFAULT_MONTHLY_CHAR_BUDGET = 350_000


class BudgetExceeded(RuntimeError):
    pass


class MonthlyBudgetGuard:
    """Tracks characters sent to the Google Cloud API this calendar month
    and refuses to send more once the configured budget is hit."""

    def __init__(self, monthly_char_budget: int = DEFAULT_MONTHLY_CHAR_BUDGET, ledger_path: Path = USAGE_LEDGER_PATH):
        self.monthly_char_budget = monthly_char_budget
        self.ledger_path = ledger_path
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        self._ledger = self._load()

    def _load(self) -> dict:
        if self.ledger_path.exists():
            return json.loads(self.ledger_path.read_text())
        return {}

    def _save(self) -> None:
        self.ledger_path.write_text(json.dumps(self._ledger, indent=2))

    @staticmethod
    def _current_month_key() -> str:
        return dt.date.today().strftime("%Y-%m")

    def used_this_month(self) -> int:
        return self._ledger.get(self._current_month_key(), 0)

    def remaining_this_month(self) -> int:
        return max(0, self.monthly_char_budget - self.used_this_month())

    def check_and_reserve(self, char_count: int) -> None:
        """Raise BudgetExceeded if sending char_count more characters this
        month would exceed the budget. Otherwise reserve them."""
        month_key = self._current_month_key()
        used = self._ledger.get(month_key, 0)
        if used + char_count > self.monthly_char_budget:
            raise BudgetExceeded(
                f"Sending {char_count} more characters would bring this month's "
                f"total to {used + char_count}, over the {self.monthly_char_budget} budget. "
                f"Already used {used} this month. Wait until next month or raise "
                f"the budget explicitly."
            )
        self._ledger[month_key] = used + char_count
        self._save()


class GoogleCloudTranslator:
    """Minimal wrapper around google-cloud-translate v2, with the budget
    guard and explicit src/tgt languages (never auto-detect)."""

    name = "google_cloud_v2"

    def __init__(self, monthly_char_budget: int = DEFAULT_MONTHLY_CHAR_BUDGET, api_key: str | None = None):
        self.budget = MonthlyBudgetGuard(monthly_char_budget)
        self.api_key = api_key or os.environ.get("GOOGLE_TRANSLATE_API_KEY")
        if not self.api_key:
            raise RuntimeError(
                "GOOGLE_TRANSLATE_API_KEY is not set. Put it in a git-ignored "
                ".env file or export it in your shell before running this."
            )
        self._client = None

    def _load_client(self):
        if self._client is None:
            from google.cloud import translate_v2 as translate

            self._client = translate.Client(client_options={"api_key": self.api_key})
        return self._client

    def settings(self) -> dict:
        return {
            "api": "Cloud Translation API v2 (Basic)",
            "monthly_char_budget": self.budget.monthly_char_budget,
            "reason": "official, billed endpoint used only because the free endpoint is IP-blocked (HTTP 429 / sorry redirect)",
        }

    def translate(self, texts: list[str], src_lang: str, tgt_lang: str) -> list[str]:
        total_chars = sum(len(t) for t in texts)
        self.budget.check_and_reserve(total_chars)  # raises BudgetExceeded if over
        client = self._load_client()
        results = []
        for t in texts:
            resp = client.translate(t, source_language=src_lang, target_language=tgt_lang, format_="text")
            results.append(resp["translatedText"])
        return results
