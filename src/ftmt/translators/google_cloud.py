"""Monthly character budget guard for the official Google Cloud
Translation API (v2 Basic).

The requests themselves are made by src/run_google_eval.py, which calls
the official REST endpoint directly with the API key in a header (the
google-cloud-translate v2 client ignores API keys and demands Application
Default Credentials, so the earlier client-library wrapper was removed;
a copy is in _to_delete/).

This guard sits on top of whatever is set in the Cloud Console, because
console-side budget alerts are notifications, not hard stops -- they can
arrive after the spend already happened. It refuses to reserve characters
that would push this calendar month's count over the configured limit,
and persists its running count to a local JSON ledger
(data/cache/google_usage.json) so it survives across script runs.

Default monthly budget: 350,000 characters (configurable).
"""
from __future__ import annotations

import datetime as dt
import json
import logging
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
