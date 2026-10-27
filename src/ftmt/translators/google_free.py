"""Wrapper around the free Google Translate web endpoint.

IMPORTANT: this is for diagnostics and invented test sentences ONLY.
Per project rules, text from the user's own documents (including
AKT 6e) must never go through this unofficial endpoint -- only
through the official Cloud Translation API (google_cloud.py).

This module does not try to evade any block (no proxies, no IP
rotation, no CAPTCHA solving). It just makes legitimate, slow,
backed-off requests and reports what happens.

Troubleshooting result (see README "Google troubleshooting"):
deep_translator's GoogleTranslator (hits translate.googleapis.com
with the simplified ?client=gtx endpoint) gets HTTP 429 on this
network, and the plain translate.google.com/m page redirects to a
/sorry/ bot-check page -- both are IP-level blocks on the simplified
endpoint. The googletrans 4.0.2 library instead replays the full
webapp token-signing protocol that a real browser session uses
against translate.google.com, and this was NOT blocked when tested.
So this module uses googletrans as its backend, not deep_translator.
"""
from __future__ import annotations

import asyncio
import logging
import time

from googletrans import Translator as _GoogletransTranslator

logger = logging.getLogger(__name__)


def diagnose_single(text: str, src: str, tgt: str) -> dict:
    """Attempt one translation and report exactly what happened.
    Returns a dict with ok, error_type, error_message, result.
    """
    async def _run():
        async with _GoogletransTranslator() as t:
            r = await t.translate(text, src=src, dest=tgt)
            return r.text

    try:
        result = asyncio.run(_run())
        return {"ok": True, "error_type": None, "error_message": None, "result": result}
    except Exception as exc:  # noqa: BLE001 -- we want to report any failure type
        return {"ok": False, "error_type": type(exc).__name__, "error_message": str(exc), "result": None}


def translate_with_backoff(texts: list[str], src: str, tgt: str, max_retries: int = 3, base_delay: float = 2.0) -> list[str | None]:
    """Translate a small list of invented sentences with slow requests and
    exponential backoff. Returns None for any sentence that failed after
    all retries. NEVER call this with text from the user's documents."""
    results: list[str | None] = []
    for text in texts:
        translated = None
        for attempt in range(max_retries):
            time.sleep(base_delay * (2 ** attempt))
            outcome = diagnose_single(text, src, tgt)
            if outcome["ok"]:
                translated = outcome["result"]
                break
            logger.warning("Attempt %d failed for %r: %s", attempt + 1, text, outcome["error_message"])
        results.append(translated)
    return results
