"""Extract raw text from the AKT 6e PDF's parallel EN/TR introduction pages.

Page ranges are PDF page numbers (confirmed in Phase 0, see CLAUDE.md):
  EN introduction prose: 15-34, 37-38, 39 (tables/footnotes within these
    pages get filtered out later in clean.py, not here)
  TR GİRİŞ prose:        55-75, 77-79, 80

We deliberately extract page-by-page (not the whole range in one
pdftotext call) so we can keep a page number on every line, needed
later for the review CSV and for debugging alignment.

Uses `pdftotext` in normal mode (no -layout), which Phase 0 found
already rejoins most line-end hyphens and is the better default for
this PDF's prose pages.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

PDF_PATH = Path(__file__).resolve().parents[3] / "data" / "raw" / "akt" / "AKT_6e.pdf"

EN_INTRO_PAGES = list(range(15, 35)) + [37, 38, 39]
TR_INTRO_PAGES = list(range(55, 76)) + [77, 78, 79, 80]


def extract_page(pdf_path: Path, page: int) -> str:
    result = subprocess.run(
        ["pdftotext", "-f", str(page), "-l", str(page), str(pdf_path), "-"],
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout


def extract_pages(pdf_path: Path, pages: list[int]) -> list[tuple[int, str]]:
    """Returns a list of (page_number, raw_text) tuples."""
    return [(p, extract_page(pdf_path, p)) for p in pages]


def extract_intro(pdf_path: Path = PDF_PATH) -> tuple[list[tuple[int, str]], list[tuple[int, str]]]:
    """Returns (en_pages, tr_pages), each a list of (page_number, raw_text)."""
    en_pages = extract_pages(pdf_path, EN_INTRO_PAGES)
    tr_pages = extract_pages(pdf_path, TR_INTRO_PAGES)
    return en_pages, tr_pages


if __name__ == "__main__":
    en_pages, tr_pages = extract_intro()
    print(f"Extracted {len(en_pages)} EN pages, {len(tr_pages)} TR pages")
    from ftmt.akt.words import word_count

    en_words = sum(word_count(t) for _, t in en_pages)
    tr_words = sum(word_count(t) for _, t in tr_pages)
    print(f"EN words (raw, incl. headers/footnotes/tables): {en_words}")
    print(f"TR words (raw, incl. headers/footnotes/tables): {tr_words}")
