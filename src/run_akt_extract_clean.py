"""Phase 2 step: extract + clean the AKT 6e parallel introduction,
write interim sentence files and the cleaning log, and report the
actual sentence counts before any alignment/pilot work.

Usage:
    .venv/bin/python src/run_akt_extract_clean.py
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from ftmt.akt.clean import clean_pages
from ftmt.akt.extract import extract_intro
from ftmt.akt.sentences import paragraphs_to_sentences
from ftmt.akt.words import word_count

INTERIM_DIR = Path(__file__).parent.parent / "data" / "interim"
INTERIM_DIR.mkdir(parents=True, exist_ok=True)


def write_sentences_csv(sentences, path: Path, lang: str) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["sentence_id", "lang", "page", "paragraph_index", "text"])
        for i, s in enumerate(sentences):
            writer.writerow([f"{lang}_{i}", lang, s.page, s.paragraph_index, s.text])


def write_cleaning_log(log_entries, path: Path, lang: str) -> None:
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        for e in log_entries:
            writer.writerow([lang, e.page, e.rule, e.before, e.after])


def main() -> None:
    en_pages, tr_pages = extract_intro()
    en_result = clean_pages(en_pages)
    tr_result = clean_pages(tr_pages)

    en_sents = paragraphs_to_sentences(en_result.paragraphs)
    tr_sents = paragraphs_to_sentences(tr_result.paragraphs)

    write_sentences_csv(en_sents, INTERIM_DIR / "akt6e_en_sentences.csv", "en")
    write_sentences_csv(tr_sents, INTERIM_DIR / "akt6e_tr_sentences.csv", "tr")

    log_path = INTERIM_DIR / "cleaning_log.csv"
    with open(log_path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(["lang", "page", "rule", "before", "after"])
    write_cleaning_log(en_result.log, log_path, "en")
    write_cleaning_log(tr_result.log, log_path, "tr")

    print(f"EN: {len(en_pages)} pages extracted -> {len(en_result.paragraphs)} prose paragraphs -> {len(en_sents)} sentences")
    print(f"TR: {len(tr_pages)} pages extracted -> {len(tr_result.paragraphs)} prose paragraphs -> {len(tr_sents)} sentences")
    print(f"EN cleaned words: {sum(word_count(t) for _, t in en_result.paragraphs)}")
    print(f"TR cleaned words: {sum(word_count(t) for _, t in tr_result.paragraphs)}")
    print(f"Cleaning log: {len(en_result.log) + len(tr_result.log)} automatic fixes/drops logged to {log_path}")
    print(f"Wrote {INTERIM_DIR / 'akt6e_en_sentences.csv'}")
    print(f"Wrote {INTERIM_DIR / 'akt6e_tr_sentences.csv'}")


if __name__ == "__main__":
    main()
