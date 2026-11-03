"""Clean raw per-page AKT 6e text into paragraphs of usable prose,
logging every automatic fix so the user can review what changed.

Pipeline, in order:
  1. Join all pages for one language into one stream, inserting a
     page-break marker so we can still recover source page numbers.
  2. Remove running headers ("INTRODUCTION" / "GİRİŞ" + page number,
     on their own lines, in either order -- see extract.py).
  3. Remove non-prose blocks: tables (name/number listings) and the
     "Errata and further comments" / "düzeltmeler ve ek yorumlar"
     citation lists at the end of the page ranges.
  4. Rejoin line-end hyphenation (pdftotext normal mode already joins
     most of these; we only need to fix the ones it left as literal
     "word-\\nword" patterns).
  5. Fix known OCR digit errors: "1 O" -> "10" style patterns, and
     remove the stray space before Turkish suffix apostrophes.
  6. NFC-normalize Unicode.
  7. Split into paragraphs (blank-line separated).

Every substitution in steps 3-5 is appended to the cleaning log so
nothing is silently changed without a record.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

HEADER_WORDS = {"INTRODUCTION", "GİRİŞ", "GIRIS", ".. :uIJUCTION"}  # last one: known OCR garble of "INTRODUCTION" on EN p.30


@dataclass
class CleaningLogEntry:
    page: int
    rule: str
    before: str
    after: str


@dataclass
class CleaningResult:
    paragraphs: list[tuple[int, str]]  # (first_page_number, paragraph_text)
    log: list[CleaningLogEntry] = field(default_factory=list)


def _is_header_line(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return False
    if stripped in HEADER_WORDS:
        return True
    if re.fullmatch(r"\d{1,3}", stripped):
        return True  # bare page number line
    return False


def _strip_headers(pages: list[tuple[int, str]], log: list[CleaningLogEntry]) -> list[tuple[int, str]]:
    """Remove the first 1-2 lines of each page if they are the running
    header/page-number pattern (see extract.py's page dump: header
    text and page number appear as the first two non-empty lines, in
    either order)."""
    out = []
    for page, text in pages:
        lines = text.split("\n")
        # find index of first non-empty line, check up to 2 header-like
        # lines at the very start of the page text
        removed = 0
        idx = 0
        header_lines_seen = 0
        while idx < len(lines) and header_lines_seen < 2:
            if lines[idx].strip() == "":
                idx += 1
                continue
            if _is_header_line(lines[idx]):
                log.append(CleaningLogEntry(page, "strip_header", lines[idx], ""))
                idx += 1
                header_lines_seen += 1
                removed += 1
                continue
            break
        out.append((page, "\n".join(lines[idx:])))
    return out


# Markers for the start of a non-prose block we exclude until the next
# recognized prose paragraph start, or end of page range. These are
# matched against a normalized (lowercased) version of each paragraph.
TABLE_SECTION_HEADERS_EN = ["caravans", "silver shipments"]
TABLE_SECTION_HEADERS_TR = ["kervanlar", "gümüş sevkiyat"]
ERRATA_HEADERS_EN = ["errata and further comments"]
ERRATA_HEADERS_TR = ["düzeltmeler ve ek yorumlar", "duzeltmeler ve ek yorumlar"]

# A paragraph is "table-like" if it's mostly short lines of
# Name / number-colon-number shape with little connected prose --
# used to drop the per-row table fragments that pdftotext breaks into
# many tiny "paragraphs" between blank lines (see p.39/p.80 dump).
_TABLE_ROW_RE = re.compile(r"^\s*[\w'’()?.-]+\s*$|^\s*\d+\s*:\s*[\d,;: ]+\s*$")


def _looks_like_table_row(paragraph: str) -> bool:
    lines = [l for l in paragraph.split("\n") if l.strip()]
    if not lines:
        return False
    return all(_TABLE_ROW_RE.match(l) for l in lines)


def _split_paragraphs(pages: list[tuple[int, str]]) -> list[tuple[int, str]]:
    """Split each page's text on blank lines, keep track of the page
    each paragraph started on."""
    out = []
    for page, text in pages:
        # collapse 3+ newlines to exactly 2 (one blank line) first
        text = re.sub(r"\n{3,}", "\n\n", text)
        chunks = [c.strip() for c in text.split("\n\n")]
        for c in chunks:
            if c:
                out.append((page, c))
    return out


_ALL_ERRATA_HEADERS = ERRATA_HEADERS_EN + ERRATA_HEADERS_TR


def _find_errata_start_in_lines(para: str) -> int | None:
    """Return the character offset where an errata-section header
    line begins within a paragraph, or None if not found. The source
    PDF has no blank line between the last real prose sentence and
    this heading (see p.39/p.80), so we have to search line-by-line
    within an already-split paragraph, not just check the start."""
    lines = para.split("\n")
    offset = 0
    for line in lines:
        norm = line.lower().strip()
        if any(h in norm for h in _ALL_ERRATA_HEADERS):
            return offset
        offset += len(line) + 1  # +1 for the \n joiner
    return None


def _drop_excluded_sections(paragraphs: list[tuple[int, str]], log: list[CleaningLogEntry]) -> list[tuple[int, str]]:
    """Drop table paragraphs and, from the errata/corrections-list
    header onward, drop the rest of that paragraph plus every
    following paragraph in the page range (the errata list runs to
    the end of our extracted page range in both EN p.39 and TR
    p.80)."""
    out = []
    in_errata = False
    for page, para in paragraphs:
        if in_errata:
            log.append(CleaningLogEntry(page, "drop_errata_section_body", para[:60], ""))
            continue

        errata_offset = _find_errata_start_in_lines(para)
        if errata_offset is not None:
            kept = para[:errata_offset].strip()
            dropped = para[errata_offset:]
            log.append(CleaningLogEntry(page, "drop_errata_section_start", dropped[:60], ""))
            in_errata = True
            if kept:
                out.append((page, kept))
            continue

        norm = para.lower().strip()
        if any(norm.startswith(h) for h in TABLE_SECTION_HEADERS_EN + TABLE_SECTION_HEADERS_TR):
            log.append(CleaningLogEntry(page, "drop_table_section_header", para[:60], ""))
            continue
        if _looks_like_table_row(para):
            log.append(CleaningLogEntry(page, "drop_table_row", para[:60], ""))
            continue
        out.append((page, para))
    return out


_HYPHEN_LINEBREAK_RE = re.compile(r"(\w)-\n(\w)")


def _rejoin_hyphens(paragraphs: list[tuple[int, str]], log: list[CleaningLogEntry]) -> list[tuple[int, str]]:
    """Rejoin any remaining literal 'word-\\nword' patterns. We check a
    small dictionary-free heuristic: only rejoin (dropping the hyphen)
    when the two fragments, joined, don't contain another hyphen
    nearby that would suggest it's a real compound (e.g. Salim-Assur
    split across a line is "Salim-\\nAssur" -- rejoining as
    "SalimAssur" would be wrong). Since we can't safely tell real
    compounds from line-break hyphens with certainty here, we keep
    the hyphen but remove the line break, i.e. normalize to
    "word-word" on one line, and log every occurrence for review
    rather than guessing which ones should lose the hyphen."""
    out = []
    for page, para in paragraphs:
        def _replace(m: re.Match) -> str:
            return f"{m.group(1)}-{m.group(2)}"

        new_para, n = _HYPHEN_LINEBREAK_RE.subn(_replace, para)
        if n:
            log.append(CleaningLogEntry(page, "rejoin_linebreak_hyphen", para[:80], new_para[:80]))
        out.append((page, new_para))
    return out


# "1 O" / "201 O" style digit-0-read-as-letter-O errors: a run of
# digits, an optional space, then a capital O. NOT auto-fixed: Turkish
# "O" is also a real word (the pronoun "he/she/it"), and a preceding
# digit doesn't rule that out -- a real example found in this text is
# "...bahsedilmişti. 95 O ve kardeşi..." which is "(...). He and his
# brother..." in the English original (the "95" here is unrelated
# OCR noise, not part of the following "O"). Auto-"fixing" that would
# have silently corrupted a real sentence, and several genuinely
# correct cases ("REL 11 O civarında" -> "REL 110 civarında") have the
# exact same surface shape (digit, space, O, space, lowercase word),
# so this can't be told apart by a safe regex. We flag every
# occurrence for manual review instead of guessing.
_DIGIT_O_RE = re.compile(r"(\d)\s?O\b")

# Space before a Turkish suffix apostrophe: "Kanis 'ten" -> "Kanis'ten"
_SPACE_APOSTROPHE_RE = re.compile(r"(\w) '(\w)")


def _local_context(text: str, start: int, end: int, radius: int = 25) -> str:
    """A short window of text around [start, end) for log readability,
    instead of always showing the start of the (possibly long)
    paragraph, which often doesn't even contain the match."""
    lo = max(0, start - radius)
    hi = min(len(text), end + radius)
    return text[lo:hi]


def _fix_known_ocr_errors(paragraphs: list[tuple[int, str]], log: list[CleaningLogEntry]) -> list[tuple[int, str]]:
    out = []
    for page, para in paragraphs:
        new_para = para

        # Flag only -- do not auto-fix (see comment above _DIGIT_O_RE).
        for m in list(_DIGIT_O_RE.finditer(new_para)):
            ctx = _local_context(new_para, m.start(), m.end())
            log.append(CleaningLogEntry(page, "flag_possible_digit_o_error", ctx, "NEEDS MANUAL REVIEW"))

        for m in list(_SPACE_APOSTROPHE_RE.finditer(new_para)):
            before_ctx = _local_context(new_para, m.start(), m.end())
            after_text = f"{m.group(1)}'{m.group(2)}"
            after_ctx = before_ctx.replace(m.group(0), after_text, 1)
            log.append(CleaningLogEntry(page, "fix_space_before_apostrophe", before_ctx, after_ctx))

        def _fix_apostrophe(m: re.Match) -> str:
            return f"{m.group(1)}'{m.group(2)}"

        new_para = _SPACE_APOSTROPHE_RE.sub(_fix_apostrophe, new_para)

        out.append((page, new_para))
    return out


def clean_pages(pages: list[tuple[int, str]]) -> CleaningResult:
    log: list[CleaningLogEntry] = []
    pages = _strip_headers(pages, log)
    paragraphs = _split_paragraphs(pages)
    paragraphs = _drop_excluded_sections(paragraphs, log)
    paragraphs = _rejoin_hyphens(paragraphs, log)
    paragraphs = _fix_known_ocr_errors(paragraphs, log)
    paragraphs = [(p, unicodedata.normalize("NFC", t)) for p, t in paragraphs]
    # collapse any internal newlines left within a paragraph into spaces
    paragraphs = [(p, re.sub(r"\s*\n\s*", " ", t).strip()) for p, t in paragraphs]
    paragraphs = [(p, re.sub(r"\s{2,}", " ", t)) for p, t in paragraphs]
    return CleaningResult(paragraphs=paragraphs, log=log)
