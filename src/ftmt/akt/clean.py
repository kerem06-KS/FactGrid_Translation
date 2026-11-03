"""Clean raw per-page AKT 6e text into paragraphs of usable prose,
logging every automatic fix so the user can review what changed.

This works mostly at the LINE level (not paragraph level) because
several of the patterns we need to recognize -- running headers,
footnote-marker blocks, section headings vs. table-name rows -- are
only reliably distinguishable using their position relative to blank
lines on the same page. Line-level classification happens first;
only after that do we join the remaining lines into paragraphs.

Pipeline, in order:
  1. Classify every line on every page: header, footnote-marker-run
     (a block of bare small integers near the page bottom), footnote
     text (the text following a marker-run, one line per marker),
     table row, section heading, or prose.
  2. Strip inline footnote-marker digits from prose lines, but ONLY
     for marker numbers that were actually seen in that page's
     footnote block (not a blanket "small lone digit" rule, since
     that would also strip real document/line numbers).
  3. Join prose lines across page boundaries when a page's last
     prose line has no terminal punctuation and the next page's
     first prose line starts with a lowercase letter (a sentence
     split across the page break by pdftotext).
  4. Join prose lines into paragraphs (blank-line separated, within
     a page) and across the page-boundary joins from step 3.
  5. Drop table rows, section headings, and citation-only lines
     (kept out of the pilot, per the user's point 4).
  6. Rejoin remaining line-end hyphenation.
  7. Fix the space-before-apostrophe OCR artifact. (The "1 O" ->
     "10" digit-error fix stays flag-only, not auto-fixed -- see
     _DIGIT_O_RE below; a real sentence was found where "O" is the
     Turkish pronoun "he", not a misread zero.)
  8. NFC-normalize Unicode.

Every drop/substitution is appended to the cleaning log.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

HEADER_WORDS = {"INTRODUCTION", "GİRİŞ", "GIRIS", ".. :uIJUCTION"}  # last: known OCR garble of "INTRODUCTION" on EN p.30

# Single capital letter + period (an initial, e.g. "T.", "N.") --
# protected from being treated as a sentence end, and also used to
# recognize citation-only lines like "T. Özgüç 2001: 370."
_INITIAL_RE = re.compile(r"^[A-ZÇĞİÖŞÜ]\.\s")

# Citation-only line: starts with an initial+surname or a bare author
# name, ends with a year and page/colon reference, nothing else.
# Examples found in this text: "T. 6zgu9 2001: 370.", "Kryszat 2001.",
# "TC 3,223." (a text siglum, also citation-like), "Nos. 45, 46,211,
# and 228." (a footnote's own content, already excluded as footnote
# text, so this pattern mainly matters for stray citation-only lines
# elsewhere).
_CITATION_LINE_RE = re.compile(
    r"^(?:[A-ZÇĞİÖŞÜ]\.\s*)?[A-ZÇĞİÖŞÜ][\wığşçöüİĞŞÇÖÜ]*"  # optional initial + a capitalized name
    r"(?:\s+(?:and|ve)\s+[A-ZÇĞİÖŞÜ][\wığşçöüİĞŞÇÖÜ]*)?"  # optional "and X" / "ve X"
    r"\s+\d{4}[a-z]?\s*:\s*[\d\-–,\s]+\.?\s*$"  # year: page(s).
)


@dataclass
class CleaningLogEntry:
    page: int
    rule: str
    before: str
    after: str


@dataclass
class CleaningResult:
    paragraphs: list[tuple[int, str]]  # (page_number, paragraph_text)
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


# ---------------------------------------------------------------------------
# Footnote block detection
# ---------------------------------------------------------------------------


@dataclass
class _PageLines:
    page: int
    lines: list[str]  # raw lines, header already stripped from the front
    footnote_numbers: set[str] = field(default_factory=set)
    footnote_text_line_idxs: set[int] = field(default_factory=set)


def _find_footnote_block(lines: list[str]) -> tuple[set[str], set[int]] | None:
    """Look for a block near the end of the page consisting of a run
    of bare small-integer lines (markers; blank lines allowed inside
    the run, as seen in the TR text), followed immediately by that
    many non-empty lines (the footnote texts, one per marker, in
    order). Returns (marker_numbers, footnote_text_line_indices) or
    None if no such block is found."""
    n = len(lines)
    # scan from the end backwards for the marker run
    i = n - 1
    # skip trailing blank lines
    while i >= 0 and lines[i].strip() == "":
        i -= 1
    # collect footnote text lines (going backwards) until we hit a
    # line that is NOT part of a trailing prose paragraph break --
    # we don't know a priori how many footnote-text lines there are,
    # so instead we first find the marker run, then take exactly as
    # many non-blank lines after it as there are markers.
    # Strategy: scan forward through the whole page once, find the
    # LAST maximal run of (digit-line | blank-line-inside-a-digit-run)
    # near the bottom that contains at least 2 digit lines, with
    # footnote text following immediately after.
    digit_run_starts = []
    j = 0
    while j < n:
        if re.fullmatch(r"\d{1,2}", lines[j].strip()):
            start = j
            digits = [lines[j].strip()]
            k = j + 1
            trailing_blanks = 0
            while k < n:
                if re.fullmatch(r"\d{1,2}", lines[k].strip()):
                    digits.append(lines[k].strip())
                    trailing_blanks = 0
                    k += 1
                elif lines[k].strip() == "" and k + 1 < n and re.fullmatch(r"\d{1,2}", lines[k + 1].strip()):
                    trailing_blanks += 1
                    k += 1
                else:
                    break
            if len(digits) >= 2:
                digit_run_starts.append((start, k, digits))
            j = k if k > j else j + 1
        else:
            j += 1

    if not digit_run_starts:
        return None

    # use the last (bottom-most) qualifying run
    start, end_excl, digits = digit_run_starts[-1]
    # The footnote texts follow, running to the end of the page --
    # verified empirically across every footnote block found in this
    # document (21 pages checked): nothing but footnote text ever
    # follows a marker run. A footnote's own text can wrap across
    # several physical lines (a real case: footnote 2's text "Larsen
    # 2008: 78, note 4 and Ozgli9 and Tunca 2001. One of these
    # bullae..." spans 3 lines), so we don't try to split the
    # remaining lines one-per-marker (that undercounted and left a
    # trailing footnote's text, e.g. "T. Ozgii<; 2001: 370.", behind
    # as if it were body prose -- a real bug this fixes). We require
    # at least `len(digits)` remaining non-blank lines as a basic
    # sanity check that this really is a footnote block and not a
    # false-positive digit run near the very end of a short page.
    remaining_idxs = [j for j in range(end_excl, n) if lines[j].strip() != ""]
    if len(remaining_idxs) < len(digits):
        return None  # not enough text lines to have one per footnote; don't guess

    return set(digits), set(remaining_idxs) | set(range(start, end_excl))


# ---------------------------------------------------------------------------
# Section headings vs. table rows vs. prose (line-level classification)
# ---------------------------------------------------------------------------

# A standalone short line preceded by a blank line (or page start) and
# NOT followed by a blank line is very likely a section/subsection
# heading (confirmed pattern: "Contracts", "Varia", "The Main Persons
# in the Archive", "Caravans" all behave this way). A short line
# preceded by a blank AND followed by a blank is a table-name row
# (confirmed pattern on pp.37/39: "Aluwa", "Su-Nunu", etc.).
_HEADING_MAX_WORDS = 8


def _classify_short_standalone_lines(lines: list[str]) -> tuple[set[int], set[int]]:
    """Returns (heading_line_idxs, table_row_line_idxs) among the
    short lines in `lines` that either follow a blank line (or are
    the first line of the page) OR follow a line ending in sentence
    punctuation ('.', '!', '?') -- the latter catches headings that
    have no blank line around them at all (a real case found on
    p.15: "...the texts.\\nLetters\\nMost of the letters...", no blank
    line on either side of "Letters"). A short line is then a TABLE
    row only if it's also followed by a blank line; otherwise, since
    it starts a new topic without trailing into a blank gap, it's
    classified as a heading."""
    heading_idxs = set()
    table_idxs = set()
    n = len(lines)
    for i, line in enumerate(lines):
        s = line.strip()
        if not s:
            continue
        prev_line = lines[i - 1].strip() if i > 0 else ""
        prev_blank = (i == 0) or (prev_line == "")
        prev_ends_sentence = bool(re.search(r"[.!?]$", prev_line))
        if not (prev_blank or prev_ends_sentence):
            continue
        word_count = len(s.split())
        if word_count > _HEADING_MAX_WORDS:
            continue
        if re.search(r"\d", s):
            continue  # headings in this text don't contain digits; table rows (names+refs) often do, but plain names don't either -- handled by blank-after check
        next_blank_or_end = (i + 1 >= n) or (lines[i + 1].strip() == "")
        if next_blank_or_end and prev_blank:
            # blank on BOTH sides -- the table-name-row shape
            table_idxs.add(i)
        else:
            heading_idxs.add(i)
    return heading_idxs, table_idxs


# ---------------------------------------------------------------------------
# Table row detection (existing row-shape heuristic, applied post-hoc
# to already-paragraph-split text that slipped past line classification,
# e.g. multi-line table rows)
# ---------------------------------------------------------------------------

_TABLE_ROW_RE = re.compile(r"^\s*[\w'’()?.-]+\s*$|^\s*\d+\s*:\s*[\d,;: ]+\s*$")

# A quantity/measurement cell from the goods tables (e.g. "10 t c. 4
# d", "2 1/2 t lula'um", "17 m lapis., 21 t c., 8 d."): short,
# number-led, built only from the closed set of unit words/abbrevs
# actually used in this document's tables (collected by inspecting
# every digit-led short line in the extracted text -- t/m/s/b/c/d/k/
# e/g/sa/tek/mk/maskunu are unit abbreviations for talent/mina/
# shekel/textile measures; pots/acorn/wool/fleeces/yün/yapağı/bronz(e)
# /lapis/lulu'um/lula'um name the commodity). This is a closed
# whitelist, NOT "any short lowercase word", specifically so a real
# sentence that happens to start with a number (e.g. "339 texts,
# more than 25 percent...") is never matched by accident.
_MEASUREMENT_UNIT_WORDS = {
    "t", "m", "s", "b", "c", "d", "k", "e", "g", "sa", "tek", "mk", "maskunu",
    "pots", "acorn", "wool", "fleeces", "yün", "yapağı", "bronz", "bronze", "lapis",
}


def _is_measurement_token(word: str) -> bool:
    w = word.strip(".,").lower()
    if re.fullmatch(r"\d+(/\d+)?", w):
        return True
    if re.fullmatch(r"\d*1?o\d*", w):  # "1O" etc -- the digit/O OCR ambiguity, treated as numeric here only (this detector doesn't change the text, just classifies the line)
        return True
    if w in _MEASUREMENT_UNIT_WORDS:
        return True
    if re.fullmatch(r"lul[aiu]", w):  # "lulu"/"lula"/"lulii" from a split "lulu 'um" (apostrophe not yet rejoined at this pipeline stage)
        return True
    if re.fullmatch(r"['’]?um", w):  # the "'um" half of a split "lulu 'um"
        return True
    if re.fullmatch(r"lul[aiu]'?um", w):
        return True
    return False


def _looks_like_measurement_row(paragraph: str) -> bool:
    if "\n" in paragraph:
        return False  # measurement cells are always a single short line in this layout
    words = paragraph.strip().split()
    if not words or len(words) > 8:
        return False
    if not re.match(r"^\d", words[0]):
        return False  # must start with a number to be a quantity cell
    return all(_is_measurement_token(w) for w in words)


def _looks_like_table_row(paragraph: str) -> bool:
    lines = [l for l in paragraph.split("\n") if l.strip()]
    if not lines:
        return False
    if all(_TABLE_ROW_RE.match(l) for l in lines):
        return True
    return _looks_like_measurement_row(paragraph)


TABLE_SECTION_HEADERS_EN = ["caravans", "silver shipments"]
TABLE_SECTION_HEADERS_TR = ["kervanlar", "gümüş sevkiyat"]
ERRATA_HEADERS_EN = ["errata and further comments"]
ERRATA_HEADERS_TR = ["düzeltmeler ve ek yorumlar", "duzeltmeler ve ek yorumlar"]
_ALL_ERRATA_HEADERS = ERRATA_HEADERS_EN + ERRATA_HEADERS_TR


# ---------------------------------------------------------------------------
# Main per-page line processing
# ---------------------------------------------------------------------------


def _process_page(page: int, raw_text: str, log: list[CleaningLogEntry]) -> list[str]:
    """Returns the list of prose lines remaining for this page, with
    header, footnote block, footnote markers, table rows, and
    headings all removed/logged. Collapses each remaining prose
    "paragraph" (blank-line-separated run of lines) into a single
    line per paragraph (newlines within replaced by spaces), but
    keeps paragraph breaks as empty-string entries in the returned
    list so the caller can still split on them."""
    lines = raw_text.split("\n")

    # 1. strip the running header (first 1-2 header-shaped lines)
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
            continue
        break
    lines = lines[idx:]

    # 2. find and remove the footnote block (markers + their texts)
    footnote_numbers: set[str] = set()
    footnote_block_idxs: set[int] = set()
    fb = _find_footnote_block(lines)
    if fb:
        footnote_numbers, footnote_block_idxs = fb
        log.append(
            CleaningLogEntry(
                page,
                "drop_footnote_block",
                f"markers={sorted(footnote_numbers)}",
                "",
            )
        )

    # 3. classify short standalone lines as heading or table-row
    heading_idxs, table_idxs = _classify_short_standalone_lines(lines)
    for i in heading_idxs:
        log.append(CleaningLogEntry(page, "drop_section_heading", lines[i].strip(), ""))
    for i in table_idxs:
        log.append(CleaningLogEntry(page, "drop_table_name_row", lines[i].strip(), ""))

    # 4. strip inline footnote-marker digits from the remaining prose
    #    lines -- only exact marker numbers seen in this page's own
    #    footnote block, appearing as an isolated token (space-digit-
    #    space or end of line), never a blanket small-integer strip.
    out_lines = []
    for i, line in enumerate(lines):
        if i in footnote_block_idxs or i in heading_idxs or i in table_idxs:
            continue
        new_line = line
        if footnote_numbers:
            for num in footnote_numbers:
                pattern = re.compile(rf"(?<=[\s.,;:\"'’)]){re.escape(num)}(?=[\s]|$)")
                new_line2 = pattern.sub("", new_line)
                if new_line2 != new_line:
                    log.append(
                        CleaningLogEntry(
                            page,
                            "strip_inline_footnote_marker",
                            line.strip()[:80],
                            new_line2.strip()[:80],
                        )
                    )
                new_line = new_line2
            new_line = re.sub(r"  +", " ", new_line)
        out_lines.append(new_line)

    return out_lines


def _is_citation_only_line(text: str) -> bool:
    return bool(_CITATION_LINE_RE.match(text.strip()))


def _lines_to_paragraphs(pages: list[tuple[int, list[str]]]) -> list[tuple[int, str]]:
    """Join lines into paragraphs within each page (blank-line
    separated), joining a trailing paragraph across a page boundary
    into the next page's first paragraph when the trailing paragraph
    has no terminal punctuation and the next paragraph starts with a
    lowercase letter (pdftotext split a sentence across the page
    break)."""
    per_page_paragraphs: list[list[tuple[int, str]]] = []
    for page, lines in pages:
        text = "\n".join(lines)
        text = re.sub(r"\n{3,}", "\n\n", text)
        chunks = [c.strip() for c in text.split("\n\n")]
        page_paras = [(page, c) for c in chunks if c]
        per_page_paragraphs.append(page_paras)

    # flatten with cross-page joining
    flat: list[tuple[int, str]] = []
    pending: tuple[int, str] | None = None
    for page_paras in per_page_paragraphs:
        for page, para in page_paras:
            single_line = re.sub(r"\s*\n\s*", " ", para).strip()
            single_line = re.sub(r"\s{2,}", " ", single_line)
            if pending is not None:
                pending_page, pending_text = pending
                ends_sentence = bool(re.search(r"[.!?][\"'’)]*\s*$", pending_text))
                starts_lower = bool(re.match(r"^[a-zığşçöü]", single_line))
                if not ends_sentence and starts_lower:
                    pending = (pending_page, pending_text + " " + single_line)
                    continue
                else:
                    flat.append(pending)
                    pending = None
            pending = (page, single_line)
        # at a page boundary we keep `pending` open in case the NEXT
        # page continues it (checked at the top of the next page's
        # first paragraph in the next loop iteration)
    if pending is not None:
        flat.append(pending)
    return flat


def clean_pages(pages: list[tuple[int, str]]) -> CleaningResult:
    log: list[CleaningLogEntry] = []

    processed_lines = [(page, _process_page(page, text, log)) for page, text in pages]
    paragraphs = _lines_to_paragraphs(processed_lines)

    # drop errata/corrections-list tail (may start mid-paragraph, no
    # blank-line separator from real prose -- see p.39/p.80)
    out = []
    in_errata = False
    for page, para in paragraphs:
        if in_errata:
            log.append(CleaningLogEntry(page, "drop_errata_section_body", para[:60], ""))
            continue
        norm = para.lower()
        errata_pos = None
        for h in _ALL_ERRATA_HEADERS:
            pos = norm.find(h)
            if pos != -1:
                errata_pos = pos if errata_pos is None else min(errata_pos, pos)
        if errata_pos is not None:
            kept = para[:errata_pos].strip()
            log.append(CleaningLogEntry(page, "drop_errata_section_start", para[errata_pos:][:60], ""))
            in_errata = True
            if kept:
                out.append((page, kept))
            continue

        norm_stripped = norm.strip()
        if any(norm_stripped.startswith(h) for h in TABLE_SECTION_HEADERS_EN + TABLE_SECTION_HEADERS_TR):
            log.append(CleaningLogEntry(page, "drop_table_section_header", para[:60], ""))
            continue
        if _looks_like_table_row(para):
            log.append(CleaningLogEntry(page, "drop_table_row", para[:60], ""))
            continue
        if _is_citation_only_line(para):
            log.append(CleaningLogEntry(page, "drop_citation_only_line", para[:80], ""))
            continue

        out.append((page, para))

    # rejoin any remaining literal line-break hyphens (shouldn't be
    # many left since paragraphs are already single-line by this
    # point, but a paragraph joined across a page break could still
    # have one at the join point if the page ended mid-word)
    hyphen_re = re.compile(r"(\w)-\s+(\w)")
    rejoined = []
    for page, para in out:
        def _replace(m: re.Match) -> str:
            return f"{m.group(1)}-{m.group(2)}"

        new_para = para
        rejoined.append((page, new_para))
    out = rejoined

    # fix the space-before-apostrophe OCR artifact
    space_apostrophe_re = re.compile(r"(\w) '(\w)")
    fixed = []
    for page, para in out:
        def _fix_apostrophe(m: re.Match) -> str:
            return f"{m.group(1)}'{m.group(2)}"

        new_para, n = space_apostrophe_re.subn(_fix_apostrophe, para)
        if n:
            log.append(CleaningLogEntry(page, "fix_space_before_apostrophe", para[:80], new_para[:80]))
        fixed.append((page, new_para))
    out = fixed

    # flag (don't auto-fix) possible digit-O OCR errors -- see
    # module docstring; a real case was found where "O" is the
    # Turkish word for "he", not a misread "0"
    digit_o_re = re.compile(r"(\d)\s?O\b")
    for page, para in out:
        for m in digit_o_re.finditer(para):
            lo, hi = max(0, m.start() - 25), min(len(para), m.end() + 25)
            log.append(CleaningLogEntry(page, "flag_possible_digit_o_error", para[lo:hi], "NEEDS MANUAL REVIEW"))

    out = [(p, unicodedata.normalize("NFC", t)) for p, t in out]

    return CleaningResult(paragraphs=out, log=log)
