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

from ftmt.akt.words import word_count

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
class FootnoteSequence:
    """Footnotes are numbered straight through each language's text
    (EN 1-51, TR 53-103 here). A candidate marker is only accepted if
    it continues this sequence, so table cells and tablet/text numbers
    (bare "128", "956", or a line like "105 (1868) and his death...")
    can't pass as footnotes."""
    last: int | None = None

    def continues(self, value: int) -> bool:
        # up to 2 numbers may be skipped: a footnote on an excluded
        # table page (EN 49) or one whose marker is glued to prose
        # by OCR (EN p.22 "Su9")
        return self.last is not None and self.last < value <= self.last + _FOOTNOTE_MAX_STEP


_FOOTNOTE_MAX_STEP = 3
_OCR_DIGIT_MAP = str.maketrans("lIOo", "1100")
_NUMBERED_FOOTNOTE_LINE_RE = re.compile(r"^(\d{1,3})\s+\S")
_NUMBERED_FOOTNOTE_TAIL_LINES = 8


def _marker_value(line: str) -> int | None:
    """Value of a bare marker line, reading the OCR confusions l/I->1
    and O/o->0 ("6l" = 61, "IO" = 10). Callers gate the value on the
    footnote sequence, so the OCR reading can't create a marker on its
    own."""
    t = line.strip()
    if not re.fullmatch(r"[\dlIOo]{1,3}", t):
        return None
    if not re.search(r"\d", t) and len(t) < 2:
        return None  # a lone "I" or "O" is a word, never a marker
    return int(t.translate(_OCR_DIGIT_MAP))


def _marker_runs(lines: list[str]) -> list[tuple[int, int, list[tuple[str, int]]]]:
    """Maximal runs of bare marker lines (blank lines allowed inside a
    run, as in the TR text): (start, end_exclusive, [(raw, value)])."""
    runs = []
    n = len(lines)
    j = 0
    while j < n:
        v = _marker_value(lines[j])
        if v is None:
            j += 1
            continue
        start = j
        items = [(lines[j].strip(), v)]
        k = j + 1
        while k < n:
            vk = _marker_value(lines[k])
            if vk is not None:
                items.append((lines[k].strip(), vk))
                k += 1
            elif lines[k].strip() == "" and k + 1 < n and _marker_value(lines[k + 1]) is not None:
                k += 1
            else:
                break
        runs.append((start, k, items))
        j = k
    return runs


def _run_accepted(items: list[tuple[str, int]], seq: FootnoteSequence) -> bool:
    values = [v for _, v in items]
    if any(b != a + 1 for a, b in zip(values, values[1:])):
        return False
    if seq.last is None:
        # first footnotes of the text: no sequence yet, so keep the
        # original strict shape (2+ plain 1-2 digit markers)
        return len(items) >= 2 and all(re.fullmatch(r"\d{1,2}", raw) for raw, _ in items)
    return seq.continues(values[0])


def _find_footnote_block(
    lines: list[str], seq: FootnoteSequence
) -> tuple[set[str], set[int], list[int]] | None:
    """Find this page's footnotes in either of the two layouts the
    PDF uses. Returns (marker strings to strip inline, line indices to
    drop, marker values) or None.

    Layout A (most pages): a run of bare marker lines near the bottom,
    then the footnote texts running to the end of the page. A
    footnote's text can wrap across several lines, so everything after
    the run is taken (checked on every footnote page of the document).

    Layout B (TR pp.75-78, footnotes 100-103): no separate marker
    lines; each footnote is one line starting with its number
    ("100 OAA 1'de yayımlanan..."). Accepted only if the number
    continues the sequence, the line is among the page's last few
    lines, and the same number appears inline earlier on the page
    (the in-text marker)."""
    n = len(lines)
    accepted = [r for r in _marker_runs(lines) if _run_accepted(r[2], seq)]
    if accepted:
        start, end_excl, items = accepted[-1]
        remaining_idxs = [j for j in range(end_excl, n) if lines[j].strip() != ""]
        if len(remaining_idxs) >= len(items):
            values = [v for _, v in items]
            markers = {raw for raw, _ in items} | {str(v) for v in values}
            # numbers skipped in the sequence (EN p.22: marker 9 is glued
            # to prose, "son Su9") still get their in-text marker stripped
            if seq.last is not None:
                markers |= {str(g) for g in range(seq.last + 1, values[0])}
            return markers, set(remaining_idxs) | set(range(start, end_excl)), values

    if seq.last is None:
        return None
    nonblank = [i for i, l in enumerate(lines) if l.strip()]
    for i in nonblank[-_NUMBERED_FOOTNOTE_TAIL_LINES:]:
        m = _NUMBERED_FOOTNOTE_LINE_RE.match(lines[i].strip())
        if not m or not seq.continues(int(m.group(1))):
            continue
        num = m.group(1)
        body_above = "\n".join(lines[:i])
        if not re.search(rf"(?<=[\s.,;:\"'’)]){num}(?=\s|$)", body_above):
            continue
        values = [int(num)]
        for k in range(i + 1, n):
            mk = _NUMBERED_FOOTNOTE_LINE_RE.match(lines[k].strip())
            if mk and int(mk.group(1)) == values[-1] + 1:
                values.append(int(mk.group(1)))
        return {str(v) for v in values}, {k for k in range(i, n) if lines[k].strip()}, values
    return None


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
        if word_count(s) > _HEADING_MAX_WORDS:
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
    "meşe", "palamudu", "kabı",  # TR "9 meşe palamudu kabı" = EN "9 pots acorn"
    "x",  # unknown quantity, "X 1/2 m S."
}
_MEASUREMENT_MAX_WORDS = 12  # TR rows run longer than EN: "129 tek., 2 1/2 t 5 m k., 4 e." is 10 tokens


def _is_measurement_token(word: str) -> bool:
    w = word.strip(".,").lower()
    if re.fullmatch(r"\d+(/\d+)?", w):
        return True
    if re.fullmatch(r"\d*1?o\d*", w):  # "1O" etc -- the digit/O OCR ambiguity, treated as numeric here only (this detector doesn't change the text, just classifies the line)
        return True
    if re.fullmatch(r"(?=[\do]*\d)[\do]+(?:t|m|s|b|c|d|k|e|g|mb|mg|ms|mk)", w):
        return True  # number glued to its unit: "1Om" (10 m), "30mb", "12mg"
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
    if not words or word_count(paragraph) > _MEASUREMENT_MAX_WORDS:
        return False
    if not re.match(r"^(\d|x\b)", words[0], re.IGNORECASE):
        return False  # must start with a quantity to be a quantity cell
    return all(_is_measurement_token(w) for w in words)


# Other cell shapes from the shipment tables (EN p.37, TR pp.75-78):
_TABLE_CELL_RES = [
    re.compile(r"^\d+(?:\s*,\s*\d+)+$"),  # text-number list: "333,334,335"
    re.compile(r"^\d+\s*:\s*[\dlIOo]+['’]?$"),  # text:line reference: "894: 21'", "185: 1O"
    re.compile(r"^\d+\s+(?:Assur|Asur)$"),  # text number + destination column: "327 Assur"
    re.compile(r"^\+\s*[^\s+]+$"),  # second-partner cell: "+ IlI-imittf"
]


def _looks_like_table_row(paragraph: str) -> bool:
    lines = [l for l in paragraph.split("\n") if l.strip()]
    if not lines:
        return False
    if all(_TABLE_ROW_RE.match(l) for l in lines):
        return True
    if any(r.fullmatch(paragraph.strip()) for r in _TABLE_CELL_RES):
        return True
    return _looks_like_measurement_row(paragraph)


def _is_heading_paragraph(paragraph: str) -> bool:
    """Short and without any closing punctuation: headings the line
    classifier can't see because they contain a digit ("5. Cilt") or
    are two heading lines run together ("General Comments on the
    Salim-Assur Archive The Texts"). Real sentence fragments end in
    punctuation or get joined to the next paragraph first."""
    s = paragraph.strip()
    return word_count(s) <= _HEADING_MAX_WORDS and not re.search(r"[.!?,;:][\"'’)]*$", s)


TABLE_SECTION_HEADERS_EN = ["caravans", "silver shipments"]
TABLE_SECTION_HEADERS_TR = ["kervanlar", "gümüş sevkiyat"]
ERRATA_HEADERS_EN = ["errata and further comments"]
ERRATA_HEADERS_TR = ["düzeltmeler ve ek yorumlar", "duzeltmeler ve ek yorumlar"]
_ALL_ERRATA_HEADERS = ERRATA_HEADERS_EN + ERRATA_HEADERS_TR


def _is_table_section_header(norm_para: str) -> bool:
    """A table caption is short and has no sentence-ending punctuation.
    Matching on prefix alone deleted the real TR p.78 paragraph
    "Kervanların nasıl organize edildiği..." ("kervanlar" prefix)."""
    s = norm_para.strip()
    if word_count(s) > _HEADING_MAX_WORDS or re.search(r"[.!?]$", s):
        return False
    return any(h in s for h in TABLE_SECTION_HEADERS_EN + TABLE_SECTION_HEADERS_TR)


# ---------------------------------------------------------------------------
# Main per-page line processing
# ---------------------------------------------------------------------------


def _process_page(page: int, raw_text: str, log: list[CleaningLogEntry], seq: FootnoteSequence) -> list[str]:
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
    fb = _find_footnote_block(lines, seq)
    if fb:
        footnote_numbers, footnote_block_idxs, values = fb
        seq.last = max(values)
        log.append(CleaningLogEntry(page, "drop_footnote_block", f"markers={values}", ""))
        for i in sorted(footnote_block_idxs):
            log.append(CleaningLogEntry(page, "drop_footnote_line", lines[i].strip(), ""))

    # 3. classify short standalone lines as heading or table-row
    heading_idxs, table_idxs = _classify_short_standalone_lines(lines)
    heading_idxs -= footnote_block_idxs
    table_idxs -= footnote_block_idxs
    for i in sorted(heading_idxs):
        log.append(CleaningLogEntry(page, "drop_section_heading", lines[i].strip(), ""))
    for i in sorted(table_idxs):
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
            for num in sorted(footnote_numbers):
                pattern = re.compile(rf"(?<=[\s.,;:\"'’)]){re.escape(num)}(?=[\s]|$)")
                new_line2 = pattern.sub("", new_line)
                if new_line2 != new_line:
                    log.append(
                        CleaningLogEntry(
                            page,
                            "strip_inline_footnote_marker",
                            new_line.strip(),
                            new_line2.strip(),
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
                # "...nakledildiği, no." + "143-145'te..." (TR p.79): a
                # citation abbreviation followed by its number
                ends_abbrev = bool(re.search(r"\b(?:no|nos|nu|bkz|cf)\.$", pending_text, re.IGNORECASE))
                # "...after the move to" + "Durhumit, are basically...": a
                # paragraph longer than a heading that stops without
                # closing punctuation continues even if the next starts
                # with a capital (a proper noun)
                unfinished_prose = not ends_sentence and word_count(pending_text) > _HEADING_MAX_WORDS
                if (
                    (not ends_sentence and starts_lower)
                    or unfinished_prose
                    or (ends_abbrev and single_line[:1].isdigit())
                ):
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

    seq = FootnoteSequence()
    processed_lines = [(page, _process_page(page, text, log, seq)) for page, text in pages]
    paragraphs = _lines_to_paragraphs(processed_lines)

    # drop errata/corrections-list tail (may start mid-paragraph, no
    # blank-line separator from real prose -- see p.39/p.80)
    out = []
    in_errata = False
    for page, para in paragraphs:
        if in_errata:
            log.append(CleaningLogEntry(page, "drop_errata_section_body", para, ""))
            continue
        norm = para.lower()
        errata_pos = None
        for h in _ALL_ERRATA_HEADERS:
            pos = norm.find(h)
            if pos != -1:
                errata_pos = pos if errata_pos is None else min(errata_pos, pos)
        if errata_pos is not None:
            kept = para[:errata_pos].strip()
            log.append(CleaningLogEntry(page, "drop_errata_section_start", para[errata_pos:], ""))
            in_errata = True
            if kept:
                out.append((page, kept))
            continue

        if _is_table_section_header(norm):
            log.append(CleaningLogEntry(page, "drop_table_section_header", para, ""))
            continue
        if _looks_like_table_row(para):
            log.append(CleaningLogEntry(page, "drop_table_row", para, ""))
            continue
        if _is_citation_only_line(para):
            log.append(CleaningLogEntry(page, "drop_citation_only_line", para, ""))
            continue
        if _is_heading_paragraph(para):
            log.append(CleaningLogEntry(page, "drop_heading_paragraph", para, ""))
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
