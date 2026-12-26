"""Minimal .xlsx reader (standard library only: zipfile + XML).

Reads the first worksheet into a pandas DataFrame of strings, first row as
header. Handles shared strings (incl. rich-text runs), inline strings,
numbers and booleans. Used for the user's completed review files so no
extra package (openpyxl) is needed. Cell text is taken exactly as stored.
"""
from __future__ import annotations

import re
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd

NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
      "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships"}
REL_NS = "{http://schemas.openxmlformats.org/package/2006/relationships}"


def _text(el) -> str:
    # concatenate every <t> under a shared-string / inline-string item (rich text runs included)
    return "".join(t.text or "" for t in el.iter(f"{{{NS['m']}}}t"))


def _col_index(ref: str) -> int:
    letters = re.match(r"[A-Z]+", ref).group(0)
    n = 0
    for ch in letters:
        n = n * 26 + (ord(ch) - 64)
    return n - 1


def first_sheet_path(z: zipfile.ZipFile) -> str:
    wb = ET.fromstring(z.read("xl/workbook.xml"))
    sheet = wb.find("m:sheets/m:sheet", NS)
    rid = sheet.get(f"{{{NS['r']}}}id")
    rels = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
    for rel in rels.iter(f"{REL_NS}Relationship"):
        if rel.get("Id") == rid:
            target = rel.get("Target").lstrip("/")
            return target if target.startswith("xl/") else f"xl/{target}"
    raise ValueError("first sheet not found")


def read_xlsx(path: Path | str) -> pd.DataFrame:
    with zipfile.ZipFile(path) as z:
        shared = []
        if "xl/sharedStrings.xml" in z.namelist():
            sst = ET.fromstring(z.read("xl/sharedStrings.xml"))
            shared = [_text(si) for si in sst.findall("m:si", NS)]
        sheet = ET.fromstring(z.read(first_sheet_path(z)))
    rows = []
    for row in sheet.iter(f"{{{NS['m']}}}row"):
        cells = {}
        for c in row.findall("m:c", NS):
            t = c.get("t")
            v = c.find("m:v", NS)
            if t == "s":
                val = shared[int(v.text)]
            elif t == "inlineStr":
                val = _text(c.find("m:is", NS))
            elif t == "b":
                val = "TRUE" if v is not None and v.text == "1" else "FALSE"
            else:
                val = v.text if v is not None and v.text is not None else ""
            cells[_col_index(c.get("r"))] = val
        width = max(cells) + 1 if cells else 0
        rows.append([cells.get(i, "") for i in range(width)])
    header, body = rows[0], rows[1:]
    body = [r + [""] * (len(header) - len(r)) for r in body if any(x.strip() for x in r)]
    return pd.DataFrame([r[:len(header)] for r in body], columns=header, dtype=str)
