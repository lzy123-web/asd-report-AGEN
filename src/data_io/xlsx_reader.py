"""Zero-dependency lightweight XLSX reader using Python stdlib (zipfile + xml)."""

from __future__ import annotations

import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any


_NS = {"main": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


def _col_letters_to_index(col_letters: str) -> int:
    idx = 0
    for ch in col_letters:
        if ch.isalpha():
            idx = idx * 26 + (ord(ch.upper()) - ord("A") + 1)
    return idx - 1


def read_xlsx_rows(xlsx_path: str | Path, sheet_index: int = 1) -> list[dict[str, Any]]:
    """Read rows from the specified sheet (1-indexed) as list of dicts keyed by header."""
    path = Path(xlsx_path)
    if not path.exists():
        return []

    with zipfile.ZipFile(path, "r") as zf:
        shared_strings: list[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in root.findall("main:si", _NS):
                texts = [t.text or "" for t in si.findall(".//main:t", _NS)]
                shared_strings.append("".join(texts))

        sheet_name = f"xl/worksheets/sheet{sheet_index}.xml"
        if sheet_name not in zf.namelist():
            return []

        sheet_root = ET.fromstring(zf.read(sheet_name))
        raw_rows: list[list[str]] = []
        for row_el in sheet_root.findall(".//main:sheetData/main:row", _NS):
            row_map: dict[int, str] = {}
            max_col = -1
            for cell in row_el.findall("main:c", _NS):
                ref = cell.attrib.get("r", "")
                col_letters = "".join(ch for ch in ref if ch.isalpha())
                col_idx = _col_letters_to_index(col_letters) if col_letters else (max_col + 1)
                max_col = max(max_col, col_idx)

                cell_type = cell.attrib.get("t", "")
                val = ""
                if cell_type == "inlineStr":
                    val = "".join(t.text or "" for t in cell.findall(".//main:t", _NS))
                else:
                    v_el = cell.find("main:v", _NS)
                    if v_el is not None and v_el.text is not None:
                        if cell_type == "s":
                            s_idx = int(v_el.text)
                            val = shared_strings[s_idx] if 0 <= s_idx < len(shared_strings) else ""
                        else:
                            val = v_el.text
                row_map[col_idx] = val.strip()

            if max_col >= 0:
                raw_rows.append([row_map.get(i, "") for i in range(max_col + 1)])

    if not raw_rows:
        return []

    headers = [h if h else f"col_{i}" for i, h in enumerate(raw_rows[0])]
    records: list[dict[str, Any]] = []
    for r in raw_rows[1:]:
        if not any(cell != "" for cell in r):
            continue
        rec = {headers[i]: (r[i] if i < len(r) else "") for i in range(len(headers))}
        records.append(rec)
    return records
