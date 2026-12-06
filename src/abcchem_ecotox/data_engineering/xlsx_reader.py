"""Streaming `.xlsx` reader using openpyxl when installed, with stdlib XML fallback."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

_MAIN_NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
_COL_RE = re.compile(r"([A-Z]+)")


def _col_letters_to_index(letters: str) -> int:
    idx = 0
    for ch in letters:
        idx = idx * 26 + (ord(ch) - ord("A") + 1)
    return idx - 1


def list_xlsx_sheets(xlsx_path: Path) -> List[str]:
    """Return worksheet names in workbook order."""
    with zipfile.ZipFile(xlsx_path) as zf:
        wb_xml = ET.fromstring(zf.read("xl/workbook.xml"))
        return [
            el.attrib.get("name", "")
            for el in wb_xml.findall(f".//{{{_MAIN_NS}}}sheet")
        ]


def iter_xlsx_dicts(
    xlsx_path: Path,
    sheet_name: Optional[str] = None,
) -> Tuple[List[str], Iterator[Dict[str, str]]]:
    """Stream rows from an `.xlsx` sheet as dictionaries keyed by header column."""
    sheets = list_xlsx_sheets(xlsx_path)
    if not sheets:
        return [], iter(())
    target_sheet = sheet_name if sheet_name in sheets else sheets[0]
    sheet_idx = sheets.index(target_sheet) + 1

    def _raw_rows() -> Iterator[List[str]]:
        with zipfile.ZipFile(xlsx_path) as zf:
            shared_strings: List[str] = []
            if "xl/sharedStrings.xml" in zf.namelist():
                for _, elem in ET.iterparse(zf.open("xl/sharedStrings.xml"), events=("end",)):
                    if elem.tag == f"{{{_MAIN_NS}}}si":
                        shared_strings.append(
                            "".join(
                                t.text or ""
                                for t in elem.iter()
                                if t.tag == f"{{{_MAIN_NS}}}t"
                            )
                        )
                        elem.clear()

            sheet_xml = f"xl/worksheets/sheet{sheet_idx}.xml"
            if sheet_xml not in zf.namelist():
                return
            for _, elem in ET.iterparse(zf.open(sheet_xml), events=("end",)):
                if elem.tag == f"{{{_MAIN_NS}}}row":
                    row_map: Dict[int, str] = {}
                    max_col = -1
                    for cell in elem:
                        ref = cell.attrib.get("r", "")
                        match = _COL_RE.match(ref)
                        col_idx = _col_letters_to_index(match.group(1)) if match else (max_col + 1)
                        max_col = max(max_col, col_idx)
                        cell_type = cell.attrib.get("t")
                        v_el = cell.find(f"{{{_MAIN_NS}}}v")
                        is_el = cell.find(f"{{{_MAIN_NS}}}is")
                        if cell_type == "s" and v_el is not None and v_el.text is not None:
                            val = shared_strings[int(v_el.text)]
                        elif cell_type == "inlineStr" and is_el is not None:
                            val = "".join(
                                x.text or ""
                                for x in is_el.iter()
                                if x.tag == f"{{{_MAIN_NS}}}t"
                            )
                        elif v_el is not None and v_el.text is not None:
                            val = v_el.text
                        else:
                            val = ""
                        row_map[col_idx] = val
                    row_list = [row_map.get(i, "") for i in range(max_col + 1)]
                    elem.clear()
                    yield row_list

    row_iter = _raw_rows()
    try:
        headers = [h.strip() for h in next(row_iter)]
    except StopIteration:
        return [], iter(())

    def _dict_iter() -> Iterator[Dict[str, str]]:
        for row in row_iter:
            if not any(cell.strip() for cell in row):
                continue
            yield {
                headers[i]: (row[i].strip() if i < len(row) else "")
                for i in range(len(headers))
                if headers[i]
            }

    return headers, _dict_iter()
