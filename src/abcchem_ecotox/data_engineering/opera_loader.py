"""Offline loader for OPERA QSAR-ready physicochemical datasets."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Set, Tuple

from .dsstox_loader import normalize_casrn

_OPERA_CSV_MAP: Dict[str, str] = {
    "logp": "LogP_2.9_update.csv",
    "ws": "WS_2.9_update.csv",
    "hl": "HL_2.9_update.csv",
    "bp": "BP_2.9_update.csv",
    "mp": "MP_2.9_update.csv",
    "vp": "VP_2.9_update.csv",
}


def _parse_float(raw: str) -> Optional[float]:
    text = (raw or "").strip()
    if not text:
        return None
    try:
        return float(text.replace(",", "."))
    except ValueError:
        return None


def load_opera_physicochemical(
    opera_dir: Optional[Path],
    target_casrns: Optional[Iterable[str]] = None,
    target_inchikeys: Optional[Iterable[str]] = None,
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Any]]:
    """Load OPERA physicochemical point estimates offline from `OPERA_Data/*.csv`.

    Explicitly reports which properties were found in CSV vs. SDF-only (e.g., `pKa_QR.sdf`).
    """
    cas_filter: Set[str] = {
        c for c in (normalize_casrn(x) for x in (target_casrns or [])) if c
    }
    ik_filter: Set[str] = {x.strip() for x in (target_inchikeys or []) if x and x.strip()}
    use_filter = bool(cas_filter or ik_filter)

    audit: Dict[str, Any] = {
        "source": "NIEHS_EPA_OPERA_Offline",
        "files_loaded": {},
        "empty_or_incomplete_files": [],
        "missing_csv_properties": [],
        "sdf_only_notes": [],
    }
    if not opera_dir or not opera_dir.is_dir():
        audit["status"] = "missing_directory"
        return {}, audit

    data_root = opera_dir / "OPERA_Data" if (opera_dir / "OPERA_Data").is_dir() else opera_dir
    if (data_root / "pKa_QR.sdf").is_file():
        audit["sdf_only_notes"].append(
            "pKa_QR.sdf detected (SDF format; parsed via RDKit when available, or via CCD-Batch OPERA columns)."
        )

    props_by_key: Dict[str, Dict[str, Any]] = {}
    for prop_name, filename in _OPERA_CSV_MAP.items():
        path = data_root / filename
        if not path.is_file():
            audit["missing_csv_properties"].append(prop_name)
            continue
        if path.stat().st_size == 0:
            audit["empty_or_incomplete_files"].append(filename)
            continue

        matched_count = 0
        with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as fh:
            reader = csv.DictReader(fh)
            fieldnames = reader.fieldnames or []
            if "value_point_estimate" not in fieldnames:
                audit["empty_or_incomplete_files"].append(filename)
                continue
            for row in reader:
                casrn = normalize_casrn(row.get("CASRN", ""))
                ik = (row.get("InChI Key_QSARr") or "").strip() or None
                if use_filter and (casrn not in cas_filter and ik not in ik_filter):
                    continue
                val = _parse_float(row.get("value_point_estimate", ""))
                if val is None:
                    continue
                unit = (row.get("unit") or "").strip() or None
                for key in [k for k in (ik, casrn) if k]:
                    entry = props_by_key.setdefault(key, {})
                    entry[prop_name] = val
                    entry[f"{prop_name}_unit"] = unit
                matched_count += 1
        audit["files_loaded"][prop_name] = {"file": filename, "matched_rows": matched_count}

    audit["unique_keys_enriched"] = len(props_by_key)
    audit["status"] = "ok" if audit["files_loaded"] else "no_valid_opera_csvs"
    return props_by_key, audit
