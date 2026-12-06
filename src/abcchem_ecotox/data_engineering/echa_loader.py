"""Offline loader for ECHA REACH / IUCLID local files.

- Uses `toxval_all_res_toxval_v97_0_ECHA_IUCLID.xlsx` for regulatory/mammalian
  cross-reference metadata keyed by `DTXSID`/`CASRN`.
- Scans `echa_dir` for optional local ECHA CHEM aquatic CSV/XLSX exports.
"""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from .dsstox_loader import normalize_casrn
from .xlsx_reader import iter_xlsx_dicts


def load_echa_local_sources(
    echa_dir: Path,
    target_dtxsids: Optional[Iterable[str]] = None,
    target_casrns: Optional[Iterable[str]] = None,
) -> Tuple[Dict[str, Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Load local ECHA regulatory metadata and any optional ECHA CHEM aquatic exports.

    Returns:
        `(metadata_by_key, aquatic_daphnia_records, audit_report)`
    """
    dtx_filter: Set[str] = {d.strip() for d in (target_dtxsids or []) if d and d.strip()}
    cas_filter: Set[str] = {
        c for c in (normalize_casrn(x) for x in (target_casrns or [])) if c
    }

    audit: Dict[str, Any] = {
        "source": "ECHA_REACH_IUCLID_Local",
        "files_scanned": [],
        "empty_files_skipped": [],
        "toxval_echa_total_rows": 0,
        "toxval_echa_daphnia_rows": 0,
        "toxval_echa_species_supercategories": {},
        "regulatory_metadata_compounds_matched": 0,
        "echa_chem_aquatic_files_found": [],
        "echa_chem_daphnia_records_loaded": 0,
        "missing_expected_columns": [],
    }
    metadata: Dict[str, Dict[str, Any]] = {}
    aquatic_records: List[Dict[str, Any]] = []

    if not echa_dir.is_dir():
        audit["status"] = "missing_directory"
        return metadata, aquatic_records, audit

    iuclid_files = sorted(echa_dir.glob("*ECHA_IUCLID*.xlsx"))
    if iuclid_files:
        iuclid_path = iuclid_files[0]
        if iuclid_path.stat().st_size == 0:
            audit["empty_files_skipped"].append(iuclid_path.name)
            iuclid_files = []
    if iuclid_files:
        iuclid_path = iuclid_files[0]
        audit["files_scanned"].append(iuclid_path.name)
        headers, rows = iter_xlsx_dicts(iuclid_path, sheet_name="toxval")
        expected = [
            "DTXSID",
            "CASRN",
            "STUDY_TYPE",
            "TOXVAL_TYPE",
            "SPECIES_SUPERCATEGORY",
            "LATIN_NAME",
        ]
        audit["missing_expected_columns"] = [c for c in expected if c not in headers]
        supercats = Counter()
        for row in rows:
            audit["toxval_echa_total_rows"] += 1
            sp_super = row.get("SPECIES_SUPERCATEGORY", "")
            if sp_super:
                supercats[sp_super] += 1
            latin = (row.get("LATIN_NAME") or "").lower()
            if "daphnia" in latin:
                audit["toxval_echa_daphnia_rows"] += 1

            dtxsid = (row.get("DTXSID") or "").strip()
            casrn = normalize_casrn(row.get("CASRN", ""))
            if (dtx_filter or cas_filter) and (
                dtxsid not in dtx_filter and (casrn not in cas_filter)
            ):
                continue

            key = dtxsid or casrn
            if not key:
                continue
            entry = metadata.setdefault(
                key,
                {
                    "dtxsid": dtxsid or None,
                    "casrn": casrn,
                    "echa_iuclid_record_count": 0,
                    "echa_study_types": set(),
                    "echa_toxval_types": set(),
                    "echa_has_aquatic_daphnia": False,
                },
            )
            entry["echa_iuclid_record_count"] += 1
            if row.get("STUDY_TYPE"):
                entry["echa_study_types"].add(row["STUDY_TYPE"])
            if row.get("TOXVAL_TYPE"):
                entry["echa_toxval_types"].add(row["TOXVAL_TYPE"])

        audit["toxval_echa_species_supercategories"] = dict(supercats)
        for entry in metadata.values():
            entry["echa_study_types"] = sorted(entry["echa_study_types"])
            entry["echa_toxval_types"] = sorted(entry["echa_toxval_types"])
        audit["regulatory_metadata_compounds_matched"] = len(metadata)

    for candidate in sorted(echa_dir.iterdir()):
        if not candidate.is_file():
            continue
        lname = candidate.name.lower()
        if "echa_iuclid" in lname or candidate.suffix.lower() not in {".csv", ".xlsx"}:
            continue
        if candidate.stat().st_size == 0:
            audit["empty_files_skipped"].append(candidate.name)
            continue
        audit["echa_chem_aquatic_files_found"].append(candidate.name)
        audit["files_scanned"].append(candidate.name)
        if candidate.suffix.lower() == ".csv":
            with candidate.open("r", encoding="utf-8-sig", errors="replace", newline="") as fh:
                reader = csv.DictReader(fh)
                for row in reader:
                    row_text = " ".join(str(v) for v in row.values()).lower()
                    if "daphnia" in row_text:
                        aquatic_records.append(dict(row))
        else:
            _, xrows = iter_xlsx_dicts(candidate)
            for row in xrows:
                row_text = " ".join(str(v) for v in row.values()).lower()
                if "daphnia" in row_text:
                    aquatic_records.append(dict(row))

    audit["echa_chem_daphnia_records_loaded"] = len(aquatic_records)
    audit["status"] = "ok"
    return metadata, aquatic_records, audit
