"""Strictly offline PubChem local CSV/cache loader (zero network/API calls)."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .dsstox_loader import extract_casrns


def _parse_float(raw: str) -> Optional[float]:
    text = (raw or "").strip()
    if not text:
        return None
    try:
        return float(text.replace(",", "."))
    except ValueError:
        return None


def load_pubchem_local_cache(
    pubchem_dir: Optional[Path],
    extra_csv_paths: Optional[List[Path]] = None,
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Any]]:
    """Load any local PubChem CSV files without calling PubChem PUG-REST.

    Supports both `amostra_pubchem.csv` schema (`Query`, `CID`, `CanonicalSMILES`,
    `InChIKey`, `MolecularWeight`, `XLogP`, `TPSA`) and exported PubChem CSVs
    (`CID`, `SMILES`, `InChIKey`, `MolecularWeight`, `XLogP`, `TPSA`).
    """
    audit: Dict[str, Any] = {
        "source": "PubChem_Local_Offline_Cache",
        "files_loaded": [],
        "empty_or_incomplete_files": [],
        "records_loaded": 0,
        "dropped_rows": 0,
        "missing_fields_by_file": {},
    }
    csv_files: List[Path] = []
    if pubchem_dir and pubchem_dir.is_dir():
        csv_files.extend(sorted(pubchem_dir.glob("*.csv")))
    for extra in extra_csv_paths or []:
        if extra.is_file() and extra not in csv_files:
            csv_files.append(extra)

    if not csv_files:
        audit["status"] = "no_local_csv_found"
        return {}, audit

    by_key: Dict[str, Dict[str, Any]] = {}
    expected_any = ["CID", "InChIKey", "MolecularWeight", "XLogP", "TPSA"]

    for csv_path in csv_files:
        if csv_path.stat().st_size == 0:
            audit["empty_or_incomplete_files"].append(csv_path.name)
            continue
        with csv_path.open("r", encoding="utf-8-sig", errors="replace", newline="") as fh:
            reader = csv.DictReader(fh)
            fieldnames = reader.fieldnames or []
            if not fieldnames:
                audit["empty_or_incomplete_files"].append(csv_path.name)
                continue
            audit["files_loaded"].append(csv_path.name)
            missing = [c for c in expected_any if c not in fieldnames]
            if missing:
                audit["missing_fields_by_file"][csv_path.name] = missing

            for row in reader:
                inchikey = (row.get("InChIKey") or "").strip() or None
                cas_list = extract_casrns(row.get("Query", "") or row.get("CASRN", ""))
                query_cas = cas_list[0] if cas_list else None
                smiles = (
                    row.get("CanonicalSMILES")
                    or row.get("ConnectivitySMILES")
                    or row.get("SMILES")
                    or row.get("IsomericSMILES")
                    or ""
                ).strip() or None
                if not inchikey and not cas_list and not smiles:
                    audit["dropped_rows"] += 1
                    continue
                record = {
                    "pubchem_cid": (row.get("CID") or "").strip() or None,
                    "casrn": query_cas,
                    "inchikey": inchikey,
                    "smiles": smiles,
                    "mw": _parse_float(row.get("MolecularWeight", "")),
                    "xlogp": _parse_float(row.get("XLogP", "")),
                    "tpsa": _parse_float(row.get("TPSA", "")),
                    "hbd": _parse_float(row.get("HBondDonorCount", "")),
                    "hba": _parse_float(row.get("HBondAcceptorCount", "")),
                    "rotatable_bonds": _parse_float(row.get("RotatableBondCount", "")),
                    "source_file": csv_path.name,
                }
                if inchikey:
                    by_key[inchikey] = record
                for cas in cas_list:
                    by_key[cas] = record
                audit["records_loaded"] += 1

    audit["unique_lookup_keys"] = len(by_key)
    audit["status"] = "ok" if audit["files_loaded"] else "only_empty_or_incomplete_files"
    return by_key, audit
