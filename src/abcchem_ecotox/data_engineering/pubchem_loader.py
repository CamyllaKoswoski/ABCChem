"""Strictly offline PubChem local CSV/cache loader (zero network/API calls)."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .dsstox_loader import normalize_casrn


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
        "records_loaded": 0,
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
        audit["files_loaded"].append(csv_path.name)
        with csv_path.open("r", encoding="utf-8-sig", errors="replace", newline="") as fh:
            reader = csv.DictReader(fh)
            fieldnames = reader.fieldnames or []
            missing = [c for c in expected_any if c not in fieldnames]
            if missing:
                audit["missing_fields_by_file"][csv_path.name] = missing

            for row in reader:
                inchikey = (row.get("InChIKey") or "").strip() or None
                query_cas = normalize_casrn(row.get("Query", ""))
                smiles = (
                    row.get("CanonicalSMILES")
                    or row.get("ConnectivitySMILES")
                    or row.get("SMILES")
                    or row.get("IsomericSMILES")
                    or ""
                ).strip() or None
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
                if query_cas:
                    by_key[query_cas] = record
                audit["records_loaded"] += 1

    audit["unique_lookup_keys"] = len(by_key)
    audit["status"] = "ok"
    return by_key, audit
