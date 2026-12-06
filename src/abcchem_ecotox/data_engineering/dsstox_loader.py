"""Offline loader for US EPA DSSTox/CompTox dumps and CCD Batch Search spreadsheets."""

from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from .xlsx_reader import iter_xlsx_dicts

_DIGITS_RE = re.compile(r"\D+")
_NUMERIC_CAS_RE = re.compile(r"^\d+(?:\.\d+)?(?:[eE][+-]?\d+)?$")
_MULTI_CAS_SPLIT_RE = re.compile(r"[,;|/\s]+")
_HYPHEN_CAS_RE = re.compile(r"\b\d{2,7}-\d{2}-\d\b")


def _normalize_single_cas_token(token: str) -> Optional[str]:
    text = (token or "").strip()
    if not text:
        return None
    if "-" not in text and _NUMERIC_CAS_RE.match(text):
        try:
            text = str(int(round(float(text))))
        except (ValueError, OverflowError):
            return None
    digits = _DIGITS_RE.sub("", text)
    if len(digits) < 5 or len(digits) > 10:
        return None
    return f"{digits[:-3]}-{digits[-3:-1]}-{digits[-1]}"


def extract_casrns(raw_cas: str) -> List[str]:
    """Extract all valid normalized CAS registry numbers from single or multi-CAS strings."""
    if not raw_cas:
        return []
    text = str(raw_cas).strip()
    if not text:
        return []
    found: List[str] = []
    seen: Set[str] = set()
    hyphen_matches = _HYPHEN_CAS_RE.findall(text)
    if hyphen_matches:
        for match in hyphen_matches:
            if match not in seen:
                seen.add(match)
                found.append(match)
        return found
    for token in _MULTI_CAS_SPLIT_RE.split(text):
        norm = _normalize_single_cas_token(token)
        if norm and norm not in seen:
            seen.add(norm)
            found.append(norm)
    return found


def normalize_casrn(raw_cas: str) -> Optional[str]:
    """Normalize a single CAS registry number (with or without hyphens) to `XXXXX-XX-X`.

    Handles ECOTOX digit-only CAS numbers (e.g., `121755` -> `121-75-5`), already-hyphenated
    CASRN (`121-75-5`), Excel float strings (`50000.0`), and scientific notation (`1.0004441E7`).
    When multiple CAS numbers appear in a single cell, extracts the first valid token cleanly
    instead of concatenating digits across identifiers.
    """
    if not raw_cas:
        return None
    text = str(raw_cas).strip()
    if not text:
        return None
    if any(sep in text for sep in (",", ";", "|", "/")):
        candidates = extract_casrns(text)
        return candidates[0] if candidates else None
    return _normalize_single_cas_token(text)


def validate_smiles(raw_smiles: str) -> Tuple[bool, Optional[str], Optional[str]]:
    """Validate a SMILES string cleanly without fabricating missing structures.

    Returns `(is_valid, canonical_or_raw_smiles, error_reason)`.
    Uses RDKit when installed and falls back safely to non-empty structural checks otherwise.
    """
    smi = (raw_smiles or "").strip()
    if not smi:
        return False, None, "empty_smiles"
    if "*" in smi or "~" in smi or "|" in smi:
        return False, None, "markush_or_wildcard_smiles"
    try:
        from rdkit import Chem

        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return False, None, "invalid_smiles_rdkit"
        canon = Chem.MolToSmiles(mol, canonical=True)
        if not canon or "*" in canon or "~" in canon:
            return False, None, "invalid_smiles_rdkit"
        return True, canon, None
    except ImportError:
        return True, smi, None


def _find_dsstox_dump_csv(dsstox_dir: Path) -> Optional[Path]:
    candidates = list(dsstox_dir.rglob("DSSToxCCDdump.csv"))
    if candidates:
        return candidates[0]
    parts = sorted(dsstox_dir.rglob("DSSToxCCDdump*.csv"))
    return parts[0] if parts else None


def lookup_dsstox_by_cas(
    dsstox_dir: Path,
    target_casrns: Iterable[str],
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Any]]:
    """Stream `DSSToxCCDdump.csv` offline and return records matching `target_casrns`.

    Records missing columns and unmatched CAS numbers in the returned audit dictionary.
    """
    normalized_targets: Set[str] = {
        cas for cas in (normalize_casrn(c) for c in target_casrns) if cas
    }
    audit: Dict[str, Any] = {
        "source": "US_EPA_DSSTox",
        "file_used": None,
        "requested_unique_cas": len(normalized_targets),
        "matched_unique_cas": 0,
        "missing_expected_columns": [],
    }
    dump_csv = _find_dsstox_dump_csv(dsstox_dir)
    if dump_csv is None:
        audit["status"] = "missing_dump_file"
        return {}, audit

    audit["file_used"] = dump_csv.name
    expected_cols = [
        "DTXSID",
        "PREFERRED_NAME",
        "CASRN",
        "INCHIKEY",
        "SMILES",
        "QSAR_READY_SMILES",
        "AVERAGE_MASS",
    ]
    matched: Dict[str, Dict[str, Any]] = {}
    with dump_csv.open("r", encoding="utf-8-sig", errors="replace", newline="") as fh:
        reader = csv.DictReader(fh)
        fieldnames = reader.fieldnames or []
        audit["missing_expected_columns"] = [
            col for col in expected_cols if col not in fieldnames
        ]
        if "CASRN" not in fieldnames:
            audit["status"] = "missing_casrn_column"
            return {}, audit

        for row in reader:
            cas = normalize_casrn(row.get("CASRN", ""))
            if not cas or cas not in normalized_targets or cas in matched:
                continue
            avg_mass_raw = (row.get("AVERAGE_MASS") or "").strip()
            try:
                avg_mass = float(avg_mass_raw) if avg_mass_raw else None
            except ValueError:
                avg_mass = None
            matched[cas] = {
                "dtxsid": (row.get("DTXSID") or "").strip() or None,
                "preferred_name": (row.get("PREFERRED_NAME") or "").strip() or None,
                "casrn": cas,
                "inchikey": (row.get("INCHIKEY") or "").strip() or None,
                "smiles": (row.get("SMILES") or "").strip() or None,
                "qsar_ready_smiles": (row.get("QSAR_READY_SMILES") or "").strip() or None,
                "average_mass": avg_mass,
            }
            if len(matched) == len(normalized_targets):
                break

    audit["matched_unique_cas"] = len(matched)
    audit["unmatched_unique_cas"] = len(normalized_targets) - len(matched)
    audit["status"] = "ok"
    return matched, audit


def lookup_dsstox_by_inchikey(
    dsstox_dir: Path,
    target_inchikeys: Iterable[str],
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Any]]:
    """Stream `DSSToxCCDdump.csv` offline and resolve compounds by exact or connectivity InChIKey."""
    targets = {ik.strip() for ik in target_inchikeys if ik and str(ik).strip()}
    target_ik14 = {ik[:14] for ik in targets if len(ik) >= 14}
    audit: Dict[str, Any] = {
        "source": "US_EPA_DSSTox_InChIKey_Lookup",
        "file_used": None,
        "requested_unique_inchikey": len(targets),
        "matched_unique_inchikey": 0,
    }
    dump_csv = _find_dsstox_dump_csv(dsstox_dir)
    if dump_csv is None or not targets:
        audit["status"] = "missing_dump_file" if dump_csv is None else "no_targets"
        return {}, audit

    audit["file_used"] = dump_csv.name
    exact_hits: Dict[str, Dict[str, Any]] = {}
    conn_hits: Dict[str, Dict[str, Any]] = {}

    with dump_csv.open("r", encoding="utf-8-sig", errors="replace", newline="") as fh:
        reader = csv.DictReader(fh)
        fieldnames = reader.fieldnames or []
        if "INCHIKEY" not in fieldnames:
            audit["status"] = "missing_inchikey_column"
            return {}, audit

        for row in reader:
            ik = (row.get("INCHIKEY") or "").strip()
            if not ik:
                continue
            ik14 = ik[:14]
            need_exact = ik in targets and ik not in exact_hits
            need_conn = ik14 in target_ik14 and ik14 not in conn_hits
            if not need_exact and not need_conn:
                continue
            avg_mass_raw = (row.get("AVERAGE_MASS") or "").strip()
            try:
                avg_mass = float(avg_mass_raw) if avg_mass_raw else None
            except ValueError:
                avg_mass = None
            rec = {
                "dtxsid": (row.get("DTXSID") or "").strip() or None,
                "preferred_name": (row.get("PREFERRED_NAME") or "").strip() or None,
                "casrn": normalize_casrn(row.get("CASRN", "")),
                "inchikey": ik,
                "smiles": (row.get("SMILES") or "").strip() or None,
                "qsar_ready_smiles": (row.get("QSAR_READY_SMILES") or "").strip() or None,
                "average_mass": avg_mass,
            }
            if need_exact:
                exact_hits[ik] = rec
            if need_conn:
                conn_hits[ik14] = rec

    resolved: Dict[str, Dict[str, Any]] = {}
    for ik in sorted(targets):
        hit = exact_hits.get(ik) or conn_hits.get(ik[:14])
        if hit is not None:
            resolved[ik] = hit

    audit["matched_unique_inchikey"] = len(resolved)
    audit["unmatched_unique_inchikey"] = len(targets) - len(resolved)
    audit["status"] = "ok"
    return resolved, audit


def lookup_dsstox_by_name(
    dsstox_dir: Path,
    target_names: Iterable[str],
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Any]]:
    """Stream `DSSToxCCDdump.csv` offline and resolve compounds by case-insensitive preferred name."""
    norm_to_orig: Dict[str, str] = {}
    for name in target_names:
        cleaned = (name or "").strip()
        if cleaned:
            norm_to_orig[cleaned.lower()] = cleaned
    audit: Dict[str, Any] = {
        "source": "US_EPA_DSSTox_Name_Lookup",
        "file_used": None,
        "requested_unique_names": len(norm_to_orig),
        "matched_unique_names": 0,
    }
    dump_csv = _find_dsstox_dump_csv(dsstox_dir)
    if dump_csv is None or not norm_to_orig:
        audit["status"] = "missing_dump_file" if dump_csv is None else "no_targets"
        return {}, audit

    audit["file_used"] = dump_csv.name
    matched: Dict[str, Dict[str, Any]] = {}

    with dump_csv.open("r", encoding="utf-8-sig", errors="replace", newline="") as fh:
        reader = csv.DictReader(fh)
        fieldnames = reader.fieldnames or []
        if "PREFERRED_NAME" not in fieldnames:
            audit["status"] = "missing_preferred_name_column"
            return {}, audit

        for row in reader:
            pref = (row.get("PREFERRED_NAME") or "").strip()
            if not pref:
                continue
            key = pref.lower()
            if key not in norm_to_orig or norm_to_orig[key] in matched:
                continue
            avg_mass_raw = (row.get("AVERAGE_MASS") or "").strip()
            try:
                avg_mass = float(avg_mass_raw) if avg_mass_raw else None
            except ValueError:
                avg_mass = None
            matched[norm_to_orig[key]] = {
                "dtxsid": (row.get("DTXSID") or "").strip() or None,
                "preferred_name": pref,
                "casrn": normalize_casrn(row.get("CASRN", "")),
                "inchikey": (row.get("INCHIKEY") or "").strip() or None,
                "smiles": (row.get("SMILES") or "").strip() or None,
                "qsar_ready_smiles": (row.get("QSAR_READY_SMILES") or "").strip() or None,
                "average_mass": avg_mass,
            }
            if len(matched) == len(norm_to_orig):
                break

    audit["matched_unique_names"] = len(matched)
    audit["unmatched_unique_names"] = len(norm_to_orig) - len(matched)
    audit["status"] = "ok"
    return matched, audit


def _parse_optional_float(raw: str) -> Optional[float]:
    text = (raw or "").strip()
    if not text or text in {"-", "N/A", "NA", "null", "None"}:
        return None
    try:
        return float(text.replace(",", "."))
    except ValueError:
        return None


def load_ccd_batch_pilots(
    xlsx_path: Path,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Read a local CompTox `CCD-Batch-Search_*.xlsx` file containing pilot compounds."""
    audit: Dict[str, Any] = {
        "source": "US_EPA_CompTox_CCD_Batch",
        "file_used": xlsx_path.name if xlsx_path.is_file() else None,
        "compound_count": 0,
        "missing_expected_columns": [],
    }
    if not xlsx_path.is_file():
        audit["status"] = "missing_file"
        return [], audit

    headers, rows = iter_xlsx_dicts(xlsx_path, sheet_name="Main Data")
    expected_cols = [
        "DTXSID",
        "PREFERRED_NAME",
        "CASRN",
        "INCHIKEY",
        "SMILES",
        "QSAR_READY_SMILES",
        "AVERAGE_MASS",
        "OCTANOL_WATER_PARTITION_LOGP_OPERA_PRED",
        "WATER_SOLUBILITY_MOL/L_OPERA_PRED",
        "OPERA_PKAA_OPERA_PRED",
        "OPERA_PKAB_OPERA_PRED",
        "48HR_DAPHNIA_LC50_MOL/L_TEST_PRED",
    ]
    audit["missing_expected_columns"] = [c for c in expected_cols if c not in headers]

    pilots: List[Dict[str, Any]] = []
    for row in rows:
        smiles = (row.get("QSAR_READY_SMILES") or row.get("SMILES") or "").strip()
        if not smiles:
            continue
        pilots.append(
            {
                "dtxsid": (row.get("DTXSID") or "").strip() or None,
                "name": (row.get("PREFERRED_NAME") or "").strip() or None,
                "casrn": normalize_casrn(row.get("CASRN", "")),
                "inchikey": (row.get("INCHIKEY") or "").strip() or None,
                "smiles": smiles,
                "original_smiles": (row.get("SMILES") or "").strip() or None,
                "mw": _parse_optional_float(row.get("AVERAGE_MASS", "")),
                "opera_logp": _parse_optional_float(
                    row.get("OCTANOL_WATER_PARTITION_LOGP_OPERA_PRED", "")
                ),
                "opera_ws_mol_L": _parse_optional_float(
                    row.get("WATER_SOLUBILITY_MOL/L_OPERA_PRED", "")
                ),
                "opera_pkaa": _parse_optional_float(row.get("OPERA_PKAA_OPERA_PRED", "")),
                "opera_pkab": _parse_optional_float(row.get("OPERA_PKAB_OPERA_PRED", "")),
                "opera_hl_atm_m3_mol": _parse_optional_float(
                    row.get("HENRYS_LAW_ATM-M3/MOLE_OPERA_PRED", "")
                ),
                "opera_koc_L_kg": _parse_optional_float(
                    row.get("SOIL_ADSORPTION_COEFFICIENT_KOC_L/KG_OPERA_PRED", "")
                ),
                "test_daphnia_48h_lc50_mol_L": _parse_optional_float(
                    row.get("48HR_DAPHNIA_LC50_MOL/L_TEST_PRED", "")
                ),
            }
        )

    audit["compound_count"] = len(pilots)
    audit["status"] = "ok"
    return pilots, audit
