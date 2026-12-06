"""Offline loader and physical unit standardizer for US EPA ECOTOX Daphnia magna data."""

from __future__ import annotations

import csv
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .dsstox_loader import extract_casrns, normalize_casrn, validate_smiles
from .xlsx_reader import iter_xlsx_dicts, list_xlsx_sheets

_FLOAT_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")
_CENSORED_OPS = {">", "<", ">=", "<=", ">>", "<<", "=>", "=<"}

_MASS_UNIT_TO_MG_L: Dict[str, float] = {
    "mg/l": 1.0,
    "mg/dm3": 1.0,
    "ppm": 1.0,
    "ai mg/l": 1.0,
    "ai ppm": 1.0,
    "ae mg/l": 1.0,
    "ae ppm": 1.0,
    "ug/l": 1e-3,
    "ug/dm3": 1e-3,
    "ppb": 1e-3,
    "ai ug/l": 1e-3,
    "ai ppb": 1e-3,
    "ae ug/l": 1e-3,
    "ae ppb": 1e-3,
    "ng/l": 1e-6,
    "ppt": 1e-6,
    "ai ng/l": 1e-6,
    "ae ng/l": 1e-6,
    "g/l": 1e3,
    "mg/ml": 1e3,
    "ug/ml": 1.0,
}

_MOLAR_UNIT_TO_MOL_L: Dict[str, float] = {
    "mol/l": 1.0,
    "m": 1.0,
    "mmol/l": 1e-3,
    "mm": 1e-3,
    "umol/l": 1e-6,
    "um": 1e-6,
    "nmol/l": 1e-9,
    "nm": 1e-9,
}


def parse_duration_hours(raw_mean: str, raw_unit: str) -> Optional[float]:
    """Convert ECOTOX observation duration to hours without guessing ambiguous values."""
    val_txt = (raw_mean or "").strip()
    unit_txt = (raw_unit or "").strip().lower()
    if not val_txt or not _FLOAT_RE.match(val_txt):
        return None
    val = float(val_txt)
    if val <= 0:
        return None
    if unit_txt in {"h", "hr", "hrs", "hr(s)", "hour", "hours", "hour(s)"}:
        return val
    if unit_txt in {"d", "day", "days", "day(s)"}:
        return val * 24.0
    if unit_txt in {"mi", "min", "mins", "minute", "minutes", "minute(s)"}:
        return val / 60.0
    return None


def standardize_concentration(
    raw_value: str,
    raw_unit: str,
    molecular_weight: Optional[float],
) -> Tuple[Optional[float], Optional[float], Optional[float], Optional[str]]:
    """Standardize a concentration reading into `(conc_mg_L, conc_mol_L, pLC50, error_reason)`.

    - `pLC50 = -log10(mol/L)` requires a valid positive molecular weight (`g/mol`) for
      mass-based units, or directly converts molar units.
    - Returns `(None, None, None, reason)` if non-numeric, non-positive, or unsupported unit.
    """
    val_txt = (raw_value or "").strip()
    if not val_txt or not _FLOAT_RE.match(val_txt):
        return None, None, None, "non_numeric_concentration"
    val = float(val_txt)
    if val <= 0.0:
        return None, None, None, "non_positive_concentration"

    unit_norm = " ".join((raw_unit or "").strip().lower().split())
    if unit_norm in _MASS_UNIT_TO_MG_L:
        conc_mg_l = val * _MASS_UNIT_TO_MG_L[unit_norm]
        if molecular_weight is None or molecular_weight <= 0.0:
            return conc_mg_l, None, None, "missing_molecular_weight_for_pLC50"
        conc_mol_l = (conc_mg_l * 1e-3) / molecular_weight
        plc50 = -math.log10(conc_mol_l)
        return conc_mg_l, conc_mol_l, plc50, None

    if unit_norm in _MOLAR_UNIT_TO_MOL_L:
        conc_mol_l = val * _MOLAR_UNIT_TO_MOL_L[unit_norm]
        plc50 = -math.log10(conc_mol_l)
        conc_mg_l = (
            conc_mol_l * molecular_weight * 1e3
            if (molecular_weight is not None and molecular_weight > 0.0)
            else None
        )
        return conc_mg_l, conc_mol_l, plc50, None

    return None, None, None, f"unsupported_unit:{unit_norm or 'empty'}"


def _classify_endpoint(raw_endpoint: str) -> Optional[str]:
    ep = (raw_endpoint or "").strip().upper()
    if ep.startswith("LC50"):
        return "LC50"
    if ep.startswith("EC50"):
        return "EC50"
    return None


def load_ecotox_daphnia_dataset(
    ecotox_csv: Path,
    dsstox_map: Dict[str, Dict[str, Any]],
    include_lc50: bool = True,
    include_ec50: bool = False,
    duration_h: Optional[float] = 48.0,
    duration_tolerance_h: float = 0.0,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Load, filter, and standardize `ecotox_daphnia_magna_LC50_EC50.csv` offline.

    Logs every filtering step, missing column, and excluded record explicitly.
    """
    audit: Dict[str, Any] = {
        "source": "US_EPA_ECOTOX_Daphnia_magna",
        "file_used": ecotox_csv.name if ecotox_csv.is_file() else None,
        "filters": {
            "include_lc50": include_lc50,
            "include_ec50": include_ec50,
            "duration_h": duration_h,
            "duration_tolerance_h": duration_tolerance_h,
        },
        "total_rows_read": 0,
        "kept_rows": 0,
        "discarded_rows": 0,
        "kept_by_endpoint": {},
        "kept_by_original_unit": {},
        "dropped_reasons": {},
        "missing_expected_columns": [],
    }
    if not ecotox_csv.is_file():
        audit["status"] = "missing_file"
        return [], audit
    if ecotox_csv.stat().st_size == 0:
        audit["status"] = "empty_file"
        return [], audit

    expected_cols = [
        "test_id",
        "cas_number",
        "chemical_name",
        "species",
        "effect",
        "endpoint",
        "conc1_mean",
        "conc1_unit",
        "obs_duration_mean",
        "obs_duration_unit",
    ]
    dropped = Counter()
    kept_ep = Counter()
    kept_units = Counter()
    smiles_cache: Dict[str, Tuple[bool, Optional[str], Optional[str]]] = {}
    records: List[Dict[str, Any]] = []

    with ecotox_csv.open("r", encoding="utf-8-sig", errors="replace", newline="") as fh:
        reader = csv.DictReader(fh)
        fieldnames = reader.fieldnames or []
        if not fieldnames:
            audit["status"] = "empty_file"
            return [], audit
        audit["missing_expected_columns"] = [c for c in expected_cols if c not in fieldnames]
        if any(c not in fieldnames for c in ["cas_number", "endpoint", "conc1_mean", "conc1_unit"]):
            audit["status"] = "missing_required_columns"
            return [], audit

        for row in reader:
            audit["total_rows_read"] += 1

            ep_group = _classify_endpoint(row.get("endpoint", ""))
            if ep_group == "LC50" and not include_lc50:
                dropped["endpoint_excluded_LC50"] += 1
                continue
            if ep_group == "EC50" and not include_ec50:
                dropped["endpoint_excluded_EC50"] += 1
                continue
            if ep_group is None:
                dropped["endpoint_other"] += 1
                continue

            dur_h = parse_duration_hours(
                row.get("obs_duration_mean", ""),
                row.get("obs_duration_unit", ""),
            )
            if duration_h is not None:
                if dur_h is None:
                    dropped["missing_or_unparseable_duration"] += 1
                    continue
                if abs(dur_h - duration_h) > duration_tolerance_h:
                    dropped["duration_outside_filter"] += 1
                    continue

            cas_candidates = extract_casrns(row.get("cas_number", ""))
            if not cas_candidates:
                dropped["invalid_cas_number"] += 1
                continue

            casrn = next((c for c in cas_candidates if c in dsstox_map), cas_candidates[0])
            dsstox_rec = dsstox_map.get(casrn)
            if not dsstox_rec:
                dropped["cas_not_found_in_dsstox"] += 1
                continue

            raw_smiles = dsstox_rec.get("qsar_ready_smiles") or dsstox_rec.get("smiles")
            if not raw_smiles:
                dropped["missing_smiles_in_dsstox"] += 1
                continue
            if raw_smiles not in smiles_cache:
                smiles_cache[raw_smiles] = validate_smiles(raw_smiles)
            is_valid_smi, smiles, smi_err = smiles_cache[raw_smiles]
            if not is_valid_smi or not smiles:
                dropped[smi_err or "invalid_smiles_rdkit"] += 1
                continue

            mw = dsstox_rec.get("average_mass")
            conc_mg_l, conc_mol_l, plc50, err = standardize_concentration(
                row.get("conc1_mean", ""),
                row.get("conc1_unit", ""),
                molecular_weight=mw,
            )
            if err is not None or plc50 is None:
                dropped[err or "standardization_failed"] += 1
                continue

            orig_unit = (row.get("conc1_unit") or "").strip()
            kept_ep[ep_group] += 1
            if orig_unit:
                kept_units[orig_unit] += 1
            records.append(
                {
                    "test_id": (row.get("test_id") or "").strip(),
                    "casrn": casrn,
                    "dtxsid": dsstox_rec.get("dtxsid"),
                    "inchikey": dsstox_rec.get("inchikey"),
                    "chemical_name": dsstox_rec.get("preferred_name")
                    or (row.get("chemical_name") or "").strip(),
                    "species": (row.get("species") or "").strip() or "Daphnia magna",
                    "smiles": smiles,
                    "mw": mw,
                    "effect": (row.get("effect") or "").strip(),
                    "endpoint_group": ep_group,
                    "endpoint_raw": (row.get("endpoint") or "").strip(),
                    "duration_h": dur_h,
                    "original_conc": (row.get("conc1_mean") or "").strip(),
                    "original_unit": orig_unit,
                    "conc_mg_L": conc_mg_l,
                    "conc_mol_L": conc_mol_l,
                    "pLC50": plc50,
                    "target_unit": "-log10(mol/L)",
                    "mass_unit": "mg/L",
                    "exposure_type": (row.get("exposure_type") or "").strip(),
                    "media_type": (row.get("media_type") or "").strip(),
                    "reference_number": (row.get("reference_number") or "").strip(),
                }
            )

    audit["kept_rows"] = len(records)
    audit["discarded_rows"] = audit["total_rows_read"] - len(records)
    audit["kept_by_endpoint"] = dict(kept_ep)
    audit["kept_by_original_unit"] = dict(kept_units.most_common())
    audit["unique_cas_kept"] = len({r["casrn"] for r in records})
    audit["unique_inchikey_kept"] = len({r["inchikey"] for r in records if r.get("inchikey")})
    audit["dropped_reasons"] = dict(dropped.most_common())
    audit["status"] = "ok"
    return records, audit


def discover_ecotox_aquatic_xlsx_files(search_dirs: Iterable[Path]) -> List[Path]:
    """Locate non-empty US EPA ECOTOX Aquatic Export `.xlsx` spreadsheets in local directories."""
    found: List[Path] = []
    seen = set()
    for root in search_dirs:
        if not root or not root.is_dir():
            continue
        for path in sorted(root.glob("ECOTOX-Aquatic-Export_*.xlsx")):
            if not path.is_file() or path.stat().st_size == 0:
                continue
            resolved = path.resolve()
            if resolved not in seen:
                seen.add(resolved)
                found.append(path)
    return found


def collect_ecotox_xlsx_cas_numbers(xlsx_paths: Sequence[Path]) -> List[str]:
    """Collect normalized CAS numbers from ECOTOX Aquatic Export `.xlsx` files."""
    cas_list: List[str] = []
    for path in xlsx_paths:
        if not path.is_file() or path.stat().st_size == 0:
            continue
        sheets = list_xlsx_sheets(path)
        sheet = "Aquatic-Export" if "Aquatic-Export" in sheets else (sheets[0] if sheets else None)
        if not sheet:
            continue
        _, rows = iter_xlsx_dicts(path, sheet_name=sheet)
        for row in rows:
            cas_list.extend(extract_casrns(row.get("CAS Number") or row.get("cas_number") or ""))
    return cas_list


def load_ecotox_aquatic_xlsx_records(
    xlsx_paths: Sequence[Path],
    dsstox_map: Dict[str, Dict[str, Any]],
    include_lc50: bool = True,
    include_ec50: bool = False,
    duration_h: Optional[float] = 48.0,
    duration_tolerance_h: float = 0.0,
    target_species: str = "daphnia magna",
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Load, filter, and standardize US EPA ECOTOX Aquatic Export `.xlsx` files offline.

    Excludes censored concentration operators (`>`, `<`, `>=`, `<=`) and retains only
    standardized positive endpoints with validated structures resolved against DSSTox.
    """
    audit: Dict[str, Any] = {
        "source": "US_EPA_ECOTOX_Aquatic_Export_XLSX",
        "files_processed": [],
        "total_rows_read": 0,
        "kept_rows": 0,
        "discarded_rows": 0,
        "kept_by_endpoint": {},
        "kept_by_original_unit": {},
        "dropped_reasons": {},
        "status": "no_xlsx_files_found",
    }
    if not xlsx_paths:
        return [], audit

    dropped = Counter()
    kept_ep = Counter()
    kept_units = Counter()
    smiles_cache: Dict[str, Tuple[bool, Optional[str], Optional[str]]] = {}
    records: List[Dict[str, Any]] = []
    target_species_norm = target_species.strip().lower()

    for path in xlsx_paths:
        if not path.is_file() or path.stat().st_size == 0:
            dropped["empty_or_missing_xlsx"] += 1
            continue
        sheets = list_xlsx_sheets(path)
        sheet = "Aquatic-Export" if "Aquatic-Export" in sheets else (sheets[0] if sheets else None)
        if not sheet:
            dropped["missing_sheet"] += 1
            continue
        headers, rows = iter_xlsx_dicts(path, sheet_name=sheet)
        if "CAS Number" not in headers or "Endpoint" not in headers:
            dropped["missing_required_columns"] += 1
            continue

        audit["files_processed"].append(path.name)
        for row in rows:
            audit["total_rows_read"] += 1

            species = (row.get("Species Scientific Name") or "").strip().lower()
            if species and target_species_norm and species != target_species_norm:
                dropped["species_excluded"] += 1
                continue

            ep_group = _classify_endpoint(row.get("Endpoint", ""))
            if ep_group == "LC50" and not include_lc50:
                dropped["endpoint_excluded_LC50"] += 1
                continue
            if ep_group == "EC50" and not include_ec50:
                dropped["endpoint_excluded_EC50"] += 1
                continue
            if ep_group is None:
                dropped["endpoint_other"] += 1
                continue

            dur_h = parse_duration_hours(
                row.get("Observed Duration Mean (Days)", ""),
                row.get("Observed Duration Units (Days)", "") or "Day(s)",
            )
            if duration_h is not None:
                if dur_h is None:
                    dropped["missing_or_unparseable_duration"] += 1
                    continue
                if abs(dur_h - duration_h) > duration_tolerance_h:
                    dropped["duration_outside_filter"] += 1
                    continue

            conc_op = (row.get("Conc 1 Mean Op (Standardized)") or "").strip()
            if conc_op in _CENSORED_OPS:
                dropped["censored_operator"] += 1
                continue

            cas_candidates = extract_casrns(row.get("CAS Number", ""))
            if not cas_candidates:
                dropped["invalid_cas_number"] += 1
                continue

            casrn = next((c for c in cas_candidates if c in dsstox_map), cas_candidates[0])
            dsstox_rec = dsstox_map.get(casrn)
            if not dsstox_rec:
                dropped["cas_not_found_in_dsstox"] += 1
                continue

            raw_smiles = dsstox_rec.get("qsar_ready_smiles") or dsstox_rec.get("smiles")
            if not raw_smiles:
                dropped["missing_smiles_in_dsstox"] += 1
                continue
            if raw_smiles not in smiles_cache:
                smiles_cache[raw_smiles] = validate_smiles(raw_smiles)
            is_valid_smi, smiles, smi_err = smiles_cache[raw_smiles]
            if not is_valid_smi or not smiles:
                dropped[smi_err or "invalid_smiles_rdkit"] += 1
                continue

            mw = dsstox_rec.get("average_mass")
            raw_conc = (row.get("Conc 1 Mean (Standardized)") or "").strip()
            raw_unit = (row.get("Conc 1 Units (Standardized)") or "").strip()
            conc_mg_l, conc_mol_l, plc50, err = standardize_concentration(
                raw_conc,
                raw_unit,
                molecular_weight=mw,
            )
            if err is not None or plc50 is None:
                dropped[err or "standardization_failed"] += 1
                continue

            kept_ep[ep_group] += 1
            if raw_unit:
                kept_units[raw_unit] += 1
            ref_num = (row.get("Reference Number") or "").strip()
            if ref_num.endswith(".0"):
                ref_num = ref_num[:-2]
            records.append(
                {
                    "test_id": "",
                    "casrn": casrn,
                    "dtxsid": dsstox_rec.get("dtxsid"),
                    "inchikey": dsstox_rec.get("inchikey"),
                    "chemical_name": dsstox_rec.get("preferred_name")
                    or (row.get("Chemical Name") or "").strip(),
                    "species": (row.get("Species Scientific Name") or "").strip() or "Daphnia magna",
                    "smiles": smiles,
                    "mw": mw,
                    "effect": (row.get("Effect") or "").strip(),
                    "endpoint_group": ep_group,
                    "endpoint_raw": (row.get("Endpoint") or "").strip(),
                    "duration_h": dur_h,
                    "original_conc": raw_conc,
                    "original_unit": raw_unit,
                    "conc_mg_L": conc_mg_l,
                    "conc_mol_L": conc_mol_l,
                    "pLC50": plc50,
                    "target_unit": "-log10(mol/L)",
                    "mass_unit": "mg/L",
                    "exposure_type": (row.get("Exposure Type") or "").strip(),
                    "media_type": (row.get("Media Type") or "").strip(),
                    "reference_number": ref_num,
                    "source_file": path.name,
                }
            )

    audit["kept_rows"] = len(records)
    audit["discarded_rows"] = audit["total_rows_read"] - len(records)
    audit["kept_by_endpoint"] = dict(kept_ep)
    audit["kept_by_original_unit"] = dict(kept_units.most_common())
    audit["unique_cas_kept"] = len({r["casrn"] for r in records})
    audit["unique_inchikey_kept"] = len({r["inchikey"] for r in records if r.get("inchikey")})
    audit["dropped_reasons"] = dict(dropped.most_common())
    audit["status"] = "ok" if audit["files_processed"] else "no_valid_xlsx_processed"
    return records, audit


def deduplicate_ecotox_records(
    records: Sequence[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], int]:
    """Deduplicate merged ECOTOX records using compound, endpoint, duration, value, and reference."""
    seen = set()
    unique: List[Dict[str, Any]] = []
    removed = 0
    for rec in records:
        ref = str(rec.get("reference_number") or "").strip()
        if ref.endswith(".0"):
            ref = ref[:-2]
        dur = rec.get("duration_h")
        dur_key = round(float(dur), 2) if dur is not None else None
        key = (
            rec.get("inchikey") or rec.get("casrn"),
            rec.get("endpoint_group"),
            dur_key,
            round(float(rec["pLC50"]), 4),
            ref,
        )
        if key in seen:
            removed += 1
            continue
        seen.add(key)
        unique.append(rec)
    return unique, removed
