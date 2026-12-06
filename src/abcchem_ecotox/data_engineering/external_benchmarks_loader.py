"""Offline loaders and auditors for external local exports: ECHA CHEM search, VEGA HUB, and US EPA CTS."""

from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from .dsstox_loader import extract_casrns, normalize_casrn, validate_smiles
from .xlsx_reader import iter_xlsx_dicts, list_xlsx_sheets


def load_echa_chem_search_exports(
    search_dirs: Iterable[Path],
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Any]]:
    """Read local ECHA CHEM `Search_results_*.xlsx` files (substance identity / EC numbers).

    Explicitly records that these exports contain substance identity (`Name`, `EC number`,
    `CAS number`) and search links, NOT aquatic *Daphnia magna* toxicity endpoints.
    """
    audit: Dict[str, Any] = {
        "source": "ECHA_CHEM_Substance_Search_Exports",
        "files_found": [],
        "matched_substances_by_cas": 0,
        "aquatic_daphnia_endpoints_present": False,
        "status": "no_files_found",
    }
    by_cas: Dict[str, Dict[str, Any]] = {}
    seen_files = set()

    for root in search_dirs:
        if not root or not root.is_dir():
            continue
        for xlsx_path in sorted(root.glob("Search_results_*.xlsx")):
            if xlsx_path.resolve() in seen_files:
                continue
            seen_files.add(xlsx_path.resolve())
            sheets = list_xlsx_sheets(xlsx_path)
            if "Search_criteria" not in sheets or "Search_results" not in sheets:
                continue

            _, crit_rows = iter_xlsx_dicts(xlsx_path, sheet_name="Search_criteria")
            crit_first = next(crit_rows, {})
            search_link = (crit_first.get("Search link") or "").strip()
            if "echa.europa.eu" not in search_link.lower():
                continue

            audit["files_found"].append(xlsx_path.name)
            searched_cas = normalize_casrn(crit_first.get("Search term", ""))
            _, res_rows = iter_xlsx_dicts(xlsx_path, sheet_name="Search_results")
            exact_matches: List[Dict[str, str]] = []
            for row in res_rows:
                row_cas = normalize_casrn(row.get("CAS number", ""))
                if searched_cas and row_cas == searched_cas:
                    exact_matches.append(
                        {
                            "name": (row.get("Name") or "").strip(),
                            "ec_number": (row.get("EC number") or "").strip(),
                            "casrn": row_cas,
                        }
                    )

            if searched_cas and exact_matches:
                ec_numbers = sorted(
                    {m["ec_number"] for m in exact_matches if m["ec_number"] and m["ec_number"] != "-"}
                )
                by_cas[searched_cas] = {
                    "casrn": searched_cas,
                    "echa_chem_name": exact_matches[0]["name"] or None,
                    "echa_ec_numbers": ec_numbers,
                    "echa_chem_search_url": search_link,
                    "source_file": xlsx_path.name,
                }

    audit["matched_substances_by_cas"] = len(by_cas)
    if audit["files_found"]:
        audit["status"] = "ok_identity_metadata_only"
    return by_cas, audit


def _looks_like_vega_prediction_file(path: Path) -> bool:
    lname = path.name.lower()
    if any(skip in lname for skip in ("readme", "uninstall", "launcher", "ecotox", "dsstox", "ccd-batch", "search_results", "pchemprop")):
        return False
    if path.suffix.lower() not in {".txt", ".tsv", ".csv", ".xlsx"}:
        return False
    return "vega" in lname or "daphnia" in lname or "prediction" in lname or "report_summary" in lname


def load_vega_hub_exports(
    vega_dirs: Iterable[Path],
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Any]]:
    """Scan local directories for VEGA HUB exported prediction tables (Daphnia magna + AD).

    If only the VEGA GUI installer/JAR is present without exported prediction tables,
    returns an empty dict with `status = 'no_vega_export_found'`.
    """
    audit: Dict[str, Any] = {
        "source": "VEGA_HUB_Local_Exports",
        "files_found": [],
        "predictions_loaded": 0,
        "status": "no_vega_export_found",
        "notes": [],
    }
    predictions: Dict[str, Dict[str, Any]] = {}
    seen_files = set()

    for root in vega_dirs:
        if not root or not root.is_dir():
            continue
        candidates = list(root.glob("*"))
        for path in sorted(candidates):
            if not path.is_file() or path.resolve() in seen_files:
                continue
            if not _looks_like_vega_prediction_file(path):
                continue
            seen_files.add(path.resolve())
            if path.stat().st_size == 0:
                audit["notes"].append(f"{path.name}: empty_file_0_bytes")
                continue

            rows_iter: Iterable[Dict[str, str]]
            headers: List[str] = []
            if path.suffix.lower() == ".xlsx":
                headers, rows_iter = iter_xlsx_dicts(path)
            else:
                delim = "\t" if path.suffix.lower() in {".txt", ".tsv"} else ","
                with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as fh:
                    sample = fh.read(2048)
                    if "\t" in sample and sample.count("\t") >= sample.count(","):
                        delim = "\t"
                    fh.seek(0)
                    reader = csv.DictReader(fh, delimiter=delim)
                    headers = list(reader.fieldnames or [])
                    rows_iter = list(reader)

            header_join = " ".join(h.lower() for h in headers)
            if not any(tok in header_join for tok in ("daphnia", "adi", "assessment", "prediction", "lc50")):
                continue

            audit["files_found"].append(path.name)
            for row in rows_iter:
                smi = (row.get("SMILES") or row.get("Smiles") or row.get("smiles") or "").strip()
                cas = normalize_casrn(row.get("CAS") or row.get("CASRN") or "")
                cid = (row.get("Id") or row.get("ID") or row.get("Name") or "").strip()
                key = cas or smi or cid
                if not key:
                    continue
                predictions[key] = {
                    "source": "VEGA HUB",
                    "source_file": path.name,
                    "raw_fields": {k: v for k, v in row.items() if v not in ("", None)},
                }

    audit["predictions_loaded"] = len(predictions)
    if predictions:
        audit["status"] = "ok"
    elif not audit["notes"]:
        audit["notes"].append(
            "Nenhum arquivo exportado de predições do VEGA HUB (txt/tsv/csv/xlsx com predição Daphnia magna e AD) foi encontrado nas pastas locais."
        )
    return predictions, audit


def _canonicalize_smiles_if_available(smiles: str) -> str:
    raw = (smiles or "").strip()
    if not raw:
        return ""
    try:
        from rdkit import Chem

        mol = Chem.MolFromSmiles(raw)
        if mol is not None:
            return Chem.MolToSmiles(mol, canonical=True)
    except ImportError:
        pass
    return raw


def _inchikey_if_available(smiles: str) -> Optional[str]:
    raw = (smiles or "").strip()
    if not raw:
        return None
    try:
        from rdkit import Chem
        from rdkit.Chem.inchi import MolToInchiKey

        mol = Chem.MolFromSmiles(raw)
        if mol is not None:
            return MolToInchiKey(mol)
    except Exception:
        pass
    return None


def load_cts_gentrans_parents(
    cts_dirs: Iterable[Path],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Extract unique parent compounds and route inventories from local CTS `gentrans_*.csv` files."""
    by_key: Dict[str, Dict[str, Any]] = {}
    seen_files = set()
    files_scanned = 0
    empty_files_skipped: List[str] = []
    invalid_parent_smiles_files: List[str] = []
    zero_route_parents: List[str] = []

    for root in cts_dirs:
        if not root or not root.is_dir():
            continue
        for path in sorted(root.glob("gentrans_*.csv")):
            if not path.is_file():
                continue
            resolved = path.resolve()
            if resolved in seen_files:
                continue
            seen_files.add(resolved)
            if path.stat().st_size == 0:
                empty_files_skipped.append(path.name)
                continue
            files_scanned += 1
            with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as fh:
                rows = list(csv.DictReader(fh))
            parent_rows = [r for r in rows if (r.get("genKey") or "").strip() == "molecule 1"]
            if not parent_rows:
                empty_files_skipped.append(path.name)
                continue
            prow = parent_rows[0]
            raw_smi = (prow.get("smiles") or prow.get("SMILES") or "").strip()
            is_valid_smi, canon_smi, _ = validate_smiles(raw_smi)
            if not is_valid_smi or not canon_smi:
                invalid_parent_smiles_files.append(path.name)
                continue
            ik = _inchikey_if_available(canon_smi)
            key = ik or canon_smi
            routes = sorted({(r.get("routes") or "").strip() for r in rows if (r.get("routes") or "").strip()})
            tp_count = sum(1 for r in rows if (r.get("genKey") or "").strip() != "molecule 1" and (r.get("smiles") or "").strip())

            pref = (prow.get("preferredName") or "").strip()
            if pref.lower() in {"", "n/a", "nan", "none"}:
                pref = ""
            iupac = (prow.get("iupac") or "").strip()
            if iupac.lower() in {"", "n/a", "nan", "none"}:
                iupac = ""
            mass_raw = (prow.get("mass") or "").strip()
            try:
                mass_val = float(mass_raw) if mass_raw and mass_raw.lower() != "n/a" else None
            except ValueError:
                mass_val = None
            cas_tokens = extract_casrns(prow.get("cas") or "")

            if key not in by_key:
                by_key[key] = {
                    "inchikey": ik,
                    "smiles": canon_smi,
                    "original_smiles": raw_smi,
                    "preferred_name": pref or None,
                    "iupac": iupac or None,
                    "mw": mass_val,
                    "cas_candidates": cas_tokens,
                    "gentrans_files": [path.name],
                    "gentrans_routes": set(routes),
                    "gentrans_max_tp_rows": tp_count,
                }
            else:
                entry = by_key[key]
                entry["gentrans_files"].append(path.name)
                entry["gentrans_routes"].update(routes)
                entry["gentrans_max_tp_rows"] = max(entry["gentrans_max_tp_rows"], tp_count)
                if not entry["preferred_name"] and pref:
                    entry["preferred_name"] = pref
                if not entry["iupac"] and iupac:
                    entry["iupac"] = iupac
                if entry["mw"] is None and mass_val is not None:
                    entry["mw"] = mass_val

    parents: List[Dict[str, Any]] = []
    for key in sorted(by_key.keys()):
        entry = by_key[key]
        routes_sorted = sorted(entry["gentrans_routes"])
        entry["gentrans_routes"] = routes_sorted
        entry["gentrans_files"] = sorted(entry["gentrans_files"])
        if not routes_sorted and entry["gentrans_max_tp_rows"] == 0:
            zero_route_parents.append(entry["preferred_name"] or entry["inchikey"] or key)
        parents.append(entry)

    audit = {
        "files_scanned": files_scanned,
        "empty_files_skipped": sorted(empty_files_skipped),
        "invalid_parent_smiles_files": sorted(invalid_parent_smiles_files),
        "unique_parent_compounds": len(parents),
        "parents_without_cts_products": sorted(zero_route_parents),
    }
    return parents, audit


def load_cts_exports(
    cts_dirs: Iterable[Path],
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Any]]:
    """Inspect and parse local US EPA CTS exports (`pchemprop_*.csv`, `gentrans*.csv`).

    Filters `<img` loader placeholders and `error`/`processing` cells, and logs
    0-byte files, zero-numeric files, and duplicate compounds in the audit dictionary.
    """
    audit: Dict[str, Any] = {
        "source": "US_EPA_CTS_Local_Exports",
        "files_found": [],
        "empty_files_0_bytes": [],
        "pchemprop_non_empty_files": [],
        "gentrans_likely_files": [],
        "gentrans_full_files": [],
        "zero_numeric_property_files": [],
        "duplicate_smiles_files": [],
        "unique_pchemprop_compounds": 0,
        "gentrans_unique_parents": 0,
        "transformation_products_found": 0,
        "photolysis_reactions_found": 0,
        "status": "no_cts_export_found",
    }
    by_canon_smiles: Dict[str, Dict[str, Any]] = {}
    gentrans_parents_seen = set()
    seen_files = set()

    for root in cts_dirs:
        if not root or not root.is_dir():
            continue
        for path in sorted(root.glob("*")):
            if not path.is_file() or path.resolve() in seen_files:
                continue
            lname = path.name.lower()
            if path.suffix.lower() not in {".csv", ".json", ".xlsx", ".tsv"}:
                continue
            if not any(tok in lname for tok in ("pchemprop", "cts", "gentrans", "transformation_products")):
                continue

            seen_files.add(path.resolve())
            audit["files_found"].append(path.name)
            if path.stat().st_size == 0:
                audit["empty_files_0_bytes"].append(path.name)
                continue

            if path.suffix.lower() not in {".csv", ".tsv"}:
                continue

            delim = "\t" if path.suffix.lower() == ".tsv" else ","
            with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as fh:
                reader = csv.DictReader(fh, delimiter=delim)
                headers = list(reader.fieldnames or [])
                header_lower = " ".join(h.lower() for h in headers)
                is_gentrans = "genkey" in header_lower or "routes" in header_lower or "gentrans" in lname

                if is_gentrans:
                    if "likely" in lname:
                        audit["gentrans_likely_files"].append(path.name)
                    else:
                        audit["gentrans_full_files"].append(path.name)
                    for row in reader:
                        gk = (row.get("genKey") or "").strip()
                        route = (row.get("routes") or "").strip()
                        raw_smi = (row.get("smiles") or row.get("SMILES") or "").strip()
                        if gk == "molecule 1" and raw_smi:
                            gentrans_parents_seen.add(_canonicalize_smiles_if_available(raw_smi))
                        if route:
                            audit["transformation_products_found"] += 1
                            if "photo" in route.lower():
                                audit["photolysis_reactions_found"] += 1
                    continue

                audit["pchemprop_non_empty_files"].append(path.name)
                for row in reader:
                    raw_smi = (row.get("smiles") or row.get("SMILES") or "").strip()
                    if not raw_smi:
                        continue
                    canon_smi = _canonicalize_smiles_if_available(raw_smi)

                    numeric_props: Dict[str, float] = {}
                    loading_cells = 0
                    error_cells = 0
                    for col, val in row.items():
                        if col in {"smiles", "SMILES", "formula", "iupac", "mass", "exactMass"}:
                            continue
                        text = (val or "").strip()
                        if "<img" in text:
                            loading_cells += 1
                            continue
                        if text.lower() in {"", "error", "processing", "n/a", "none"}:
                            error_cells += 1
                            continue
                        try:
                            num = float(text)
                        except ValueError:
                            error_cells += 1
                            continue
                        clean_col = re.sub(r",\s*src=.*", ")", col).strip()
                        numeric_props[clean_col] = num

                    if not numeric_props:
                        audit["zero_numeric_property_files"].append(path.name)

                    entry = {
                        "source": "US EPA CTS (pchemprop)",
                        "source_file": path.name,
                        "smiles": raw_smi,
                        "canonical_smiles": canon_smi,
                        "formula": (row.get("formula") or "").strip() or None,
                        "iupac": (row.get("iupac") or "").strip() or None,
                        "mass": float(row["mass"]) if (row.get("mass") or "").strip() else None,
                        "numeric_property_count": len(numeric_props),
                        "loading_placeholder_count": loading_cells,
                        "error_or_empty_count": error_cells,
                        "water_sol_chemaxon_mg_L": numeric_props.get("water_sol (chemaxon)"),
                        "water_sol_ph_chemaxon_mg_L": numeric_props.get("water_sol_ph (chemaxon)"),
                        "kow_chemaxon_klop": numeric_props.get("kow_no_ph (chemaxon, KLOP)"),
                        "kow_chemaxon_vg": numeric_props.get("kow_no_ph (chemaxon, VG)"),
                        "kow_chemaxon_phys": numeric_props.get("kow_no_ph (chemaxon, PHYS)"),
                        "kow_wph_chemaxon_klop": numeric_props.get("kow_wph (chemaxon, KLOP)"),
                        "mol_diss_hl": numeric_props.get("mol_diss (equation, H-L)"),
                        "numeric_properties": numeric_props,
                    }

                    if canon_smi in by_canon_smiles:
                        audit["duplicate_smiles_files"].append(
                            {"file": path.name, "canonical_smiles": canon_smi}
                        )
                        if len(numeric_props) > by_canon_smiles[canon_smi]["numeric_property_count"]:
                            by_canon_smiles[canon_smi] = entry
                    else:
                        by_canon_smiles[canon_smi] = entry

    audit["unique_pchemprop_compounds"] = len(by_canon_smiles)
    audit["gentrans_unique_parents"] = len(gentrans_parents_seen)
    if by_canon_smiles and audit["transformation_products_found"] > 0:
        audit["status"] = "ok_pchemprop_and_gentrans"
    elif by_canon_smiles:
        audit["status"] = "ok_pchemprop_only_no_transformations"
    elif audit["transformation_products_found"] > 0:
        audit["status"] = "ok_gentrans_only"
    elif audit["empty_files_0_bytes"]:
        audit["status"] = "only_empty_0_byte_files_found"
    return by_canon_smiles, audit
