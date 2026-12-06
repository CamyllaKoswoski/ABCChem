"""Offline data integration pipeline: ECOTOX + DSSTox + ECHA + PubChem + OPERA."""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median
from typing import Any, Dict, List, Optional, Tuple

from ..config import LocalDataPaths
from .dsstox_loader import (
    extract_casrns,
    load_ccd_batch_pilots,
    lookup_dsstox_by_cas,
    lookup_dsstox_by_inchikey,
    normalize_casrn,
)
from .echa_loader import load_echa_local_sources
from .ecotox_loader import (
    collect_ecotox_xlsx_cas_numbers,
    deduplicate_ecotox_records,
    discover_ecotox_aquatic_xlsx_files,
    load_ecotox_aquatic_xlsx_records,
    load_ecotox_daphnia_dataset,
)
from .external_benchmarks_loader import (
    _canonicalize_smiles_if_available,
    load_cts_exports,
    load_cts_gentrans_parents,
    load_echa_chem_search_exports,
    load_vega_hub_exports,
)
from .opera_loader import load_opera_physicochemical
from .pubchem_loader import load_pubchem_local_cache


def _collect_ecotox_cas_numbers(ecotox_csv: Path) -> List[str]:
    cas_list: List[str] = []
    if not ecotox_csv.is_file() or ecotox_csv.stat().st_size == 0:
        return cas_list
    with ecotox_csv.open("r", encoding="utf-8-sig", errors="replace", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            cas_list.extend(extract_casrns(row.get("cas_number", "")))
    return cas_list


def aggregate_daphnia_by_compound(
    records: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Aggregate standardized ECOTOX records per compound (`inchikey` or `casrn`) using median.

    Preserves explicit endpoint (`LC50` vs. `EC50`), species, duration, and physical unit provenance.
    """
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for rec in records:
        key = rec.get("inchikey") or rec.get("casrn")
        if key:
            grouped[key].append(rec)

    aggregated: List[Dict[str, Any]] = []
    for key in sorted(grouped.keys()):
        items = grouped[key]
        plc50_vals = sorted(float(x["pLC50"]) for x in items)
        lc50_vals = sorted(float(x["pLC50"]) for x in items if x.get("endpoint_group") == "LC50")
        ec50_vals = sorted(float(x["pLC50"]) for x in items if x.get("endpoint_group") == "EC50")
        mg_vals = sorted(float(x["conc_mg_L"]) for x in items if x.get("conc_mg_L") is not None)
        med_plc50 = float(median(plc50_vals))
        med_mg = float(median(mg_vals)) if mg_vals else None
        first = items[0]
        aggregated.append(
            {
                "compound_key": key,
                "dtxsid": first.get("dtxsid"),
                "casrn": first.get("casrn"),
                "inchikey": first.get("inchikey"),
                "chemical_name": first.get("chemical_name"),
                "species": first.get("species") or "Daphnia magna",
                "duration_h": first.get("duration_h"),
                "smiles": first.get("smiles"),
                "mw": first.get("mw"),
                "n_records": len(items),
                "n_lc50_records": len(lc50_vals),
                "n_ec50_records": len(ec50_vals),
                "endpoints_present": ";".join(sorted({x["endpoint_group"] for x in items})),
                "original_units_present": ";".join(
                    sorted({x["original_unit"] for x in items if x.get("original_unit")})
                ),
                "target_unit": first.get("target_unit") or "-log10(mol/L)",
                "mass_unit": first.get("mass_unit") or "mg/L",
                "median_conc_mg_L": med_mg,
                "median_pLC50": med_plc50,
                "median_lc50_pLC50": float(median(lc50_vals)) if lc50_vals else None,
                "median_ec50_pLC50": float(median(ec50_vals)) if ec50_vals else None,
                "pLC50_min": plc50_vals[0],
                "pLC50_max": plc50_vals[-1],
            }
        )
    return aggregated


def run_offline_data_integration(
    paths: LocalDataPaths,
    output_processed_dir: Path,
    output_reports_dir: Path,
    include_lc50: bool = True,
    include_ec50: bool = False,
    duration_h: Optional[float] = 48.0,
    extra_pubchem_csvs: Optional[List[Path]] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Execute end-to-end offline data engineering and emit a full data audit report."""
    output_processed_dir.mkdir(parents=True, exist_ok=True)
    output_reports_dir.mkdir(parents=True, exist_ok=True)

    report: Dict[str, Any] = {
        "mode": "offline_only",
        "sources": {},
    }

    ecotox_csv = (
        paths.ecotox_dir / "ecotox_daphnia_magna_LC50_EC50.csv"
        if paths.ecotox_dir
        else Path("__missing__")
    )
    ecotox_xlsx_dirs = [d for d in (paths.ecotox_dir, paths.external_exports_dir) if d]
    ecotox_xlsx_files = discover_ecotox_aquatic_xlsx_files(ecotox_xlsx_dirs)

    pilots: List[Dict[str, Any]] = []
    if paths.pilot_compounds_file and paths.pilot_compounds_file.is_file():
        pilots, pilot_audit = load_ccd_batch_pilots(paths.pilot_compounds_file)
        for p in pilots:
            p["cohort"] = "pilot_ccd"
        report["sources"]["pilot_compounds"] = pilot_audit
    else:
        report["sources"]["pilot_compounds"] = {"status": "not_configured"}

    cts_dirs = [d for d in (paths.cts_dir, paths.cts_exports_dir, paths.external_exports_dir) if d]
    gentrans_parents, gentrans_parents_audit = load_cts_gentrans_parents(cts_dirs)
    report["sources"]["us_epa_cts_gentrans_parents"] = gentrans_parents_audit

    pilot_ik_set = {p["inchikey"] for p in pilots if p.get("inchikey")}
    pilot_ik14_set = {ik[:14] for ik in pilot_ik_set if len(ik) >= 14}
    gentrans_by_ik: Dict[str, Dict[str, Any]] = {}
    gentrans_by_ik14: Dict[str, Dict[str, Any]] = {}
    expansion_candidates: List[Dict[str, Any]] = []
    for gp in gentrans_parents:
        ik = gp.get("inchikey")
        if ik:
            gentrans_by_ik[ik] = gp
            if len(ik) >= 14 and ik[:14] not in gentrans_by_ik14:
                gentrans_by_ik14[ik[:14]] = gp
        is_existing = bool(ik and (ik in pilot_ik_set or ik[:14] in pilot_ik14_set))
        if not is_existing:
            expansion_candidates.append(gp)

    expansion_dsstox: Dict[str, Dict[str, Any]] = {}
    if expansion_candidates and paths.dsstox_dir:
        exp_iks = [c["inchikey"] for c in expansion_candidates if c.get("inchikey")]
        expansion_dsstox, exp_dss_audit = lookup_dsstox_by_inchikey(paths.dsstox_dir, exp_iks)
        report["sources"]["dsstox_expansion_lookup"] = exp_dss_audit

    expansion_compounds: List[Dict[str, Any]] = []
    for cand in expansion_candidates:
        ik = cand.get("inchikey")
        drec = expansion_dsstox.get(ik or "") or {}
        smiles = (
            drec.get("qsar_ready_smiles")
            or drec.get("smiles")
            or cand.get("smiles")
            or ""
        ).strip()
        if not smiles:
            continue
        name = (
            drec.get("preferred_name")
            or cand.get("preferred_name")
            or cand.get("iupac")
            or ik
            or "expansion_compound"
        )
        casrn = drec.get("casrn") or (cand["cas_candidates"][0] if cand.get("cas_candidates") else None)
        expansion_compounds.append(
            {
                "cohort": "cts_expansion",
                "dtxsid": drec.get("dtxsid"),
                "name": name,
                "casrn": casrn,
                "inchikey": drec.get("inchikey") or ik,
                "smiles": smiles,
                "original_smiles": cand.get("original_smiles"),
                "mw": drec.get("average_mass") or cand.get("mw"),
                "opera_logp": None,
                "opera_ws_mol_L": None,
                "opera_pkaa": None,
                "opera_pkab": None,
                "opera_hl_atm_m3_mol": None,
                "opera_koc_L_kg": None,
                "test_daphnia_48h_lc50_mol_L": None,
            }
        )
    expansion_compounds.sort(key=lambda c: str(c.get("name") or "").lower())
    pilots.extend(expansion_compounds)
    report["sources"]["cts_expansion_compounds"] = {
        "count": len(expansion_compounds),
        "names": [c["name"] for c in expansion_compounds],
    }

    target_cas = set(_collect_ecotox_cas_numbers(ecotox_csv))
    target_cas.update(collect_ecotox_xlsx_cas_numbers(ecotox_xlsx_files))
    for p in pilots:
        if p.get("casrn"):
            target_cas.add(p["casrn"])

    dsstox_map: Dict[str, Dict[str, Any]] = {}
    if paths.dsstox_dir:
        dsstox_map, dsstox_audit = lookup_dsstox_by_cas(paths.dsstox_dir, target_cas)
        report["sources"]["dsstox"] = dsstox_audit
    else:
        report["sources"]["dsstox"] = {"status": "not_configured"}

    raw_ecotox_csv_records, ecotox_csv_audit = load_ecotox_daphnia_dataset(
        ecotox_csv=ecotox_csv,
        dsstox_map=dsstox_map,
        include_lc50=include_lc50,
        include_ec50=include_ec50,
        duration_h=duration_h,
    )
    report["sources"]["ecotox"] = ecotox_csv_audit

    raw_ecotox_xlsx_records, ecotox_xlsx_audit = load_ecotox_aquatic_xlsx_records(
        xlsx_paths=ecotox_xlsx_files,
        dsstox_map=dsstox_map,
        include_lc50=include_lc50,
        include_ec50=include_ec50,
        duration_h=duration_h,
    )
    report["sources"]["ecotox_aquatic_xlsx"] = ecotox_xlsx_audit

    merged_ecotox_records, duplicates_removed = deduplicate_ecotox_records(
        raw_ecotox_csv_records + raw_ecotox_xlsx_records
    )
    report["sources"]["ecotox_merged"] = {
        "csv_kept_rows": len(raw_ecotox_csv_records),
        "xlsx_kept_rows": len(raw_ecotox_xlsx_records),
        "duplicates_removed": duplicates_removed,
        "merged_unique_rows": len(merged_ecotox_records),
        "unique_cas_merged": len({r["casrn"] for r in merged_ecotox_records}),
        "unique_inchikey_merged": len(
            {r["inchikey"] for r in merged_ecotox_records if r.get("inchikey")}
        ),
    }
    qsar_rows = aggregate_daphnia_by_compound(merged_ecotox_records)
    qsar_by_ik = {r["inchikey"]: r for r in qsar_rows if r.get("inchikey")}
    qsar_by_cas = {r["casrn"]: r for r in qsar_rows if r.get("casrn")}

    all_dtx = {r["dtxsid"] for r in qsar_rows if r.get("dtxsid")} | {
        p["dtxsid"] for p in pilots if p.get("dtxsid")
    }
    all_cas = {r["casrn"] for r in qsar_rows if r.get("casrn")} | {
        p["casrn"] for p in pilots if p.get("casrn")
    }
    all_ik = {r["inchikey"] for r in qsar_rows if r.get("inchikey")} | {
        p["inchikey"] for p in pilots if p.get("inchikey")
    }

    echa_meta: Dict[str, Dict[str, Any]] = {}
    if paths.echa_dir:
        echa_meta, _, echa_audit = load_echa_local_sources(
            paths.echa_dir, target_dtxsids=all_dtx, target_casrns=all_cas
        )
        report["sources"]["echa"] = echa_audit
    else:
        report["sources"]["echa"] = {"status": "not_configured"}

    pubchem_map, pubchem_audit = load_pubchem_local_cache(
        paths.pubchem_dir, extra_csv_paths=extra_pubchem_csvs
    )
    report["sources"]["pubchem_offline"] = pubchem_audit

    opera_map, opera_audit = load_opera_physicochemical(
        paths.opera_dir, target_casrns=all_cas, target_inchikeys=all_ik
    )
    report["sources"]["opera"] = opera_audit

    search_dirs = [d for d in (paths.external_exports_dir, paths.echa_dir) if d]
    echa_chem_map, echa_chem_audit = load_echa_chem_search_exports(search_dirs)
    report["sources"]["echa_chem_search"] = echa_chem_audit

    vega_dirs = [d for d in (paths.vega_dir, paths.external_exports_dir) if d]
    vega_map, vega_audit = load_vega_hub_exports(vega_dirs)
    report["sources"]["vega_hub"] = vega_audit

    cts_map, cts_audit = load_cts_exports(cts_dirs)
    report["sources"]["us_epa_cts"] = cts_audit

    for row in qsar_rows:
        ik = row.get("inchikey")
        cas = row.get("casrn")
        dtx = row.get("dtxsid")
        op = opera_map.get(ik or "") or opera_map.get(cas or "") or {}
        pc = pubchem_map.get(ik or "") or pubchem_map.get(cas or "") or {}
        ec = echa_meta.get(dtx or "") or echa_meta.get(cas or "") or {}
        row["opera_logp"] = op.get("logp")
        row["opera_ws"] = op.get("ws")
        row["opera_ws_unit"] = op.get("ws_unit")
        row["opera_hl"] = op.get("hl")
        row["pubchem_cid"] = pc.get("pubchem_cid")
        row["pubchem_xlogp"] = pc.get("xlogp")
        row["pubchem_tpsa"] = pc.get("tpsa")
        row["echa_iuclid_record_count"] = ec.get("echa_iuclid_record_count", 0)

    missing_cts_pilots: List[str] = []
    for p in pilots:
        ik = p.get("inchikey")
        cas = p.get("casrn")
        dtx = p.get("dtxsid")
        ec = echa_meta.get(dtx or "") or echa_meta.get(cas or "") or {}
        ec_chem = echa_chem_map.get(cas or "") or {}
        vega_rec = vega_map.get(cas or "") or vega_map.get(p.get("smiles") or "") or {}
        pc = pubchem_map.get(ik or "") or pubchem_map.get(cas or "") or {}
        op = opera_map.get(ik or "") or opera_map.get(cas or "") or {}
        qrec = qsar_by_ik.get(ik or "") or qsar_by_cas.get(cas or "") or {}
        gp = (
            gentrans_by_ik.get(ik or "")
            or (gentrans_by_ik14.get(ik[:14]) if ik and len(ik) >= 14 else None)
            or {}
        )
        canon_smi = _canonicalize_smiles_if_available(p.get("smiles") or "")
        cts_rec = cts_map.get(canon_smi) or {}
        if not cts_rec and p.get("cohort") == "pilot_ccd" and p.get("name"):
            missing_cts_pilots.append(str(p["name"]))
        if p.get("opera_logp") is None and op.get("logp") is not None:
            p["opera_logp"] = op.get("logp")
        if p.get("opera_ws_mol_L") is None and op.get("ws") is not None:
            p["opera_ws_mol_L"] = op.get("ws")
        p["echa_iuclid_record_count"] = ec.get("echa_iuclid_record_count", 0)
        p["echa_ec_numbers"] = ec_chem.get("echa_ec_numbers", [])
        p["echa_chem_name"] = ec_chem.get("echa_chem_name")
        p["cts_source_file"] = cts_rec.get("source_file")
        p["cts_numeric_property_count"] = cts_rec.get("numeric_property_count", 0)
        p["cts_water_sol_chemaxon_mg_L"] = cts_rec.get("water_sol_chemaxon_mg_L")
        p["cts_kow_chemaxon_klop"] = cts_rec.get("kow_chemaxon_klop")
        p["cts_mol_diss_hl"] = cts_rec.get("mol_diss_hl")
        p["cts_gentrans_files"] = gp.get("gentrans_files", [])
        p["cts_gentrans_routes"] = gp.get("gentrans_routes", [])
        p["cts_gentrans_max_tp_rows"] = gp.get("gentrans_max_tp_rows", 0)
        p["vega_hub_prediction"] = vega_rec if vega_rec else None
        p["pubchem_cid"] = pc.get("pubchem_cid")
        p["pubchem_tpsa"] = pc.get("tpsa")
        p["ecotox_experimental_pLC50"] = qrec.get("median_pLC50")
        p["ecotox_n_records"] = qrec.get("n_records", 0)
        if p.get("test_daphnia_48h_lc50_mol_L") and p["test_daphnia_48h_lc50_mol_L"] > 0:
            p["test_daphnia_48h_pLC50"] = -math.log10(p["test_daphnia_48h_lc50_mol_L"])
        else:
            p["test_daphnia_48h_pLC50"] = None
    ccd_count = sum(1 for p in pilots if p.get("cohort") == "pilot_ccd")
    report["sources"]["us_epa_cts"]["matched_pilot_compounds"] = ccd_count - len(missing_cts_pilots)
    report["sources"]["us_epa_cts"]["missing_pilot_compounds"] = sorted(missing_cts_pilots)

    out_csv = output_processed_dir / "daphnia_qsar_dataset.csv"
    if qsar_rows:
        fieldnames = list(qsar_rows[0].keys())
        with out_csv.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(qsar_rows)

    out_pilots = output_processed_dir / "pilot_compounds.json"
    out_pilots.write_text(json.dumps(pilots, indent=2, ensure_ascii=False), encoding="utf-8")

    report["summary"] = {
        "aggregated_qsar_compounds": len(qsar_rows),
        "pilot_ccd_compounds_loaded": ccd_count,
        "cts_expansion_compounds_loaded": len(expansion_compounds),
        "total_cohort_compounds_loaded": len(pilots),
        "pilot_compounds_loaded": len(pilots),
        "qsar_dataset_file": out_csv.name if qsar_rows else None,
        "pilot_compounds_file": out_pilots.name,
    }
    out_report = output_reports_dir / "data_audit_report.json"
    out_report.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    return qsar_rows, pilots, report
