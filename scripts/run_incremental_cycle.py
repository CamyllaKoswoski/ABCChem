"""Orchestrate incremental batch collection, validation, QSAR re-training, and visual regeneration.

Defaults strictly to offline mode (`allow_online=False`). Pass `--allow-online` only when
explicitly authorized to query public databases (PubChem, US EPA CTS) into `data/cache/online/`.
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from abcchem_ecotox.config import load_yaml_config, resolve_local_paths
from abcchem_ecotox.data_engineering.dsstox_loader import (
    lookup_dsstox_by_cas,
    lookup_dsstox_by_inchikey,
    lookup_dsstox_by_name,
    validate_smiles,
)
from abcchem_ecotox.data_engineering.online_connectors import (
    BatchConnectorConfig,
    CachedDatabaseClient,
    CompoundFetchResult,
    resolve_compound_batch,
)
from abcchem_ecotox.graph.builder import build_transformation_graph_payload, export_transformation_graph
from abcchem_ecotox.graph.risk import RiskThresholds
from abcchem_ecotox.models.bayesian.pathway_uncertainty import BayesianPathwayModel
from abcchem_ecotox.models.committee import QSARCommittee
from abcchem_ecotox.transformation.cascade_engine import CascadeConfig, run_deterministic_cascade
from abcchem_ecotox.transformation.rule_schema import load_configured_rules


def _safe_stem(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", name)
    cleaned = re.sub(r"[_-]{2,}", "_", cleaned).strip("_-")
    return cleaned or "compound"


def _load_target_csv(path: Path) -> List[Dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Target compounds CSV not found: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        return [dict(row) for row in csv.DictReader(fh) if (row.get("name") or "").strip()]


def _load_qsar_rows(csv_path: Path) -> List[Dict[str, Any]]:
    if not csv_path.is_file():
        return []
    rows: List[Dict[str, Any]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            rows.append(dict(row))
    return rows


def merge_and_deduplicate_qsar_rows(
    existing_rows: List[Dict[str, Any]],
    fetch_results: List[CompoundFetchResult],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Merge validated new 48 h Daphnia magna records into accumulated QSAR rows without duplicates."""
    seen_ik = {
        (r.get("inchikey") or "").strip()
        for r in existing_rows
        if (r.get("inchikey") or "").strip()
    }
    seen_cas = {
        (r.get("casrn") or "").strip()
        for r in existing_rows
        if (r.get("casrn") or "").strip()
    }

    merged = list(existing_rows)
    added_names: List[str] = []
    skipped_duplicates: List[str] = []
    skipped_no_ecotox: List[str] = []
    skipped_invalid_smiles: List[str] = []

    for res in fetch_results:
        if not res.smiles_valid or not res.smiles:
            skipped_invalid_smiles.append(res.input_name)
            continue
        if res.ecotox_experimental_pLC50 is None:
            skipped_no_ecotox.append(res.input_name)
            continue
        ik = (res.inchikey or "").strip()
        cas = (res.casrn or "").strip()
        if (ik and ik in seen_ik) or (cas and cas in seen_cas):
            skipped_duplicates.append(res.input_name)
            continue

        ok_smi, canon_smi, _ = validate_smiles(res.smiles)
        if not ok_smi or not canon_smi:
            skipped_invalid_smiles.append(res.input_name)
            continue

        eps = sorted({r["endpoint_group"] for r in res.ecotox_records if r.get("endpoint_group")})
        units = sorted({r["original_unit"] for r in res.ecotox_records if r.get("original_unit")})
        mg_vals = [float(r["conc_mg_L"]) for r in res.ecotox_records if r.get("conc_mg_L") is not None]
        plc_vals = [float(r["pLC50"]) for r in res.ecotox_records if r.get("pLC50") is not None]
        lc_vals = [float(r["pLC50"]) for r in res.ecotox_records if r.get("endpoint_group") == "LC50"]
        ec_vals = [float(r["pLC50"]) for r in res.ecotox_records if r.get("endpoint_group") == "EC50"]

        new_row = {
            "compound_key": ik or cas or _safe_stem(res.input_name),
            "dtxsid": res.dtxsid or "",
            "casrn": cas,
            "inchikey": ik,
            "chemical_name": res.input_name,
            "species": "Daphnia magna",
            "duration_h": 48.0,
            "smiles": canon_smi,
            "mw": res.mw if res.mw is not None else "",
            "n_records": res.ecotox_n_records,
            "n_lc50_records": len(lc_vals),
            "n_ec50_records": len(ec_vals),
            "endpoints_present": ";".join(eps) if eps else "LC50",
            "original_units_present": ";".join(units) if units else "",
            "target_unit": "-log10(mol/L)",
            "mass_unit": "mg/L",
            "median_conc_mg_L": round(sorted(mg_vals)[len(mg_vals) // 2], 6) if mg_vals else "",
            "median_pLC50": res.ecotox_experimental_pLC50,
            "median_lc50_pLC50": round(sorted(lc_vals)[len(lc_vals) // 2], 4) if lc_vals else "",
            "median_ec50_pLC50": round(sorted(ec_vals)[len(ec_vals) // 2], 4) if ec_vals else "",
            "pLC50_min": min(plc_vals) if plc_vals else res.ecotox_experimental_pLC50,
            "pLC50_max": max(plc_vals) if plc_vals else res.ecotox_experimental_pLC50,
            "opera_logp": res.pubchem_xlogp if res.pubchem_xlogp is not None else "",
            "opera_ws": "",
            "opera_ws_unit": "",
            "opera_hl": "",
            "pubchem_cid": res.pubchem_cid if res.pubchem_cid is not None else "",
            "pubchem_xlogp": res.pubchem_xlogp if res.pubchem_xlogp is not None else "",
            "pubchem_tpsa": res.pubchem_tpsa if res.pubchem_tpsa is not None else "",
            "echa_iuclid_record_count": 0,
        }
        merged.append(new_row)
        if ik:
            seen_ik.add(ik)
        if cas:
            seen_cas.add(cas)
        added_names.append(res.input_name)

    audit = {
        "existing_qsar_rows": len(existing_rows),
        "new_qsar_rows_added": len(added_names),
        "accumulated_qsar_rows": len(merged),
        "added_compounds": added_names,
        "already_present_deduplicated": skipped_duplicates,
        "skipped_no_ecotox": skipped_no_ecotox,
        "skipped_invalid_smiles": skipped_invalid_smiles,
    }
    return merged, audit


def merge_and_deduplicate_cohort(
    existing_pilots: List[Dict[str, Any]],
    fetch_results: List[CompoundFetchResult],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Merge newly resolved valid compounds into cohort metadata without duplicating existing entries."""
    seen_names = {(p.get("name") or "").strip().lower() for p in existing_pilots}
    seen_ik = {(p.get("inchikey") or "").strip() for p in existing_pilots if p.get("inchikey")}
    seen_cas = {(p.get("casrn") or "").strip() for p in existing_pilots if p.get("casrn")}

    merged = list(existing_pilots)
    added: List[str] = []
    updated_existing: List[str] = []
    rejected_invalid: List[str] = []

    for res in fetch_results:
        if not res.smiles_valid or not res.smiles:
            rejected_invalid.append(res.input_name)
            continue
        lname = res.input_name.strip().lower()
        ik = (res.inchikey or "").strip()
        cas = (res.casrn or "").strip()
        if lname in seen_names or (ik and ik in seen_ik) or (cas and cas in seen_cas):
            updated_existing.append(res.input_name)
            continue
        merged.append(res.to_pilot_record())
        seen_names.add(lname)
        if ik:
            seen_ik.add(ik)
        if cas:
            seen_cas.add(cas)
        added.append(res.input_name)

    return merged, {
        "existing_cohort_count": len(existing_pilots),
        "new_cohort_compounds_added": len(added),
        "already_in_cohort_deduplicated": updated_existing,
        "rejected_invalid_or_unresolved": rejected_invalid,
        "total_cohort_count": len(merged),
    }


def extract_metric_snapshot(bench_report: Dict[str, Any]) -> Dict[str, Any]:
    """Extract standardized RMSE, MAE, R2, PICP, MPIW snapshot from a committee benchmark report."""
    comm = bench_report.get("committee", {})
    tm = comm.get("test_metrics", {})
    uq = comm.get("test_uq_metrics", {})
    indiv_snap: Dict[str, Any] = {}
    for mname, mdata in bench_report.get("individual_models", {}).items():
        if not isinstance(mdata, dict) or not mdata.get("test_metrics"):
            continue
        mtm = mdata["test_metrics"]
        muq = mdata.get("test_uq_metrics", {})
        indiv_snap[mname] = {
            "rmse": round(float(mtm["rmse"]), 4),
            "mae": round(float(mtm["mae"]), 4),
            "r2": round(float(mtm["r2"]), 4),
            "picp": round(float(muq["picp"]), 4) if "picp" in muq else None,
            "mpiw": round(float(muq["mpiw"]), 4) if "mpiw" in muq else None,
        }
    return {
        "dataset_counts": bench_report.get("dataset_counts", {}),
        "committee": {
            "rmse": round(float(tm["rmse"]), 4) if "rmse" in tm else None,
            "mae": round(float(tm["mae"]), 4) if "mae" in tm else None,
            "r2": round(float(tm["r2"]), 4) if "r2" in tm else None,
            "picp": round(float(uq["picp"]), 4) if "picp" in uq else None,
            "mpiw": round(float(uq["mpiw"]), 4) if "mpiw" in uq else None,
            "calibration_scale": round(float(comm["calibration_scale"]), 4)
            if comm.get("calibration_scale") is not None
            else None,
            "n_test": int(tm.get("n_samples", 0)),
        },
        "individual_models": indiv_snap,
    }


def compute_metric_deltas(
    before_snap: Dict[str, Any],
    after_snap: Dict[str, Any],
) -> Dict[str, Any]:
    """Compute exact `after - before` metric deltas for committee and shared individual models."""
    def _diff_block(b: Dict[str, Any], a: Dict[str, Any]) -> Dict[str, Optional[float]]:
        out: Dict[str, Optional[float]] = {}
        for k in ("rmse", "mae", "r2", "picp", "mpiw"):
            bv, av = b.get(k), a.get(k)
            if bv is not None and av is not None:
                out[k] = round(float(av) - float(bv), 4)
            else:
                out[k] = None
        return out

    comm_delta = _diff_block(before_snap.get("committee", {}), after_snap.get("committee", {}))
    indiv_delta: Dict[str, Dict[str, Optional[float]]] = {}
    b_ind = before_snap.get("individual_models", {})
    a_ind = after_snap.get("individual_models", {})
    for mname in sorted(set(b_ind.keys()) & set(a_ind.keys())):
        indiv_delta[mname] = _diff_block(b_ind[mname], a_ind[mname])
    return {"committee": comm_delta, "individual_models": indiv_delta}


def _collect_environment_metadata() -> Dict[str, Any]:
    packages: Dict[str, Optional[str]] = {}
    for mod in ("numpy", "pandas", "sklearn", "lightgbm", "rdkit", "torch", "torch_geometric"):
        try:
            m = __import__(mod)
            packages[mod] = str(getattr(m, "__version__", "installed"))
        except ImportError:
            packages[mod] = None
    device = "cpu"
    try:
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        device = "unavailable"
    return {
        "python_version": platform.python_version(),
        "torch_device": device,
        "packages": packages,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run incremental cached data collection, validation, QSAR re-training, and visual update."
    )
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "pipeline.yaml")
    parser.add_argument("--target-csv", type=Path, default=REPO_ROOT / "data" / "target_compounds.csv")
    parser.add_argument("--cache-dir", type=Path, default=REPO_ROOT / "data" / "cache" / "online")
    parser.add_argument("--allow-online", action="store_true", default=False)
    parser.add_argument("--fetch-only", action="store_true", default=False)
    parser.add_argument("--skip-cts", action="store_true", default=False)
    parser.add_argument("--skip-visuals", action="store_true", default=False)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = load_yaml_config(args.config)
    cfg.setdefault("project", {})["random_seed"] = int(args.seed)
    models_cfg = cfg.setdefault("qsar_modeling", {}).setdefault("models", {})
    models_cfg.setdefault("dnn", {})["epochs"] = int(args.epochs)
    models_cfg.setdefault("gnn", {})["epochs"] = int(args.epochs)

    targets = _load_target_csv(args.target_csv)
    paths = resolve_local_paths()
    qsar_csv = REPO_ROOT / "data" / "processed" / "daphnia_qsar_dataset.csv"
    pilots_json = REPO_ROOT / "data" / "processed" / "pilot_compounds.json"
    reports_dir = REPO_ROOT / "outputs" / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    existing_qsar_rows = _load_qsar_rows(qsar_csv)
    qsar_by_ik = {
        (r.get("inchikey") or "").strip(): r
        for r in existing_qsar_rows
        if (r.get("inchikey") or "").strip()
    }
    qsar_by_cas = {
        (r.get("casrn") or "").strip(): r
        for r in existing_qsar_rows
        if (r.get("casrn") or "").strip()
    }

    local_dsstox_name: Dict[str, Dict[str, Any]] = {}
    if paths.dsstox_dir and paths.dsstox_dir.is_dir():
        local_dsstox_name, _ = lookup_dsstox_by_name(
            paths.dsstox_dir, [t["name"] for t in targets]
        )

    client_cfg = BatchConnectorConfig(
        cache_dir=args.cache_dir,
        allow_online=bool(args.allow_online),
        query_cts=not bool(args.skip_cts),
        query_pubchem_ecotox=True,
    )
    client = CachedDatabaseClient(client_cfg)

    print(
        f"[Incremental] Resolving {len(targets)} target compounds "
        f"(allow_online={args.allow_online}, cache_dir={args.cache_dir})..."
    )
    fetch_results = resolve_compound_batch(
        targets=targets,
        client=client,
        local_dsstox_by_name=local_dsstox_name,
        local_qsar_by_ik=qsar_by_ik,
        local_qsar_by_cas=qsar_by_cas,
    )

    missing_dtx_iks = [
        r.inchikey for r in fetch_results if not r.dtxsid and r.inchikey
    ]
    missing_dtx_cas = [
        r.casrn for r in fetch_results if not r.dtxsid and r.casrn
    ]
    if paths.dsstox_dir and paths.dsstox_dir.is_dir() and (missing_dtx_iks or missing_dtx_cas):
        d_by_ik, _ = lookup_dsstox_by_inchikey(paths.dsstox_dir, missing_dtx_iks)
        d_by_cas, _ = lookup_dsstox_by_cas(paths.dsstox_dir, missing_dtx_cas)
        for r in fetch_results:
            if not r.dtxsid:
                hit = (d_by_ik.get(r.inchikey or "") if r.inchikey else None) or (
                    d_by_cas.get(r.casrn or "") if r.casrn else None
                )
                if hit:
                    r.dtxsid = hit.get("dtxsid")
                    r.casrn = r.casrn or hit.get("casrn")
                    r.mw = r.mw or hit.get("average_mass")
                    r.source_status["dsstox_local"] = "matched_post_pubchem"

    for r in fetch_results:
        if r.ecotox_experimental_pLC50 is None:
            q_hit = (qsar_by_ik.get(r.inchikey or "") if r.inchikey else None) or (
                qsar_by_cas.get(r.casrn or "") if r.casrn else None
            )
            if q_hit is not None and q_hit.get("median_pLC50"):
                r.ecotox_experimental_pLC50 = float(q_hit["median_pLC50"])
                r.ecotox_n_records = int(float(q_hit.get("n_records", 1)))
                r.ecotox_source = "US_EPA_ECOTOX_local"
                r.source_status["ecotox"] = "matched_local_ecotox_post_resolution"

    if args.fetch_only:
        summary_fetch = {
            "mode": "fetch_only",
            "allow_online": bool(args.allow_online),
            "targets_requested": len(targets),
            "smiles_valid": sum(1 for r in fetch_results if r.smiles_valid),
            "with_ecotox_48h": sum(1 for r in fetch_results if r.ecotox_experimental_pLC50 is not None),
            "pubchem_status_counts": dict(Counter(r.source_status.get("pubchem", "unknown") for r in fetch_results)),
            "cts_gentrans_status_counts": dict(Counter(r.source_status.get("cts_gentrans", "unknown") for r in fetch_results)),
            "ecotox_source_counts": dict(Counter(r.ecotox_source or "sem_dados_ecotox" for r in fetch_results)),
        }
        print(json.dumps(summary_fetch, indent=2, ensure_ascii=False))
        return 0

    baseline_nn_path = reports_dir / "nn_training_predictability_report.json"
    baseline_qsar_path = reports_dir / "qsar_benchmark_report.json"
    if baseline_nn_path.is_file():
        baseline_raw = json.loads(baseline_nn_path.read_text(encoding="utf-8"))
        before_bench = baseline_raw.get("benchmark", baseline_raw)
    elif baseline_qsar_path.is_file():
        before_bench = json.loads(baseline_qsar_path.read_text(encoding="utf-8"))
    else:
        before_bench = {}
    before_snapshot = extract_metric_snapshot(before_bench) if before_bench else {}

    merged_qsar_rows, qsar_merge_audit = merge_and_deduplicate_qsar_rows(
        existing_qsar_rows, fetch_results
    )
    inc_qsar_csv = REPO_ROOT / "data" / "processed" / "daphnia_qsar_dataset_incremental.csv"
    if merged_qsar_rows:
        fieldnames = list(merged_qsar_rows[0].keys())
        with inc_qsar_csv.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(merged_qsar_rows)

    existing_pilots: List[Dict[str, Any]] = (
        json.loads(pilots_json.read_text(encoding="utf-8")) if pilots_json.is_file() else []
    )
    merged_pilots, cohort_merge_audit = merge_and_deduplicate_cohort(existing_pilots, fetch_results)
    pilots_json.write_text(json.dumps(merged_pilots, indent=2, ensure_ascii=False), encoding="utf-8")

    smiles_list: List[str] = []
    y_plc50: List[float] = []
    dropped_invalid_qsar = 0
    for row in merged_qsar_rows:
        smi = (row.get("smiles") or "").strip()
        val = str(row.get("median_pLC50") or "").strip()
        if not smi or not val:
            continue
        ok_smi, canon_smi, _ = validate_smiles(smi)
        if not ok_smi or not canon_smi:
            dropped_invalid_qsar += 1
            continue
        smiles_list.append(canon_smi)
        y_plc50.append(float(val))
    qsar_merge_audit["validated_qsar_compounds_for_training"] = len(smiles_list)
    qsar_merge_audit["dropped_invalid_or_markush_smiles"] = dropped_invalid_qsar

    splits = cfg.get("qsar_modeling", {}).get("splits", {})
    committee = QSARCommittee(cfg)
    after_bench = committee.fit_and_benchmark(
        smiles_list=smiles_list,
        y_plc50=y_plc50,
        test_size=float(splits.get("test_size", 0.2)),
        val_size=float(splits.get("val_size", 0.1)),
        verbose=True,
        log_every=20,
    )
    after_snapshot = extract_metric_snapshot(after_bench)
    metric_deltas = compute_metric_deltas(before_snapshot, after_snapshot) if before_snapshot else {}

    (reports_dir / "qsar_benchmark_report.json").write_text(
        json.dumps(after_bench, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    tc_cfg = cfg.get("transformation_cascade", {})
    rules, rules_audit = load_configured_rules(REPO_ROOT, tc_cfg.get("pathways", {}))
    (reports_dir / "loaded_rules_audit.json").write_text(
        json.dumps(rules_audit, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    pruning = tc_cfg.get("pruning", {})
    cascade_cfg = CascadeConfig(
        environmental_matrix=str(tc_cfg.get("environmental_matrix", "surface_water")),
        max_generations=int(tc_cfg.get("max_generations", 2)),
        deduplicate_by_inchikey=bool(pruning.get("deduplicate_by_inchikey", True)),
        max_nodes_per_generation=int(pruning.get("max_nodes_per_generation", 25)),
        max_total_nodes=int(pruning.get("max_total_nodes", 60)),
        min_pathway_probability=float(pruning.get("min_pathway_probability", 0.05)),
        min_molecular_weight=float(pruning.get("min_molecular_weight", 30.0)),
    )
    pb_cfg = cfg.get("bayesian_inference", {}).get("pathway_branching", {})
    pathway_model = BayesianPathwayModel(
        prior_strength=float(pb_cfg.get("prior_strength", 2.0)),
        default_prior=float(pb_cfg.get("default_uniform_prior", 0.5)),
        credible_interval=float(pb_cfg.get("credible_interval", 0.95)),
        mc_samples=int(pb_cfg.get("mc_samples", 1000)),
        seed=int(args.seed),
    )
    risk_cfg = cfg.get("outputs_and_ui", {}).get("risk_classification", {})
    th_cfg = risk_cfg.get("thresholds_mg_L", {})
    risk_thresholds = RiskThresholds(
        critical_max_mg_L=float(th_cfg.get("critical_max", 1.0)),
        high_max_mg_L=float(th_cfg.get("high_max", 10.0)),
        moderate_max_mg_L=float(th_cfg.get("moderate_max", 100.0)),
        standard_name=str(risk_cfg.get("standard", "GHS_EPA_Acute_Aquatic_Toxicity_mg_L")),
    )

    graphs_dir = REPO_ROOT / "outputs" / "graphs"
    graphs_dir.mkdir(parents=True, exist_ok=True)

    cohort_predictability: List[Dict[str, Any]] = []
    ad_node_totals: Dict[str, int] = {"IN_DOMAIN": 0, "BORDERLINE": 0, "OUT_OF_DOMAIN": 0}
    graph_stats_by_name: Dict[str, Dict[str, Any]] = {}

    for pilot in merged_pilots:
        name = str(pilot.get("name") or pilot.get("dtxsid") or "compound")
        smi = (pilot.get("smiles") or "").strip()
        if not smi:
            continue
        nodes, edges, c_summary = run_deterministic_cascade(
            parent_smiles=smi,
            parent_label=name,
            rules=rules,
            config=cascade_cfg,
            bayesian_pathway_model=pathway_model,
        )
        tox_preds = {}
        phys_lookup = {}
        node_ad_counts: Dict[str, int] = {"IN_DOMAIN": 0, "BORDERLINE": 0, "OUT_OF_DOMAIN": 0}
        g0_details = None
        for node in nodes:
            details = committee.predict_with_details(node.smiles, molecular_weight=node.mw)
            if details is not None and details.get("committee") is not None:
                tox_preds[node.inchikey] = details["committee"]
            if details is not None:
                ad_st = str(details["applicability_domain"]["ad_status"])
                if ad_st in node_ad_counts:
                    node_ad_counts[ad_st] += 1
                    ad_node_totals[ad_st] += 1
                if node.generation == 0:
                    g0_details = details
            if node.generation == 0:
                phys_lookup[node.inchikey] = {
                    "logp": pilot.get("opera_logp"),
                    "pka": pilot.get("opera_pkaa") or pilot.get("opera_pkab"),
                    "ws": pilot.get("opera_ws_mol_L"),
                    "cts_ws_mg_L": pilot.get("cts_water_sol_chemaxon_mg_L"),
                    "cts_logkow_klop": pilot.get("cts_kow_chemaxon_klop"),
                    "tpsa": pilot.get("pubchem_tpsa"),
                }

        payload = build_transformation_graph_payload(
            parent_name=name,
            nodes=nodes,
            edges=edges,
            tox_predictions=tox_preds,
            physicochem_lookup=phys_lookup,
            cascade_summary=c_summary,
            risk_thresholds=risk_thresholds,
        )
        export_transformation_graph(payload, graphs_dir, stem=_safe_stem(name))

        g0_node = payload["nodes"][0]
        tps = [n for n in payload["nodes"] if n["generation"] > 0 and n.get("plc50_pred") is not None]
        peak_tp = max(tps, key=lambda x: float(x["plc50_pred"])) if tps else None
        risk_rank = {"LOW": 0, "MODERATE": 1, "HIGH": 2, "CRITICAL": 3, "UNDETERMINED": -1}
        escalated = bool(
            peak_tp is not None
            and g0_node.get("plc50_pred") is not None
            and float(peak_tp["plc50_pred"]) > float(g0_node["plc50_pred"])
            and risk_rank.get(str(peak_tp["risk_level"]), -1)
            > risk_rank.get(str(g0_node["risk_level"]), -1)
        )
        graph_stats_by_name[name] = {
            "n_nodes": len(payload["nodes"]),
            "n_edges": len(payload["edges"]),
            "g0_plc50": round(float(g0_node["plc50_pred"]), 4) if g0_node.get("plc50_pred") is not None else None,
            "g0_std": round(float(g0_node["uncertainty_std"]), 4) if g0_node.get("uncertainty_std") is not None else None,
            "g0_risk": g0_node.get("risk_level"),
            "peak_tp_plc50": round(float(peak_tp["plc50_pred"]), 4) if peak_tp else None,
            "peak_tp_risk": peak_tp.get("risk_level") if peak_tp else None,
            "risk_escalated": escalated,
            "ad_status": g0_details["applicability_domain"]["ad_status"] if g0_details else "UNDETERMINED",
            "max_tanimoto": g0_details["applicability_domain"]["max_tanimoto"] if g0_details else None,
            "pathway_counts": dict(Counter(e["pathway_type"] for e in payload["edges"])),
        }

        cohort_predictability.append(
            {
                "label": name,
                "name": name,
                "cohort": pilot.get("cohort", "pilot_ccd"),
                "n_nodes": len(payload["nodes"]),
                "n_edges": len(payload["edges"]),
                "has_transformation_products": len(payload["edges"]) > 0 and len(tps) > 0,
                "parent_ad_status": g0_details["applicability_domain"]["ad_status"] if g0_details else "INVALID_STRUCTURE",
                "parent_max_tanimoto": g0_details["applicability_domain"]["max_tanimoto"] if g0_details else 0.0,
                "parent_plc50_pred": round(float(g0_node["plc50_pred"]), 4) if g0_node.get("plc50_pred") is not None else None,
                "parent_uncertainty_std": round(float(g0_node["uncertainty_std"]), 4) if g0_node.get("uncertainty_std") is not None else None,
                "parent_individual_models": g0_details["individual_predictions"] if g0_details else {},
                "node_ad_breakdown": node_ad_counts,
            }
        )

    nn_report = {
        "pipeline_stage": "incremental_nn_training_and_predictability",
        "seed": int(args.seed),
        "epochs": int(args.epochs),
        "environment": _collect_environment_metadata(),
        "benchmark": after_bench,
        "training_histories": committee.training_histories,
        "held_out_test_predictions": committee.test_predictions,
        "cohort_ad_node_totals": ad_node_totals,
        "cohort_predictability": cohort_predictability,
    }
    baseline_nn_path.write_text(json.dumps(nn_report, indent=2, ensure_ascii=False), encoding="utf-8")

    batch_records: List[Dict[str, Any]] = []
    status_counts = Counter()
    for res in fetch_results:
        gstat = graph_stats_by_name.get(res.input_name)
        if not res.smiles_valid or gstat is None:
            route_status = "erro_consulta"
        elif gstat["n_edges"] > 0 and gstat["n_nodes"] > 1:
            route_status = "com_rotas"
        else:
            route_status = "apenas_precursor"

        ecotox_status = (
            "com_dados_ecotox" if res.ecotox_experimental_pLC50 is not None else "sem_dados_ecotox"
        )
        flags: List[str] = [route_status]
        if ecotox_status == "sem_dados_ecotox" and route_status != "erro_consulta":
            flags.append("sem_dados_ecotox")
        for f in flags:
            status_counts[f] += 1

        batch_records.append(
            {
                "name": res.input_name,
                "chemical_class": res.chemical_class,
                "priority_group": res.priority_group,
                "casrn": res.casrn,
                "dtxsid": res.dtxsid,
                "inchikey": res.inchikey,
                "pubchem_cid": res.pubchem_cid,
                "smiles_valid": res.smiles_valid,
                "route_status": route_status,
                "ecotox_status": ecotox_status,
                "status_flags": flags,
                "ecotox_source": res.ecotox_source,
                "ecotox_experimental_pLC50": res.ecotox_experimental_pLC50,
                "ecotox_n_records": res.ecotox_n_records,
                "n_nodes": gstat["n_nodes"] if gstat else 0,
                "n_edges": gstat["n_edges"] if gstat else 0,
                "g0_plc50_pred": gstat["g0_plc50"] if gstat else None,
                "g0_std": gstat["g0_std"] if gstat else None,
                "g0_risk": gstat["g0_risk"] if gstat else "UNDETERMINED",
                "peak_tp_plc50": gstat["peak_tp_plc50"] if gstat else None,
                "peak_tp_risk": gstat["peak_tp_risk"] if gstat else None,
                "risk_escalated": gstat["risk_escalated"] if gstat else False,
                "ad_status": gstat["ad_status"] if gstat else "INVALID_STRUCTURE",
                "max_tanimoto": gstat["max_tanimoto"] if gstat else None,
                "pathway_counts": gstat["pathway_counts"] if gstat else {},
                "cts_gentrans_routes": res.cts_gentrans_routes,
                "cts_gentrans_tp_count": res.cts_gentrans_tp_count,
                "source_status": res.source_status,
                "errors": res.errors,
            }
        )

    batch_report = {
        "cycle_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "target_file": args.target_csv.name,
        "allow_online": bool(args.allow_online),
        "total_targets": len(fetch_results),
        "status_summary": {
            "com_rotas": status_counts["com_rotas"],
            "apenas_precursor": status_counts["apenas_precursor"],
            "sem_dados_ecotox": sum(1 for r in batch_records if r["ecotox_status"] == "sem_dados_ecotox"),
            "com_dados_ecotox": sum(1 for r in batch_records if r["ecotox_status"] == "com_dados_ecotox"),
            "erro_consulta": status_counts["erro_consulta"],
        },
        "qsar_merge_audit": qsar_merge_audit,
        "cohort_merge_audit": cohort_merge_audit,
        "compounds": batch_records,
    }
    (reports_dir / "incremental_batch_report.json").write_text(
        json.dumps(batch_report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    evo_path = reports_dir / "model_evolution_log.json"
    existing_evo = (
        json.loads(evo_path.read_text(encoding="utf-8"))
        if evo_path.is_file()
        else {"schema_version": "1.0.0", "cycles": []}
    )
    cycle_entry = {
        "cycle_id": len(existing_evo.get("cycles", [])) + 1,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "seed": int(args.seed),
        "epochs": int(args.epochs),
        "target_batch_size": len(fetch_results),
        "qsar_merge_audit": qsar_merge_audit,
        "cohort_merge_audit": cohort_merge_audit,
        "before": before_snapshot,
        "after": after_snapshot,
        "delta": metric_deltas,
    }
    existing_evo.setdefault("cycles", []).append(cycle_entry)
    existing_evo["latest"] = cycle_entry
    evo_path.write_text(json.dumps(existing_evo, indent=2, ensure_ascii=False), encoding="utf-8")

    if not args.skip_visuals:
        import subprocess

        for script_name in (
            "scripts/export_figures.py",
            "scripts/export_nn_diagnostics.py",
            "scripts/build_interactive_html.py",
        ):
            subprocess.run([sys.executable, str(REPO_ROOT / script_name)], check=True)

    print(
        json.dumps(
            {
                "batch_status_summary": batch_report["status_summary"],
                "qsar_merge": qsar_merge_audit,
                "cohort_merge": cohort_merge_audit,
                "committee_before": before_snapshot.get("committee"),
                "committee_after": after_snapshot.get("committee"),
                "committee_delta": metric_deltas.get("committee"),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
