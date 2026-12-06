"""Visible neural network training (GNN + DNN), committee benchmarking, and AD-aware predictability."""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from abcchem_ecotox.config import load_yaml_config
from abcchem_ecotox.data_engineering.dsstox_loader import validate_smiles
from abcchem_ecotox.graph.risk import RiskThresholds, classify_acute_aquatic_risk
from abcchem_ecotox.models.bayesian.pathway_uncertainty import BayesianPathwayModel
from abcchem_ecotox.models.committee import QSARCommittee
from abcchem_ecotox.transformation.cascade_engine import CascadeConfig, run_deterministic_cascade
from abcchem_ecotox.transformation.rule_schema import load_configured_rules


def audit_environment() -> Dict[str, Any]:
    """Audit installed ML/chemistry libraries and compute device without fabricating availability."""
    packages: Dict[str, Optional[str]] = {}
    for pkg in ("torch", "torch_geometric", "rdkit", "sklearn", "lightgbm", "numpy", "pandas"):
        try:
            mod = importlib.import_module(pkg)
            packages[pkg] = str(getattr(mod, "__version__", "installed"))
        except ImportError:
            packages[pkg] = None

    device = "cpu"
    if packages.get("torch"):
        import torch

        if torch.cuda.is_available():
            device = "cuda"
    return {"packages": packages, "torch_device": device}


def predict_compound_and_cascade(
    committee: QSARCommittee,
    smiles: str,
    label: str,
    rules: List[Any],
    cascade_cfg: CascadeConfig,
    pathway_model: BayesianPathwayModel,
    risk_thresholds: RiskThresholds,
) -> Dict[str, Any]:
    """Run predictability & Applicability Domain assessment on a precursor and its transformation products."""
    is_valid, canon_smi, err = validate_smiles(smiles)
    if not is_valid or not canon_smi:
        return {
            "label": label,
            "input_smiles": smiles,
            "status": "invalid_smiles",
            "error": err,
        }

    nodes, edges, c_summary = run_deterministic_cascade(
        parent_smiles=canon_smi,
        parent_label=label,
        rules=rules,
        config=cascade_cfg,
        bayesian_pathway_model=pathway_model,
    )

    node_assessments: List[Dict[str, Any]] = []
    ad_counts: Counter = Counter()
    for node in nodes:
        details = committee.predict_with_details(node.smiles, molecular_weight=node.mw)
        comm_pred = details.get("committee") if details else None
        ad_info = details.get("applicability_domain") if details else {}
        indiv = details.get("individual_predictions") if details else {}
        ad_status = str(ad_info.get("ad_status") or "UNDETERMINED")
        ad_counts[ad_status] += 1

        lc50_mg = comm_pred.lc50_pred_mg_L if comm_pred else None
        risk_lvl = classify_acute_aquatic_risk(lc50_mg, risk_thresholds)
        node_assessments.append(
            {
                "id": node.node_id,
                "label": node.label,
                "generation": node.generation,
                "smiles": node.smiles,
                "inchikey": node.inchikey,
                "mw": round(float(node.mw), 2) if node.mw is not None else None,
                "pathway_prob": round(float(node.pathway_prob), 4),
                "plc50_pred": round(float(comm_pred.plc50_pred), 4) if comm_pred else None,
                "uncertainty_std": round(float(comm_pred.uncertainty_std), 4) if comm_pred else None,
                "ci_low": round(float(comm_pred.ci_low), 4) if comm_pred else None,
                "ci_high": round(float(comm_pred.ci_high), 4) if comm_pred else None,
                "lc50_pred_mg_L": round(float(lc50_mg), 4) if lc50_mg is not None else None,
                "risk_level": risk_lvl,
                "ad_status": ad_status,
                "max_tanimoto": ad_info.get("max_tanimoto"),
                "ad_notes": ad_info.get("notes"),
                "individual_models": indiv,
            }
        )

    has_tps = len(edges) > 0 and len(nodes) > 1
    parent_eval = node_assessments[0]
    tps_eval = [n for n in node_assessments if n["generation"] > 0 and n["plc50_pred"] is not None]
    peak_tp = max(tps_eval, key=lambda n: float(n["plc50_pred"])) if tps_eval else None
    delta_plc50 = (
        round(float(peak_tp["plc50_pred"]) - float(parent_eval["plc50_pred"]), 4)
        if (peak_tp is not None and parent_eval["plc50_pred"] is not None)
        else None
    )

    warnings_list: List[str] = []
    if not has_tps:
        warnings_list.append(
            "No transformation products generated under active SMARTS/SMIRKS rules (precursor only: 1 node / 0 edges)."
        )
    if parent_eval["ad_status"] == "OUT_OF_DOMAIN":
        warnings_list.append(
            f"Precursor is OUT_OF_DOMAIN (max Tanimoto = {parent_eval['max_tanimoto']}); interpret uncertainty cautiously."
        )
    ood_tps = [n["id"] for n in tps_eval if n["ad_status"] == "OUT_OF_DOMAIN"]
    if ood_tps:
        warnings_list.append(
            f"{len(ood_tps)} transformation product(s) fall OUT_OF_DOMAIN ({', '.join(ood_tps[:5])})."
        )

    return {
        "label": label,
        "status": "ok",
        "has_transformation_products": has_tps,
        "n_nodes": len(nodes),
        "n_edges": len(edges),
        "parent_plc50": parent_eval["plc50_pred"],
        "parent_std": parent_eval["uncertainty_std"],
        "parent_risk": parent_eval["risk_level"],
        "parent_ad_status": parent_eval["ad_status"],
        "parent_max_tanimoto": parent_eval["max_tanimoto"],
        "peak_tp_plc50": peak_tp["plc50_pred"] if peak_tp else None,
        "peak_tp_risk": peak_tp["risk_level"] if peak_tp else None,
        "delta_plc50": delta_plc50,
        "ad_counts_across_nodes": dict(ad_counts),
        "warnings": warnings_list,
        "cascade_summary": c_summary,
        "nodes": node_assessments,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Train GNN/DNN + QSAR committee with visible logs and AD-aware predictability."
    )
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "pipeline.yaml")
    parser.add_argument("--epochs", type=int, default=None, help="Optional epoch override for DNN and GNN.")
    parser.add_argument("--log-every", type=int, default=10, help="Print training progress every N epochs.")
    parser.add_argument(
        "--predict-smiles",
        action="append",
        default=[],
        help="Optional query SMILES to evaluate with cascade + Applicability Domain.",
    )
    parser.add_argument(
        "--skip-cohort",
        action="store_true",
        help="Skip full 27-compound cohort cascade predictability sweep.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "outputs" / "reports" / "nn_training_predictability_report.json",
    )
    args = parser.parse_args()

    env_audit = audit_environment()
    print("=== Environment & Device Audit ===")
    for pkg, ver in env_audit["packages"].items():
        print(f"  {pkg:18s}: {ver or 'NOT INSTALLED'}")
    print(f"  torch_device      : {env_audit['torch_device']}")

    qsar_csv = REPO_ROOT / "data" / "processed" / "daphnia_qsar_dataset.csv"
    if not qsar_csv.is_file():
        print(
            "[ERROR] Real QSAR dataset not found at data/processed/daphnia_qsar_dataset.csv. "
            "Run `python scripts/run_offline_etl.py --include-ec50` first.",
            file=sys.stderr,
        )
        return 1

    cfg = load_yaml_config(args.config)
    if args.epochs is not None:
        cfg.setdefault("qsar_modeling", {}).setdefault("models", {}).setdefault("dnn", {})["epochs"] = int(args.epochs)
        cfg.setdefault("qsar_modeling", {}).setdefault("models", {}).setdefault("gnn", {})["epochs"] = int(args.epochs)

    smiles_list: List[str] = []
    y_plc50: List[float] = []
    skipped_invalid_csv = 0
    with qsar_csv.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            smi = (row.get("smiles") or "").strip()
            val = (row.get("median_pLC50") or "").strip()
            if not smi or not val:
                skipped_invalid_csv += 1
                continue
            ok_smi, canon_smi, _ = validate_smiles(smi)
            if not ok_smi or not canon_smi:
                skipped_invalid_csv += 1
                continue
            smiles_list.append(canon_smi)
            y_plc50.append(float(val))

    print(
        f"\n=== Real Daphnia magna 48 h Dataset ===\n"
        f"  valid_compounds={len(smiles_list)} | skipped_invalid_smiles={skipped_invalid_csv}"
    )

    splits = cfg.get("qsar_modeling", {}).get("splits", {})
    committee = QSARCommittee(cfg)
    print("\n=== Starting Visible Training (RF, GBM, DNN, GNN, Bayesian Ridge & Calibrated Committee) ===")
    bench_report = committee.fit_and_benchmark(
        smiles_list=smiles_list,
        y_plc50=y_plc50,
        test_size=float(splits.get("test_size", 0.2)),
        val_size=float(splits.get("val_size", 0.1)),
        verbose=True,
        log_every=args.log_every,
    )

    print("\n=== Held-Out Test Performance & Bayesian Calibration ===")
    for mname, mdata in bench_report.get("individual_models", {}).items():
        if mdata.get("status") != "trained":
            print(f"  {mname:22s}: {mdata.get('status')}")
            continue
        tm = mdata["test_metrics"]
        uq = mdata["test_uq_metrics"]
        extra = f" (best_epoch={mdata['best_epoch']})" if "best_epoch" in mdata else ""
        print(
            f"  {mname:22s}: RMSE={tm['rmse']:.3f} | MAE={tm['mae']:.3f} | R2={tm['r2']:.3f} | "
            f"PICP={uq['picp']:.3f} | MPIW={uq['mpiw']:.3f}{extra}"
        )
    comm = bench_report["committee"]
    ctm, cuq = comm["test_metrics"], comm["test_uq_metrics"]
    print(
        f"  {'calibrated_committee':22s}: RMSE={ctm['rmse']:.3f} | MAE={ctm['mae']:.3f} | R2={ctm['r2']:.3f} | "
        f"PICP={cuq['picp']:.3f} | MPIW={cuq['mpiw']:.3f} (scale={comm['calibration_scale']:.3f})"
    )

    print("\n=== Held-Out Predictability by Applicability Domain (AD) ===")
    for ad_lvl, stats in comm.get("test_metrics_by_ad", {}).items():
        rm = stats["regression"]
        um = stats["uq"]
        print(
            f"  {ad_lvl:15s} (n={stats['count']:3d}): RMSE={rm['rmse']:.3f} | MAE={rm['mae']:.3f} | "
            f"R2={rm['r2']:.3f} | PICP={um['picp']:.3f} | MPIW={um['mpiw']:.3f}"
        )

    tc_cfg = cfg.get("transformation_cascade", {})
    rules, rules_audit = load_configured_rules(REPO_ROOT, tc_cfg.get("pathways", {}))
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
        seed=int(cfg.get("project", {}).get("random_seed", 42)),
    )
    risk_cfg = cfg.get("outputs_and_ui", {}).get("risk_classification", {})
    th_cfg = risk_cfg.get("thresholds_mg_L", {})
    risk_thresholds = RiskThresholds(
        critical_max_mg_L=float(th_cfg.get("critical_max", 1.0)),
        high_max_mg_L=float(th_cfg.get("high_max", 10.0)),
        moderate_max_mg_L=float(th_cfg.get("moderate_max", 100.0)),
        standard_name=str(risk_cfg.get("standard", "GHS_EPA_Acute_Aquatic_Toxicity_mg_L")),
    )

    cohort_predictions: List[Dict[str, Any]] = []
    cohort_ad_totals: Counter = Counter()
    pilots_path = REPO_ROOT / "data" / "processed" / "pilot_compounds.json"
    if not args.skip_cohort and pilots_path.is_file():
        pilots = json.loads(pilots_path.read_text(encoding="utf-8"))
        print(f"\n=== Cohort Predictability & Applicability Domain ({len(pilots)} Compounds) ===")
        for p in pilots:
            name = str(p.get("name") or p.get("dtxsid") or "compound")
            smi = str(p.get("smiles") or "").strip()
            if not smi:
                continue
            res = predict_compound_and_cascade(
                committee=committee,
                smiles=smi,
                label=name,
                rules=rules,
                cascade_cfg=cascade_cfg,
                pathway_model=pathway_model,
                risk_thresholds=risk_thresholds,
            )
            res["cohort"] = p.get("cohort", "pilot_ccd")
            cohort_predictions.append(res)
            for k, v in res.get("ad_counts_across_nodes", {}).items():
                cohort_ad_totals[k] += v
            tp_note = (
                f"peakTP={res['peak_tp_plc50']:.2f}({res['peak_tp_risk']}) d={res['delta_plc50']:+.2f}"
                if res["has_transformation_products"] and res["peak_tp_plc50"] is not None
                else "NO_TP (precursor only)"
            )
            print(
                f"  {name:32s} | G0={res['parent_plc50']:.2f}±{res['parent_std']:.2f} "
                f"[{res['parent_ad_status']:13s} T={res['parent_max_tanimoto']:.2f}] | {tp_note}"
            )

    custom_queries: List[Dict[str, Any]] = []
    for idx, q_smi in enumerate(args.predict_smiles, start=1):
        q_res = predict_compound_and_cascade(
            committee=committee,
            smiles=q_smi,
            label=f"Query_{idx}",
            rules=rules,
            cascade_cfg=cascade_cfg,
            pathway_model=pathway_model,
            risk_thresholds=risk_thresholds,
        )
        custom_queries.append(q_res)
        print(f"\n=== Query {idx}: {q_smi} ===")
        print(json.dumps({k: v for k, v in q_res.items() if k != "nodes"}, indent=2, ensure_ascii=False))

    payload = {
        "environment": env_audit,
        "seed": int(cfg.get("project", {}).get("random_seed", 42)),
        "dataset_audit": {
            "source_file": qsar_csv.name,
            "valid_compounds": len(smiles_list),
            "skipped_invalid_smiles": skipped_invalid_csv,
        },
        "rules_loaded_summary": {
            k: v.get("rule_count", 0) for k, v in rules_audit.items() if isinstance(v, dict)
        },
        "benchmark": bench_report,
        "training_histories": committee.training_histories,
        "held_out_test_predictions": committee.test_predictions,
        "cohort_ad_node_totals": dict(cohort_ad_totals),
        "cohort_predictability": [
            {k: v for k, v in item.items() if k != "nodes"} for item in cohort_predictions
        ],
        "custom_queries": custom_queries,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    resolved_out = args.output.resolve()
    display_out = (
        resolved_out.relative_to(REPO_ROOT.resolve())
        if resolved_out.is_relative_to(REPO_ROOT.resolve())
        else args.output
    )
    print(f"\nSaved structured report to {display_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
