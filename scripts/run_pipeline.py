"""End-to-end offline pipeline: QSAR committee training + SMARTS cascades + transformation graphs.

Requires the scientific Python environment defined in `environment.yml` / `requirements.txt`
(RDKit, scikit-learn, PyTorch, PyTorch Geometric, NetworkX).
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from abcchem_ecotox.config import load_yaml_config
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


def _check_runtime_dependencies() -> List[str]:
    required = ["numpy", "pandas", "sklearn", "rdkit", "networkx"]
    optional_dl = ["torch", "torch_geometric"]
    missing = []
    for mod in required:
        try:
            __import__(mod)
        except ImportError:
            missing.append(mod)
    missing_dl = []
    for mod in optional_dl:
        try:
            __import__(mod)
        except ImportError:
            missing_dl.append(mod)
    if missing_dl:
        print(
            f"[INFO] Optional deep-learning packages not installed ({', '.join(missing_dl)}): "
            "GNN/DNN models will be skipped until installed.",
            file=sys.stderr,
        )
    return missing


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Train QSAR committee and generate annotated transformation graphs offline."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs" / "pipeline.yaml",
    )
    parser.add_argument(
        "--max-pilots",
        type=int,
        default=None,
        help="Optional cap on number of pilot compounds processed.",
    )
    args = parser.parse_args()

    missing_deps = _check_runtime_dependencies()
    if missing_deps:
        print(
            "[ERROR] Missing required scientific packages for QSAR training & RDKit cascades: "
            f"{', '.join(missing_deps)}.\n"
            "Create the project environment using `conda env create -f environment.yml` "
            "or `pip install -r requirements.txt` and re-run with that interpreter.",
            file=sys.stderr,
        )
        return 2

    cfg = load_yaml_config(args.config)
    qsar_csv = REPO_ROOT / "data" / "processed" / "daphnia_qsar_dataset.csv"
    pilots_json = REPO_ROOT / "data" / "processed" / "pilot_compounds.json"
    if not qsar_csv.is_file() or not pilots_json.is_file():
        print(
            "[ERROR] Processed datasets not found in `data/processed/`. "
            "Run `python scripts/run_offline_etl.py` first.",
            file=sys.stderr,
        )
        return 1

    smiles_list: List[str] = []
    y_plc50: List[float] = []
    with qsar_csv.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            smi = (row.get("smiles") or "").strip()
            val = (row.get("median_pLC50") or "").strip()
            if smi and val:
                smiles_list.append(smi)
                y_plc50.append(float(val))

    splits = cfg.get("qsar_modeling", {}).get("splits", {})
    committee = QSARCommittee(cfg)
    bench_report = committee.fit_and_benchmark(
        smiles_list=smiles_list,
        y_plc50=y_plc50,
        test_size=float(splits.get("test_size", 0.2)),
        val_size=float(splits.get("val_size", 0.1)),
    )

    reports_dir = REPO_ROOT / "outputs" / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "qsar_benchmark_report.json").write_text(
        json.dumps(bench_report, indent=2, ensure_ascii=False), encoding="utf-8"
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

    pilots: List[Dict[str, Any]] = json.loads(pilots_json.read_text(encoding="utf-8"))
    if args.max_pilots is not None:
        pilots = pilots[: args.max_pilots]

    graphs_dir = REPO_ROOT / "outputs" / "graphs"
    exported_summary: Dict[str, Any] = {}
    for pilot in pilots:
        name = pilot.get("name") or pilot.get("dtxsid") or "compound"
        smi = pilot.get("smiles")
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
        for node in nodes:
            pred = committee.predict_molecule(node.smiles, molecular_weight=node.mw)
            if pred is not None:
                tox_preds[node.inchikey] = pred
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
        exported_summary[name] = export_transformation_graph(
            payload, graphs_dir, stem=_safe_stem(name)
        )

    print(json.dumps({"benchmark": bench_report, "exported_graphs": exported_summary}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
