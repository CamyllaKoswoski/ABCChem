"""Build a self-contained interactive HTML dashboard (`docs/interactive_dashboard.html`) from real pipeline outputs."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
GRAPHS_DIR = REPO_ROOT / "outputs" / "graphs"
REPORTS_DIR = REPO_ROOT / "outputs" / "reports"
PILOTS_PATH = REPO_ROOT / "data" / "processed" / "pilot_compounds.json"
DEFAULT_OUTPUT = REPO_ROOT / "docs" / "interactive_dashboard.html"

RISK_RANK = {"LOW": 0, "MODERATE": 1, "HIGH": 2, "CRITICAL": 3, "UNDETERMINED": -1}


def _load_json_if_exists(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _extract_2d_structure(smiles: str) -> Optional[Dict[str, Any]]:
    try:
        from rdkit import Chem
        from rdkit.Chem import AllChem

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        AllChem.Compute2DCoords(mol)
        conf = mol.GetConformer()
        xs: List[float] = []
        ys: List[float] = []
        atoms: List[List[Any]] = []
        for idx in range(mol.GetNumAtoms()):
            pos = conf.GetAtomPosition(idx)
            x, y = float(pos.x), float(pos.y)
            xs.append(x)
            ys.append(y)
            atom = mol.GetAtomWithIdx(idx)
            sym = atom.GetSymbol()
            chg = atom.GetFormalCharge()
            atoms.append([round(x, 3), round(y, 3), sym, int(chg), int(atom.GetTotalNumHs())])
        bonds: List[List[Any]] = []
        for bond in mol.GetBonds():
            bt = bond.GetBondTypeAsDouble()
            bcode = 4 if bond.GetIsAromatic() else (2 if bt == 2.0 else (3 if bt == 3.0 else 1))
            bonds.append([int(bond.GetBeginAtomIdx()), int(bond.GetEndAtomIdx()), bcode])
        if not xs:
            return None
        return {
            "atoms": atoms,
            "bonds": bonds,
            "bbox": [round(min(xs), 3), round(min(ys), 3), round(max(xs), 3), round(max(ys), 3)],
        }
    except Exception:
        return None


def _round_opt(val: Any, digits: int = 4) -> Optional[float]:
    if val is None:
        return None
    try:
        num = float(val)
        if math.isnan(num) or math.isinf(num):
            return None
        return round(num, digits)
    except (TypeError, ValueError):
        return None


def collect_dashboard_payload(
    graphs_dir: Path = GRAPHS_DIR,
    reports_dir: Path = REPORTS_DIR,
    pilots_path: Path = PILOTS_PATH,
) -> Dict[str, Any]:
    """Assemble all real metrics, reports, applicability domain data, 2D structures, and unified transformation graphs."""
    bench_report = _load_json_if_exists(reports_dir / "qsar_benchmark_report.json")
    data_audit = _load_json_if_exists(reports_dir / "data_audit_report.json")
    rules_audit = _load_json_if_exists(reports_dir / "loaded_rules_audit.json")
    cts_report = _load_json_if_exists(reports_dir / "cts_photolysis_extraction_report.json")
    nn_report = _load_json_if_exists(reports_dir / "nn_training_predictability_report.json")
    evo_log = _load_json_if_exists(reports_dir / "model_evolution_log.json")

    cts_rule_prod: Dict[str, float] = {}
    for detail in cts_report.get("details", []) + cts_report.get("hydrolysis_details", []):
        rid = detail.get("rule_id")
        pct = detail.get("cts_mean_production_pct")
        if rid and pct is not None:
            cts_rule_prod[str(rid)] = round(float(pct), 2)

    pilot_meta_by_name: Dict[str, Dict[str, Any]] = {}
    if pilots_path.is_file():
        for rec in json.loads(pilots_path.read_text(encoding="utf-8")):
            if isinstance(rec, dict) and rec.get("name"):
                pilot_meta_by_name[str(rec["name"])] = rec

    ad_by_name: Dict[str, Dict[str, Any]] = {}
    for rec in nn_report.get("cohort_predictability", []):
        key = rec.get("label") or rec.get("name")
        if key:
            ad_by_name[str(key)] = rec

    structures: Dict[str, Dict[str, Any]] = {}
    compounds: List[Dict[str, Any]] = []

    for gpath in sorted(graphs_dir.glob("*.json")):
        raw = json.loads(gpath.read_text(encoding="utf-8"))
        name = str(raw.get("parent_name") or gpath.stem)
        pmeta = pilot_meta_by_name.get(name, {})
        ad_meta = ad_by_name.get(name, {})

        raw_nodes = raw.get("nodes") or []
        raw_edges = raw.get("edges") or []
        nodes: List[Dict[str, Any]] = []
        for n in raw_nodes:
            ik = str(n.get("inchikey") or "")
            smi = str(n.get("smiles") or "")
            if ik and smi and ik not in structures:
                st2d = _extract_2d_structure(smi)
                if st2d is not None:
                    structures[ik] = st2d
            lc50_val = _round_opt(n.get("lc50_pred"), 4)
            log10_lc50 = (
                round(math.log10(lc50_val), 4)
                if lc50_val is not None and lc50_val > 0
                else None
            )
            nodes.append(
                {
                    "id": str(n.get("id")),
                    "label": str(n.get("label")),
                    "smiles": smi,
                    "inchikey": ik,
                    "generation": int(n.get("generation", 0)),
                    "mw": _round_opt(n.get("mw"), 2),
                    "logp": _round_opt(n.get("logp"), 3),
                    "tpsa": _round_opt(n.get("tpsa"), 2),
                    "pka": _round_opt(n.get("pka"), 3),
                    "ws": _round_opt(n.get("ws"), 6),
                    "cts_ws_mg_L": _round_opt(n.get("cts_ws_mg_L"), 3),
                    "cts_logkow_klop": _round_opt(n.get("cts_logkow_klop"), 3),
                    "lc50_pred": lc50_val,
                    "log10_lc50": log10_lc50,
                    "plc50_pred": _round_opt(n.get("plc50_pred"), 4),
                    "ci_low": _round_opt(n.get("ci_low"), 4),
                    "ci_high": _round_opt(n.get("ci_high"), 4),
                    "uncertainty_std": _round_opt(n.get("uncertainty_std"), 4),
                    "lc50_ci_low_mg_L": _round_opt(n.get("lc50_ci_low_mg_L"), 4),
                    "lc50_ci_high_mg_L": _round_opt(n.get("lc50_ci_high_mg_L"), 4),
                    "pathway_prob": _round_opt(n.get("pathway_prob"), 4),
                    "pathway_prob_ci_low": _round_opt(n.get("pathway_prob_ci_low"), 4),
                    "pathway_prob_ci_high": _round_opt(n.get("pathway_prob_ci_high"), 4),
                    "risk_level": str(n.get("risk_level") or "UNDETERMINED"),
                }
            )

        edges: List[Dict[str, Any]] = []
        for e in raw_edges:
            rid = str(e.get("rule_id") or "")
            edges.append(
                {
                    "source": str(e.get("source")),
                    "target": str(e.get("target")),
                    "rule_id": rid,
                    "rule_name": str(e.get("rule_name") or rid),
                    "pathway_type": str(e.get("pathway_type") or "unknown"),
                    "step_prob_mean": _round_opt(e.get("step_prob_mean"), 4),
                    "step_prob_ci_low": _round_opt(e.get("step_prob_ci_low"), 4),
                    "step_prob_ci_high": _round_opt(e.get("step_prob_ci_high"), 4),
                    "generation": int(e.get("generation", 1)),
                    "cts_production_pct": cts_rule_prod.get(rid),
                }
            )

        g0 = nodes[0] if nodes else {}
        tps = [n for n in nodes if n["generation"] > 0 and n["plc50_pred"] is not None]
        if tps:
            peak_tp = max(tps, key=lambda x: float(x["plc50_pred"]))
            peak_plc50 = float(peak_tp["plc50_pred"])
            peak_risk = str(peak_tp["risk_level"])
            delta_plc50 = (
                round(peak_plc50 - float(g0["plc50_pred"]), 4)
                if g0.get("plc50_pred") is not None
                else None
            )
            escalated = bool(
                delta_plc50 is not None
                and delta_plc50 > 0
                and RISK_RANK.get(peak_risk, -1) > RISK_RANK.get(str(g0.get("risk_level")), -1)
            )
        else:
            peak_plc50 = None
            peak_risk = None
            delta_plc50 = None
            escalated = False

        pw_counts = dict(Counter(e["pathway_type"] for e in edges))
        max_gen = max((n["generation"] for n in nodes), default=0)

        compounds.append(
            {
                "id": gpath.stem,
                "name": name,
                "casrn": pmeta.get("casrn"),
                "dtxsid": pmeta.get("dtxsid"),
                "inchikey": g0.get("inchikey"),
                "smiles": g0.get("smiles"),
                "echa_ec_numbers": pmeta.get("echa_ec_numbers") or [],
                "ecotox_experimental_pLC50": _round_opt(pmeta.get("ecotox_experimental_pLC50"), 4),
                "ecotox_n_records": int(pmeta.get("ecotox_n_records") or 0),
                "test_daphnia_48h_pLC50": _round_opt(pmeta.get("test_daphnia_48h_pLC50"), 4),
                "ad_status": str(ad_meta.get("parent_ad_status") or "UNDETERMINED"),
                "max_tanimoto": _round_opt(ad_meta.get("parent_max_tanimoto"), 4),
                "n_nodes": len(nodes),
                "n_edges": len(edges),
                "max_generation": max_gen,
                "has_tps": len(edges) > 0 and len(tps) > 0,
                "g0_plc50": g0.get("plc50_pred"),
                "g0_lc50": g0.get("lc50_pred"),
                "g0_std": g0.get("uncertainty_std"),
                "g0_risk": g0.get("risk_level"),
                "peak_tp_plc50": peak_plc50,
                "peak_tp_risk": peak_risk,
                "delta_plc50": delta_plc50,
                "risk_escalated": escalated,
                "risk_counts": dict(Counter(n["risk_level"] for n in nodes)),
                "pathway_counts": pw_counts,
                "active_pathways": sorted(pw_counts.keys()),
                "risk_standard": raw.get("risk_classification_standard"),
                "risk_thresholds": raw.get("risk_thresholds_mg_L"),
                "nodes": nodes,
                "edges": edges,
            }
        )

    compounds.sort(key=lambda c: c["name"].lower())

    ecotox_merged = data_audit.get("sources", {}).get("ecotox_merged", {})
    cts_parents_audit = data_audit.get("sources", {}).get("us_epa_cts_gentrans_parents", {})
    ds_counts = bench_report.get("dataset_counts", {})
    qsar_trained_rows = int(
        ds_counts.get("input_rows")
        or data_audit.get("summary", {}).get("aggregated_qsar_compounds", 0)
    )
    summary_stats = {
        "qsar_compounds": qsar_trained_rows,
        "train_size": int(ds_counts.get("train_size", 0)),
        "val_size": int(ds_counts.get("val_size", 0)),
        "test_size": int(ds_counts.get("test_size", 0)),
        "inchikey_overlap": int(ds_counts.get("train_test_inchikey_overlap", 0))
        + int(ds_counts.get("train_val_inchikey_overlap", 0))
        + int(ds_counts.get("val_test_inchikey_overlap", 0)),
        "ecotox_unique_rows": int(ecotox_merged.get("merged_unique_rows", 0)),
        "ecotox_csv_rows": int(ecotox_merged.get("csv_kept_rows", 0)),
        "ecotox_xlsx_rows": int(ecotox_merged.get("xlsx_kept_rows", 0)),
        "ecotox_duplicates_removed": int(ecotox_merged.get("duplicates_removed", 0)),
        "total_compounds": len(compounds),
        "transforming_compounds": sum(1 for c in compounds if c["has_tps"]),
        "zero_tp_count": sum(1 for c in compounds if not c["has_tps"]),
        "zero_tp_compounds": [c["name"] for c in compounds if not c["has_tps"]],
        "total_nodes": sum(c["n_nodes"] for c in compounds),
        "total_edges": sum(c["n_edges"] for c in compounds),
        "total_escalations": sum(1 for c in compounds if c["risk_escalated"]),
        "cts_gentrans_files_scanned": int(cts_parents_audit.get("files_scanned", 0)),
        "cts_photolysis_rules": int(cts_report.get("validated_photolysis_rules", 0)),
        "cts_hydrolysis_rules": int(cts_report.get("validated_cts_hydrolysis_rules", 0)),
        "total_active_rules": sum(
            int(v.get("rule_count", 0))
            for v in rules_audit.values()
            if isinstance(v, dict)
        ),
        "ad_node_totals": nn_report.get("cohort_ad_node_totals", {}),
    }

    latest_evo = evo_log.get("latest") if isinstance(evo_log, dict) else None
    clean_evo = None
    if isinstance(latest_evo, dict):
        clean_evo = {
            "cycle_id": latest_evo.get("cycle_id"),
            "seed": latest_evo.get("seed"),
            "epochs": latest_evo.get("epochs"),
            "before": latest_evo.get("before"),
            "after": latest_evo.get("after"),
            "delta": latest_evo.get("delta"),
            "validated_compounds": (latest_evo.get("qsar_merge_audit") or {}).get(
                "validated_qsar_compounds_for_training", qsar_trained_rows
            ),
        }

    return {
        "project_title": "ABCChem 2026 — Inferência de Risco em Sistemas Químicos Dinâmicos",
        "summary": summary_stats,
        "benchmark": bench_report,
        "rules_audit": rules_audit,
        "evolution": clean_evo,
        "data_audit_sources": {
            "dsstox": data_audit.get("sources", {}).get("dsstox", {}),
            "ecotox": data_audit.get("sources", {}).get("ecotox", {}),
            "ecotox_aquatic_xlsx": data_audit.get("sources", {}).get("ecotox_aquatic_xlsx", {}),
            "ecotox_merged": ecotox_merged,
            "echa": data_audit.get("sources", {}).get("echa", {}),
            "us_epa_cts_gentrans_parents": {
                "files_scanned": cts_parents_audit.get("files_scanned", 0),
                "unique_parent_compounds": cts_parents_audit.get("unique_parent_compounds", 0),
            },
        },
        "compounds": compounds,
        "structures": structures,
    }


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="pt-BR">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>ABCChem 2026 — Painel Interativo de Transformação Ambiental e Ecotoxicidade (Daphnia magna 48 h)</title>
<style>
  :root {
    --bg: #f8fafc;
    --surface: #ffffff;
    --surface-2: #f1f5f9;
    --border: #e2e8f0;
    --text: #0f172a;
    --text-muted: #475569;
    --text-soft: #64748b;
    --primary: #2563eb;
    --primary-dark: #1d4ed8;
    --teal: #0d9488;
    --purple: #7c3aed;
    --crit: #dc2626;
    --crit-bg: #fee2e2;
    --high: #ea580c;
    --high-bg: #ffedd5;
    --mod: #b45309;
    --mod-bg: #fef3c7;
    --low: #15803d;
    --low-bg: #dcfce7;
    --radius: 12px;
    --shadow: 0 1px 3px rgba(15, 23, 42, 0.06), 0 1px 2px rgba(15, 23, 42, 0.04);
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.5;
  }
  header {
    background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 60%, #1d4ed8 100%);
    color: #ffffff;
    padding: 20px 28px;
    border-bottom: 3px solid #38bdf8;
  }
  .header-inner {
    max-width: 1480px;
    margin: 0 auto;
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 14px;
  }
  header h1 {
    margin: 0;
    font-size: 1.42rem;
    letter-spacing: -0.01em;
  }
  header p {
    margin: 4px 0 0 0;
    font-size: 0.9rem;
    color: #dbeafe;
  }
  .header-badges {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
  }
  .hbadge {
    background: rgba(255, 255, 255, 0.14);
    border: 1px solid rgba(255, 255, 255, 0.28);
    color: #f8fafc;
    padding: 5px 12px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
  }
  nav.tabs {
    background: var(--surface);
    border-bottom: 1px solid var(--border);
    position: sticky;
    top: 0;
    z-index: 30;
  }
  .tabs-inner {
    max-width: 1480px;
    margin: 0 auto;
    display: flex;
    flex-wrap: wrap;
    gap: 4px;
    padding: 0 24px;
  }
  .tab-btn {
    border: none;
    background: transparent;
    padding: 14px 16px;
    font-size: 0.9rem;
    font-weight: 600;
    color: var(--text-muted);
    cursor: pointer;
    border-bottom: 3px solid transparent;
    transition: all 0.15s ease;
  }
  .tab-btn:hover { color: var(--primary); }
  .tab-btn.active {
    color: var(--primary);
    border-bottom-color: var(--primary);
  }
  main {
    max-width: 1480px;
    margin: 0 auto;
    padding: 22px 24px 48px 24px;
  }
  .tab-panel { display: none; }
  .tab-panel.active { display: block; }
  .kpi-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
    gap: 14px;
    margin-bottom: 20px;
  }
  .kpi-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 16px 18px;
    box-shadow: var(--shadow);
  }
  .kpi-label {
    font-size: 0.76rem;
    font-weight: 700;
    color: var(--text-soft);
    text-transform: uppercase;
    letter-spacing: 0.03em;
  }
  .kpi-val {
    font-size: 1.6rem;
    font-weight: 800;
    color: var(--text);
    margin: 4px 0 2px 0;
  }
  .kpi-sub {
    font-size: 0.8rem;
    color: var(--text-muted);
  }
  .grid-2 {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(460px, 1fr));
    gap: 18px;
    margin-bottom: 18px;
  }
  .card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 18px 20px;
    box-shadow: var(--shadow);
    margin-bottom: 18px;
  }
  .card h2 {
    margin: 0 0 4px 0;
    font-size: 1.06rem;
    color: var(--text);
  }
  .card-sub {
    margin: 0 0 14px 0;
    font-size: 0.84rem;
    color: var(--text-soft);
  }
  .explorer-layout {
    display: grid;
    grid-template-columns: 330px 1fr;
    gap: 18px;
    align-items: start;
  }
  .stage3d-layout {
    display: grid;
    grid-template-columns: 1fr 350px;
    gap: 18px;
    align-items: start;
  }
  @media (max-width: 1120px) {
    .explorer-layout, .stage3d-layout, .graph-workspace { grid-template-columns: 1fr; }
    .grid-2 { grid-template-columns: 1fr; }
  }
  .sidebar {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 14px;
    box-shadow: var(--shadow);
  }
  .filter-group { margin-bottom: 12px; }
  .filter-group label {
    display: block;
    font-size: 0.74rem;
    font-weight: 700;
    color: var(--text-muted);
    margin-bottom: 5px;
    text-transform: uppercase;
    letter-spacing: 0.03em;
  }
  .controls-bar {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(185px, 1fr));
    gap: 12px;
    margin-bottom: 14px;
    align-items: end;
  }
  .btn-group {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
  }
  .pill-btn {
    border: 1px solid var(--border);
    background: var(--surface-2);
    color: var(--text-muted);
    padding: 6px 11px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    cursor: pointer;
    transition: all 0.12s;
  }
  .pill-btn:hover { border-color: var(--primary); color: var(--primary); }
  .pill-btn.active {
    background: var(--primary);
    border-color: var(--primary);
    color: #ffffff;
  }
  .action-btn {
    width: 100%;
    border: none;
    background: var(--primary);
    color: #ffffff;
    padding: 9px 12px;
    border-radius: 8px;
    font-size: 0.83rem;
    font-weight: 700;
    cursor: pointer;
    margin-top: 10px;
    transition: background 0.15s;
  }
  .action-btn:hover { background: var(--primary-dark); }
  input[type="text"], select {
    width: 100%;
    padding: 8px 10px;
    border: 1px solid var(--border);
    border-radius: 8px;
    font-size: 0.85rem;
    background: #ffffff;
    color: var(--text);
  }
  .compound-list {
    max-height: 560px;
    overflow-y: auto;
    border-top: 1px solid var(--border);
    margin-top: 10px;
    padding-top: 8px;
    display: flex;
    flex-direction: column;
    gap: 6px;
  }
  .compound-item {
    border: 1px solid var(--border);
    border-radius: 9px;
    padding: 9px 11px;
    cursor: pointer;
    background: #ffffff;
    transition: all 0.12s;
  }
  .compound-item:hover {
    border-color: #93c5fd;
    background: #f8fafc;
  }
  .compound-item.active {
    border-color: var(--primary);
    background: #eff6ff;
    box-shadow: inset 3px 0 0 var(--primary);
  }
  .ci-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 6px;
    font-weight: 700;
    font-size: 0.85rem;
  }
  .ci-meta {
    font-size: 0.74rem;
    color: var(--text-soft);
    margin-top: 3px;
    display: flex;
    justify-content: space-between;
    gap: 6px;
    flex-wrap: wrap;
  }
  .risk-badge {
    display: inline-block;
    padding: 2px 8px;
    border-radius: 6px;
    font-size: 0.71rem;
    font-weight: 700;
    letter-spacing: 0.02em;
  }
  .risk-CRITICAL { background: var(--crit-bg); color: var(--crit); border: 1px solid #fecaca; }
  .risk-HIGH { background: var(--high-bg); color: var(--high); border: 1px solid #fed7aa; }
  .risk-MODERATE { background: var(--mod-bg); color: var(--mod); border: 1px solid #fde68a; }
  .risk-LOW { background: var(--low-bg); color: var(--low); border: 1px solid #bbf7d0; }
  .risk-UNDETERMINED { background: var(--surface-2); color: var(--text-soft); border: 1px solid var(--border); }
  .ad-badge {
    display: inline-block;
    padding: 2px 8px;
    border-radius: 6px;
    font-size: 0.71rem;
    font-weight: 700;
  }
  .ad-IN_DOMAIN { background: #ccfbf1; color: #0f766e; border: 1px solid #99f6e4; }
  .ad-BORDERLINE { background: #fef3c7; color: #b45309; border: 1px solid #fde68a; }
  .ad-OUT_OF_DOMAIN { background: #fee2e2; color: #b91c1c; border: 1px solid #fecaca; }
  .ad-UNDETERMINED { background: var(--surface-2); color: var(--text-soft); border: 1px solid var(--border); }
  .tag-notp {
    background: #f1f5f9;
    color: #475569;
    border: 1px solid #cbd5e1;
    font-size: 0.67rem;
    font-weight: 700;
    padding: 1px 6px;
    border-radius: 4px;
  }
  .tag-esc {
    background: #fee2e2;
    color: #b91c1c;
    border: 1px solid #fecaca;
    font-size: 0.67rem;
    font-weight: 700;
    padding: 1px 6px;
    border-radius: 4px;
  }
  .alert-notp {
    background: #fffbeb;
    border: 1px solid #fcd34d;
    border-left: 5px solid #d97706;
    color: #78350f;
    padding: 12px 16px;
    border-radius: 9px;
    margin-bottom: 14px;
    font-size: 0.87rem;
  }
  .alert-esc {
    background: #fef2f2;
    border: 1px solid #fecaca;
    border-left: 5px solid #dc2626;
    color: #991b1b;
    padding: 12px 16px;
    border-radius: 9px;
    margin-bottom: 14px;
    font-size: 0.87rem;
  }
  .graph-workspace {
    display: grid;
    grid-template-columns: 1fr 330px;
    gap: 14px;
    align-items: start;
  }
  .svg-stage-wrap, .canvas3d-wrap {
    border: 1px solid var(--border);
    border-radius: 10px;
    background: #fcfdff;
    position: relative;
    overflow: hidden;
  }
  .canvas3d-wrap {
    background: radial-gradient(circle at 50% 35%, #1e293b 0%, #0f172a 100%);
    border-color: #1e293b;
  }
  .stage-toolbar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 9px 13px;
    background: var(--surface-2);
    border-bottom: 1px solid var(--border);
    font-size: 0.78rem;
    flex-wrap: wrap;
    gap: 8px;
  }
  .stage-toolbar-dark {
    background: rgba(15, 23, 42, 0.92);
    border-bottom: 1px solid #334155;
    color: #e2e8f0;
  }
  .stage-toolbar-dark .pill-btn {
    background: #1e293b;
    border-color: #334155;
    color: #e2e8f0;
  }
  .stage-toolbar-dark .pill-btn:hover {
    border-color: #38bdf8;
    color: #38bdf8;
  }
  .stage-toolbar-dark .pill-btn.active {
    background: #2563eb;
    border-color: #2563eb;
    color: #ffffff;
  }
  .legend-inline {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    align-items: center;
  }
  .leg-dot {
    display: inline-block;
    width: 10px;
    height: 10px;
    border-radius: 50%;
    margin-right: 4px;
    vertical-align: middle;
  }
  .canvas3d-hint {
    position: absolute;
    left: 14px;
    bottom: 12px;
    background: rgba(15, 23, 42, 0.78);
    color: #cbd5e1;
    border: 1px solid rgba(148, 163, 184, 0.25);
    padding: 5px 10px;
    border-radius: 8px;
    font-size: 0.75rem;
    pointer-events: none;
  }
  .canvas3d-legend-float {
    position: absolute;
    right: 14px;
    bottom: 12px;
    background: rgba(15, 23, 42, 0.82);
    color: #e2e8f0;
    border: 1px solid rgba(148, 163, 184, 0.25);
    padding: 7px 11px;
    border-radius: 8px;
    font-size: 0.74rem;
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    pointer-events: none;
  }
  .inspector-box {
    border: 1px solid var(--border);
    border-radius: 10px;
    background: var(--surface);
    padding: 14px;
  }
  .inspector-box h3 {
    margin: 0 0 8px 0;
    font-size: 0.96rem;
    color: var(--text);
  }
  .mol-canvas {
    width: 100%;
    height: 165px;
    border: 1px solid var(--border);
    border-radius: 8px;
    background: #ffffff;
    margin-bottom: 10px;
    display: flex;
    align-items: center;
    justify-content: center;
  }
  .kv-list {
    display: grid;
    grid-template-columns: 118px 1fr;
    gap: 5px 8px;
    font-size: 0.8rem;
  }
  .kv-k { color: var(--text-soft); font-weight: 600; }
  .kv-v { color: var(--text); word-break: break-word; }
  .mono {
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 0.75rem;
    background: var(--surface-2);
    padding: 2px 5px;
    border-radius: 4px;
  }
  .table-wrap {
    overflow-x: auto;
    border: 1px solid var(--border);
    border-radius: 9px;
  }
  table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.82rem;
  }
  th, td {
    padding: 8px 10px;
    text-align: left;
    border-bottom: 1px solid var(--border);
    white-space: nowrap;
  }
  th {
    background: var(--surface-2);
    color: var(--text-muted);
    font-weight: 700;
    font-size: 0.75rem;
    text-transform: uppercase;
    letter-spacing: 0.02em;
  }
  tbody tr:hover { background: #f8fafc; }
  tbody tr.clickable { cursor: pointer; }
  tbody tr.selected-row { background: #eff6ff; }
  .tooltip-float {
    position: fixed;
    pointer-events: none;
    background: rgba(15, 23, 42, 0.95);
    color: #f8fafc;
    padding: 9px 12px;
    border-radius: 8px;
    font-size: 0.78rem;
    line-height: 1.45;
    z-index: 999;
    max-width: 330px;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.25);
    border: 1px solid rgba(148, 163, 184, 0.25);
    display: none;
  }
  footer {
    text-align: center;
    padding: 18px 20px;
    font-size: 0.8rem;
    color: var(--text-soft);
    border-top: 1px solid var(--border);
    background: var(--surface);
  }
</style>
</head>
<body>

<header>
  <div class="header-inner">
    <div>
      <h1>ABCChem 2026 — Inferência de Risco em Sistemas Químicos Dinâmicos</h1>
      <p>Painel interativo autocontido (100% offline) para modelagem de transformações ambientais e ecotoxicidade aguda em <em>Daphnia magna</em> (48 h)</p>
    </div>
    <div class="header-badges" id="header-badges"></div>
  </div>
</header>

<nav class="tabs" aria-label="Navegação principal">
  <div class="tabs-inner">
    <button class="tab-btn active" data-tab="tab-overview">1. Resumo Executivo &amp; Comitê QSAR</button>
    <button class="tab-btn" data-tab="tab-3d">2. Exploração 3D — Daphnia magna (48 h)</button>
    <button class="tab-btn" data-tab="tab-explorer">3. Explorador de Cascatas</button>
    <button class="tab-btn" data-tab="tab-panorama">4. Panorama Analítico</button>
    <button class="tab-btn" data-tab="tab-audit">5. Auditoria &amp; Rastreabilidade</button>
  </div>
</nav>

<main>
  <section id="tab-overview" class="tab-panel active">
    <div class="kpi-grid" id="overview-kpis"></div>

    <div class="grid-2">
      <div class="card">
        <h2>Desempenho Preditivo no Conjunto de Teste (<em>Daphnia magna</em> 48 h)</h2>
        <p class="card-sub" id="bench-sub"></p>
        <div id="chart-qsar-perf"></div>
      </div>
      <div class="card">
        <h2>Calibração Bayesiana de Incerteza (IC 95% — PICP vs. MPIW)</h2>
        <p class="card-sub">Cobertura empírica (PICP) frente ao alvo nominal de 0,95 e largura média do intervalo (MPIW)</p>
        <div id="chart-qsar-uq"></div>
      </div>
    </div>

    <div class="grid-2">
      <div class="card">
        <h2>Paridade Externa e Experimental (pLC50 — 48 h)</h2>
        <p class="card-sub">Comitê Bayesiano Calibrado (&plusmn;1&sigma;) frente ao benchmark externo US EPA T.E.S.T. e ao US EPA ECOTOX experimental</p>
        <div class="btn-group" style="margin-bottom:10px;">
          <button class="pill-btn active" id="parity-both">Ambos</button>
          <button class="pill-btn" id="parity-test">Somente US EPA T.E.S.T.</button>
          <button class="pill-btn" id="parity-ecotox">Somente ECOTOX Experimental</button>
        </div>
        <div id="chart-parity"></div>
      </div>
      <div class="card">
        <h2>Métricas Consolidadas do Comitê Preditivo</h2>
        <p class="card-sub">Resultados reais no conjunto de teste independente sem sobreposição de InChIKey</p>
        <div class="table-wrap" id="bench-table-wrap"></div>
        <div style="margin-top:16px;">
          <h2 style="font-size:0.98rem;">Desempenho Estratificado por Domínio de Aplicabilidade</h2>
          <p class="card-sub" style="margin-bottom:8px;">Similaridade máxima de Tanimoto (Morgan 2048 bits) e faixas de massa molar/LogP do conjunto de treino</p>
          <div class="table-wrap" id="ad-strat-table-wrap"></div>
        </div>
      </div>
    </div>

    <div class="card" id="overview-evolution-card" style="display:none;">
      <h2>Comparativo de Evolução do Modelo (Antes vs. Depois)</h2>
      <p class="card-sub" id="overview-evolution-sub"></p>
      <div class="table-wrap" id="overview-evolution-table"></div>
    </div>
  </section>

  <section id="tab-3d" class="tab-panel">
    <div class="card" style="padding:16px 20px;">
      <h2>Espaço Interativo 3D de Ecotoxicidade Aguda em <em>Daphnia magna</em> (48 h)</h2>
      <p class="card-sub" id="subtitle-3d"></p>
      <div class="controls-bar">
        <div class="filter-group" style="margin-bottom:0;">
          <label for="scope-3d">Escopo das Moléculas</label>
          <select id="scope-3d">
            <option value="ALL">Todos os nós das cascatas (G0 + G1 + G2)</option>
            <option value="G0">Somente precursores (G0)</option>
            <option value="TPS">Somente produtos de transformação (G1/G2)</option>
          </select>
        </div>
        <div class="filter-group" style="margin-bottom:0;">
          <label for="axis-x-3d">Eixo X (Dimensão Estrutural)</label>
          <select id="axis-x-3d">
            <option value="mw" selected>Massa Molar (Da)</option>
            <option value="logp">Lipofilicidade (LogP)</option>
            <option value="generation">Geração na Cascata (G0, G1, G2)</option>
            <option value="cascade_size">Complexidade da Cascata (nº de nós)</option>
          </select>
        </div>
        <div class="filter-group" style="margin-bottom:0;">
          <label for="axis-y-3d">Eixo Y (Toxicidade em Daphnia magna 48 h)</label>
          <select id="axis-y-3d">
            <option value="plc50_pred" selected>Toxicidade Predita — pLC50 (−log10 mol/L)</option>
            <option value="log10_lc50">Concentração Letal — log10 LC50 (mg/L)</option>
          </select>
        </div>
        <div class="filter-group" style="margin-bottom:0;">
          <label for="axis-z-3d">Eixo Z (Incerteza / Probabilidade)</label>
          <select id="axis-z-3d">
            <option value="uncertainty_std" selected>Incerteza Bayesiana (σ em pLC50)</option>
            <option value="pathway_prob">Probabilidade Acumulada de Rota (P)</option>
            <option value="tpsa">Área de Superfície Polar — TPSA (Å²)</option>
          </select>
        </div>
        <div class="filter-group" style="margin-bottom:0;">
          <label for="risk-3d">Classe de Risco GHS/EPA</label>
          <select id="risk-3d">
            <option value="ALL">Todas as classes</option>
            <option value="CRITICAL">Crítico (LC50 &le; 1 mg/L)</option>
            <option value="HIGH">Alto (1–10 mg/L)</option>
            <option value="MODERATE">Moderado (10–100 mg/L)</option>
            <option value="LOW">Baixo (&gt; 100 mg/L)</option>
          </select>
        </div>
        <div class="filter-group" style="margin-bottom:0;">
          <label for="highlight-3d">Destacar Trajetória do Composto</label>
          <select id="highlight-3d">
            <option value="">Nenhum destaque (nuvem completa)</option>
          </select>
        </div>
      </div>

      <div class="stage3d-layout">
        <div class="canvas3d-wrap">
          <div class="stage-toolbar stage-toolbar-dark">
            <div class="btn-group">
              <button class="pill-btn active" id="cam-iso">Isométrica</button>
              <button class="pill-btn" id="cam-xy">Frontal (X–Y)</button>
              <button class="pill-btn" id="cam-zy">Lateral (Z–Y)</button>
              <button class="pill-btn" id="cam-xz">Topo (X–Z)</button>
            </div>
            <div class="btn-group">
              <button class="pill-btn" id="btn-3d-zin">Zoom +</button>
              <button class="pill-btn" id="btn-3d-zout">Zoom &minus;</button>
              <button class="pill-btn" id="btn-3d-auto">Rotação Automática</button>
              <button class="pill-btn" id="btn-3d-reset">Resetar Câmera</button>
            </div>
          </div>
          <div style="position:relative;width:100%;height:590px;">
            <canvas id="canvas-3d" style="width:100%;height:100%;display:block;cursor:grab;"></canvas>
            <div class="canvas3d-hint" id="hint-3d">Arraste para rotacionar · Roda do mouse para zoom · Shift + arraste para mover · Clique em um ponto para inspecionar</div>
            <div class="canvas3d-legend-float">
              <span><span class="leg-dot" style="background:#ef4444;"></span>Crítico</span>
              <span><span class="leg-dot" style="background:#f97316;"></span>Alto</span>
              <span><span class="leg-dot" style="background:#eab308;"></span>Moderado</span>
              <span><span class="leg-dot" style="background:#22c55e;"></span>Baixo</span>
              <span>&#9670; Precursor (G0)</span>
              <span>&#9679; Metabólito (G1/G2)</span>
            </div>
          </div>
        </div>

        <div class="inspector-box" id="inspector-3d"></div>
      </div>
    </div>
  </section>

  <section id="tab-explorer" class="tab-panel">
    <div class="explorer-layout">
      <aside class="sidebar">
        <div class="filter-group">
          <label>Status da Cascata</label>
          <div class="btn-group" id="cascade-filter-btns">
            <button class="pill-btn active" data-mode="ALL">Todos</button>
            <button class="pill-btn" data-mode="WITH_TP">Cascata ativa</button>
            <button class="pill-btn" data-mode="NO_TP">Apenas precursor</button>
          </div>
        </div>
        <div class="filter-group">
          <label for="risk-filter">Classe de Risco GHS/EPA</label>
          <select id="risk-filter">
            <option value="ALL">Todas as classes</option>
            <option value="CRITICAL">Crítico (LC50 &le; 1 mg/L)</option>
            <option value="HIGH">Alto (1–10 mg/L)</option>
            <option value="MODERATE">Moderado (10–100 mg/L)</option>
            <option value="LOW">Baixo (&gt; 100 mg/L)</option>
            <option value="ESCALATED">Somente amplificação tóxica</option>
          </select>
        </div>
        <div class="filter-group">
          <label for="pathway-filter">Via de Transformação Ativa</label>
          <select id="pathway-filter">
            <option value="ALL">Todas as vias</option>
            <option value="photolysis">Fotólise Direta</option>
            <option value="hydrolysis">Hidrólise</option>
            <option value="oxidation">Oxidação</option>
            <option value="envmicro">Microbiana Ambiental</option>
          </select>
        </div>
        <div class="filter-group">
          <label for="sort-select">Ordenação</label>
          <select id="sort-select">
            <option value="name">Ordem alfabética (A–Z)</option>
            <option value="delta">Maior amplificação tóxica (&Delta;pLC50)</option>
            <option value="nodes">Maior tamanho da cascata (nós)</option>
            <option value="tox">Maior toxicidade do precursor (pLC50 G0)</option>
          </select>
        </div>
        <div class="filter-group">
          <label for="search-input">Busca Instantânea (Nome, CASRN, DTXSID ou SMILES)</label>
          <input type="text" id="search-input" placeholder="Ex.: Diclofenac, 80-05-7, MCPA, c1ccc...">
        </div>
        <div style="font-size:0.78rem;color:var(--text-soft);" id="compound-count-lbl"></div>
        <div class="compound-list" id="compound-list"></div>
      </aside>

      <div>
        <div class="card" id="compound-detail-card">
          <div style="display:flex;justify-content:space-between;align-items:flex-start;flex-wrap:wrap;gap:10px;margin-bottom:10px;">
            <div>
              <h2 id="sel-title" style="font-size:1.24rem;"></h2>
              <p class="card-sub" id="sel-subtitle" style="margin-bottom:0;"></p>
            </div>
            <div id="sel-badges" style="display:flex;gap:6px;flex-wrap:wrap;align-items:center;"></div>
          </div>

          <div class="kpi-grid" id="sel-kpis" style="margin-bottom:14px;"></div>
          <div id="sel-alerts"></div>

          <div class="graph-workspace">
            <div class="svg-stage-wrap">
              <div class="stage-toolbar">
                <div class="legend-inline">
                  <span><span class="leg-dot" style="background:#2563eb;"></span>Fotólise</span>
                  <span><span class="leg-dot" style="background:#0d9488;"></span>Hidrólise</span>
                  <span><span class="leg-dot" style="background:#9333ea;"></span>Oxidação</span>
                  <span><span class="leg-dot" style="background:#475569;"></span>Microbiana Ambiental</span>
                </div>
                <div class="btn-group">
                  <button class="pill-btn" id="btn-view-in-3d">Ver trajetória em 3D</button>
                  <button class="pill-btn" id="btn-zoom-in">Zoom +</button>
                  <button class="pill-btn" id="btn-zoom-out">Zoom &minus;</button>
                  <button class="pill-btn" id="btn-zoom-reset">Resetar</button>
                </div>
              </div>
              <div id="graph-svg-container" style="width:100%;height:500px;overflow:auto;"></div>
            </div>

            <div class="inspector-box" id="inspector-panel"></div>
          </div>
        </div>

        <div class="grid-2">
          <div class="card">
            <h2>Nós da Cascata — Precursor e Metabólitos (Clique para inspecionar)</h2>
            <p class="card-sub">Atributos físico-químicos, pLC50 &plusmn; &sigma;, LC50 (mg/L), probabilidade acumulada e classe de risco GHS/EPA</p>
            <div class="table-wrap" id="sel-nodes-table"></div>
          </div>
          <div class="card">
            <h2>Arestas e Reações de Transformação (Clique para inspecionar)</h2>
            <p class="card-sub">Regras SMARTS/SMIRKS aplicadas, via ambiental, probabilidade bayesiana e rendimento empírico CTS</p>
            <div class="table-wrap" id="sel-edges-table"></div>
          </div>
        </div>
      </div>
    </div>
  </section>

  <section id="tab-panorama" class="tab-panel">
    <div class="card" style="padding:14px 20px;">
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:12px;">
        <div>
          <h2 style="margin:0;">Filtros Analíticos da Base Consolidada</h2>
          <p class="card-sub" style="margin:2px 0 0 0;">Clique em qualquer composto nos gráficos ou na tabela para abrir sua cascata completa</p>
        </div>
        <div class="btn-group" id="panorama-filter-btns">
          <button class="pill-btn active" data-filter="ALL">Todos (66)</button>
          <button class="pill-btn" data-filter="WITH_TP">Com cascata ativa</button>
          <button class="pill-btn" data-filter="ESCALATED">Com amplificação tóxica</button>
          <button class="pill-btn" data-filter="NO_TP">Apenas precursor (0 produtos)</button>
          <button class="pill-btn" data-filter="photolysis">Via: Fotólise</button>
          <button class="pill-btn" data-filter="hydrolysis">Via: Hidrólise</button>
          <button class="pill-btn" data-filter="oxidation">Via: Oxidação</button>
          <button class="pill-btn" data-filter="envmicro">Via: Microbiana</button>
        </div>
      </div>
    </div>

    <div class="kpi-grid" id="panorama-kpis"></div>

    <div class="grid-2">
      <div class="card">
        <h2>Tamanho das Cascatas e Perfil de Risco GHS/EPA</h2>
        <p class="card-sub">Total de nós (G0 + G1 + G2) segmentados por classe de risco agudo aquático</p>
        <div style="max-height:560px;overflow-y:auto;" id="chart-panorama-bars"></div>
      </div>
      <div class="card">
        <h2>Deslocamento de Ecotoxicidade Secundária (Precursor G0 vs. Metabólito de Pico)</h2>
        <p class="card-sub">&Delta;pLC50 = máx(pLC50 dos metabólitos) &minus; pLC50 do precursor (ordenado pela maior amplificação)</p>
        <div style="max-height:560px;overflow-y:auto;" id="chart-panorama-shift"></div>
      </div>
    </div>

    <div class="grid-2">
      <div class="card">
        <h2>Vias de Transformação Ativas por Classe de Risco do Produto</h2>
        <p class="card-sub">Contagem de arestas dirigidas por mecanismo ambiental e geração (G1 / G2)</p>
        <div id="chart-pathways"></div>
      </div>
      <div class="card">
        <h2>Espaço Físico-Químico (LogP vs. Massa Molar)</h2>
        <p class="card-sub">Losangos = precursores G0 | Círculos = metabólitos G1/G2 coloridos por risco GHS/EPA</p>
        <div id="chart-physchem"></div>
      </div>
    </div>

    <div class="card">
      <h2>Tabela Consolidada dos Compostos Avaliados</h2>
      <p class="card-sub">Clique em qualquer linha para abrir o composto no Explorador de Cascatas</p>
      <div class="table-wrap" id="panorama-table-wrap"></div>
    </div>
  </section>

  <section id="tab-audit" class="tab-panel">
    <div class="kpi-grid" id="audit-kpis"></div>
    <div class="grid-2">
      <div class="card">
        <h2>Regras SMARTS/SMIRKS Ativas por Via Ambiental</h2>
        <p class="card-sub">Proveniência técnica registrada em <code>outputs/reports/loaded_rules_audit.json</code></p>
        <div class="table-wrap" id="audit-rules-table"></div>
      </div>
      <div class="card">
        <h2>Fontes Científicas e Volume de Dados Integrados</h2>
        <p class="card-sub">Auditoria de dados consolidados para <em>Daphnia magna</em> (48 h)</p>
        <div class="table-wrap" id="audit-sources-table"></div>
      </div>
    </div>
    <div class="card">
      <h2>Transparência sobre Compostos sem Produtos de Transformação</h2>
      <p class="card-sub">Compostos mantidos estritamente com 1 nó (precursor) e 0 arestas sob o conjunto atual de regras, sem fabricação de rotas</p>
      <div class="table-wrap" id="audit-notp-table"></div>
    </div>
  </section>
</main>

<footer>
  ABCChem 2026 — Inferência de risco em sistemas químicos dinâmicos: modelagem computacional de transformações ambientais e ecotoxicidade emergente em <em>Daphnia magna</em> (48 h). Painel HTML autocontido gerado por <code>scripts/build_interactive_html.py</code>.
</footer>

<div class="tooltip-float" id="tooltip"></div>

<script id="dashboard-data" type="application/json">__PAYLOAD_JSON__</script>
<script>
(function() {
  const DATA = JSON.parse(document.getElementById("dashboard-data").textContent);

  const RISK_COLORS = {
    CRITICAL: "#dc2626",
    HIGH: "#ea580c",
    MODERATE: "#d97706",
    LOW: "#16a34a",
    UNDETERMINED: "#64748b"
  };
  const RISK_COLORS_3D = {
    CRITICAL: "#ef4444",
    HIGH: "#f97316",
    MODERATE: "#eab308",
    LOW: "#22c55e",
    UNDETERMINED: "#94a3b8"
  };
  const RISK_LABELS = {
    CRITICAL: "Crítico",
    HIGH: "Alto",
    MODERATE: "Moderado",
    LOW: "Baixo",
    UNDETERMINED: "Indeterminado"
  };
  const AD_LABELS = {
    IN_DOMAIN: "Dentro do Domínio",
    BORDERLINE: "Limítrofe",
    OUT_OF_DOMAIN: "Fora do Domínio",
    UNDETERMINED: "Indeterminado"
  };
  const PATHWAY_COLORS = {
    photolysis: "#2563eb",
    hydrolysis: "#0d9488",
    oxidation: "#9333ea",
    envmicro: "#475569"
  };
  const PATHWAY_LABELS = {
    photolysis: "Fotólise Direta",
    hydrolysis: "Hidrólise",
    oxidation: "Oxidação",
    envmicro: "Microbiana Ambiental"
  };
  const PATHWAY_SHORT = {
    photolysis: "Fotólise",
    hydrolysis: "Hidrólise",
    oxidation: "Oxidação",
    envmicro: "Microbiana"
  };
  const MODEL_LABELS = {
    bayesian_ridge_meta: "Bayesian Ridge (meta)",
    gradient_boosting: "Gradient Boosting (LightGBM)",
    random_forest: "Random Forest",
    gnn: "GNN (GINEConv + MC Dropout)",
    dnn: "DNN (PyTorch + MC Dropout)"
  };
  const ATOM_COLORS = {
    O: "#dc2626",
    N: "#2563eb",
    Cl: "#16a34a",
    F: "#059669",
    Br: "#b45309",
    S: "#d97706",
    P: "#ea580c"
  };

  const state = {
    cascadeFilter: "ALL",
    riskFilter: "ALL",
    pathwayFilter: "ALL",
    sortMode: "name",
    searchText: "",
    selectedCompoundId: null,
    selectedNodeId: "N000",
    selectedEdgeIdx: null,
    zoom: 1.0,
    panoramaFilter: "ALL",
    parityMode: "both"
  };

  const state3d = {
    scope: "ALL",
    axisX: "mw",
    axisY: "plc50_pred",
    axisZ: "uncertainty_std",
    risk: "ALL",
    highlightCid: "",
    selectedPointKey: null,
    yaw: -0.68,
    pitch: 0.36,
    zoom: 1.08,
    panX: 0,
    panY: 0,
    autoRotate: false,
    dragging: false,
    panning: false,
    lastX: 0,
    lastY: 0,
    projected: []
  };

  const AXIS_META = {
    mw: { label: "Massa Molar (Da)", unit: "Da", digits: 1 },
    logp: { label: "LogP", unit: "", digits: 2 },
    generation: { label: "Geração na Cascata", unit: "", digits: 0 },
    cascade_size: { label: "Complexidade da Cascata (nós)", unit: "nós", digits: 0 },
    plc50_pred: { label: "pLC50 Predito (Daphnia magna 48 h)", unit: "−log10 mol/L", digits: 2 },
    log10_lc50: { label: "log10 LC50 (mg/L)", unit: "log10 mg/L", digits: 2 },
    uncertainty_std: { label: "Incerteza Bayesiana (σ)", unit: "pLC50", digits: 2 },
    pathway_prob: { label: "Probabilidade de Rota (P)", unit: "", digits: 2 },
    tpsa: { label: "TPSA (Å²)", unit: "Å²", digits: 1 }
  };

  const ALL_3D_POINTS = [];
  DATA.compounds.forEach(comp => {
    comp.nodes.forEach(n => {
      ALL_3D_POINTS.push({
        key: `${comp.id}::${n.id}`,
        cid: comp.id,
        compName: comp.name,
        casrn: comp.casrn,
        ad_status: comp.ad_status,
        max_tanimoto: comp.max_tanimoto,
        cascade_size: comp.n_nodes,
        cascade_edges: comp.n_edges,
        risk_escalated: comp.risk_escalated,
        id: n.id,
        label: n.label,
        smiles: n.smiles,
        inchikey: n.inchikey,
        generation: n.generation,
        mw: n.mw,
        logp: n.logp,
        tpsa: n.tpsa,
        plc50_pred: n.plc50_pred,
        lc50_pred: n.lc50_pred,
        log10_lc50: n.log10_lc50,
        ci_low: n.ci_low,
        ci_high: n.ci_high,
        uncertainty_std: n.uncertainty_std,
        pathway_prob: n.pathway_prob,
        risk_level: n.risk_level
      });
    });
  });

  const tooltipEl = document.getElementById("tooltip");
  function showTip(evt, html) {
    tooltipEl.innerHTML = html;
    tooltipEl.style.display = "block";
    const x = Math.min(window.innerWidth - 340, evt.clientX + 14);
    const y = Math.min(window.innerHeight - 170, evt.clientY + 14);
    tooltipEl.style.left = Math.max(8, x) + "px";
    tooltipEl.style.top = Math.max(8, y) + "px";
  }
  function hideTip() {
    tooltipEl.style.display = "none";
  }

  function esc(s) {
    return String(s == null ? "" : s)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function fmt(v, d = 2) {
    return typeof v === "number" && isFinite(v) ? v.toFixed(d).replace(".", ",") : "Indisponível";
  }

  function fmtDot(v, d = 2) {
    return typeof v === "number" && isFinite(v) ? v.toFixed(d) : "N/A";
  }

  function riskLabel(r) {
    return RISK_LABELS[r] || RISK_LABELS.UNDETERMINED;
  }

  function riskBadge(r) {
    const k = r || "UNDETERMINED";
    return `<span class="risk-badge risk-${esc(k)}">${esc(riskLabel(k))}</span>`;
  }

  function adBadge(status) {
    const k = status || "UNDETERMINED";
    return `<span class="ad-badge ad-${esc(k)}">${esc(AD_LABELS[k] || "Indeterminado")}</span>`;
  }

  function pwLabel(pw) {
    return PATHWAY_LABELS[pw] || pw;
  }

  function switchTab(tabId) {
    document.querySelectorAll(".tab-btn").forEach(b => b.classList.toggle("active", b.dataset.tab === tabId));
    document.querySelectorAll(".tab-panel").forEach(p => p.classList.toggle("active", p.id === tabId));
    if (tabId === "tab-3d") {
      requestAnimationFrame(() => {
        resizeCanvas3D();
        draw3DScene();
      });
    }
  }

  document.querySelectorAll(".tab-btn").forEach(btn => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });

  function bindSvgTips(container) {
    container.querySelectorAll(".tip-target").forEach(el => {
      el.addEventListener("mousemove", e => showTip(e, el.getAttribute("data-tip")));
      el.addEventListener("mouseleave", hideTip);
    });
  }

  function renderHeaderAndOverview() {
    const s = DATA.summary;
    const bench = DATA.benchmark || {};
    const comm = bench.committee || {};
    const indiv = bench.individual_models || {};

    document.getElementById("header-badges").innerHTML = [
      `${s.qsar_compounds.toLocaleString("pt-BR")} compostos ECOTOX 48 h`,
      `${s.total_active_rules} regras SMARTS/SMIRKS`,
      `${s.total_compounds} compostos avaliados`,
      `${s.total_nodes} nós · ${s.total_edges.toLocaleString("pt-BR")} arestas`
    ].map(t => `<span class="hbadge">${esc(t)}</span>`).join("");

    const candidateModels = [
      { name: "Comitê Bayesiano Calibrado", data: comm },
      { name: "Bayesian Ridge (meta)", data: indiv.bayesian_ridge_meta },
      { name: "GNN (GINEConv)", data: indiv.gnn },
      { name: "Random Forest", data: indiv.random_forest },
      { name: "LightGBM", data: indiv.gradient_boosting },
      { name: "DNN (PyTorch)", data: indiv.dnn }
    ].filter(m => m.data && m.data.test_metrics && typeof m.data.test_metrics.r2 === "number");
    candidateModels.sort((a, b) => b.data.test_metrics.r2 - a.data.test_metrics.r2);
    const bestM = candidateModels[0] || { name: "Indisponível", data: { test_metrics: {} } };

    const kpis = [
      {
        l: "Base de Treino (Daphnia magna 48 h)",
        v: s.qsar_compounds.toLocaleString("pt-BR"),
        sub: `${s.ecotox_unique_rows.toLocaleString("pt-BR")} registros experimentais deduplicados`
      },
      {
        l: "Melhor R² no Teste Independente",
        v: fmt(bestM.data.test_metrics.r2, 3),
        sub: `${bestM.name} (RMSE = ${fmt(bestM.data.test_metrics.rmse, 3)})`
      },
      {
        l: "Cobertura Bayesiana IC 95% (Comitê)",
        v: fmt(comm.test_uq_metrics && comm.test_uq_metrics.picp, 3),
        sub: `Alvo nominal 0,950 (escala = ${fmt(comm.calibration_scale, 3)})`
      },
      {
        l: "Regras SMARTS/SMIRKS Ativas",
        v: s.total_active_rules.toLocaleString("pt-BR"),
        sub: `${s.cts_photolysis_rules} fotólise + ${s.cts_hydrolysis_rules} hidrólise CTS integradas`
      },
      {
        l: "Base Consolidada Avaliada",
        v: `${s.total_compounds} compostos`,
        sub: `${s.total_nodes} nós (${s.total_edges.toLocaleString("pt-BR")} arestas dirigidas)`
      },
      {
        l: "Amplificações de Risco GHS/EPA",
        v: `${s.total_escalations}/${s.total_compounds}`,
        sub: `${s.transforming_compounds} com cascata ativa · ${s.zero_tp_count} apenas precursor`
      }
    ];
    document.getElementById("overview-kpis").innerHTML = kpis.map(k =>
      `<div class="kpi-card"><div class="kpi-label">${esc(k.l)}</div><div class="kpi-val">${esc(k.v)}</div><div class="kpi-sub">${esc(k.sub)}</div></div>`
    ).join("");

    const nTest = comm.test_metrics ? Math.round(comm.test_metrics.n_samples) : 0;
    document.getElementById("bench-sub").textContent =
      `Avaliação em teste independente (n = ${nTest}, sem sobreposição de InChIKey) em pLC50 (−log10 mol/L)`;

    const models = [
      { label: "Comitê Calibrado", data: comm },
      { label: "Bayesian Ridge", data: indiv.bayesian_ridge_meta },
      { label: "Random Forest", data: indiv.random_forest },
      { label: "GNN (GINEConv)", data: indiv.gnn },
      { label: "LightGBM", data: indiv.gradient_boosting },
      { label: "DNN (PyTorch)", data: indiv.dnn }
    ].filter(m => m.data && m.data.test_metrics);

    renderPerformanceSvg(models);
    renderUqSvg(models);
    renderBenchTable(models);
    renderAdStratTable(comm.test_metrics_by_ad || {});
    renderParitySvg();
    renderEvolutionBlock("overview");
  }

  function renderPerformanceSvg(models) {
    const W = 640, H = 315, ml = 46, mr = 18, mt = 34, mb = 56;
    const pw = W - ml - mr, ph = H - mt - mb;
    const ymax = 1.8;
    const sy = v => mt + ph - (Math.max(0, v) / ymax) * ph;
    let svg = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;">`;
    [0, 0.5, 1.0, 1.5].forEach(t => {
      const y = sy(t);
      svg += `<line x1="${ml}" y1="${y}" x2="${W - mr}" y2="${y}" stroke="#e2e8f0" stroke-width="1"/>`;
      svg += `<text x="${ml - 8}" y="${y + 4}" text-anchor="end" font-size="11" fill="#475569">${t.toFixed(1).replace(".", ",")}</text>`;
    });
    svg += `<line x1="${ml}" y1="${mt}" x2="${ml}" y2="${mt + ph}" stroke="#475569" stroke-width="1.5"/>`;
    svg += `<line x1="${ml}" y1="${mt + ph}" x2="${W - mr}" y2="${mt + ph}" stroke="#475569" stroke-width="1.5"/>`;

    const metrics = [
      { k: "rmse", n: "RMSE (menor melhor)", c: "#2563eb" },
      { k: "mae", n: "MAE (menor melhor)", c: "#0ea5e9" },
      { k: "r2", n: "R² (maior melhor)", c: "#10b981" }
    ];
    let lx = ml + 6;
    metrics.forEach(m => {
      svg += `<rect x="${lx}" y="7" width="11" height="11" rx="2" fill="${m.c}"/>`;
      svg += `<text x="${lx + 15}" y="16" font-size="10.5" font-weight="600" fill="#334155">${m.n}</text>`;
      lx += 160;
    });

    const gw = pw / models.length;
    const bw = Math.min(22, gw * 0.24);
    models.forEach((m, i) => {
      const cx = ml + (i + 0.5) * gw;
      const sx0 = cx - (3 * bw + 6) / 2;
      metrics.forEach((met, j) => {
        const val = m.data.test_metrics[met.k];
        const bx = sx0 + j * (bw + 3);
        const by = sy(val);
        const bh = mt + ph - by;
        const tip = `<b>${esc(m.label)}</b><br>${met.n}: <b>${fmt(val, 3)}</b>`;
        svg += `<rect x="${bx.toFixed(1)}" y="${by.toFixed(1)}" width="${bw.toFixed(1)}" height="${bh.toFixed(1)}" rx="3" fill="${met.c}" class="tip-target" data-tip="${esc(tip)}"/>`;
        svg += `<text x="${(bx + bw / 2).toFixed(1)}" y="${(by - 4).toFixed(1)}" text-anchor="middle" font-size="9.5" font-weight="700" fill="#0f172a">${fmt(val, 2)}</text>`;
      });
      svg += `<text x="${cx.toFixed(1)}" y="${mt + ph + 19}" text-anchor="middle" font-size="10" font-weight="600" fill="#0f172a">${esc(m.label)}</text>`;
    });
    svg += `</svg>`;
    const host = document.getElementById("chart-qsar-perf");
    host.innerHTML = svg;
    bindSvgTips(host);
  }

  function renderUqSvg(models) {
    const W = 640, H = 315, ml = 46, mr = 18, mt = 34, mb = 56;
    const pw = W - ml - mr, ph = H - mt - mb;
    const sy = v => mt + ph - Math.min(1.05, Math.max(0, v)) * ph;
    let svg = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;">`;
    [0, 0.25, 0.5, 0.75, 1.0].forEach(t => {
      const y = sy(t);
      svg += `<line x1="${ml}" y1="${y}" x2="${W - mr}" y2="${y}" stroke="#e2e8f0" stroke-width="1"/>`;
      svg += `<text x="${ml - 8}" y="${y + 4}" text-anchor="end" font-size="11" fill="#475569">${t.toFixed(2).replace(".", ",")}</text>`;
    });
    const y95 = sy(0.95);
    svg += `<line x1="${ml}" y1="${y95}" x2="${W - mr}" y2="${y95}" stroke="#dc2626" stroke-width="1.8" stroke-dasharray="6,4"/>`;
    svg += `<text x="${W - mr - 4}" y="${y95 - 5}" text-anchor="end" font-size="10" font-weight="700" fill="#dc2626">Alvo nominal 0,95</text>`;
    svg += `<line x1="${ml}" y1="${mt}" x2="${ml}" y2="${mt + ph}" stroke="#475569" stroke-width="1.5"/>`;
    svg += `<line x1="${ml}" y1="${mt + ph}" x2="${W - mr}" y2="${mt + ph}" stroke="#475569" stroke-width="1.5"/>`;

    const gw = pw / models.length;
    const bw = Math.min(48, gw * 0.54);
    models.forEach((m, i) => {
      const uq = m.data.test_uq_metrics || {};
      const picp = Number(uq.picp || 0);
      const mpiw = Number(uq.mpiw || 0);
      const col = picp >= 0.9 ? "#0d9488" : "#94a3b8";
      const cx = ml + (i + 0.5) * gw;
      const bx = cx - bw / 2;
      const by = sy(picp);
      const bh = mt + ph - by;
      const tip = `<b>${esc(m.label)}</b><br>PICP (IC 95%): <b>${fmt(picp, 3)}</b><br>MPIW: <b>${fmt(mpiw, 3)}</b>`;
      svg += `<rect x="${bx.toFixed(1)}" y="${by.toFixed(1)}" width="${bw.toFixed(1)}" height="${bh.toFixed(1)}" rx="4" fill="${col}" class="tip-target" data-tip="${esc(tip)}"/>`;
      svg += `<text x="${cx.toFixed(1)}" y="${Math.min(by - 5, picp >= 0.9 ? y95 - 5 : by - 5).toFixed(1)}" text-anchor="middle" font-size="10" font-weight="700" fill="#0f172a">${fmt(picp, 3)}</text>`;
      if (bh > 34) {
        svg += `<text x="${cx.toFixed(1)}" y="${(by + 16).toFixed(1)}" text-anchor="middle" font-size="9" font-weight="700" fill="#ffffff">MPIW</text>`;
        svg += `<text x="${cx.toFixed(1)}" y="${(by + 28).toFixed(1)}" text-anchor="middle" font-size="9.5" font-weight="700" fill="#ffffff">${fmt(mpiw, 2)}</text>`;
      }
      svg += `<text x="${cx.toFixed(1)}" y="${mt + ph + 19}" text-anchor="middle" font-size="10" font-weight="600" fill="#0f172a">${esc(m.label)}</text>`;
    });
    svg += `</svg>`;
    const host = document.getElementById("chart-qsar-uq");
    host.innerHTML = svg;
    bindSvgTips(host);
  }

  function renderBenchTable(models) {
    let html = `<table><thead><tr><th>Modelo</th><th>RMSE</th><th>MAE</th><th>R²</th><th>PICP (IC 95%)</th><th>MPIW</th><th>n (teste)</th></tr></thead><tbody>`;
    models.forEach(m => {
      const tm = m.data.test_metrics || {};
      const uq = m.data.test_uq_metrics || {};
      html += `<tr><td><b>${esc(m.label)}</b></td><td>${fmt(tm.rmse, 3)}</td><td>${fmt(tm.mae, 3)}</td><td>${fmt(tm.r2, 3)}</td><td>${fmt(uq.picp, 3)}</td><td>${fmt(uq.mpiw, 3)}</td><td>${Math.round(tm.n_samples || 0)}</td></tr>`;
    });
    html += `</tbody></table>`;
    document.getElementById("bench-table-wrap").innerHTML = html;
  }

  function renderAdStratTable(byAd) {
    const order = ["IN_DOMAIN", "BORDERLINE", "OUT_OF_DOMAIN"].filter(k => byAd[k]);
    if (!order.length) {
      document.getElementById("ad-strat-table-wrap").innerHTML = `<div style="padding:10px;font-size:0.82rem;color:var(--text-soft);">Estratificação por domínio indisponível.</div>`;
      return;
    }
    let html = `<table><thead><tr><th>Faixa de Domínio</th><th>n</th><th>RMSE</th><th>MAE</th><th>R²</th><th>PICP (95%)</th><th>MPIW</th></tr></thead><tbody>`;
    order.forEach(k => {
      const st = byAd[k];
      const rg = st.regression || {};
      const uq = st.uq || {};
      html += `<tr><td>${adBadge(k)}</td><td>${st.count}</td><td>${fmt(rg.rmse, 3)}</td><td>${fmt(rg.mae, 3)}</td><td>${fmt(rg.r2, 3)}</td><td>${fmt(uq.picp, 3)}</td><td>${fmt(uq.mpiw, 3)}</td></tr>`;
    });
    html += `</tbody></table>`;
    document.getElementById("ad-strat-table-wrap").innerHTML = html;
  }

  function renderEvolutionBlock(prefix) {
    const evo = DATA.evolution;
    const card = document.getElementById(prefix + "-evolution-card");
    if (!card || !evo || !evo.before || !evo.after) return;
    card.style.display = "block";
    document.getElementById(prefix + "-evolution-sub").textContent =
      `Ciclo #${evo.cycle_id} (semente = ${evo.seed}, épocas = ${evo.epochs}, n_validados = ${evo.validated_compounds.toLocaleString("pt-BR")}) — comparação direta no mesmo conjunto de teste independente (n = ${evo.after.committee.n_test})`;
    const bC = evo.before.committee || {};
    const aC = evo.after.committee || {};
    const dC = (evo.delta || {}).committee || {};
    const fmtDelta = v => typeof v === "number" && isFinite(v) ? `${v >= 0 ? "+" : ""}${v.toFixed(4).replace(".", ",")}` : "Indisponível";
    let html = `<table><thead><tr><th>Modelo</th><th>RMSE (Antes &rarr; Depois / &Delta;)</th><th>MAE (Antes &rarr; Depois / &Delta;)</th><th>R² (Antes &rarr; Depois / &Delta;)</th><th>PICP 95% (Antes &rarr; Depois / &Delta;)</th><th>MPIW (Antes &rarr; Depois / &Delta;)</th></tr></thead><tbody>`;
    html += `<tr><td><b>Comitê Bayesiano Calibrado</b></td>` +
      `<td>${fmt(bC.rmse, 3)} &rarr; <b>${fmt(aC.rmse, 3)}</b> (${fmtDelta(dC.rmse)})</td>` +
      `<td>${fmt(bC.mae, 3)} &rarr; <b>${fmt(aC.mae, 3)}</b> (${fmtDelta(dC.mae)})</td>` +
      `<td>${fmt(bC.r2, 3)} &rarr; <b>${fmt(aC.r2, 3)}</b> (${fmtDelta(dC.r2)})</td>` +
      `<td>${fmt(bC.picp, 3)} &rarr; <b>${fmt(aC.picp, 3)}</b> (${fmtDelta(dC.picp)})</td>` +
      `<td>${fmt(bC.mpiw, 3)} &rarr; <b>${fmt(aC.mpiw, 3)}</b> (${fmtDelta(dC.mpiw)})</td></tr>`;
    Object.keys((evo.delta || {}).individual_models || {}).forEach(mn => {
      const bm = (evo.before.individual_models || {})[mn] || {};
      const am = (evo.after.individual_models || {})[mn] || {};
      const dm = ((evo.delta || {}).individual_models || {})[mn] || {};
      html += `<tr><td>${esc(MODEL_LABELS[mn] || mn)}</td>` +
        `<td>${fmt(bm.rmse, 3)} &rarr; ${fmt(am.rmse, 3)} (${fmtDelta(dm.rmse)})</td>` +
        `<td>${fmt(bm.mae, 3)} &rarr; ${fmt(am.mae, 3)} (${fmtDelta(dm.mae)})</td>` +
        `<td>${fmt(bm.r2, 3)} &rarr; ${fmt(am.r2, 3)} (${fmtDelta(dm.r2)})</td>` +
        `<td>${fmt(bm.picp, 3)} &rarr; ${fmt(am.picp, 3)} (${fmtDelta(dm.picp)})</td>` +
        `<td>${fmt(bm.mpiw, 3)} &rarr; ${fmt(am.mpiw, 3)} (${fmtDelta(dm.mpiw)})</td></tr>`;
    });
    html += `</tbody></table>`;
    document.getElementById(prefix + "-evolution-table").innerHTML = html;
  }

  function renderParitySvg() {
    const W = 580, H = 370, ml = 52, mr = 20, mt = 18, mb = 44;
    const pw = W - ml - mr, ph = H - mt - mb;
    const pmin = 2.0, pmax = 9.2;
    const sx = v => ml + ((Math.min(pmax, Math.max(pmin, v)) - pmin) / (pmax - pmin)) * pw;
    const sy = v => mt + ph - ((Math.min(pmax, Math.max(pmin, v)) - pmin) / (pmax - pmin)) * ph;

    let svg = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;">`;
    const band = [
      [sx(2), sy(3)], [sx(8.2), sy(9.2)], [sx(9.2), sy(9.2)],
      [sx(9.2), sy(8.2)], [sx(3), sy(2)], [sx(2), sy(2)]
    ].map(p => p.map(x => x.toFixed(1)).join(",")).join(" ");
    svg += `<polygon points="${band}" fill="#eff6ff"/>`;
    [2, 3, 4, 5, 6, 7, 8, 9].forEach(t => {
      const gx = sx(t), gy = sy(t);
      svg += `<line x1="${gx}" y1="${mt}" x2="${gx}" y2="${mt + ph}" stroke="#e2e8f0" stroke-width="1"/>`;
      svg += `<line x1="${ml}" y1="${gy}" x2="${W - mr}" y2="${gy}" stroke="#e2e8f0" stroke-width="1"/>`;
      svg += `<text x="${gx}" y="${mt + ph + 16}" text-anchor="middle" font-size="10.5" fill="#475569">${t}</text>`;
      svg += `<text x="${ml - 8}" y="${gy + 4}" text-anchor="end" font-size="10.5" fill="#475569">${t}</text>`;
    });
    svg += `<line x1="${ml}" y1="${mt}" x2="${ml}" y2="${mt + ph}" stroke="#475569" stroke-width="1.5"/>`;
    svg += `<line x1="${ml}" y1="${mt + ph}" x2="${W - mr}" y2="${mt + ph}" stroke="#475569" stroke-width="1.5"/>`;
    svg += `<line x1="${sx(2)}" y1="${sy(2)}" x2="${sx(9.2)}" y2="${sy(9.2)}" stroke="#2563eb" stroke-width="1.6" stroke-dasharray="6,4"/>`;

    const showTest = state.parityMode === "both" || state.parityMode === "test";
    const showExp = state.parityMode === "both" || state.parityMode === "ecotox";

    if (showExp) {
      DATA.compounds.forEach(c => {
        if (c.ecotox_experimental_pLC50 == null || c.g0_plc50 == null) return;
        const cx = sx(c.ecotox_experimental_pLC50), cy = sy(c.g0_plc50);
        const tip = `<b>${esc(c.name)}</b> (ECOTOX Experimental)<br>Experimental: <b>${fmt(c.ecotox_experimental_pLC50, 2)}</b><br>Comitê: <b>${fmt(c.g0_plc50, 2)} &plusmn; ${fmt(c.g0_std, 2)}</b>`;
        svg += `<polygon points="${cx},${cy - 5.2} ${cx + 5.2},${cy} ${cx},${cy + 5.2} ${cx - 5.2},${cy}" fill="#0d9488" stroke="#0f172a" stroke-width="0.9" class="tip-target" data-tip="${esc(tip)}"/>`;
      });
    }
    if (showTest) {
      DATA.compounds.forEach(c => {
        if (c.test_daphnia_48h_pLC50 == null || c.g0_plc50 == null) return;
        const cx = sx(c.test_daphnia_48h_pLC50), cy = sy(c.g0_plc50);
        const ylo = Math.min(mt + ph, sy(c.g0_plc50 - (c.g0_std || 0)));
        const yhi = Math.max(mt, sy(c.g0_plc50 + (c.g0_std || 0)));
        svg += `<line x1="${cx}" y1="${yhi}" x2="${cx}" y2="${ylo}" stroke="#94a3b8" stroke-width="1.3"/>`;
        const col = RISK_COLORS[c.g0_risk] || "#ea580c";
        const tip = `<b>${esc(c.name)}</b> (US EPA T.E.S.T.)<br>Referência T.E.S.T.: <b>${fmt(c.test_daphnia_48h_pLC50, 2)}</b><br>Comitê: <b>${fmt(c.g0_plc50, 2)} &plusmn; ${fmt(c.g0_std, 2)}</b>`;
        svg += `<circle cx="${cx}" cy="${cy}" r="5.5" fill="${col}" stroke="#0f172a" stroke-width="1.2" class="tip-target" data-tip="${esc(tip)}"/>`;
      });
    }
    svg += `<text x="${ml + pw / 2}" y="${H - 8}" text-anchor="middle" font-size="11" font-weight="700" fill="#334155">Referência 48 h — pLC50 (−log10 mol/L)</text>`;
    svg += `<text x="14" y="${mt + ph / 2}" text-anchor="middle" font-size="11" font-weight="700" fill="#334155" transform="rotate(-90 14 ${mt + ph / 2})">Comitê Predito (pLC50)</text>`;
    svg += `</svg>`;
    const host = document.getElementById("chart-parity");
    host.innerHTML = svg;
    bindSvgTips(host);
  }

  ["both", "test", "ecotox"].forEach(mode => {
    document.getElementById("parity-" + mode).addEventListener("click", () => {
      state.parityMode = mode;
      ["both", "test", "ecotox"].forEach(m =>
        document.getElementById("parity-" + m).classList.toggle("active", m === mode)
      );
      renderParitySvg();
    });
  });

  function renderMolecule2DSvg(inchikey) {
    const st = DATA.structures[inchikey];
    if (!st || !st.atoms || !st.atoms.length) {
      return `<div style="font-size:0.78rem;color:var(--text-soft);">Estrutura 2D indisponível</div>`;
    }
    const [minx, miny, maxx, maxy] = st.bbox;
    const spanX = Math.max(1.5, maxx - minx);
    const spanY = Math.max(1.5, maxy - miny);
    const W = 280, H = 155, pad = 22;
    const scale = Math.min((W - 2 * pad) / spanX, (H - 2 * pad) / spanY);
    const ox = (W - spanX * scale) / 2 - minx * scale;
    const oy = (H - spanY * scale) / 2 + maxy * scale;
    const tx = x => ox + x * scale;
    const ty = y => oy - y * scale;

    let svg = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:100%;">`;
    st.bonds.forEach(([a, b, order]) => {
      const [x1, y1] = [tx(st.atoms[a][0]), ty(st.atoms[a][1])];
      const [x2, y2] = [tx(st.atoms[b][0]), ty(st.atoms[b][1])];
      const dx = x2 - x1, dy = y2 - y1;
      const dist = Math.hypot(dx, dy) || 1;
      const px = -dy / dist, py = dx / dist;
      if (order === 2) {
        svg += `<line x1="${(x1 + px * 2.1).toFixed(1)}" y1="${(y1 + py * 2.1).toFixed(1)}" x2="${(x2 + px * 2.1).toFixed(1)}" y2="${(y2 + py * 2.1).toFixed(1)}" stroke="#1e293b" stroke-width="1.6"/>`;
        svg += `<line x1="${(x1 - px * 2.1).toFixed(1)}" y1="${(y1 - py * 2.1).toFixed(1)}" x2="${(x2 - px * 2.1).toFixed(1)}" y2="${(y2 - py * 2.1).toFixed(1)}" stroke="#1e293b" stroke-width="1.6"/>`;
      } else if (order === 3) {
        [-3, 0, 3].forEach(off => {
          svg += `<line x1="${(x1 + px * off).toFixed(1)}" y1="${(y1 + py * off).toFixed(1)}" x2="${(x2 + px * off).toFixed(1)}" y2="${(y2 + py * off).toFixed(1)}" stroke="#1e293b" stroke-width="1.4"/>`;
        });
      } else if (order === 4) {
        svg += `<line x1="${x1.toFixed(1)}" y1="${y1.toFixed(1)}" x2="${x2.toFixed(1)}" y2="${y2.toFixed(1)}" stroke="#1e293b" stroke-width="1.7"/>`;
        svg += `<line x1="${(x1 + px * 2.6).toFixed(1)}" y1="${(y1 + py * 2.6).toFixed(1)}" x2="${(x2 + px * 2.6).toFixed(1)}" y2="${(y2 + py * 2.6).toFixed(1)}" stroke="#475569" stroke-width="1.2" stroke-dasharray="3,2"/>`;
      } else {
        svg += `<line x1="${x1.toFixed(1)}" y1="${y1.toFixed(1)}" x2="${x2.toFixed(1)}" y2="${y2.toFixed(1)}" stroke="#1e293b" stroke-width="1.7"/>`;
      }
    });
    st.atoms.forEach(([x, y, sym, chg, nh]) => {
      if (sym === "C" && chg === 0) return;
      const cx = tx(x), cy = ty(y);
      const col = ATOM_COLORS[sym] || "#0f172a";
      const lbl = sym + (nh > 0 && (sym === "O" || sym === "N" || sym === "S") ? (nh === 1 ? "H" : "H" + nh) : "") + (chg > 0 ? "+" : chg < 0 ? "-" : "");
      const bw = Math.max(12, lbl.length * 7.2);
      svg += `<rect x="${(cx - bw / 2).toFixed(1)}" y="${(cy - 7).toFixed(1)}" width="${bw.toFixed(1)}" height="14" rx="3" fill="#ffffff"/>`;
      svg += `<text x="${cx.toFixed(1)}" y="${(cy + 4).toFixed(1)}" text-anchor="middle" font-size="11" font-weight="700" fill="${col}">${esc(lbl)}</text>`;
    });
    svg += `</svg>`;
    return svg;
  }

  const canvas3d = document.getElementById("canvas-3d");
  const ctx3d = canvas3d.getContext("2d");

  function init3DControls() {
    const sel = document.getElementById("highlight-3d");
    DATA.compounds.forEach(c => {
      const opt = document.createElement("option");
      opt.value = c.id;
      opt.textContent = `${c.name} (${c.n_nodes} ${c.n_nodes === 1 ? "nó" : "nós"} · ${riskLabel(c.peak_tp_risk || c.g0_risk)})`;
      sel.appendChild(opt);
    });
    if (ALL_3D_POINTS.length) {
      const diclo = ALL_3D_POINTS.find(p => p.compName === "Diclofenac" && p.generation === 0);
      state3d.selectedPointKey = diclo ? diclo.key : ALL_3D_POINTS[0].key;
    }

    ["scope-3d", "axis-x-3d", "axis-y-3d", "axis-z-3d", "risk-3d", "highlight-3d"].forEach(id => {
      document.getElementById(id).addEventListener("change", () => {
        state3d.scope = document.getElementById("scope-3d").value;
        state3d.axisX = document.getElementById("axis-x-3d").value;
        state3d.axisY = document.getElementById("axis-y-3d").value;
        state3d.axisZ = document.getElementById("axis-z-3d").value;
        state3d.risk = document.getElementById("risk-3d").value;
        state3d.highlightCid = document.getElementById("highlight-3d").value;
        if (state3d.highlightCid) {
          const hit = ALL_3D_POINTS.find(p => p.cid === state3d.highlightCid && p.generation === 0);
          if (hit) state3d.selectedPointKey = hit.key;
        }
        draw3DScene();
        renderInspector3D();
      });
    });

    const camPresets = {
      "cam-iso": [-0.68, 0.36],
      "cam-xy": [0.0, 0.0],
      "cam-zy": [-Math.PI / 2, 0.0],
      "cam-xz": [0.0, Math.PI / 2 - 0.02]
    };
    Object.entries(camPresets).forEach(([id, [yaw, pitch]]) => {
      document.getElementById(id).addEventListener("click", () => {
        state3d.yaw = yaw;
        state3d.pitch = pitch;
        state3d.panX = 0;
        state3d.panY = 0;
        Object.keys(camPresets).forEach(k => document.getElementById(k).classList.toggle("active", k === id));
        draw3DScene();
      });
    });

    document.getElementById("btn-3d-zin").addEventListener("click", () => {
      state3d.zoom = Math.min(2.8, state3d.zoom * 1.18);
      draw3DScene();
    });
    document.getElementById("btn-3d-zout").addEventListener("click", () => {
      state3d.zoom = Math.max(0.55, state3d.zoom / 1.18);
      draw3DScene();
    });
    document.getElementById("btn-3d-reset").addEventListener("click", () => {
      state3d.yaw = -0.68;
      state3d.pitch = 0.36;
      state3d.zoom = 1.08;
      state3d.panX = 0;
      state3d.panY = 0;
      state3d.autoRotate = false;
      document.getElementById("btn-3d-auto").classList.remove("active");
      draw3DScene();
    });
    document.getElementById("btn-3d-auto").addEventListener("click", () => {
      state3d.autoRotate = !state3d.autoRotate;
      document.getElementById("btn-3d-auto").classList.toggle("active", state3d.autoRotate);
      if (state3d.autoRotate) tickAutoRotate();
    });

    canvas3d.addEventListener("mousedown", e => {
      state3d.dragging = true;
      state3d.panning = e.shiftKey || e.button === 2;
      state3d.lastX = e.clientX;
      state3d.lastY = e.clientY;
      canvas3d.style.cursor = "grabbing";
    });
    canvas3d.addEventListener("contextmenu", e => e.preventDefault());
    window.addEventListener("mouseup", () => {
      state3d.dragging = false;
      state3d.panning = false;
      canvas3d.style.cursor = "grab";
    });
    window.addEventListener("mousemove", e => {
      if (state3d.dragging) {
        const dx = e.clientX - state3d.lastX;
        const dy = e.clientY - state3d.lastY;
        state3d.lastX = e.clientX;
        state3d.lastY = e.clientY;
        if (state3d.panning) {
          state3d.panX += dx;
          state3d.panY += dy;
        } else {
          state3d.yaw += dx * 0.008;
          state3d.pitch = Math.max(-Math.PI / 2 + 0.02, Math.min(Math.PI / 2 - 0.02, state3d.pitch + dy * 0.008));
        }
        draw3DScene();
        hideTip();
        return;
      }
      if (!document.getElementById("tab-3d").classList.contains("active")) return;
      const hit = pickPoint3D(e);
      if (hit) {
        canvas3d.style.cursor = "pointer";
        const p = hit.pt;
        const genTxt = p.generation === 0 ? "Precursor (G0)" : `Metabólito (G${p.generation})`;
        showTip(e,
          `<b>${esc(p.compName)}</b> · ${esc(p.id)} (${genTxt})<br>` +
          `Risco GHS/EPA: <b>${esc(riskLabel(p.risk_level))}</b><br>` +
          `pLC50 (48 h): <b>${fmt(p.plc50_pred, 2)} &plusmn; ${fmt(p.uncertainty_std, 2)}</b><br>` +
          `LC50: <b>${fmt(p.lc50_pred, 2)} mg/L</b> | Prob. de Rota: ${fmt(p.pathway_prob, 2)}<br>` +
          `Massa Molar: ${fmt(p.mw, 1)} Da | LogP: ${fmt(p.logp, 2)} | TPSA: ${fmt(p.tpsa, 1)} Å²`
        );
      } else {
        canvas3d.style.cursor = "grab";
        hideTip();
      }
    });
    canvas3d.addEventListener("mouseleave", hideTip);
    canvas3d.addEventListener("wheel", e => {
      e.preventDefault();
      const factor = e.deltaY < 0 ? 1.1 : 0.91;
      state3d.zoom = Math.max(0.55, Math.min(2.8, state3d.zoom * factor));
      draw3DScene();
    }, { passive: false });
    canvas3d.addEventListener("click", e => {
      const hit = pickPoint3D(e);
      if (!hit) return;
      state3d.selectedPointKey = hit.pt.key;
      state3d.highlightCid = hit.pt.cid;
      document.getElementById("highlight-3d").value = hit.pt.cid;
      draw3DScene();
      renderInspector3D();
    });
    window.addEventListener("resize", () => {
      if (document.getElementById("tab-3d").classList.contains("active")) {
        resizeCanvas3D();
        draw3DScene();
      }
    });
  }

  function tickAutoRotate() {
    if (!state3d.autoRotate) return;
    if (document.getElementById("tab-3d").classList.contains("active") && !state3d.dragging) {
      state3d.yaw += 0.006;
      draw3DScene();
    }
    requestAnimationFrame(tickAutoRotate);
  }

  function resizeCanvas3D() {
    const rect = canvas3d.parentElement.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas3d.width = Math.max(300, Math.round(rect.width * dpr));
    canvas3d.height = Math.max(300, Math.round(rect.height * dpr));
    ctx3d.setTransform(dpr, 0, 0, dpr, 0, 0);
  }

  function getFiltered3DPoints() {
    return ALL_3D_POINTS.filter(p => {
      if (state3d.scope === "G0" && p.generation !== 0) return false;
      if (state3d.scope === "TPS" && p.generation === 0) return false;
      if (state3d.risk !== "ALL" && p.risk_level !== state3d.risk) return false;
      const vx = p[state3d.axisX], vy = p[state3d.axisY], vz = p[state3d.axisZ];
      return typeof vx === "number" && isFinite(vx) && typeof vy === "number" && isFinite(vy) && typeof vz === "number" && isFinite(vz);
    });
  }

  function project3D(nx, ny, nz, W, H) {
    const cy = Math.cos(state3d.yaw), sy = Math.sin(state3d.yaw);
    const cp = Math.cos(state3d.pitch), sp = Math.sin(state3d.pitch);
    const x1 = nx * cy - nz * sy;
    const z1 = nx * sy + nz * cy;
    const y2 = ny * cp - z1 * sp;
    const z2 = ny * sp + z1 * cp;
    const dist = 3.9;
    const scale = (Math.min(W, H) * 0.62 * state3d.zoom) / (dist - z2);
    return {
      sx: W / 2 + state3d.panX + x1 * scale,
      sy: H / 2 + state3d.panY - y2 * scale,
      depth: z2,
      scale
    };
  }

  function computeAxisBounds(pts, key) {
    if (!pts.length) return [0, 1];
    let mn = Infinity, mx = -Infinity;
    pts.forEach(p => {
      const v = p[key];
      if (v < mn) mn = v;
      if (v > mx) mx = v;
    });
    if (key === "generation") return [0, 2];
    if (mn === mx) return [mn - 1, mx + 1];
    const pad = (mx - mn) * 0.06;
    return [mn - pad, mx + pad];
  }

  function draw3DScene() {
    const W = canvas3d.clientWidth || 720;
    const H = canvas3d.clientHeight || 590;
    ctx3d.clearRect(0, 0, W, H);

    const pts = getFiltered3DPoints();
    document.getElementById("subtitle-3d").textContent =
      `Exibindo ${pts.length} de ${ALL_3D_POINTS.length} moléculas reais (${DATA.summary.total_compounds} compostos consolidados) — ` +
      `Eixo X: ${AXIS_META[state3d.axisX].label} | Eixo Y: ${AXIS_META[state3d.axisY].label} | Eixo Z: ${AXIS_META[state3d.axisZ].label}`;

    const [xMin, xMax] = computeAxisBounds(pts, state3d.axisX);
    const [yMin, yMax] = computeAxisBounds(pts, state3d.axisY);
    const [zMin, zMax] = computeAxisBounds(pts, state3d.axisZ);
    const norm = (v, a, b) => ((v - a) / Math.max(b - a, 1e-6)) * 2 - 1;

    const corners = [
      [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
      [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]
    ].map(([x, y, z]) => project3D(x, y, z, W, H));

    const cubeEdges = [
      [0, 1], [1, 2], [2, 3], [3, 0],
      [4, 5], [5, 6], [6, 7], [7, 4],
      [0, 4], [1, 5], [2, 6], [3, 7]
    ];
    ctx3d.strokeStyle = "rgba(148, 163, 184, 0.24)";
    ctx3d.lineWidth = 1;
    cubeEdges.forEach(([a, b]) => {
      ctx3d.beginPath();
      ctx3d.moveTo(corners[a].sx, corners[a].sy);
      ctx3d.lineTo(corners[b].sx, corners[b].sy);
      ctx3d.stroke();
    });

    ctx3d.strokeStyle = "rgba(148, 163, 184, 0.12)";
    for (let t = -0.5; t <= 0.5; t += 0.5) {
      const a1 = project3D(t, -1, -1, W, H), b1 = project3D(t, -1, 1, W, H);
      ctx3d.beginPath(); ctx3d.moveTo(a1.sx, a1.sy); ctx3d.lineTo(b1.sx, b1.sy); ctx3d.stroke();
      const a2 = project3D(-1, -1, t, W, H), b2 = project3D(1, -1, t, W, H);
      ctx3d.beginPath(); ctx3d.moveTo(a2.sx, a2.sy); ctx3d.lineTo(b2.sx, b2.sy); ctx3d.stroke();
      const a3 = project3D(-1, t, -1, W, H), b3 = project3D(1, t, -1, W, H);
      ctx3d.beginPath(); ctx3d.moveTo(a3.sx, a3.sy); ctx3d.lineTo(b3.sx, b3.sy); ctx3d.stroke();
    }

    const origin = project3D(-1, -1, -1, W, H);
    const xEnd = project3D(1.16, -1, -1, W, H);
    const yEnd = project3D(-1, 1.16, -1, W, H);
    const zEnd = project3D(-1, -1, 1.16, W, H);

    const drawAxisLine = (endP, col, text) => {
      ctx3d.strokeStyle = col;
      ctx3d.lineWidth = 2.2;
      ctx3d.beginPath();
      ctx3d.moveTo(origin.sx, origin.sy);
      ctx3d.lineTo(endP.sx, endP.sy);
      ctx3d.stroke();
      ctx3d.fillStyle = col;
      ctx3d.font = "bold 11.5px -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif";
      ctx3d.textAlign = "center";
      ctx3d.fillText(text, endP.sx, endP.sy - 6);
    };
    drawAxisLine(xEnd, "#60a5fa", "X: " + AXIS_META[state3d.axisX].label);
    drawAxisLine(yEnd, "#34d399", "Y: " + AXIS_META[state3d.axisY].label);
    drawAxisLine(zEnd, "#c084fc", "Z: " + AXIS_META[state3d.axisZ].label);

    ctx3d.fillStyle = "rgba(203, 213, 225, 0.72)";
    ctx3d.font = "10px ui-monospace, Menlo, monospace";
    const xDig = AXIS_META[state3d.axisX].digits;
    const yDig = AXIS_META[state3d.axisY].digits;
    const zDig = AXIS_META[state3d.axisZ].digits;
    [0, 0.5, 1].forEach(f => {
      const tx = project3D(-1 + 2 * f, -1.08, -1, W, H);
      ctx3d.fillText((xMin + f * (xMax - xMin)).toFixed(xDig).replace(".", ","), tx.sx, tx.sy);
      const ty = project3D(-1.12, -1 + 2 * f, -1, W, H);
      ctx3d.fillText((yMin + f * (yMax - yMin)).toFixed(yDig).replace(".", ","), ty.sx, ty.sy);
      const tz = project3D(-1, -1.08, -1 + 2 * f, W, H);
      ctx3d.fillText((zMin + f * (zMax - zMin)).toFixed(zDig).replace(".", ","), tz.sx, tz.sy);
    });

    const projMap = {};
    const projected = pts.map(pt => {
      const nx = norm(pt[state3d.axisX], xMin, xMax);
      const ny = norm(pt[state3d.axisY], yMin, yMax);
      const nz = norm(pt[state3d.axisZ], zMin, zMax);
      const pr = project3D(nx, ny, nz, W, H);
      const baseR = pt.generation === 0 ? 7.2 : 4.8 + Math.max(0, Math.min(3.0, ((pt.plc50_pred || 3) - 2.5) * 0.48));
      const radius = Math.max(3.2, baseR * Math.min(1.35, Math.max(0.75, state3d.zoom * 0.85)));
      const item = { pt, sx: pr.sx, sy: pr.sy, depth: pr.depth, r: radius };
      projMap[pt.key] = item;
      return item;
    });

    if (state3d.highlightCid) {
      const hlComp = DATA.compounds.find(c => c.id === state3d.highlightCid);
      if (hlComp && hlComp.edges.length) {
        hlComp.edges.forEach(e => {
          const a = projMap[`${hlComp.id}::${e.source}`];
          const b = projMap[`${hlComp.id}::${e.target}`];
          if (!a || !b) return;
          ctx3d.strokeStyle = PATHWAY_COLORS[e.pathway_type] || "#38bdf8";
          ctx3d.lineWidth = 2.0;
          ctx3d.globalAlpha = 0.88;
          ctx3d.beginPath();
          ctx3d.moveTo(a.sx, a.sy);
          ctx3d.lineTo(b.sx, b.sy);
          ctx3d.stroke();
        });
        ctx3d.globalAlpha = 1.0;
      }
    }

    projected.sort((a, b) => a.depth - b.depth);
    state3d.projected = projected;

    projected.forEach(item => {
      const p = item.pt;
      const isSelected = p.key === state3d.selectedPointKey;
      const isHighlighted = !state3d.highlightCid || p.cid === state3d.highlightCid;
      const col = RISK_COLORS_3D[p.risk_level] || "#94a3b8";
      const alpha = isHighlighted ? (0.68 + 0.32 * Math.max(0, Math.min(1, (item.depth + 1.5) / 3))) : 0.14;
      ctx3d.globalAlpha = isSelected ? 1.0 : alpha;

      if (isSelected) {
        ctx3d.beginPath();
        ctx3d.arc(item.sx, item.sy, item.r + 5.5, 0, Math.PI * 2);
        ctx3d.strokeStyle = "#38bdf8";
        ctx3d.lineWidth = 2.4;
        ctx3d.stroke();
      }

      if (p.generation === 0) {
        const rr = item.r + 1.2;
        ctx3d.beginPath();
        ctx3d.moveTo(item.sx, item.sy - rr);
        ctx3d.lineTo(item.sx + rr, item.sy);
        ctx3d.lineTo(item.sx, item.sy + rr);
        ctx3d.lineTo(item.sx - rr, item.sy);
        ctx3d.closePath();
        ctx3d.fillStyle = col;
        ctx3d.fill();
        ctx3d.strokeStyle = isSelected ? "#ffffff" : "rgba(15, 23, 42, 0.85)";
        ctx3d.lineWidth = isSelected ? 2 : 1.1;
        ctx3d.stroke();
      } else {
        const grad = ctx3d.createRadialGradient(
          item.sx - item.r * 0.35, item.sy - item.r * 0.35, item.r * 0.12,
          item.sx, item.sy, item.r
        );
        grad.addColorStop(0, "#ffffff");
        grad.addColorStop(0.32, col);
        grad.addColorStop(1, "#0f172a");
        ctx3d.beginPath();
        ctx3d.arc(item.sx, item.sy, item.r, 0, Math.PI * 2);
        ctx3d.fillStyle = grad;
        ctx3d.fill();
      }

      if (isHighlighted && state3d.highlightCid && (p.generation === 0 || isSelected)) {
        ctx3d.globalAlpha = 0.95;
        ctx3d.fillStyle = "#f8fafc";
        ctx3d.font = "bold 10.5px -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif";
        ctx3d.textAlign = "left";
        ctx3d.fillText(p.generation === 0 ? p.compName : p.id, item.sx + item.r + 5, item.sy + 3);
      }
    });
    ctx3d.globalAlpha = 1.0;
  }

  function pickPoint3D(evt) {
    const rect = canvas3d.getBoundingClientRect();
    const mx = evt.clientX - rect.left;
    const my = evt.clientY - rect.top;
    for (let i = state3d.projected.length - 1; i >= 0; i--) {
      const item = state3d.projected[i];
      const d = Math.hypot(mx - item.sx, my - item.sy);
      if (d <= item.r + 4) return item;
    }
    return null;
  }

  function renderInspector3D() {
    const box = document.getElementById("inspector-3d");
    const pt = ALL_3D_POINTS.find(p => p.key === state3d.selectedPointKey) || ALL_3D_POINTS[0];
    if (!pt) {
      box.innerHTML = `<div style="font-size:0.84rem;color:var(--text-soft);">Nenhum ponto disponível nos filtros atuais.</div>`;
      return;
    }
    const genTxt = pt.generation === 0 ? "Precursor (G0)" : `Metabólito (G${pt.generation})`;
    box.innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;margin-bottom:8px;">
        <h3 style="margin:0;">Ficha Técnica 3D — ${esc(pt.id)}</h3>
        ${riskBadge(pt.risk_level)}
      </div>
      <div class="mol-canvas">${renderMolecule2DSvg(pt.inchikey)}</div>
      <div class="kv-list">
        <div class="kv-k">Composto</div><div class="kv-v"><b>${esc(pt.compName)}</b></div>
        <div class="kv-k">Papel</div><div class="kv-v">${esc(genTxt)} · ${pt.cascade_size} ${pt.cascade_size === 1 ? "nó" : "nós"} (${pt.cascade_edges} ${pt.cascade_edges === 1 ? "aresta" : "arestas"})</div>
        <div class="kv-k">CASRN</div><div class="kv-v">${esc(pt.casrn || "Indisponível")}</div>
        <div class="kv-k">pLC50 (48 h)</div><div class="kv-v"><b>${fmt(pt.plc50_pred, 3)} &plusmn; ${fmt(pt.uncertainty_std, 3)}</b></div>
        <div class="kv-k">IC 95% pLC50</div><div class="kv-v">[${fmt(pt.ci_low, 2)}; ${fmt(pt.ci_high, 2)}]</div>
        <div class="kv-k">LC50 Predita</div><div class="kv-v"><b>${fmt(pt.lc50_pred, 3)} mg/L</b></div>
        <div class="kv-k">Prob. de Rota</div><div class="kv-v">${fmt(pt.pathway_prob, 3)}</div>
        <div class="kv-k">Massa Molar</div><div class="kv-v">${fmt(pt.mw, 1)} Da</div>
        <div class="kv-k">LogP / TPSA</div><div class="kv-v">${fmt(pt.logp, 2)} / ${fmt(pt.tpsa, 1)} Å²</div>
        <div class="kv-k">Domínio (AD)</div><div class="kv-v">${adBadge(pt.ad_status)} ${pt.max_tanimoto != null ? `(T = ${fmt(pt.max_tanimoto, 2)})` : ""}</div>
        <div class="kv-k">SMILES</div><div class="kv-v"><span class="mono">${esc(pt.smiles)}</span></div>
      </div>
      <button class="action-btn" id="btn-3d-open-explorer">Abrir cascata completa no Explorador</button>
    `;
    document.getElementById("btn-3d-open-explorer").addEventListener("click", () => {
      openCompoundInExplorer(pt.cid, pt.id);
    });
  }

  function getFilteredExplorerCompounds() {
    const q = state.searchText.trim().toLowerCase();
    const list = DATA.compounds.filter(c => {
      if (state.cascadeFilter === "WITH_TP" && !c.has_tps) return false;
      if (state.cascadeFilter === "NO_TP" && c.has_tps) return false;
      if (state.riskFilter === "ESCALATED" && !c.risk_escalated) return false;
      if (["CRITICAL", "HIGH", "MODERATE", "LOW"].includes(state.riskFilter)) {
        if ((c.risk_counts[state.riskFilter] || 0) === 0) return false;
      }
      if (state.pathwayFilter !== "ALL") {
        if ((c.pathway_counts[state.pathwayFilter] || 0) === 0) return false;
      }
      if (q) {
        const hay = `${c.name} ${c.casrn || ""} ${c.dtxsid || ""} ${c.smiles || ""}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });

    if (state.sortMode === "delta") {
      list.sort((a, b) => (b.delta_plc50 == null ? -99 : b.delta_plc50) - (a.delta_plc50 == null ? -99 : a.delta_plc50));
    } else if (state.sortMode === "nodes") {
      list.sort((a, b) => b.n_nodes - a.n_nodes || b.n_edges - a.n_edges);
    } else if (state.sortMode === "tox") {
      list.sort((a, b) => (b.g0_plc50 || 0) - (a.g0_plc50 || 0));
    } else {
      list.sort((a, b) => a.name.localeCompare(b.name, "pt-BR"));
    }
    return list;
  }

  function renderExplorerList() {
    const items = getFilteredExplorerCompounds();
    document.getElementById("compound-count-lbl").textContent =
      `Exibindo ${items.length} de ${DATA.compounds.length} compostos`;
    if (!items.some(c => c.id === state.selectedCompoundId)) {
      state.selectedCompoundId = items.length ? items[0].id : null;
      state.selectedNodeId = "N000";
      state.selectedEdgeIdx = null;
    }
    const listEl = document.getElementById("compound-list");
    if (!items.length) {
      listEl.innerHTML = `<div style="padding:12px;font-size:0.84rem;color:var(--text-soft);">Nenhum composto corresponde aos filtros aplicados.</div>`;
      renderSelectedCompound();
      return;
    }
    listEl.innerHTML = items.map(c => {
      const act = c.id === state.selectedCompoundId ? "active" : "";
      const noTpTag = !c.has_tps ? `<span class="tag-notp">0 produtos</span>` : "";
      const escTag = c.risk_escalated ? `<span class="tag-esc">Escalada</span>` : "";
      return `<div class="compound-item ${act}" data-cid="${esc(c.id)}">
        <div class="ci-top"><span>${esc(c.name)} ${escTag} ${noTpTag}</span>${riskBadge(c.peak_tp_risk || c.g0_risk)}</div>
        <div class="ci-meta"><span>CASRN: ${esc(c.casrn || "Indisponível")}</span><span>${c.n_nodes} ${c.n_nodes === 1 ? "nó" : "nós"} · ${c.n_edges} ${c.n_edges === 1 ? "aresta" : "arestas"}</span></div>
      </div>`;
    }).join("");

    listEl.querySelectorAll(".compound-item").forEach(el => {
      el.addEventListener("click", () => {
        state.selectedCompoundId = el.dataset.cid;
        state.selectedNodeId = "N000";
        state.selectedEdgeIdx = null;
        state.zoom = 1.0;
        renderExplorerList();
      });
    });
    renderSelectedCompound();
  }

  function renderSelectedCompound() {
    const comp = DATA.compounds.find(c => c.id === state.selectedCompoundId);
    if (!comp) {
      document.getElementById("sel-title").textContent = "Nenhum composto selecionado";
      document.getElementById("sel-subtitle").textContent = "";
      document.getElementById("sel-badges").innerHTML = "";
      document.getElementById("sel-kpis").innerHTML = "";
      document.getElementById("sel-alerts").innerHTML = "";
      document.getElementById("graph-svg-container").innerHTML = "";
      document.getElementById("inspector-panel").innerHTML = "";
      document.getElementById("sel-nodes-table").innerHTML = "";
      document.getElementById("sel-edges-table").innerHTML = "";
      return;
    }

    document.getElementById("sel-title").textContent = comp.name;
    document.getElementById("sel-subtitle").textContent =
      `CASRN: ${comp.casrn || "Indisponível"} | DTXSID: ${comp.dtxsid || "Indisponível"} | InChIKey: ${comp.inchikey || "Indisponível"}`;

    document.getElementById("sel-badges").innerHTML = [
      riskBadge(comp.g0_risk),
      adBadge(comp.ad_status),
      comp.risk_escalated
        ? `<span class="risk-badge risk-CRITICAL">Amplificação Tóxica (${esc(riskLabel(comp.g0_risk))} &rarr; ${esc(riskLabel(comp.peak_tp_risk))})</span>`
        : ""
    ].join("");

    const kpis = [
      {
        l: "Estrutura da Cascata",
        v: `${comp.n_nodes} ${comp.n_nodes === 1 ? "nó" : "nós"} / ${comp.n_edges} ${comp.n_edges === 1 ? "aresta" : "arestas"}`,
        sub: comp.has_tps ? `${comp.n_nodes - 1} produtos de transformação (até G${comp.max_generation})` : "Apenas composto precursor (G0)"
      },
      {
        l: "Toxicidade Precursor (G0)",
        v: `${fmt(comp.g0_plc50, 2)} ± ${fmt(comp.g0_std, 2)}`,
        sub: `LC50 = ${fmt(comp.g0_lc50, 2)} mg/L (${riskLabel(comp.g0_risk)})`
      },
      {
        l: comp.has_tps ? "Metabólito Mais Tóxico" : "Produtos de Transformação",
        v: comp.has_tps ? `pLC50 ${fmt(comp.peak_tp_plc50, 2)}` : "0 produtos",
        sub: comp.has_tps
          ? `ΔpLC50 = ${comp.delta_plc50 >= 0 ? "+" : ""}${fmt(comp.delta_plc50, 2)} (${riskLabel(comp.peak_tp_risk)})`
          : "Sem rotas comprovadas sob as regras ativas"
      },
      {
        l: "Referências 48 h (Daphnia magna)",
        v: comp.ecotox_experimental_pLC50 != null ? `ECOTOX ${fmt(comp.ecotox_experimental_pLC50, 2)}` : "ECOTOX Indisponível",
        sub: comp.test_daphnia_48h_pLC50 != null
          ? `US EPA T.E.S.T.: ${fmt(comp.test_daphnia_48h_pLC50, 2)}`
          : (comp.ecotox_n_records ? `${comp.ecotox_n_records} registros experimentais` : "Sem registro 48 h não-censurado")
      }
    ];
    document.getElementById("sel-kpis").innerHTML = kpis.map(k =>
      `<div class="kpi-card" style="padding:12px 14px;"><div class="kpi-label">${esc(k.l)}</div><div class="kpi-val" style="font-size:1.22rem;">${esc(k.v)}</div><div class="kpi-sub">${esc(k.sub)}</div></div>`
    ).join("");

    let alertHtml = "";
    if (!comp.has_tps) {
      alertHtml = `<div class="alert-notp"><strong>Sem produtos de transformação comprovados:</strong> <b>${esc(comp.name)}</b> apresenta exclusivamente o composto precursor (<code>1 nó / 0 arestas / 0 produtos</code>) sob as ${DATA.summary.total_active_rules} regras SMARTS/SMIRKS ativas e os dados disponíveis. Sua predição em <em>Daphnia magna</em> (48 h) é exibida integralmente sem fabricação de rotas.</div>`;
    } else if (comp.risk_escalated) {
      alertHtml = `<div class="alert-esc"><strong>Alerta de amplificação tóxica:</strong> pelo menos um produto de transformação de <b>${esc(comp.name)}</b> eleva a classificação aguda GHS/EPA de <b>${esc(riskLabel(comp.g0_risk))}</b> para <b>${esc(riskLabel(comp.peak_tp_risk))}</b> (&Delta;pLC50 = +${fmt(comp.delta_plc50, 2)}).</div>`;
    }
    document.getElementById("sel-alerts").innerHTML = alertHtml;

    renderGraphSvg(comp);
    renderInspector(comp);
    renderCompoundTables(comp);
  }

  function renderGraphSvg(comp) {
    const byGen = { 0: [], 1: [], 2: [] };
    comp.nodes.forEach(n => {
      const g = Math.min(2, Math.max(0, n.generation || 0));
      byGen[g].push(n);
    });
    const activeGens = [0, 1, 2].filter(g => byGen[g].length > 0);
    const maxPerCol = Math.max(1, ...activeGens.map(g => byGen[g].length));
    const baseW = Math.max(680, activeGens.length * 290 + 140);
    const baseH = Math.max(460, maxPerCol * 74 + 90);
    const W = Math.round(baseW * state.zoom);
    const H = Math.round(baseH * state.zoom);

    const pos = {};
    activeGens.forEach((g, colIdx) => {
      const colNodes = byGen[g];
      const cx = activeGens.length === 1 ? baseW / 2 : 135 + colIdx * ((baseW - 270) / (activeGens.length - 1));
      const stepY = (baseH - 90) / (colNodes.length + 1);
      colNodes.forEach((n, rowIdx) => {
        pos[n.id] = { x: cx, y: 55 + (rowIdx + 1) * stepY };
      });
    });

    let svg = `<svg width="${W}" height="${H}" viewBox="0 0 ${baseW} ${baseH}" style="display:block;">`;
    svg += `<defs>`;
    Object.entries(PATHWAY_COLORS).forEach(([pw, col]) => {
      svg += `<marker id="arr-${pw}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="${col}"/></marker>`;
    });
    svg += `</defs>`;

    activeGens.forEach((g, colIdx) => {
      const cx = activeGens.length === 1 ? baseW / 2 : 135 + colIdx * ((baseW - 270) / (activeGens.length - 1));
      const gName = g === 0 ? "G0 — Precursor" : `G${g} — Metabólitos (${byGen[g].length})`;
      svg += `<text x="${cx}" y="24" text-anchor="middle" font-size="12" font-weight="700" fill="#64748b">${esc(gName)}</text>`;
    });

    comp.edges.forEach((e, idx) => {
      const p1 = pos[e.source], p2 = pos[e.target];
      if (!p1 || !p2) return;
      const col = PATHWAY_COLORS[e.pathway_type] || "#64748b";
      const isSel = state.selectedEdgeIdx === idx;
      const dx = p2.x - p1.x, dy = p2.y - p1.y;
      const dist = Math.hypot(dx, dy) || 1;
      const rPad = 24;
      const x1 = p1.x + (dx / dist) * rPad;
      const y1 = p1.y + (dy / dist) * rPad;
      const x2 = p2.x - (dx / dist) * (rPad + 4);
      const y2 = p2.y - (dy / dist) * (rPad + 4);
      const mx = (x1 + x2) / 2;
      const my = (y1 + y2) / 2 - (dx === 0 ? 0 : 12);
      const tip = `<b>${esc(e.source)} &rarr; ${esc(e.target)}</b><br>Via: ${esc(pwLabel(e.pathway_type))}<br>Regra: ${esc(e.rule_name)}<br>Probabilidade: ${fmt(e.step_prob_mean, 2)}${e.cts_production_pct != null ? `<br>Produção empírica CTS: ${fmt(e.cts_production_pct, 1)}%` : ""}`;
      svg += `<path d="M ${x1.toFixed(1)} ${y1.toFixed(1)} Q ${mx.toFixed(1)} ${my.toFixed(1)} ${x2.toFixed(1)} ${y2.toFixed(1)}" fill="none" stroke="${col}" stroke-width="${isSel ? 3.8 : 2}" opacity="${isSel ? 1 : 0.78}" marker-end="url(#arr-${e.pathway_type})" style="cursor:pointer;" class="edge-hit tip-target" data-eidx="${idx}" data-tip="${esc(tip)}"/>`;
      if (comp.edges.length <= 16 || isSel) {
        svg += `<text x="${mx.toFixed(1)}" y="${(my - 4).toFixed(1)}" text-anchor="middle" font-size="9.5" font-weight="700" fill="${col}">${esc(PATHWAY_SHORT[e.pathway_type] || e.pathway_type)} (${fmt(e.step_prob_mean, 2)})</text>`;
      }
    });

    comp.nodes.forEach(n => {
      const p = pos[n.id];
      if (!p) return;
      const col = RISK_COLORS[n.risk_level] || "#64748b";
      const isSel = state.selectedNodeId === n.id && state.selectedEdgeIdx === null;
      const shortLbl = n.generation === 0 ? comp.name : n.id;
      const tip = `<b>${esc(n.label)}</b> (${esc(n.id)} · G${n.generation})<br>pLC50: <b>${fmt(n.plc50_pred, 2)} &plusmn; ${fmt(n.uncertainty_std, 2)}</b><br>LC50: <b>${fmt(n.lc50_pred, 2)} mg/L</b> (${esc(riskLabel(n.risk_level))})<br>Probabilidade da rota: ${fmt(n.pathway_prob, 2)}`;

      svg += `<g class="node-hit tip-target" data-nid="${esc(n.id)}" data-tip="${esc(tip)}" style="cursor:pointer;">`;
      if (isSel) {
        svg += `<circle cx="${p.x}" cy="${p.y}" r="28" fill="none" stroke="#2563eb" stroke-width="3" stroke-dasharray="4,3"/>`;
      }
      if (n.generation === 0) {
        svg += `<polygon points="${p.x},${p.y - 22} ${p.x + 22},${p.y} ${p.x},${p.y + 22} ${p.x - 22},${p.y}" fill="${col}" stroke="#0f172a" stroke-width="2"/>`;
      } else {
        svg += `<circle cx="${p.x}" cy="${p.y}" r="18" fill="${col}" stroke="#0f172a" stroke-width="1.8"/>`;
      }
      svg += `<text x="${p.x}" y="${p.y + 4}" text-anchor="middle" font-size="9.5" font-weight="800" fill="#ffffff">${esc(n.id)}</text>`;
      svg += `<text x="${p.x}" y="${p.y + (n.generation === 0 ? 37 : 32)}" text-anchor="middle" font-size="10.5" font-weight="700" fill="#0f172a">${esc(shortLbl.length > 22 ? shortLbl.slice(0, 20) + "…" : shortLbl)}</text>`;
      svg += `<text x="${p.x}" y="${p.y + (n.generation === 0 ? 50 : 44)}" text-anchor="middle" font-size="9.5" fill="#475569">pLC50 ${fmt(n.plc50_pred, 2)} · P=${fmt(n.pathway_prob, 2)}</text>`;
      svg += `</g>`;
    });

    svg += `</svg>`;
    const container = document.getElementById("graph-svg-container");
    container.innerHTML = svg;
    bindSvgTips(container);

    container.querySelectorAll(".node-hit").forEach(el => {
      el.addEventListener("click", () => {
        state.selectedNodeId = el.dataset.nid;
        state.selectedEdgeIdx = null;
        renderGraphSvg(comp);
        renderInspector(comp);
        renderCompoundTables(comp);
      });
    });
    container.querySelectorAll(".edge-hit").forEach(el => {
      el.addEventListener("click", () => {
        state.selectedEdgeIdx = Number(el.dataset.eidx);
        renderGraphSvg(comp);
        renderInspector(comp);
        renderCompoundTables(comp);
      });
    });
  }

  function renderInspector(comp) {
    const panel = document.getElementById("inspector-panel");
    if (state.selectedEdgeIdx !== null && comp.edges[state.selectedEdgeIdx]) {
      const e = comp.edges[state.selectedEdgeIdx];
      const src = comp.nodes.find(n => n.id === e.source);
      const tgt = comp.nodes.find(n => n.id === e.target);
      panel.innerHTML = `
        <h3>Aresta Selecionada: ${esc(e.source)} &rarr; ${esc(e.target)}</h3>
        <div class="mol-canvas">${tgt ? renderMolecule2DSvg(tgt.inchikey) : ""}</div>
        <div class="kv-list">
          <div class="kv-k">Via Ambiental</div><div class="kv-v"><b>${esc(pwLabel(e.pathway_type))}</b> (G${e.generation})</div>
          <div class="kv-k">Código da Regra</div><div class="kv-v"><span class="mono">${esc(e.rule_id)}</span></div>
          <div class="kv-k">Reação</div><div class="kv-v">${esc(e.rule_name)}</div>
          <div class="kv-k">Prob. Bayesiana</div><div class="kv-v"><b>${fmt(e.step_prob_mean, 3)}</b> [${fmt(e.step_prob_ci_low, 3)}; ${fmt(e.step_prob_ci_high, 3)}]</div>
          <div class="kv-k">Produção CTS</div><div class="kv-v">${e.cts_production_pct != null ? `${fmt(e.cts_production_pct, 1)}% (média empírica)` : "Não aplicável"}</div>
          <div class="kv-k">Reagente</div><div class="kv-v">${src ? `${esc(src.label)} (pLC50 ${fmt(src.plc50_pred, 2)})` : esc(e.source)}</div>
          <div class="kv-k">Produto</div><div class="kv-v">${tgt ? `${esc(tgt.label)} (pLC50 ${fmt(tgt.plc50_pred, 2)}) ${riskBadge(tgt.risk_level)}` : esc(e.target)}</div>
        </div>
      `;
      return;
    }

    const n = comp.nodes.find(x => x.id === state.selectedNodeId) || comp.nodes[0];
    if (!n) {
      panel.innerHTML = "";
      return;
    }
    panel.innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;margin-bottom:8px;">
        <h3 style="margin:0;">Nó ${esc(n.id)} (${n.generation === 0 ? "Precursor G0" : "Metabólito G" + n.generation})</h3>
        ${riskBadge(n.risk_level)}
      </div>
      <div class="mol-canvas">${renderMolecule2DSvg(n.inchikey)}</div>
      <div class="kv-list">
        <div class="kv-k">Identificador</div><div class="kv-v"><b>${esc(n.label)}</b></div>
        <div class="kv-k">pLC50 (&plusmn;&sigma;)</div><div class="kv-v"><b>${fmt(n.plc50_pred, 3)} &plusmn; ${fmt(n.uncertainty_std, 3)}</b></div>
        <div class="kv-k">IC 95% pLC50</div><div class="kv-v">[${fmt(n.ci_low, 2)}; ${fmt(n.ci_high, 2)}]</div>
        <div class="kv-k">LC50 (mg/L)</div><div class="kv-v"><b>${fmt(n.lc50_pred, 3)} mg/L</b></div>
        <div class="kv-k">Prob. da Rota</div><div class="kv-v">${fmt(n.pathway_prob, 3)} [${fmt(n.pathway_prob_ci_low, 3)}; ${fmt(n.pathway_prob_ci_high, 3)}]</div>
        <div class="kv-k">Massa Molar / LogP</div><div class="kv-v">${fmt(n.mw, 1)} Da / ${fmt(n.logp, 2)}</div>
        <div class="kv-k">TPSA / pKa</div><div class="kv-v">${fmt(n.tpsa, 1)} Å² / ${n.pka != null ? fmt(n.pka, 2) : "Indisponível"}</div>
        <div class="kv-k">Solubilidade</div><div class="kv-v">${n.cts_ws_mg_L != null ? fmt(n.cts_ws_mg_L, 2) + " mg/L" : (n.ws != null ? n.ws.toExponential(2) + " mol/L" : "Indisponível")}</div>
        <div class="kv-k">InChIKey</div><div class="kv-v"><span class="mono">${esc(n.inchikey)}</span></div>
        <div class="kv-k">SMILES</div><div class="kv-v"><span class="mono">${esc(n.smiles)}</span></div>
      </div>
    `;
  }

  function renderCompoundTables(comp) {
    let nh = `<table><thead><tr><th>Nó</th><th>Geração</th><th>Identificador</th><th>pLC50 &plusmn; &sigma;</th><th>LC50 (mg/L)</th><th>Prob. Rota</th><th>Risco GHS/EPA</th></tr></thead><tbody>`;
    comp.nodes.forEach(n => {
      const sel = state.selectedNodeId === n.id && state.selectedEdgeIdx === null ? "selected-row" : "";
      nh += `<tr class="clickable ${sel}" data-nid="${esc(n.id)}"><td><b>${esc(n.id)}</b></td><td>G${n.generation}</td><td>${esc(n.label)}</td><td>${fmt(n.plc50_pred, 2)} &plusmn; ${fmt(n.uncertainty_std, 2)}</td><td>${fmt(n.lc50_pred, 2)}</td><td>${fmt(n.pathway_prob, 2)}</td><td>${riskBadge(n.risk_level)}</td></tr>`;
    });
    nh += `</tbody></table>`;
    const nt = document.getElementById("sel-nodes-table");
    nt.innerHTML = nh;
    nt.querySelectorAll("tr[data-nid]").forEach(tr => {
      tr.addEventListener("click", () => {
        state.selectedNodeId = tr.dataset.nid;
        state.selectedEdgeIdx = null;
        renderGraphSvg(comp);
        renderInspector(comp);
        renderCompoundTables(comp);
      });
    });

    const et = document.getElementById("sel-edges-table");
    if (!comp.edges.length) {
      et.innerHTML = `<div style="padding:14px;font-size:0.84rem;color:var(--text-soft);">Nenhuma aresta registrada — apenas o composto precursor está presente sob o conjunto atual de regras.</div>`;
      return;
    }
    let eh = `<table><thead><tr><th>Transição</th><th>Via Ambiental</th><th>Regra SMARTS/SMIRKS</th><th>Probabilidade</th><th>Produção CTS</th></tr></thead><tbody>`;
    comp.edges.forEach((e, idx) => {
      const sel = state.selectedEdgeIdx === idx ? "selected-row" : "";
      eh += `<tr class="clickable ${sel}" data-eidx="${idx}"><td><b>${esc(e.source)} &rarr; ${esc(e.target)}</b></td><td>${esc(pwLabel(e.pathway_type))}</td><td>${esc(e.rule_name)}</td><td>${fmt(e.step_prob_mean, 2)}</td><td>${e.cts_production_pct != null ? fmt(e.cts_production_pct, 1) + "%" : "—"}</td></tr>`;
    });
    eh += `</tbody></table>`;
    et.innerHTML = eh;
    et.querySelectorAll("tr[data-eidx]").forEach(tr => {
      tr.addEventListener("click", () => {
        state.selectedEdgeIdx = Number(tr.dataset.eidx);
        renderGraphSvg(comp);
        renderInspector(comp);
        renderCompoundTables(comp);
      });
    });
  }

  document.getElementById("cascade-filter-btns").querySelectorAll("button").forEach(btn => {
    btn.addEventListener("click", () => {
      state.cascadeFilter = btn.dataset.mode;
      document.getElementById("cascade-filter-btns").querySelectorAll("button").forEach(b => b.classList.toggle("active", b === btn));
      renderExplorerList();
    });
  });
  document.getElementById("risk-filter").addEventListener("change", e => {
    state.riskFilter = e.target.value;
    renderExplorerList();
  });
  document.getElementById("pathway-filter").addEventListener("change", e => {
    state.pathwayFilter = e.target.value;
    renderExplorerList();
  });
  document.getElementById("sort-select").addEventListener("change", e => {
    state.sortMode = e.target.value;
    renderExplorerList();
  });
  document.getElementById("search-input").addEventListener("input", e => {
    state.searchText = e.target.value;
    renderExplorerList();
  });
  document.getElementById("btn-zoom-in").addEventListener("click", () => {
    state.zoom = Math.min(2.2, state.zoom + 0.2);
    renderSelectedCompound();
  });
  document.getElementById("btn-zoom-out").addEventListener("click", () => {
    state.zoom = Math.max(0.6, state.zoom - 0.2);
    renderSelectedCompound();
  });
  document.getElementById("btn-zoom-reset").addEventListener("click", () => {
    state.zoom = 1.0;
    renderSelectedCompound();
  });
  document.getElementById("btn-view-in-3d").addEventListener("click", () => {
    if (!state.selectedCompoundId) return;
    state3d.scope = "ALL";
    state3d.risk = "ALL";
    state3d.highlightCid = state.selectedCompoundId;
    state3d.selectedPointKey = `${state.selectedCompoundId}::${state.selectedNodeId || "N000"}`;
    document.getElementById("scope-3d").value = "ALL";
    document.getElementById("risk-3d").value = "ALL";
    document.getElementById("highlight-3d").value = state.selectedCompoundId;
    switchTab("tab-3d");
    renderInspector3D();
  });

  function openCompoundInExplorer(cid, nid) {
    state.cascadeFilter = "ALL";
    state.riskFilter = "ALL";
    state.pathwayFilter = "ALL";
    state.searchText = "";
    state.selectedCompoundId = cid;
    state.selectedNodeId = nid || "N000";
    state.selectedEdgeIdx = null;
    state.zoom = 1.0;
    document.getElementById("risk-filter").value = "ALL";
    document.getElementById("pathway-filter").value = "ALL";
    document.getElementById("search-input").value = "";
    document.getElementById("cascade-filter-btns").querySelectorAll("button").forEach(b =>
      b.classList.toggle("active", b.dataset.mode === "ALL")
    );
    renderExplorerList();
    switchTab("tab-explorer");
  }

  function getPanoramaItems() {
    const f = state.panoramaFilter;
    return DATA.compounds.filter(c => {
      if (f === "ALL") return true;
      if (f === "WITH_TP") return c.has_tps;
      if (f === "NO_TP") return !c.has_tps;
      if (f === "ESCALATED") return c.risk_escalated;
      return (c.pathway_counts[f] || 0) > 0;
    });
  }

  function renderPanorama() {
    const items = getPanoramaItems();
    const nTp = items.filter(c => c.has_tps).length;
    const nNoTp = items.length - nTp;
    const nEsc = items.filter(c => c.risk_escalated).length;
    const totNodes = items.reduce((a, c) => a + c.n_nodes, 0);
    const totEdges = items.reduce((a, c) => a + c.n_edges, 0);

    document.getElementById("panorama-kpis").innerHTML = [
      { l: "Compostos na Seleção", v: items.length, sub: `De ${DATA.summary.total_compounds} compostos consolidados` },
      { l: "Cascata Ativa / Apenas Precursor", v: `${nTp} / ${nNoTp}`, sub: nNoTp ? `${nNoTp} sem produtos comprovados` : "Todos com transformação ativa" },
      { l: "Amplificações de Risco", v: nEsc, sub: "Elevação de classe GHS/EPA em metabólitos" },
      { l: "Espaço Químico Gerado", v: `${totNodes} / ${totEdges.toLocaleString("pt-BR")}`, sub: "Nós únicos / arestas dirigidas" }
    ].map(k =>
      `<div class="kpi-card"><div class="kpi-label">${esc(k.l)}</div><div class="kpi-val">${esc(k.v)}</div><div class="kpi-sub">${esc(k.sub)}</div></div>`
    ).join("");

    renderPanoramaBarsSvg(items);
    renderPanoramaShiftSvg(items);
    renderPathwaysSvg(items);
    renderPhyschemSvg(items);
    renderPanoramaTable(items);
  }

  function renderPanoramaBarsSvg(items) {
    const sorted = [...items].sort((a, b) => b.n_nodes - a.n_nodes || b.n_edges - a.n_edges);
    const rowH = 22, ml = 165, mr = 75, mt = 14, mb = 28;
    const W = 620, H = Math.max(200, mt + mb + sorted.length * rowH);
    const pw = W - ml - mr;
    const maxN = Math.max(10, ...sorted.map(c => c.n_nodes));
    let svg = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;">`;
    sorted.forEach((c, i) => {
      const y = mt + i * rowH;
      const lbl = c.name.length > 22 ? c.name.slice(0, 20) + "…" : c.name;
      svg += `<text x="${ml - 8}" y="${y + 14}" text-anchor="end" font-size="10.5" font-weight="600" fill="#0f172a" style="cursor:pointer;" class="jump-comp" data-cid="${esc(c.id)}">${esc(lbl)}</text>`;
      let x = ml;
      ["CRITICAL", "HIGH", "MODERATE", "LOW"].forEach(rk => {
        const cnt = c.risk_counts[rk] || 0;
        if (!cnt) return;
        const bw = (cnt / maxN) * pw;
        const tip = `<b>${esc(c.name)}</b><br>${esc(riskLabel(rk))}: <b>${cnt}</b> ${cnt === 1 ? "nó" : "nós"}<br>Total: ${c.n_nodes} nós, ${c.n_edges} arestas`;
        svg += `<rect x="${x.toFixed(1)}" y="${y + 4}" width="${Math.max(2, bw).toFixed(1)}" height="13" fill="${RISK_COLORS[rk]}" style="cursor:pointer;" class="jump-comp tip-target" data-cid="${esc(c.id)}" data-tip="${esc(tip)}"/>`;
        x += bw;
      });
      svg += `<text x="${(x + 6).toFixed(1)}" y="${y + 14}" font-size="10" fill="#475569">${c.n_nodes}n / ${c.n_edges}a</text>`;
    });
    svg += `</svg>`;
    const host = document.getElementById("chart-panorama-bars");
    host.innerHTML = svg;
    bindSvgTips(host);
    host.querySelectorAll(".jump-comp").forEach(el => el.addEventListener("click", () => openCompoundInExplorer(el.dataset.cid)));
  }

  function renderPanoramaShiftSvg(items) {
    const tItems = items.filter(c => c.has_tps && c.delta_plc50 != null).sort((a, b) => b.delta_plc50 - a.delta_plc50);
    if (!tItems.length) {
      document.getElementById("chart-panorama-shift").innerHTML = `<div style="padding:14px;font-size:0.84rem;color:var(--text-soft);">Nenhum composto com produtos de transformação nesta seleção.</div>`;
      return;
    }
    const rowH = 22, ml = 165, mr = 72, mt = 14, mb = 32;
    const W = 620, H = Math.max(200, mt + mb + tItems.length * rowH);
    const pw = W - ml - mr;
    const xmin = 2.5, xmax = 8.5;
    const sx = v => ml + ((Math.min(xmax, Math.max(xmin, v)) - xmin) / (xmax - xmin)) * pw;
    let svg = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;">`;
    [3, 4, 5, 6, 7, 8].forEach(t => {
      const gx = sx(t);
      svg += `<line x1="${gx}" y1="${mt}" x2="${gx}" y2="${H - mb}" stroke="#e2e8f0" stroke-width="1"/>`;
      svg += `<text x="${gx}" y="${H - 12}" text-anchor="middle" font-size="10" fill="#475569">${t}</text>`;
    });
    tItems.forEach((c, i) => {
      const y = mt + i * rowH + 11;
      const lbl = c.name.length > 22 ? c.name.slice(0, 20) + "…" : c.name;
      const xg0 = sx(c.g0_plc50), xtp = sx(c.peak_tp_plc50);
      const lcol = c.delta_plc50 > 0.05 ? "#dc2626" : c.delta_plc50 < -0.05 ? "#16a34a" : "#64748b";
      const tip = `<b>${esc(c.name)}</b><br>Precursor (G0): ${fmt(c.g0_plc50, 2)} (${esc(riskLabel(c.g0_risk))})<br>Metabólito de pico: ${fmt(c.peak_tp_plc50, 2)} (${esc(riskLabel(c.peak_tp_risk))})<br>&Delta;pLC50: <b>${c.delta_plc50 >= 0 ? "+" : ""}${fmt(c.delta_plc50, 2)}</b>`;
      svg += `<text x="${ml - 8}" y="${y + 3}" text-anchor="end" font-size="10.5" font-weight="600" fill="#0f172a" style="cursor:pointer;" class="jump-comp" data-cid="${esc(c.id)}">${esc(lbl)}</text>`;
      svg += `<line x1="${xg0}" y1="${y}" x2="${xtp}" y2="${y}" stroke="${lcol}" stroke-width="3" class="tip-target" data-tip="${esc(tip)}"/>`;
      svg += `<circle cx="${xg0}" cy="${y}" r="4.5" fill="#ffffff" stroke="${RISK_COLORS[c.g0_risk]}" stroke-width="2" class="tip-target" data-tip="${esc(tip)}"/>`;
      svg += `<circle cx="${xtp}" cy="${y}" r="5" fill="${RISK_COLORS[c.peak_tp_risk]}" stroke="#0f172a" stroke-width="1" style="cursor:pointer;" class="jump-comp tip-target" data-cid="${esc(c.id)}" data-tip="${esc(tip)}"/>`;
      svg += `<text x="${W - mr + 6}" y="${y + 3}" font-size="10" font-weight="700" fill="${lcol}">${c.delta_plc50 >= 0 ? "+" : ""}${fmt(c.delta_plc50, 2)}</text>`;
    });
    svg += `</svg>`;
    const host = document.getElementById("chart-panorama-shift");
    host.innerHTML = svg;
    bindSvgTips(host);
    host.querySelectorAll(".jump-comp").forEach(el => el.addEventListener("click", () => openCompoundInExplorer(el.dataset.cid)));
  }

  function renderPathwaysSvg(items) {
    const pwOrder = [
      ["envmicro", "Microbiana Ambiental"],
      ["photolysis", "Fotólise Direta"],
      ["oxidation", "Oxidação"],
      ["hydrolysis", "Hidrólise"]
    ];
    const stats = {};
    pwOrder.forEach(([k]) => { stats[k] = { tot: 0, g1: 0, g2: 0, CRITICAL: 0, HIGH: 0, MODERATE: 0, LOW: 0 }; });
    items.forEach(c => {
      const nmap = Object.fromEntries(c.nodes.map(n => [n.id, n]));
      c.edges.forEach(e => {
        const s = stats[e.pathway_type];
        if (!s) return;
        s.tot += 1;
        if (e.generation === 1) s.g1 += 1; else s.g2 += 1;
        const tgt = nmap[e.target];
        if (tgt && s[tgt.risk_level] != null) s[tgt.risk_level] += 1;
      });
    });
    const maxV = Math.max(10, ...pwOrder.map(([k]) => stats[k].tot));
    const W = 620, H = 240, ml = 152, mr = 115, mt = 18, mb = 24;
    const pw = W - ml - mr;
    const slot = (H - mt - mb) / pwOrder.length;
    let svg = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;">`;
    pwOrder.forEach(([k, lbl], i) => {
      const s = stats[k];
      const y = mt + i * slot + 10;
      svg += `<text x="${ml - 10}" y="${y + 17}" text-anchor="end" font-size="11.2" font-weight="700" fill="#0f172a">${lbl}</text>`;
      let x = ml;
      ["CRITICAL", "HIGH", "MODERATE", "LOW"].forEach(rk => {
        const cnt = s[rk];
        if (!cnt) return;
        const bw = (cnt / maxV) * pw;
        const tip = `<b>${lbl}</b><br>${esc(riskLabel(rk))}: <b>${cnt}</b> arestas<br>Total: ${s.tot} (G1: ${s.g1}, G2: ${s.g2})`;
        svg += `<rect x="${x.toFixed(1)}" y="${y}" width="${Math.max(2, bw).toFixed(1)}" height="24" fill="${RISK_COLORS[rk]}" class="tip-target" data-tip="${esc(tip)}"/>`;
        x += bw;
      });
      svg += `<text x="${(x + 8).toFixed(1)}" y="${y + 16}" font-size="10.2" font-weight="700" fill="#334155">${s.tot} (G1:${s.g1}, G2:${s.g2})</text>`;
    });
    svg += `</svg>`;
    const host = document.getElementById("chart-pathways");
    host.innerHTML = svg;
    bindSvgTips(host);
  }

  function renderPhyschemSvg(items) {
    const allMws = [];
    items.forEach(c => c.nodes.forEach(n => { if (n.mw != null) allMws.push(n.mw); }));
    const mwMax = Math.max(500, Math.ceil((Math.max(500, ...allMws)) / 100) * 100);
    const W = 620, H = 260, ml = 46, mr = 18, mt = 16, mb = 36;
    const pw = W - ml - mr, ph = H - mt - mb;
    const sx = mw => ml + (Math.min(mwMax, Math.max(0, mw)) / mwMax) * pw;
    const sy = lp => mt + ph - ((Math.min(8.0, Math.max(-3, lp)) + 3) / 11.0) * ph;
    let svg = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;">`;
    const mwStep = mwMax > 600 ? 200 : 100;
    for (let t = 0; t <= mwMax; t += mwStep) {
      const gx = sx(t);
      svg += `<line x1="${gx}" y1="${mt}" x2="${gx}" y2="${mt + ph}" stroke="#e2e8f0" stroke-width="1"/>`;
      svg += `<text x="${gx}" y="${mt + ph + 15}" text-anchor="middle" font-size="10" fill="#475569">${t}</text>`;
    }
    [-2, 0, 2, 4, 6, 8].forEach(t => {
      const gy = sy(t);
      svg += `<line x1="${ml}" y1="${gy}" x2="${W - mr}" y2="${gy}" stroke="#e2e8f0" stroke-width="1"/>`;
      svg += `<text x="${ml - 8}" y="${gy + 3}" text-anchor="end" font-size="10" fill="#475569">${t}</text>`;
    });
    svg += `<line x1="${ml}" y1="${mt}" x2="${ml}" y2="${mt + ph}" stroke="#475569" stroke-width="1.3"/>`;
    svg += `<line x1="${ml}" y1="${mt + ph}" x2="${W - mr}" y2="${mt + ph}" stroke="#475569" stroke-width="1.3"/>`;

    items.forEach(c => {
      c.nodes.forEach(n => {
        if (n.mw == null || n.logp == null) return;
        const cx = sx(n.mw), cy = sy(n.logp);
        const col = RISK_COLORS[n.risk_level] || "#64748b";
        const tip = `<b>${esc(c.name)}</b> · ${esc(n.id)} (G${n.generation})<br>Massa Molar: ${fmt(n.mw, 1)} Da | LogP: ${fmt(n.logp, 2)}<br>pLC50: ${fmt(n.plc50_pred, 2)} (${esc(riskLabel(n.risk_level))})`;
        if (n.generation === 0) {
          svg += `<polygon points="${cx},${cy - 5.5} ${cx + 5.5},${cy} ${cx},${cy + 5.5} ${cx - 5.5},${cy}" fill="${col}" stroke="#0f172a" stroke-width="1.1" class="tip-target" data-tip="${esc(tip)}"/>`;
        } else {
          svg += `<circle cx="${cx}" cy="${cy}" r="3.2" fill="${col}" opacity="0.82" class="tip-target" data-tip="${esc(tip)}"/>`;
        }
      });
    });
    svg += `<text x="${ml + pw / 2}" y="${H - 4}" text-anchor="middle" font-size="10.5" font-weight="700" fill="#334155">Massa Molar (Da)</text>`;
    svg += `</svg>`;
    const host = document.getElementById("chart-physchem");
    host.innerHTML = svg;
    bindSvgTips(host);
  }

  function renderPanoramaTable(items) {
    let html = `<table><thead><tr><th>Composto</th><th>CASRN</th><th>Nós / Arestas</th><th>Vias Ativas</th><th>Risco G0</th><th>pLC50 G0</th><th>Metabólito de Pico</th><th>&Delta;pLC50</th><th>Domínio (AD)</th><th>ECOTOX Exp.</th></tr></thead><tbody>`;
    items.forEach(c => {
      const pws = c.active_pathways.length
        ? c.active_pathways.map(p => PATHWAY_SHORT[p] || p).join(", ")
        : "Apenas precursor";
      html += `<tr class="clickable jump-comp" data-cid="${esc(c.id)}">
        <td><b>${esc(c.name)}</b>${!c.has_tps ? ` <span class="tag-notp">0 produtos</span>` : ""}</td>
        <td>${esc(c.casrn || "Indisponível")}</td>
        <td>${c.n_nodes} / ${c.n_edges}</td>
        <td>${esc(pws)}</td>
        <td>${riskBadge(c.g0_risk)}</td>
        <td>${fmt(c.g0_plc50, 2)}</td>
        <td>${c.has_tps ? `${fmt(c.peak_tp_plc50, 2)} ${riskBadge(c.peak_tp_risk)}` : "—"}</td>
        <td>${c.delta_plc50 != null ? `${c.delta_plc50 >= 0 ? "+" : ""}${fmt(c.delta_plc50, 2)}` : "—"}</td>
        <td>${adBadge(c.ad_status)}</td>
        <td>${c.ecotox_experimental_pLC50 != null ? fmt(c.ecotox_experimental_pLC50, 2) : "—"}</td>
      </tr>`;
    });
    html += `</tbody></table>`;
    const wrap = document.getElementById("panorama-table-wrap");
    wrap.innerHTML = html;
    wrap.querySelectorAll(".jump-comp").forEach(tr => tr.addEventListener("click", () => openCompoundInExplorer(tr.dataset.cid)));
  }

  document.getElementById("panorama-filter-btns").querySelectorAll("button").forEach(btn => {
    btn.addEventListener("click", () => {
      state.panoramaFilter = btn.dataset.filter;
      document.getElementById("panorama-filter-btns").querySelectorAll("button").forEach(b => b.classList.toggle("active", b === btn));
      renderPanorama();
    });
  });

  function renderAuditTab() {
    const s = DATA.summary;
    const src = DATA.data_audit_sources || {};
    const adTot = s.ad_node_totals || {};
    document.getElementById("audit-kpis").innerHTML = [
      { l: "Registros ECOTOX Consolidados", v: s.ecotox_unique_rows.toLocaleString("pt-BR"), sub: `${s.ecotox_duplicates_removed.toLocaleString("pt-BR")} duplicatas removidas` },
      { l: "Validação Sem Vazamento", v: `${s.inchikey_overlap} sobreposições`, sub: `Treino ${s.train_size} · Validação ${s.val_size} · Teste ${s.test_size}` },
      { l: "Regras SMARTS/SMIRKS Ativas", v: s.total_active_rules, sub: `${s.cts_photolysis_rules} fotólise + ${s.cts_hydrolysis_rules} hidrólise CTS validadas` },
      { l: "Domínio de Aplicabilidade (Nós)", v: `${adTot.IN_DOMAIN || 0} / ${s.total_nodes}`, sub: `Limítrofe: ${adTot.BORDERLINE || 0} · Fora: ${adTot.OUT_OF_DOMAIN || 0}` }
    ].map(k =>
      `<div class="kpi-card"><div class="kpi-label">${esc(k.l)}</div><div class="kpi-val" style="font-size:1.35rem;">${esc(k.v)}</div><div class="kpi-sub">${esc(k.sub)}</div></div>`
    ).join("");

    let rh = `<table><thead><tr><th>Via Ambiental</th><th>Situação</th><th>Regras Ativas</th><th>Arquivos Fonte</th></tr></thead><tbody>`;
    Object.entries(DATA.rules_audit || {}).forEach(([pw, info]) => {
      const files = info.files ? info.files.join(", ") : (info.file || "Indisponível");
      rh += `<tr><td><b>${esc(pwLabel(pw))}</b></td><td>${info.status === "ok" ? "Ativo e validado" : esc(info.status)}</td><td>${info.rule_count || 0}</td><td><span class="mono">${esc(files)}</span></td></tr>`;
    });
    rh += `</tbody></table>`;
    document.getElementById("audit-rules-table").innerHTML = rh;

    const rows = [
      ["US EPA ECOTOX (CSV)", `${((src.ecotox || {}).kept_rows || 0).toLocaleString("pt-BR")} registros válidos 48 h`, `${((src.ecotox || {}).unique_cas_kept || 0).toLocaleString("pt-BR")} CASRN únicos`],
      ["US EPA ECOTOX (Planilhas Aquáticas)", `${((src.ecotox_aquatic_xlsx || {}).kept_rows || 0).toLocaleString("pt-BR")} registros válidos 48 h`, `${(((src.ecotox_aquatic_xlsx || {}).dropped_reasons || {}).censored_operator || 0).toLocaleString("pt-BR")} valores censurados descartados`],
      ["Base QSAR Consolidada (48 h)", `${s.qsar_compounds.toLocaleString("pt-BR")} compostos válidos`, `${s.ecotox_unique_rows.toLocaleString("pt-BR")} registros experimentais deduplicados`],
      ["US EPA DSSTox / CompTox", `${((src.dsstox || {}).matched_unique_cas || 0).toLocaleString("pt-BR")}/${((src.dsstox || {}).requested_unique_cas || 0).toLocaleString("pt-BR")} CASRN resolvidos`, "Padronização de SMILES, InChIKey e massa molar"],
      ["ECHA IUCLID (ToxValDB)", `${((src.echa || {}).regulatory_metadata_compounds_matched || 0).toLocaleString("pt-BR")} compostos vinculados`, "Metadados regulatórios cruzados"],
      ["US EPA CTS (Transformação Ambiental)", `${s.cts_gentrans_files_scanned} arquivos processados`, `${s.cts_photolysis_rules} regras de fotólise + ${s.cts_hydrolysis_rules} de hidrólise validadas no RDKit`]
    ];
    let sh = `<table><thead><tr><th>Fonte Científica</th><th>Volume Integrado</th><th>Observação de Auditoria</th></tr></thead><tbody>`;
    rows.forEach(([a, b, c]) => { sh += `<tr><td><b>${esc(a)}</b></td><td>${esc(b)}</td><td>${esc(c)}</td></tr>`; });
    sh += `</tbody></table>`;
    document.getElementById("audit-sources-table").innerHTML = sh;

    const noTpComps = DATA.compounds.filter(c => !c.has_tps);
    let nh = `<table><thead><tr><th>Composto</th><th>CASRN</th><th>Estrutura no Grafo</th><th>pLC50 Predito (48 h)</th><th>LC50 (mg/L)</th><th>Risco GHS/EPA</th><th>Domínio (AD)</th></tr></thead><tbody>`;
    noTpComps.forEach(c => {
      nh += `<tr class="clickable jump-comp" data-cid="${esc(c.id)}"><td><b>${esc(c.name)}</b></td><td>${esc(c.casrn || "Indisponível")}</td><td>1 nó / 0 arestas</td><td>${fmt(c.g0_plc50, 2)} &plusmn; ${fmt(c.g0_std, 2)}</td><td>${fmt(c.g0_lc50, 2)}</td><td>${riskBadge(c.g0_risk)}</td><td>${adBadge(c.ad_status)}</td></tr>`;
    });
    nh += `</tbody></table>`;
    const notpEl = document.getElementById("audit-notp-table");
    notpEl.innerHTML = nh;
    notpEl.querySelectorAll(".jump-comp").forEach(tr => tr.addEventListener("click", () => openCompoundInExplorer(tr.dataset.cid)));
  }

  renderHeaderAndOverview();
  init3DControls();
  renderInspector3D();
  renderExplorerList();
  renderPanorama();
  renderAuditTab();
})();
</script>
</body>
</html>
"""


def build_interactive_html(
    output_path: Path = DEFAULT_OUTPUT,
    graphs_dir: Path = GRAPHS_DIR,
    reports_dir: Path = REPORTS_DIR,
    pilots_path: Path = PILOTS_PATH,
) -> Path:
    """Generate the self-contained interactive HTML dashboard from local pipeline outputs."""
    payload = collect_dashboard_payload(
        graphs_dir=graphs_dir,
        reports_dir=reports_dir,
        pilots_path=pilots_path,
    )
    payload_json = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    html = HTML_TEMPLATE.replace("__PAYLOAD_JSON__", payload_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html, encoding="utf-8")
    return output_path


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate self-contained interactive HTML dashboard from real pipeline outputs."
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--graphs-dir", type=Path, default=GRAPHS_DIR)
    parser.add_argument("--reports-dir", type=Path, default=REPORTS_DIR)
    parser.add_argument("--pilots-path", type=Path, default=PILOTS_PATH)
    args = parser.parse_args()

    out = build_interactive_html(
        output_path=args.output,
        graphs_dir=args.graphs_dir,
        reports_dir=args.reports_dir,
        pilots_path=args.pilots_path,
    )
    print(f"Generated {out.relative_to(REPO_ROOT)} ({out.stat().st_size / 1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
