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
            peak_tp_id = str(peak_tp["id"])
            peak_plc50 = float(peak_tp["plc50_pred"])
            peak_risk = str(peak_tp["risk_level"])
            peak_tp_prob = _round_opt(peak_tp.get("pathway_prob"), 4)
            weighted_num = sum(
                float(x["pathway_prob"]) * float(x["plc50_pred"])
                for x in tps
                if x.get("pathway_prob") is not None and float(x["pathway_prob"]) > 0
            )
            weighted_den = sum(
                float(x["pathway_prob"])
                for x in tps
                if x.get("pathway_prob") is not None and float(x["pathway_prob"]) > 0
            )
            weighted_tp_plc50 = round(weighted_num / weighted_den, 4) if weighted_den > 0 else None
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
            peak_tp_id = None
            peak_plc50 = None
            peak_risk = None
            peak_tp_prob = None
            weighted_tp_plc50 = None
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
                "node_ad_breakdown": ad_meta.get("node_ad_breakdown") or {},
                "n_nodes": len(nodes),
                "n_edges": len(edges),
                "max_generation": max_gen,
                "has_tps": len(edges) > 0 and len(tps) > 0,
                "g0_plc50": g0.get("plc50_pred"),
                "g0_lc50": g0.get("lc50_pred"),
                "g0_std": g0.get("uncertainty_std"),
                "g0_risk": g0.get("risk_level"),
                "peak_tp_id": peak_tp_id,
                "peak_tp_plc50": peak_plc50,
                "peak_tp_risk": peak_risk,
                "peak_tp_prob": peak_tp_prob,
                "weighted_tp_plc50": weighted_tp_plc50,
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


HTML_TEMPLATE = r"""<!DOCTYPE html>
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
  .canvas3d-stage {
    position: relative;
    width: 100%;
    height: clamp(320px, 56vh, 570px);
  }
  #canvas-3d {
    width: 100%;
    height: 100%;
    display: block;
    cursor: grab;
    touch-action: none;
  }
  .canvas3d-meta-bar {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 8px 14px;
    padding: 8px 14px;
    background: rgba(15, 23, 42, 0.94);
    border-top: 1px solid #334155;
  }
  .canvas3d-hint {
    background: rgba(30, 41, 59, 0.75);
    color: #cbd5e1;
    border: 1px solid rgba(148, 163, 184, 0.25);
    padding: 5px 10px;
    border-radius: 8px;
    font-size: 0.74rem;
    line-height: 1.35;
  }
  .canvas3d-legend-float {
    background: rgba(30, 41, 59, 0.82);
    color: #e2e8f0;
    border: 1px solid rgba(148, 163, 184, 0.25);
    padding: 6px 11px;
    border-radius: 8px;
    font-size: 0.74rem;
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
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
  .header-right {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 10px;
  }
  .lang-switch {
    display: inline-flex;
    align-items: center;
    background: rgba(15, 23, 42, 0.38);
    border: 1px solid rgba(255, 255, 255, 0.32);
    border-radius: 999px;
    padding: 3px;
    gap: 2px;
  }
  .lang-btn {
    border: none;
    background: transparent;
    color: #dbeafe;
    padding: 4px 11px;
    border-radius: 999px;
    font-size: 0.76rem;
    font-weight: 800;
    cursor: pointer;
    letter-spacing: 0.03em;
    transition: all 0.14s ease;
  }
  .lang-btn:hover { color: #ffffff; }
  .lang-btn.active {
    background: #ffffff;
    color: #0f172a;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.25);
  }
  .compare-shortcut {
    border: 1px solid rgba(56, 189, 248, 0.65);
    background: rgba(56, 189, 248, 0.18);
    color: #f8fafc;
    padding: 5px 12px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 700;
    cursor: pointer;
    transition: all 0.14s ease;
  }
  .compare-shortcut:hover {
    background: rgba(56, 189, 248, 0.32);
  }
  .mini-btn {
    border: 1px solid var(--border);
    background: var(--surface-2);
    color: var(--text);
    padding: 3px 8px;
    border-radius: 6px;
    font-size: 0.72rem;
    font-weight: 700;
    cursor: pointer;
    transition: all 0.12s;
  }
  .mini-btn:hover { border-color: var(--primary); color: var(--primary); }
  .mini-btn.pinned {
    background: #dbeafe;
    border-color: #3b82f6;
    color: #1d4ed8;
  }
  .action-btn-secondary {
    width: 100%;
    border: 1px solid var(--border);
    background: var(--surface-2);
    color: var(--text);
    padding: 8px 12px;
    border-radius: 8px;
    font-size: 0.81rem;
    font-weight: 700;
    cursor: pointer;
    margin-top: 8px;
    transition: all 0.15s;
  }
  .action-btn-secondary:hover { border-color: var(--primary); color: var(--primary); }
  .action-btn-secondary.pinned {
    background: #eff6ff;
    border-color: var(--primary);
    color: var(--primary-dark);
  }
  .csv-btn {
    border: 1px solid #0d9488;
    background: #0d9488;
    color: #ffffff;
    padding: 6px 12px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 700;
    cursor: pointer;
    transition: all 0.12s;
  }
  .csv-btn:hover { background: #0f766e; border-color: #0f766e; }
  .coords3d-bar {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(195px, 1fr));
    gap: 8px;
    padding: 10px 14px;
    background: #0f172a;
    border-top: 1px solid #334155;
    color: #e2e8f0;
    font-size: 0.75rem;
  }
  .coord-pill {
    background: rgba(30, 41, 59, 0.9);
    border: 1px solid #334155;
    border-radius: 8px;
    padding: 6px 10px;
  }
  .coord-pill strong { display: block; font-size: 0.71rem; letter-spacing: 0.03em; text-transform: uppercase; margin-bottom: 2px; }
  .lineage-panel {
    margin-top: 14px;
    border: 1px solid #bfdbfe;
    background: #f8fbff;
    border-radius: 10px;
    padding: 14px 16px;
  }
  .lineage-panel h3 {
    margin: 0 0 6px 0;
    font-size: 0.96rem;
    color: #1e3a8a;
  }
  .lineage-path-list {
    display: flex;
    flex-direction: column;
    gap: 8px;
    margin-top: 8px;
  }
  .lineage-path-item {
    background: #ffffff;
    border: 1px solid var(--border);
    border-left: 4px solid var(--primary);
    border-radius: 8px;
    padding: 9px 12px;
    font-size: 0.81rem;
  }
  .lineage-chain {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 6px;
    margin-bottom: 5px;
    font-weight: 700;
  }
  .lineage-node-chip {
    display: inline-block;
    padding: 2px 7px;
    border-radius: 5px;
    background: var(--surface-2);
    border: 1px solid var(--border);
    font-size: 0.76rem;
  }
  .lineage-node-chip.current {
    background: #dbeafe;
    border-color: #2563eb;
    color: #1e3a8a;
  }
  .lineage-step-chip {
    font-size: 0.73rem;
    font-weight: 600;
    color: var(--text-muted);
    background: #f1f5f9;
    padding: 2px 6px;
    border-radius: 999px;
  }
  .compare-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
    gap: 16px;
    margin-bottom: 18px;
  }
  .compare-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-top: 4px solid var(--primary);
    border-radius: var(--radius);
    padding: 16px;
    box-shadow: var(--shadow);
  }
  .compare-slot-empty {
    background: var(--surface-2);
    border: 2px dashed #cbd5e1;
    border-radius: var(--radius);
    padding: 28px 18px;
    text-align: center;
    color: var(--text-soft);
    font-size: 0.85rem;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    min-height: 280px;
  }
  .compare-picker-bar {
    display: grid;
    grid-template-columns: 1fr 1fr auto auto;
    gap: 10px;
    align-items: end;
    margin-bottom: 16px;
  }
  @media (max-width: 900px) {
    .compare-picker-bar { grid-template-columns: 1fr; }
  }
  .stat-strip {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-bottom: 10px;
  }
  .stat-chip {
    background: var(--surface-2);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 4px 10px;
    font-size: 0.76rem;
    font-weight: 700;
    color: var(--text-muted);
  }
  @keyframes tabReveal {
    from { opacity: 0; transform: translateY(6px); }
    to { opacity: 1; transform: translateY(0); }
  }
  .tab-panel.active {
    display: block;
    animation: tabReveal 0.22s ease-out;
  }
  .card, .kpi-card {
    transition: box-shadow 0.18s ease, border-color 0.18s ease, transform 0.16s ease;
  }
  .kpi-card:hover {
    border-color: #cbd5e1;
    box-shadow: 0 4px 12px rgba(15, 23, 42, 0.06);
  }
  .compound-item {
    border-left: 3px solid transparent;
  }
  .compound-item.ci-risk-CRITICAL { border-left-color: var(--crit); }
  .compound-item.ci-risk-HIGH { border-left-color: var(--high); }
  .compound-item.ci-risk-MODERATE { border-left-color: var(--mod); }
  .compound-item.ci-risk-LOW { border-left-color: var(--low); }
  .card-risk-CRITICAL { border-top: 3px solid var(--crit); }
  .card-risk-HIGH { border-top: 3px solid var(--high); }
  .card-risk-MODERATE { border-top: 3px solid var(--mod); }
  .card-risk-LOW { border-top: 3px solid var(--low); }
  .dimmed-el {
    opacity: 0.2 !important;
    transition: opacity 0.18s ease;
  }
  .focused-el {
    opacity: 1 !important;
    transition: opacity 0.18s ease;
  }
  .copy-inline {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    flex-wrap: wrap;
  }
  .copy-btn {
    border: 1px solid var(--border);
    background: #ffffff;
    color: var(--text-muted);
    padding: 2px 7px;
    border-radius: 5px;
    font-size: 0.69rem;
    font-weight: 700;
    cursor: pointer;
    transition: all 0.14s ease;
  }
  .copy-btn:hover {
    border-color: var(--primary);
    color: var(--primary);
    background: #eff6ff;
  }
  .copy-btn.copied {
    border-color: #16a34a;
    color: #15803d;
    background: #dcfce7;
  }
  .toast-notify {
    position: fixed;
    right: 22px;
    bottom: 22px;
    background: #0f172a;
    color: #f8fafc;
    border: 1px solid rgba(56, 189, 248, 0.45);
    border-left: 4px solid #38bdf8;
    padding: 10px 16px;
    border-radius: 10px;
    font-size: 0.82rem;
    font-weight: 600;
    box-shadow: 0 10px 28px rgba(15, 23, 42, 0.28);
    z-index: 1200;
    opacity: 0;
    transform: translateY(12px);
    pointer-events: none;
    transition: opacity 0.2s ease, transform 0.2s ease;
  }
  .toast-notify.show {
    opacity: 1;
    transform: translateY(0);
  }
  .matrix-table {
    width: 100%;
    border-collapse: separate;
    border-spacing: 5px;
    font-size: 0.8rem;
  }
  .matrix-table th {
    background: transparent;
    border: none;
    text-align: center;
    padding: 4px 6px;
    font-size: 0.72rem;
  }
  .matrix-table th.row-hdr { text-align: right; padding-right: 8px; }
  .matrix-cell {
    text-align: center;
    padding: 11px 8px;
    border-radius: 8px;
    border: 1px solid var(--border);
    cursor: pointer;
    font-weight: 800;
    transition: transform 0.14s ease, box-shadow 0.14s ease, opacity 0.16s ease;
  }
  .matrix-cell:hover {
    transform: translateY(-1px);
    box-shadow: 0 3px 10px rgba(15, 23, 42, 0.12);
  }
  .matrix-cell.active-cell {
    outline: 2.5px solid #1d4ed8;
    outline-offset: 1px;
  }
  .matrix-cell.dim-cell { opacity: 0.35; }
  .matrix-cell small {
    display: block;
    font-size: 0.68rem;
    font-weight: 600;
    opacity: 0.85;
  }
  .matrix-detail-list {
    margin-top: 12px;
    padding: 10px 12px;
    border-radius: 9px;
    background: var(--surface-2);
    border: 1px solid var(--border);
    font-size: 0.8rem;
  }
  .sim-controls {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 14px;
    padding: 12px 14px;
    background: var(--surface-2);
    border: 1px solid var(--border);
    border-radius: 10px;
    margin-bottom: 14px;
  }
  .sim-slider-wrap {
    flex: 1 1 260px;
    min-width: 220px;
  }
  .sim-slider {
    width: 100%;
    accent-color: var(--primary);
    cursor: pointer;
  }
  .sim-check {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    font-size: 0.81rem;
    font-weight: 700;
    color: var(--text);
    cursor: pointer;
    background: #ffffff;
    border: 1px solid var(--border);
    padding: 6px 12px;
    border-radius: 999px;
  }
  .synergy-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 12px;
    margin-bottom: 14px;
  }
  .synergy-box {
    background: #f8fafc;
    border: 1px solid var(--border);
    border-left: 4px solid var(--primary);
    border-radius: 10px;
    padding: 12px 14px;
  }
  .synergy-box.teal { border-left-color: var(--teal); }
  .synergy-box.purple { border-left-color: var(--purple); }
  .synergy-box.amber { border-left-color: var(--mod); }
  .synergy-k { font-size: 0.72rem; font-weight: 700; text-transform: uppercase; color: var(--text-soft); }
  .synergy-v { font-size: 1.25rem; font-weight: 800; color: var(--text); margin: 3px 0; }
  .synergy-s { font-size: 0.78rem; color: var(--text-muted); }
  .pres-btn {
    border: 1px solid rgba(255, 255, 255, 0.38);
    background: rgba(255, 255, 255, 0.12);
    color: #f8fafc;
    padding: 5px 12px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 700;
    cursor: pointer;
    transition: all 0.14s ease;
  }
  .pres-btn:hover { background: rgba(255, 255, 255, 0.24); }
  .pres-btn.active {
    background: #38bdf8;
    border-color: #38bdf8;
    color: #0f172a;
  }
  body.presentation-mode header { padding: 12px 24px; }
  body.presentation-mode header p,
  body.presentation-mode .header-badges,
  body.presentation-mode footer { display: none; }
  body.presentation-mode main { max-width: 1720px; padding: 18px 28px 36px 28px; }
  body.presentation-mode .explorer-layout { grid-template-columns: 1fr; }
  body.presentation-mode .sidebar { display: none; }
  body.presentation-mode .card { padding: 22px 24px; box-shadow: 0 3px 14px rgba(15, 23, 42, 0.08); }
  body.presentation-mode .kpi-val { font-size: 1.8rem; }
  body.presentation-mode .stage3d-layout { grid-template-columns: 1fr 370px; }
  .svg-dl-wrap {
    display: flex;
    justify-content: flex-end;
    margin-bottom: 4px;
  }
  .svg-dl-btn {
    border: 1px solid var(--border);
    background: #ffffff;
    color: var(--text-soft);
    padding: 2px 9px;
    border-radius: 999px;
    font-size: 0.7rem;
    font-weight: 700;
    cursor: pointer;
    transition: all 0.14s ease;
  }
  .svg-dl-btn:hover {
    border-color: var(--primary);
    color: var(--primary);
    background: #eff6ff;
  }
  .quad-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
    gap: 8px;
    margin-bottom: 10px;
  }
  .quad-btn {
    text-align: left;
    border: 1px solid var(--border);
    background: var(--surface-2);
    border-radius: 8px;
    padding: 7px 10px;
    cursor: pointer;
    transition: all 0.14s ease;
  }
  .quad-btn:hover { border-color: var(--primary); }
  .quad-btn.active {
    background: #eff6ff;
    border-color: var(--primary);
    box-shadow: inset 3px 0 0 var(--primary);
  }
  .quad-btn strong { display: block; font-size: 0.74rem; color: var(--text); }
  .quad-btn span { font-size: 0.72rem; color: var(--text-soft); }
  .hub-badge {
    display: inline-block;
    padding: 2px 7px;
    border-radius: 999px;
    font-size: 0.69rem;
    font-weight: 700;
    background: #f3e8ff;
    color: #6b21a8;
    border: 1px solid #d8b4fe;
  }
  .late-peak-strip {
    margin-top: 10px;
    padding: 10px 12px;
    background: #fff7ed;
    border: 1px solid #fed7aa;
    border-left: 4px solid #ea580c;
    border-radius: 9px;
    font-size: 0.8rem;
  }
  .cases-bar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
    background: var(--surface);
    border: 1px solid var(--border);
    border-left: 4px solid var(--primary);
    border-radius: 10px;
    padding: 9px 14px;
    margin-bottom: 14px;
    box-shadow: var(--shadow);
  }
  .cases-bar-label {
    font-size: 0.74rem;
    font-weight: 800;
    color: var(--text-muted);
    text-transform: uppercase;
    letter-spacing: 0.03em;
    margin-right: 4px;
  }
  .case-pill {
    border: 1px solid #cbd5e1;
    background: #f8fafc;
    color: var(--text);
    padding: 5px 11px;
    border-radius: 999px;
    font-size: 0.77rem;
    font-weight: 700;
    cursor: pointer;
    transition: all 0.14s ease;
  }
  .case-pill:hover {
    border-color: var(--primary);
    background: #eff6ff;
    color: var(--primary-dark);
  }
  .case-pill.active {
    background: var(--primary);
    border-color: var(--primary);
    color: #ffffff;
  }
  .mix-chip-list {
    display: flex;
    flex-wrap: wrap;
    gap: 7px;
    margin: 10px 0 12px 0;
  }
  .mix-chip {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 10px;
    border-radius: 999px;
    background: #eff6ff;
    border: 1px solid #93c5fd;
    color: #1e3a8a;
    font-size: 0.78rem;
    font-weight: 700;
  }
  .mix-chip button {
    border: none;
    background: transparent;
    color: #1e3a8a;
    font-weight: 800;
    cursor: pointer;
    padding: 0 2px;
    font-size: 0.85rem;
  }
  .mix-chip button:hover { color: var(--crit); }
  .tu-slider-list {
    display: flex;
    flex-direction: column;
    gap: 10px;
    margin-bottom: 14px;
  }
  .tu-slider-row {
    display: grid;
    grid-template-columns: 185px 1fr 120px;
    gap: 12px;
    align-items: center;
    padding: 9px 12px;
    background: var(--surface-2);
    border: 1px solid var(--border);
    border-radius: 9px;
    font-size: 0.8rem;
  }
  @media (max-width: 760px) {
    .tu-slider-row { grid-template-columns: 1fr; gap: 6px; }
  }
  .tu-note {
    background: #f8fafc;
    border: 1px solid #cbd5e1;
    border-left: 4px solid #0284c7;
    border-radius: 8px;
    padding: 9px 13px;
    font-size: 0.8rem;
    color: var(--text-muted);
    margin-bottom: 14px;
  }
  footer {
    text-align: center;
    padding: 18px 20px;
    font-size: 0.8rem;
    color: var(--text-soft);
    border-top: 1px solid var(--border);
    background: var(--surface);
  }
  /* === UX/UI, Responsiveness (Desktop/Tablet/Mobile) & Accessibility Enhancements === */
  html, body {
    overflow-x: clip;
  }
  .skip-link {
    position: absolute;
    left: -9999px;
    top: 8px;
    z-index: 2000;
    background: #0f172a;
    color: #ffffff;
    padding: 10px 16px;
    border-radius: 8px;
    font-weight: 700;
    font-size: 0.85rem;
    text-decoration: none;
    border: 2px solid #38bdf8;
  }
  .skip-link:focus {
    left: 12px;
  }
  :focus-visible {
    outline: 2.5px solid var(--primary);
    outline-offset: 2px;
  }
  header :focus-visible,
  .stage-toolbar-dark :focus-visible {
    outline-color: #38bdf8;
  }
  .grid-2 > *,
  .explorer-layout > *,
  .stage3d-layout > *,
  .graph-workspace > *,
  .compare-grid > *,
  .card,
  .sidebar,
  .inspector-box {
    min-width: 0;
  }
  .kpi-grid {
    grid-template-columns: repeat(auto-fit, minmax(min(100%, 165px), 1fr));
  }
  .controls-bar {
    grid-template-columns: repeat(auto-fit, minmax(min(100%, 165px), 1fr));
  }
  .coords3d-bar {
    grid-template-columns: repeat(auto-fit, minmax(min(100%, 165px), 1fr));
  }
  .synergy-grid {
    grid-template-columns: repeat(auto-fit, minmax(min(100%, 185px), 1fr));
  }
  .compare-grid {
    grid-template-columns: repeat(auto-fit, minmax(min(100%, 280px), 1fr));
  }
  .table-wrap {
    max-width: 100%;
    overflow-x: auto;
    -webkit-overflow-scrolling: touch;
  }
  #chart-risk-matrix {
    max-width: 100%;
    overflow-x: auto;
    -webkit-overflow-scrolling: touch;
  }
  .card svg {
    max-width: 100%;
    height: auto;
  }
  #graph-svg-container {
    width: 100%;
    max-width: 100%;
    height: clamp(320px, 55vh, 500px) !important;
    overflow: auto;
    -webkit-overflow-scrolling: touch;
  }
  #graph-svg-container svg {
    max-width: none;
    height: auto;
  }
  .mol-canvas svg {
    max-width: 100%;
    max-height: 100%;
    height: auto;
  }
  @media (max-width: 1120px) {
    body.presentation-mode .stage3d-layout {
      grid-template-columns: 1fr;
    }
  }
  @media (max-width: 960px) {
    .tabs-inner {
      flex-wrap: nowrap;
      overflow-x: auto;
      -webkit-overflow-scrolling: touch;
      scrollbar-width: thin;
      padding: 0 12px;
      gap: 2px;
    }
    .tab-btn {
      white-space: nowrap;
      flex-shrink: 0;
      padding: 12px 14px;
      font-size: 0.84rem;
      min-height: 44px;
    }
    .pill-btn,
    .lang-btn,
    .compare-shortcut,
    .pres-btn,
    .csv-btn,
    .svg-dl-btn,
    .case-pill,
    .mini-btn,
    .copy-btn,
    .action-btn,
    .action-btn-secondary,
    input[type="text"],
    select {
      min-height: 44px;
      min-width: 44px;
    }
    .pill-btn,
    .lang-btn,
    .compare-shortcut,
    .pres-btn,
    .csv-btn,
    .svg-dl-btn,
    .case-pill,
    .mini-btn,
    .copy-btn {
      display: inline-flex;
      align-items: center;
      justify-content: center;
    }
    .sim-check {
      min-height: 44px;
    }
    #btn-add-compare,
    #btn-preset-compare {
      height: auto !important;
      min-height: 44px;
    }
  }
  @media (max-width: 640px) {
    header {
      padding: 12px 14px;
    }
    .header-inner {
      gap: 10px;
    }
    header h1 {
      font-size: 1.08rem;
      line-height: 1.25;
    }
    header p {
      font-size: 0.78rem;
      line-height: 1.35;
    }
    .header-right {
      width: 100%;
      gap: 6px;
    }
    .header-badges {
      flex-wrap: nowrap;
      overflow-x: auto;
      max-width: 100%;
      padding-bottom: 2px;
      -webkit-overflow-scrolling: touch;
      scrollbar-width: none;
    }
    .hbadge {
      white-space: nowrap;
      flex-shrink: 0;
      font-size: 0.72rem;
      padding: 4px 10px;
    }
    main {
      padding: 14px 12px 36px 12px;
    }
    .card {
      padding: 14px 12px;
      margin-bottom: 14px;
    }
    .kpi-card {
      padding: 12px 14px;
    }
    .kpi-val {
      font-size: clamp(1.1rem, 4.5vw, 1.35rem);
      overflow-wrap: anywhere;
    }
    .stage-toolbar {
      padding: 8px 10px;
    }
    .kv-list {
      grid-template-columns: 98px 1fr;
    }
    .canvas3d-stage {
      height: clamp(280px, 48vh, 420px);
    }
    .canvas3d-meta-bar {
      padding: 8px 10px;
    }
  }
  @media (prefers-reduced-motion: reduce) {
    *, *::before, *::after {
      animation-duration: 0.01ms !important;
      animation-iteration-count: 1 !important;
      transition-duration: 0.01ms !important;
      scroll-behavior: auto !important;
    }
  }
</style>
</head>
<body>
<a href="#main-content" class="skip-link">Pular para o conteúdo principal</a>

<header>
  <div class="header-inner">
    <div>
      <h1 data-i18n="header_title">ABCChem 2026 — Inferência de Risco em Sistemas Químicos Dinâmicos</h1>
      <p data-i18n-html="header_subtitle">Painel interativo autocontido (100% offline) para modelagem de transformações ambientais e ecotoxicidade aguda em <em>Daphnia magna</em> (48 h)</p>
    </div>
    <div class="header-right">
      <div class="header-badges" id="header-badges"></div>
      <button class="compare-shortcut" id="btn-open-compare" type="button"></button>
      <button class="pres-btn" id="btn-presentation" type="button" data-i18n="btn_pres_enter">Modo Apresentação</button>
      <div class="lang-switch" role="group" aria-label="Language">
        <button class="lang-btn active" id="lang-pt" type="button" data-lang="pt">PT</button>
        <button class="lang-btn" id="lang-en" type="button" data-lang="en">EN</button>
      </div>
    </div>
  </div>
</header>

<nav class="tabs" id="main-nav" aria-label="Navegação principal">
  <div class="tabs-inner" role="tablist">
    <button class="tab-btn active" id="btn-tab-overview" role="tab" aria-selected="true" aria-controls="tab-overview" data-tab="tab-overview" data-i18n="tab_overview">1. Resumo Executivo &amp; Comitê QSAR</button>
    <button class="tab-btn" id="btn-tab-3d" role="tab" aria-selected="false" aria-controls="tab-3d" data-tab="tab-3d" data-i18n="tab_3d">2. Exploração 3D — Daphnia magna (48 h)</button>
    <button class="tab-btn" id="btn-tab-explorer" role="tab" aria-selected="false" aria-controls="tab-explorer" data-tab="tab-explorer" data-i18n="tab_explorer">3. Explorador de Cascatas</button>
    <button class="tab-btn" id="btn-tab-compare" role="tab" aria-selected="false" aria-controls="tab-compare" data-tab="tab-compare" data-i18n="tab_compare">4. Comparador de Moléculas</button>
    <button class="tab-btn" id="btn-tab-panorama" role="tab" aria-selected="false" aria-controls="tab-panorama" data-tab="tab-panorama" data-i18n="tab_panorama">5. Panorama Analítico</button>
    <button class="tab-btn" id="btn-tab-mixtures" role="tab" aria-selected="false" aria-controls="tab-mixtures" data-tab="tab-mixtures" data-i18n="tab_mixtures">6. Risco Cumulativo, Misturas &amp; Decisão Regulatória</button>
    <button class="tab-btn" id="btn-tab-audit" role="tab" aria-selected="false" aria-controls="tab-audit" data-tab="tab-audit" data-i18n="tab_audit">7. Auditoria &amp; Rastreabilidade</button>
  </div>
</nav>

<main id="main-content" tabindex="-1">
  <section id="tab-overview" class="tab-panel active" role="tabpanel" aria-labelledby="btn-tab-overview">
    <div class="kpi-grid" id="overview-kpis"></div>

    <div class="grid-2">
      <div class="card">
        <h2 data-i18n-html="ov_perf_title">Desempenho Preditivo no Conjunto de Teste (<em>Daphnia magna</em> 48 h)</h2>
        <p class="card-sub" id="bench-sub"></p>
        <div id="chart-qsar-perf"></div>
      </div>
      <div class="card">
        <h2 data-i18n="ov_uq_title">Calibração Bayesiana de Incerteza (IC 95% — PICP vs. MPIW)</h2>
        <p class="card-sub" data-i18n="ov_uq_sub">Cobertura empírica (PICP) frente ao alvo nominal de 0,95 e largura média do intervalo (MPIW)</p>
        <div id="chart-qsar-uq"></div>
      </div>
    </div>

    <div class="grid-2">
      <div class="card">
        <h2 data-i18n="ov_parity_title">Paridade Externa e Experimental (pLC50 — 48 h)</h2>
        <p class="card-sub" data-i18n-html="ov_parity_sub">Comitê Bayesiano Calibrado (&plusmn;1&sigma;) frente ao benchmark externo US EPA T.E.S.T. e ao US EPA ECOTOX experimental</p>
        <div class="btn-group" style="margin-bottom:10px;">
          <button class="pill-btn active" id="parity-both" data-i18n="parity_both">Ambos</button>
          <button class="pill-btn" id="parity-test" data-i18n="parity_test">Somente US EPA T.E.S.T.</button>
          <button class="pill-btn" id="parity-ecotox" data-i18n="parity_ecotox">Somente ECOTOX Experimental</button>
        </div>
        <div id="chart-parity"></div>
      </div>
      <div class="card">
        <h2 data-i18n="ov_bench_title">Métricas Consolidadas do Comitê Preditivo</h2>
        <p class="card-sub" data-i18n="ov_bench_sub">Resultados reais no conjunto de teste independente sem sobreposição de InChIKey</p>
        <div class="table-wrap" id="bench-table-wrap"></div>
        <div style="margin-top:16px;">
          <h2 style="font-size:0.98rem;" data-i18n="ov_ad_title">Desempenho Estratificado por Domínio de Aplicabilidade</h2>
          <p class="card-sub" style="margin-bottom:8px;" data-i18n="ov_ad_sub">Similaridade máxima de Tanimoto (Morgan 2048 bits) e faixas de massa molar/LogP do conjunto de treino</p>
          <div class="table-wrap" id="ad-strat-table-wrap"></div>
        </div>
      </div>
    </div>

    <div class="card" id="synergy-card">
      <h2 data-i18n="syn_title">Sinergia do Comitê Híbrido (GNN, DNN, RF, GBM) e Calibração Bayesiana</h2>
      <p class="card-sub" data-i18n="syn_sub">Ganho real da combinação híbrida frente aos modelos individuais, salto de cobertura empírica (PICP) via calibração bayesiana e comportamento no Domínio de Aplicabilidade</p>
      <div class="synergy-grid" id="synergy-kpis"></div>
      <div class="grid-2" style="margin-bottom:0;">
        <div>
          <h3 style="margin:0 0 4px 0;font-size:0.93rem;" data-i18n="syn_pareto_title">Precisão Preditiva (R²) vs. Cobertura Bayesiana (PICP 95%)</h3>
          <p class="card-sub" style="margin-bottom:8px;" data-i18n="syn_pareto_sub">Comparação direta entre arquiteturas individuais e o Comitê Calibrado frente ao alvo nominal de 0,95</p>
          <div id="chart-synergy-pareto"></div>
        </div>
        <div>
          <h3 style="margin:0 0 4px 0;font-size:0.93rem;" data-i18n="syn_ad_title">Comportamento do Comitê no Domínio de Aplicabilidade (AD)</h3>
          <p class="card-sub" style="margin-bottom:8px;" data-i18n="syn_ad_sub">Erro (RMSE), R², cobertura (PICP) e largura adaptativa do intervalo (MPIW) por estrato de similaridade Tanimoto</p>
          <div id="chart-synergy-ad"></div>
        </div>
      </div>
    </div>

    <div class="card" id="overview-evolution-card" style="display:none;">
      <h2 data-i18n="ov_evo_title">Comparativo de Evolução do Modelo (Antes vs. Depois)</h2>
      <p class="card-sub" id="overview-evolution-sub"></p>
      <div class="table-wrap" id="overview-evolution-table"></div>
    </div>
  </section>

  <section id="tab-3d" class="tab-panel" role="tabpanel" aria-labelledby="btn-tab-3d">
    <div class="card" style="padding:16px 20px;">
      <h2 data-i18n-html="d3_title">Espaço Interativo 3D de Ecotoxicidade Aguda em <em>Daphnia magna</em> (48 h)</h2>
      <p class="card-sub" id="subtitle-3d"></p>
      <div class="controls-bar">
        <div class="filter-group" style="margin-bottom:0;">
          <label for="scope-3d" data-i18n="d3_gen_label">Geração na Cascata</label>
          <select id="scope-3d">
            <option value="ALL" data-i18n="d3_gen_all">Todas as gerações (G0 + G1 + G2)</option>
            <option value="G0" data-i18n="d3_gen_g0">Somente precursores (G0)</option>
            <option value="G1" data-i18n="d3_gen_g1">Somente metabólitos G1</option>
            <option value="G2" data-i18n="d3_gen_g2">Somente metabólitos G2</option>
            <option value="TPS" data-i18n="d3_gen_tps">Todos os metabólitos (G1 + G2)</option>
          </select>
        </div>
        <div class="filter-group" style="margin-bottom:0;">
          <label for="ad-3d" data-i18n="d3_ad_label">Domínio de Aplicabilidade (AD)</label>
          <select id="ad-3d">
            <option value="ALL" data-i18n="d3_ad_all">Todos os domínios</option>
            <option value="IN_DOMAIN" data-i18n="ad_IN_DOMAIN">Dentro do Domínio (IN_DOMAIN)</option>
            <option value="BORDERLINE" data-i18n="ad_BORDERLINE">Limítrofe (BORDERLINE)</option>
            <option value="OUT_OF_DOMAIN" data-i18n="ad_OUT_OF_DOMAIN_3D">Cascatas com nós OUT_OF_DOMAIN</option>
          </select>
        </div>
        <div class="filter-group" style="margin-bottom:0;">
          <label for="axis-x-3d" data-i18n="d3_ax_x">Eixo X (Dimensão Estrutural)</label>
          <select id="axis-x-3d">
            <option value="mw" selected data-i18n="ax_mw">Massa Molar (Da)</option>
            <option value="logp" data-i18n="ax_logp">Lipofilicidade (LogP)</option>
            <option value="generation" data-i18n="ax_generation">Geração na Cascata (G0, G1, G2)</option>
            <option value="cascade_size" data-i18n="ax_cascade_size">Complexidade da Cascata (nº de nós)</option>
          </select>
        </div>
        <div class="filter-group" style="margin-bottom:0;">
          <label for="axis-y-3d" data-i18n="d3_ax_y">Eixo Y (Toxicidade em Daphnia magna 48 h)</label>
          <select id="axis-y-3d">
            <option value="plc50_pred" selected data-i18n="ax_plc50_pred">Toxicidade Predita — pLC50 (−log10 mol/L)</option>
            <option value="log10_lc50" data-i18n="ax_log10_lc50">Concentração Letal — log10 LC50 (mg/L)</option>
          </select>
        </div>
        <div class="filter-group" style="margin-bottom:0;">
          <label for="axis-z-3d" data-i18n="d3_ax_z">Eixo Z (Incerteza / Probabilidade)</label>
          <select id="axis-z-3d">
            <option value="uncertainty_std" selected data-i18n="ax_uncertainty_std">Incerteza Bayesiana (σ em pLC50)</option>
            <option value="pathway_prob" data-i18n="ax_pathway_prob">Probabilidade Acumulada de Rota (P)</option>
            <option value="tpsa" data-i18n="ax_tpsa">Área de Superfície Polar — TPSA (Å²)</option>
          </select>
        </div>
        <div class="filter-group" style="margin-bottom:0;">
          <label for="risk-3d" data-i18n="filter_risk_label">Classe de Risco GHS/EPA</label>
          <select id="risk-3d">
            <option value="ALL" data-i18n="risk_all">Todas as classes</option>
            <option value="CRITICAL" data-i18n="risk_crit_opt">Crítico (LC50 &le; 1 mg/L)</option>
            <option value="HIGH" data-i18n="risk_high_opt">Alto (1–10 mg/L)</option>
            <option value="MODERATE" data-i18n="risk_mod_opt">Moderado (10–100 mg/L)</option>
            <option value="LOW" data-i18n="risk_low_opt">Baixo (&gt; 100 mg/L)</option>
          </select>
        </div>
        <div class="filter-group" style="margin-bottom:0;">
          <label for="highlight-3d" data-i18n="d3_hl_label">Destacar Trajetória do Composto</label>
          <select id="highlight-3d">
            <option value="" data-i18n="d3_hl_none">Nenhum destaque (nuvem completa)</option>
          </select>
        </div>
      </div>

      <div class="stage3d-layout">
        <div class="canvas3d-wrap">
          <div class="stage-toolbar stage-toolbar-dark">
            <div class="btn-group">
              <button class="pill-btn active" id="cam-iso" data-i18n="cam_iso">Isométrica</button>
              <button class="pill-btn" id="cam-xy" data-i18n="cam_xy">Frontal (X–Y)</button>
              <button class="pill-btn" id="cam-zy" data-i18n="cam_zy">Lateral (Z–Y)</button>
              <button class="pill-btn" id="cam-xz" data-i18n="cam_xz">Topo (X–Z)</button>
            </div>
            <div class="btn-group">
              <button class="pill-btn active" id="btn-3d-links" data-i18n="d3_links_btn">Ligações Pai–Filho</button>
              <button class="pill-btn" id="btn-3d-zin" data-i18n="zoom_in">Zoom +</button>
              <button class="pill-btn" id="btn-3d-zout" data-i18n="zoom_out">Zoom &minus;</button>
              <button class="pill-btn" id="btn-3d-auto" data-i18n="d3_autorotate">Rotação Automática</button>
              <button class="pill-btn" id="btn-3d-reset" data-i18n="d3_reset">Resetar Câmera</button>
            </div>
          </div>
          <div class="canvas3d-stage">
            <canvas id="canvas-3d"></canvas>
          </div>
          <div class="canvas3d-meta-bar">
            <div class="canvas3d-hint" id="hint-3d" data-i18n="d3_hint">Arraste para rotacionar · Roda do mouse ou pinça para zoom · Shift + arraste para mover · Clique/toque em um ponto para inspecionar</div>
            <div class="canvas3d-legend-float" id="legend-3d-float"></div>
          </div>
          <div class="coords3d-bar" id="coords-3d-bar"></div>
        </div>

        <div class="inspector-box" id="inspector-3d"></div>
      </div>
    </div>
  </section>

  <section id="tab-explorer" class="tab-panel" role="tabpanel" aria-labelledby="btn-tab-explorer">
    <div class="explorer-layout">
      <aside class="sidebar">
        <div class="filter-group">
          <label data-i18n="exp_status_label">Status da Cascata</label>
          <div class="btn-group" id="cascade-filter-btns">
            <button class="pill-btn active" data-mode="ALL" data-i18n="flt_all">Todos</button>
            <button class="pill-btn" data-mode="WITH_TP" data-i18n="flt_with_tp">Cascata ativa</button>
            <button class="pill-btn" data-mode="NO_TP" data-i18n="flt_no_tp">Apenas precursor</button>
          </div>
        </div>
        <div class="filter-group">
          <label for="risk-filter" data-i18n="filter_risk_label">Classe de Risco GHS/EPA</label>
          <select id="risk-filter">
            <option value="ALL" data-i18n="risk_all">Todas as classes</option>
            <option value="CRITICAL" data-i18n="risk_crit_opt">Crítico (LC50 &le; 1 mg/L)</option>
            <option value="HIGH" data-i18n="risk_high_opt">Alto (1–10 mg/L)</option>
            <option value="MODERATE" data-i18n="risk_mod_opt">Moderado (10–100 mg/L)</option>
            <option value="LOW" data-i18n="risk_low_opt">Baixo (&gt; 100 mg/L)</option>
            <option value="ESCALATED" data-i18n="risk_esc_opt">Somente amplificação tóxica</option>
          </select>
        </div>
        <div class="filter-group">
          <label for="pathway-filter" data-i18n="exp_pw_label">Via de Transformação Ativa</label>
          <select id="pathway-filter">
            <option value="ALL" data-i18n="pw_all">Todas as vias</option>
            <option value="photolysis" data-i18n="pw_photolysis">Fotólise Direta</option>
            <option value="hydrolysis" data-i18n="pw_hydrolysis">Hidrólise</option>
            <option value="oxidation" data-i18n="pw_oxidation">Oxidação</option>
            <option value="envmicro" data-i18n="pw_envmicro">Microbiana Ambiental</option>
          </select>
        </div>
        <div class="filter-group">
          <label for="sort-select" data-i18n="exp_sort_label">Ordenação</label>
          <select id="sort-select">
            <option value="name" data-i18n="sort_name">Ordem alfabética (A–Z)</option>
            <option value="delta" data-i18n="sort_delta">Maior amplificação tóxica (&Delta;pLC50)</option>
            <option value="nodes" data-i18n="sort_nodes">Maior tamanho da cascata (nós)</option>
            <option value="tox" data-i18n="sort_tox">Maior toxicidade do precursor (pLC50 G0)</option>
          </select>
        </div>
        <div class="filter-group">
          <label for="search-input" data-i18n="exp_search_label">Busca Instantânea (Nome, CASRN, DTXSID ou SMILES)</label>
          <input type="text" id="search-input" placeholder="Ex.: Diclofenac, 80-05-7, MCPA, c1ccc...">
        </div>
        <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
          <div style="font-size:0.78rem;color:var(--text-soft);" id="compound-count-lbl"></div>
          <button class="csv-btn" id="btn-csv-explorer" type="button" data-i18n="btn_export_csv">Baixar CSV</button>
        </div>
        <div class="compound-list" id="compound-list"></div>
      </aside>

      <div>
        <div class="cases-bar" id="key-cases-bar">
          <span class="cases-bar-label" data-i18n="cases_bar_lbl">Roteiro de Casos-Chave:</span>
          <button type="button" class="case-pill" data-case="diclofenac" data-i18n="case_diclo">Bioativação Fotolítica: Diclofenac</button>
          <button type="button" class="case-pill" data-case="carbamazepine" data-i18n="case_cbz">Pico Tardio G2: Carbamazepine</button>
          <button type="button" class="case-pill" data-case="chlorpyrifos" data-i18n="case_cpf">Rede Multi-Via: Chlorpyrifos</button>
          <button type="button" class="case-pill" data-case="bpa" data-i18n="case_bpa">Controle sem TPs: Bisphenol A</button>
        </div>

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
                <div class="legend-inline" id="graph-legend-inline"></div>
                <div class="btn-group">
                  <button class="pill-btn" id="btn-focus-peak" data-i18n="btn_focus_peak">Focar Pico Tóxico</button>
                  <button class="pill-btn active" id="btn-lineage-toggle" data-i18n="btn_lineage_toggle">Destacar Linhagem</button>
                  <button class="pill-btn" id="btn-view-in-3d" data-i18n="btn_view_3d">Ver trajetória em 3D</button>
                  <button class="pill-btn" id="btn-zoom-in" data-i18n="zoom_in">Zoom +</button>
                  <button class="pill-btn" id="btn-zoom-out" data-i18n="zoom_out">Zoom &minus;</button>
                  <button class="pill-btn" id="btn-zoom-reset" data-i18n="btn_reset">Resetar</button>
                  <button class="pill-btn" id="btn-export-graph-svg" type="button" data-i18n="btn_dl_svg">SVG &darr;</button>
                </div>
              </div>
              <div id="graph-svg-container" style="width:100%;height:500px;overflow:auto;"></div>
            </div>

            <div class="inspector-box" id="inspector-panel"></div>
          </div>

          <div class="lineage-panel" id="lineage-panel"></div>
        </div>

        <div class="grid-2">
          <div class="card">
            <h2 data-i18n="exp_nodes_title">Nós da Cascata — Precursor e Metabólitos (Clique para inspecionar)</h2>
            <p class="card-sub" data-i18n-html="exp_nodes_sub">Atributos físico-químicos, pLC50 &plusmn; &sigma;, LC50 (mg/L), probabilidade acumulada e classe de risco GHS/EPA</p>
            <div class="table-wrap" id="sel-nodes-table"></div>
          </div>
          <div class="card">
            <h2 data-i18n="exp_edges_title">Arestas e Reações de Transformação (Clique para inspecionar)</h2>
            <p class="card-sub" data-i18n="exp_edges_sub">Regras SMARTS/SMIRKS aplicadas, via ambiental, probabilidade bayesiana e rendimento empírico CTS</p>
            <div class="table-wrap" id="sel-edges-table"></div>
          </div>
        </div>
      </div>
    </div>
  </section>

  <section id="tab-compare" class="tab-panel" role="tabpanel" aria-labelledby="btn-tab-compare">
    <div class="card">
      <div style="display:flex;justify-content:space-between;align-items:flex-start;flex-wrap:wrap;gap:12px;margin-bottom:14px;">
        <div>
          <h2 style="margin:0;" data-i18n="cmp_title">Comparador Interativo de Moléculas (Até 3 Precursores ou Metabólitos)</h2>
          <p class="card-sub" style="margin:3px 0 0 0;" data-i18n="cmp_sub">Fixe moléculas diretamente pelo Explorador de Cascatas, pela Ficha 3D ou pelo seletor rápido abaixo para comparar ecotoxicidade, incerteza, propriedades físico-químicas e AD lado a lado</p>
        </div>
        <div class="btn-group">
          <button class="csv-btn" id="btn-csv-compare" type="button" data-i18n="cmp_export_csv">Baixar CSV da Comparação</button>
          <button class="pill-btn" id="btn-clear-compare" type="button" data-i18n="cmp_clear">Limpar Seleção</button>
        </div>
      </div>

      <div class="compare-picker-bar">
        <div class="filter-group" style="margin-bottom:0;">
          <label for="cmp-comp-select" data-i18n="cmp_pick_comp">1. Selecionar Composto</label>
          <select id="cmp-comp-select"></select>
        </div>
        <div class="filter-group" style="margin-bottom:0;">
          <label for="cmp-node-select" data-i18n="cmp_pick_node">2. Selecionar Nó (Precursor G0 ou Metabólito G1/G2)</label>
          <select id="cmp-node-select"></select>
        </div>
        <button class="pill-btn active" id="btn-add-compare" type="button" style="height:36px;padding:0 16px;" data-i18n="cmp_add_btn">+ Fixar na Comparação</button>
        <button class="pill-btn" id="btn-preset-compare" type="button" style="height:36px;padding:0 14px;" data-i18n="cmp_preset_btn">Exemplo (3 Moléculas)</button>
      </div>

      <div id="compare-status-msg" style="font-size:0.8rem;color:var(--text-soft);margin-bottom:12px;"></div>
      <div class="compare-grid" id="compare-cards"></div>
    </div>

    <div class="card" id="compare-chart-card">
      <h2 data-i18n="cmp_chart_title">Comparação Quantitativa Lado a Lado</h2>
      <p class="card-sub" data-i18n="cmp_chart_sub">Comparação visual de pLC50 (com ±1σ), Massa Molar (Da), LogP e TPSA (Å²) entre as moléculas fixadas</p>
      <div id="chart-compare-bars"></div>
    </div>
  </section>

  <section id="tab-panorama" class="tab-panel" role="tabpanel" aria-labelledby="btn-tab-panorama">
    <div class="card" style="padding:14px 20px;">
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:12px;">
        <div>
          <h2 style="margin:0;" data-i18n="pan_title">Filtros Analíticos da Base Consolidada</h2>
          <p class="card-sub" style="margin:2px 0 0 0;" data-i18n="pan_sub">Clique em qualquer composto nos gráficos ou na tabela para abrir sua cascata completa</p>
        </div>
        <div class="btn-group" id="panorama-filter-btns">
          <button class="pill-btn active" data-filter="ALL" data-i18n="pan_flt_all">Todos (66)</button>
          <button class="pill-btn" data-filter="WITH_TP" data-i18n="pan_flt_with_tp">Com cascata ativa</button>
          <button class="pill-btn" data-filter="ESCALATED" data-i18n="pan_flt_esc">Com amplificação tóxica</button>
          <button class="pill-btn" data-filter="NO_TP" data-i18n="pan_flt_no_tp">Apenas precursor (0 produtos)</button>
          <button class="pill-btn" data-filter="photolysis" data-i18n="pan_flt_ph">Via: Fotólise</button>
          <button class="pill-btn" data-filter="hydrolysis" data-i18n="pan_flt_hy">Via: Hidrólise</button>
          <button class="pill-btn" data-filter="oxidation" data-i18n="pan_flt_ox">Via: Oxidação</button>
          <button class="pill-btn" data-filter="envmicro" data-i18n="pan_flt_em">Via: Microbiana</button>
          <button class="csv-btn" id="btn-csv-panorama" type="button" data-i18n="btn_export_csv_filtered">Baixar CSV (Recorte Filtrado)</button>
        </div>
      </div>
    </div>

    <div class="kpi-grid" id="panorama-kpis"></div>

    <div class="grid-2">
      <div class="card">
        <h2 data-i18n="pan_bars_title">Tamanho das Cascatas e Perfil de Risco GHS/EPA</h2>
        <p class="card-sub" data-i18n="pan_bars_sub">Total de nós (G0 + G1 + G2) segmentados por classe de risco agudo aquático</p>
        <div style="max-height:560px;overflow-y:auto;" id="chart-panorama-bars"></div>
      </div>
      <div class="card">
        <h2 data-i18n="pan_shift_title">Deslocamento de Ecotoxicidade Secundária (Precursor G0 vs. Metabólito de Pico)</h2>
        <p class="card-sub" data-i18n-html="pan_shift_sub">&Delta;pLC50 = máx(pLC50 dos metabólitos) &minus; pLC50 do precursor (ordenado pela maior amplificação)</p>
        <div style="max-height:560px;overflow-y:auto;" id="chart-panorama-shift"></div>
      </div>
    </div>

    <div class="grid-2">
      <div class="card">
        <h2 data-i18n="pan_uq_tox_title">Incerteza Bayesiana (&sigma;) vs. Toxicidade Predita (pLC50)</h2>
        <p class="card-sub" data-i18n="pan_uq_tox_sub">Relação entre incerteza preditiva e toxicidade aguda em Daphnia magna (48 h) nos nós do recorte filtrado (losangos = G0 | círculos = G1/G2)</p>
        <div id="chart-uq-vs-tox"></div>
      </div>
      <div class="card">
        <h2 data-i18n="pan_exp_title">Predito vs. Experimental US EPA ECOTOX (48 h)</h2>
        <p class="card-sub" data-i18n="pan_exp_sub">Concordância do Comitê Bayesiano (±1σ) frente aos compostos com valor experimental real no recorte filtrado</p>
        <div class="stat-strip" id="ecotox-parity-stats"></div>
        <div id="chart-pred-vs-exp"></div>
      </div>
    </div>

    <div class="grid-2">
      <div class="card">
        <h2 data-i18n="pan_pw_title">Vias de Transformação Ativas por Classe de Risco do Produto</h2>
        <p class="card-sub" data-i18n="pan_pw_sub">Contagem de arestas dirigidas por mecanismo ambiental e geração (G1 / G2)</p>
        <div id="chart-pathways"></div>
      </div>
      <div class="card">
        <h2 data-i18n="pan_phys_title">Espaço Físico-Químico (LogP vs. Massa Molar)</h2>
        <p class="card-sub" data-i18n="pan_phys_sub">Losangos = precursores G0 | Círculos = metabólitos G1/G2 coloridos por risco GHS/EPA</p>
        <div id="chart-physchem"></div>
      </div>
    </div>

    <div class="grid-2">
      <div class="card">
        <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:8px;flex-wrap:wrap;">
          <div>
            <h2 data-i18n="mat_title">Matriz de Transição de Risco (G0 &rarr; Metabólito de Pico)</h2>
            <p class="card-sub" data-i18n="mat_sub">Transições entre classes GHS/EPA após transformação ambiental (clique em uma célula para focar os compostos; 7 compostos sem TPs permanecem na diagonal)</p>
          </div>
          <button class="pill-btn" id="btn-matrix-clear" type="button" style="display:none;" data-i18n="mat_clear">Limpar Foco</button>
        </div>
        <div id="chart-risk-matrix"></div>
        <div id="matrix-focus-detail"></div>
      </div>
      <div class="card">
        <h2 data-i18n="wpot_title">Potência de Pico vs. Potência Ponderada pela Probabilidade da Rota</h2>
        <p class="card-sub" data-i18n="wpot_sub">Contraste entre max(pLC50) dos metabólitos e a potência esperada ponderada por pathway_prob em relação ao precursor G0 (clique para focar o metabólito de pico)</p>
        <div style="max-height:430px;overflow-y:auto;" id="chart-weighted-potency"></div>
      </div>
    </div>

    <div class="card" id="threshold-sim-card">
      <h2 data-i18n-html="sim_title">Simulador Interativo de Limiar de Concentração Aquática (LC<sub>50</sub> — <em>Daphnia magna</em> 48 h)</h2>
      <p class="card-sub" data-i18n="sim_sub">Ajuste o limiar regulatório de LC50 para identificar compostos aparentemente seguros pelo precursor (G0) que cruzam o limite crítico via produtos de transformação (G1/G2)</p>
      <div class="sim-controls">
        <div class="sim-slider-wrap">
          <div style="display:flex;justify-content:space-between;align-items:center;font-size:0.8rem;font-weight:700;margin-bottom:4px;">
            <span data-i18n="sim_slider_lbl">Limiar de LC50 (escala logarítmica)</span>
            <span id="sim-threshold-readout" style="color:var(--primary);font-size:0.92rem;"></span>
          </div>
          <input type="range" class="sim-slider" id="sim-threshold-slider" min="-1.3" max="2.3" step="0.02" value="0">
        </div>
        <div class="btn-group" id="sim-preset-btns">
          <button class="pill-btn" type="button" data-val="0.1">0,1 mg/L</button>
          <button class="pill-btn active" type="button" data-val="1">1,0 mg/L</button>
          <button class="pill-btn" type="button" data-val="10">10,0 mg/L</button>
          <button class="pill-btn" type="button" data-val="100">100,0 mg/L</button>
        </div>
        <label class="sim-check">
          <input type="checkbox" id="sim-conservative-ci">
          <span data-i18n="sim_ci_opt">Usar limite conservador do IC 95%</span>
        </label>
      </div>
      <div class="kpi-grid" id="sim-kpis" style="margin-bottom:14px;"></div>
      <div class="table-wrap" id="sim-hidden-table" style="max-height:360px;overflow-y:auto;"></div>
    </div>

    <div class="grid-2">
      <div class="card">
        <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:8px;flex-wrap:wrap;margin-bottom:6px;">
          <div>
            <h2 data-i18n="bio_title">Análise Mecanística de Bioativação (&Delta;LogP / &Delta;TPSA vs. &Delta;pLC50)</h2>
            <p class="card-sub" style="margin-bottom:6px;" data-i18n="bio_sub">Relação físico-química em cada etapa dirigida de transformação (clique em um ponto para abrir a reação no Explorador)</p>
          </div>
          <div class="btn-group">
            <button class="pill-btn active" id="bio-axis-logp" type="button">&Delta;LogP</button>
            <button class="pill-btn" id="bio-axis-tpsa" type="button">&Delta;TPSA</button>
          </div>
        </div>
        <div class="btn-group" id="bio-pw-filter" style="margin-bottom:8px;">
          <button class="pill-btn active" type="button" data-pw="ALL" data-i18n="pw_all">Todas as vias</button>
          <button class="pill-btn" type="button" data-pw="photolysis" data-i18n="pan_flt_ph">Via: Fotólise</button>
          <button class="pill-btn" type="button" data-pw="hydrolysis" data-i18n="pan_flt_hy">Via: Hidrólise</button>
          <button class="pill-btn" type="button" data-pw="oxidation" data-i18n="pan_flt_ox">Via: Oxidação</button>
          <button class="pill-btn" type="button" data-pw="envmicro" data-i18n="pan_flt_em">Via: Microbiana</button>
        </div>
        <div class="stat-strip" id="bio-stats"></div>
        <div id="chart-bioactivation"></div>
      </div>
      <div class="card">
        <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:8px;flex-wrap:wrap;margin-bottom:6px;">
          <div>
            <h2 data-i18n="rules_rank_title">Ranking de Vias e Regras SMARTS/SMIRKS Associadas à Amplificação Tóxica</h2>
            <p class="card-sub" style="margin-bottom:6px;" data-i18n="rules_rank_sub">Regras e mecanismos ordenados pela frequência de etapas bioativadoras (&Delta;pLC50 &gt; 0) no recorte filtrado</p>
          </div>
          <div class="btn-group">
            <button class="pill-btn active" id="rank-mode-rules" type="button" data-i18n="rank_by_rules">Por Regra</button>
            <button class="pill-btn" id="rank-mode-pathways" type="button" data-i18n="rank_by_pw">Por Via</button>
          </div>
        </div>
        <div class="table-wrap" id="rules-ranking-table" style="max-height:390px;overflow-y:auto;"></div>
      </div>
    </div>

    <div class="grid-2">
      <div class="card">
        <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:8px;flex-wrap:wrap;margin-bottom:6px;">
          <div>
            <h2 data-i18n="gen_dyn_title">Dinâmica Geracional (G0 &rarr; G1 &rarr; G2) e Pico Tardio de 2ª Geração</h2>
            <p class="card-sub" style="margin-bottom:6px;" data-i18n="gen_dyn_sub">Evolução da toxicidade (pLC50) e da incerteza bayesiana (&sigma;) por profundidade da cascata, destacando compostos com pico tardio estrito (G2 &gt; G1 &gt; G0)</p>
          </div>
          <div class="btn-group">
            <button class="pill-btn active" id="gen-metric-plc50" type="button">pLC50</button>
            <button class="pill-btn" id="gen-metric-std" type="button" data-i18n="gen_metric_sigma">&sigma; (Incerteza)</button>
          </div>
        </div>
        <div id="chart-gen-dynamics"></div>
        <div id="late-peak-list"></div>
      </div>
      <div class="card">
        <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:8px;flex-wrap:wrap;margin-bottom:6px;">
          <div>
            <h2 data-i18n="quad_title">Quadrante de Priorização Ambiental (P Acumulada vs. pLC50)</h2>
            <p class="card-sub" style="margin-bottom:6px;" data-i18n="quad_sub">Probabilidade acumulada de formação (pathway_prob) cruzada com toxicidade aguda (pLC50) e incerteza (&sigma;, raio) dos metabólitos G1/G2</p>
          </div>
          <button class="pill-btn" id="btn-quad-all" type="button" data-i18n="quad_show_all">Todos os Quadrantes</button>
        </div>
        <div class="quad-grid" id="quad-filter-grid"></div>
        <div id="chart-priority-quadrant"></div>
        <div id="quad-top-list"></div>
      </div>
    </div>

    <div class="card" id="hubs-card">
      <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:10px;flex-wrap:wrap;margin-bottom:10px;">
        <div>
          <h2 style="margin:0;" data-i18n="hubs_title">Convergência Multi-Via e Hubs Metabólicos</h2>
          <p class="card-sub" style="margin:3px 0 0 0;" data-i18n="hubs_sub">Metabólitos convergentes com maior grau de entrada e formação simultânea por múltiplas vias ambientais distintas</p>
        </div>
        <div class="btn-group" id="hubs-filter-btns">
          <button class="pill-btn active" type="button" data-hmode="ALL" data-i18n="hubs_flt_all">Todos Convergentes (&ge;2)</button>
          <button class="pill-btn" type="button" data-hmode="MULTI" data-i18n="hubs_flt_multi">Multi-Via (&ge;2 vias)</button>
          <button class="pill-btn" type="button" data-hmode="TRI" data-i18n="hubs_flt_tri">3 Vias Simultâneas</button>
        </div>
      </div>
      <div class="kpi-grid" id="hubs-kpis" style="margin-bottom:12px;"></div>
      <div class="table-wrap" id="hubs-table-wrap" style="max-height:360px;overflow-y:auto;"></div>
    </div>

    <div class="card">
      <h2 data-i18n="pan_table_title">Tabela Consolidada dos Compostos Avaliados</h2>
      <p class="card-sub" data-i18n="pan_table_sub">Clique em qualquer linha para abrir o composto no Explorador de Cascatas ou fixe no Comparador</p>
      <div class="table-wrap" id="panorama-table-wrap"></div>
    </div>
  </section>

  <section id="tab-mixtures" class="tab-panel" role="tabpanel" aria-labelledby="btn-tab-mixtures">
    <div class="kpi-grid" id="mix-top-kpis"></div>

    <div class="grid-2">
      <div class="card">
        <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:10px;flex-wrap:wrap;margin-bottom:8px;">
          <div>
            <h2 data-i18n="mix_global_title">Convergência Inter-Cascatas (InChIKey Compartilhados na Base)</h2>
            <p class="card-sub" style="margin-bottom:4px;" data-i18n="mix_global_sub">Metabólitos (G1/G2) idênticos formados por 2 ou mais precursores distintos entre os 66 compostos consolidados</p>
          </div>
          <div class="btn-group" style="align-items:center;">
            <select id="mix-global-risk" style="width:auto;min-width:140px;padding:5px 8px;font-size:0.78rem;">
              <option value="ALL" data-i18n="risk_all">Todas as classes</option>
              <option value="CRITICAL" data-i18n="risk_crit_opt">Crítico (LC50 &le; 1 mg/L)</option>
              <option value="HIGH" data-i18n="risk_high_opt">Alto (1–10 mg/L)</option>
              <option value="MODERATE" data-i18n="risk_mod_opt">Moderado (10–100 mg/L)</option>
              <option value="LOW" data-i18n="risk_low_opt">Baixo (&gt; 100 mg/L)</option>
            </select>
            <label class="sim-check" style="padding:4px 10px;font-size:0.76rem;">
              <input type="checkbox" id="mix-hide-small" checked>
              <span data-i18n="mix_hide_small">Ocultar fragmentos &lt; 80 Da</span>
            </label>
          </div>
        </div>
        <div class="table-wrap" id="mix-global-table" style="max-height:420px;overflow-y:auto;"></div>
      </div>

      <div class="card">
        <h2 data-i18n="mix_eval_title">Avaliador Interativo de Misturas Co-ocorrentes (2 a 5 Precursores)</h2>
        <p class="card-sub" data-i18n="mix_eval_sub">Combine precursores co-ocorrentes ou escolha um cenário pré-definido para detectar metabólitos convergentes compartilhados e avaliar o risco cumulativo</p>
        <div class="btn-group" id="mix-preset-btns" style="margin-bottom:10px;">
          <button type="button" class="pill-btn active" data-preset="triazines" data-i18n="mix_pre_tri">Triazinas &amp; Fenilureias</button>
          <button type="button" class="pill-btn" data-preset="organophosphates" data-i18n="mix_pre_op">Organofosforados</button>
          <button type="button" class="pill-btn" data-preset="pharma" data-i18n="mix_pre_ph">Fármacos &amp; Antibióticos</button>
        </div>
        <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
          <select id="mix-add-select" style="flex:1 1 220px;"></select>
          <button type="button" class="pill-btn active" id="btn-mix-add" data-i18n="mix_add_btn">+ Adicionar à Mistura</button>
        </div>
        <div class="mix-chip-list" id="mix-selected-chips"></div>
        <div id="mix-convergent-box"></div>
      </div>
    </div>

    <div class="card" id="tu-sim-card">
      <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:10px;flex-wrap:wrap;margin-bottom:8px;">
        <div>
          <h2 data-i18n-html="tu_title">Simulador de Unidades Tóxicas (&sum; TU) em <em>Daphnia magna</em> (48 h)</h2>
          <p class="card-sub" style="margin-bottom:4px;" data-i18n="tu_sub">Decomposição em tempo real da fração de Unidades Tóxicas (TU = C / LC50) atribuída aos precursores (G0) frente aos metabólitos (G1/G2) ponderados por pathway_prob</p>
        </div>
        <div class="btn-group">
          <button type="button" class="pill-btn" id="btn-tu-reset-10" data-i18n="tu_reset_10">Igualar em 10 &mu;g/L</button>
          <button type="button" class="csv-btn" id="btn-csv-mixture" data-i18n="tu_export_csv">Baixar CSV da Mistura</button>
        </div>
      </div>
      <div class="tu-note" data-i18n="tu_disclaimer">Nota metodológica: as concentrações ambientais em μg/L abaixo são parâmetros de cenário ajustados livremente pelo usuário, aplicados sobre as LC50 (mg/L) e probabilidades de rota (pathway_prob) reais preditas pelo comitê.</div>
      <div class="kpi-grid" id="tu-kpis" style="margin-bottom:14px;"></div>
      <div class="grid-2" style="margin-bottom:0;">
        <div>
          <div class="tu-slider-list" id="tu-sliders-host"></div>
        </div>
        <div>
          <div id="chart-tu-breakdown"></div>
        </div>
      </div>
    </div>

    <div class="card" id="voi-card">
      <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:10px;flex-wrap:wrap;margin-bottom:10px;">
        <div>
          <h2 data-i18n-html="voi_title">Matriz de Priorização Experimental (Valor de Informação — Risco vs. Incerteza Bayesiana)</h2>
          <p class="card-sub" style="margin-bottom:4px;" data-i18n="voi_sub">Cruza toxicidade aguda predita (pLC50), dispersão bayesiana (σ) e Domínio de Aplicabilidade (AD) para apontar os metabólitos com maior ganho de informação em ensaios laboratoriais direcionados em Daphnia magna</p>
        </div>
        <div class="btn-group" style="align-items:center;">
          <select id="voi-ad-filter" style="width:auto;min-width:170px;padding:5px 8px;font-size:0.78rem;">
            <option value="ALL" data-i18n="d3_ad_all">Todos os domínios</option>
            <option value="IN_DOMAIN" data-i18n="ad_IN_DOMAIN">Dentro do Domínio (IN_DOMAIN)</option>
            <option value="BORDERLINE" data-i18n="ad_BORDERLINE">Limítrofe (BORDERLINE)</option>
            <option value="OUT_OF_DOMAIN" data-i18n="ad_OUT_OF_DOMAIN_3D">Fora do Domínio (cascatas com nós OUT_OF_DOMAIN)</option>
          </select>
          <select id="voi-sort-select" style="width:auto;min-width:165px;padding:5px 8px;font-size:0.78rem;">
            <option value="voi" data-i18n="voi_sort_voi">Ordenar: VoI (pLC50 × σ)</option>
            <option value="std" data-i18n="voi_sort_std">Ordenar: Maior σ</option>
            <option value="plc50" data-i18n="voi_sort_plc">Ordenar: Maior pLC50</option>
          </select>
        </div>
      </div>
      <div class="grid-2" style="margin-bottom:0;">
        <div>
          <div class="stat-strip" id="voi-stats"></div>
          <div id="chart-voi-matrix"></div>
        </div>
        <div>
          <div class="table-wrap" id="voi-ranking-table" style="max-height:365px;overflow-y:auto;"></div>
        </div>
      </div>
    </div>
  </section>

  <section id="tab-audit" class="tab-panel" role="tabpanel" aria-labelledby="btn-tab-audit">
    <div class="kpi-grid" id="audit-kpis"></div>
    <div class="grid-2">
      <div class="card">
        <h2 data-i18n="aud_rules_title">Regras SMARTS/SMIRKS Ativas por Via Ambiental</h2>
        <p class="card-sub" data-i18n-html="aud_rules_sub">Proveniência técnica registrada em <code>outputs/reports/loaded_rules_audit.json</code></p>
        <div class="table-wrap" id="audit-rules-table"></div>
      </div>
      <div class="card">
        <h2 data-i18n="aud_sources_title">Fontes Científicas e Volume de Dados Integrados</h2>
        <p class="card-sub" data-i18n-html="aud_sources_sub">Auditoria de dados consolidados para <em>Daphnia magna</em> (48 h)</p>
        <div class="table-wrap" id="audit-sources-table"></div>
      </div>
    </div>
    <div class="card">
      <h2 data-i18n="aud_notp_title">Transparência sobre Compostos sem Produtos de Transformação</h2>
      <p class="card-sub" data-i18n="aud_notp_sub">Compostos mantidos estritamente com 1 nó (precursor) e 0 arestas sob o conjunto atual de regras, sem fabricação de rotas</p>
      <div class="table-wrap" id="audit-notp-table"></div>
    </div>
  </section>
</main>

<footer id="page-footer" data-i18n-html="footer_html">
  ABCChem 2026 — Inferência de risco em sistemas químicos dinâmicos: modelagem computacional de transformações ambientais e ecotoxicidade emergente em <em>Daphnia magna</em> (48 h). Painel HTML autocontido gerado por <code>scripts/build_interactive_html.py</code>.
</footer>

<div class="tooltip-float" id="tooltip"></div>
<div class="toast-notify" id="toast" role="status" aria-live="polite"></div>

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
  const PATHWAY_COLORS = {
    photolysis: "#2563eb",
    hydrolysis: "#0d9488",
    oxidation: "#9333ea",
    envmicro: "#475569"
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

  const I18N = {
    pt: {
      page_title: "ABCChem 2026 — Painel Interativo de Transformação Ambiental e Ecotoxicidade (Daphnia magna 48 h)",
      header_title: "ABCChem 2026 — Inferência de Risco em Sistemas Químicos Dinâmicos",
      header_subtitle: "Painel interativo autocontido (100% offline) para modelagem de transformações ambientais e ecotoxicidade aguda em <em>Daphnia magna</em> (48 h)",
      nav_aria: "Navegação principal",
      tab_overview: "1. Resumo Executivo & Comitê QSAR",
      tab_3d: "2. Exploração 3D — Daphnia magna (48 h)",
      tab_explorer: "3. Explorador de Cascatas",
      tab_compare: "4. Comparador de Moléculas",
      tab_panorama: "5. Panorama Analítico",
      tab_mixtures: "6. Risco Cumulativo, Misturas & Decisão Regulatória",
      tab_audit: "7. Auditoria & Rastreabilidade",
      compare_shortcut: "Comparador",
      ov_perf_title: "Desempenho Preditivo no Conjunto de Teste (<em>Daphnia magna</em> 48 h)",
      ov_uq_title: "Calibração Bayesiana de Incerteza (IC 95% — PICP vs. MPIW)",
      ov_uq_sub: "Cobertura empírica (PICP) frente ao alvo nominal de 0,95 e largura média do intervalo (MPIW)",
      ov_parity_title: "Paridade Externa e Experimental (pLC50 — 48 h)",
      ov_parity_sub: "Comitê Bayesiano Calibrado (&plusmn;1&sigma;) frente ao benchmark externo US EPA T.E.S.T. e ao US EPA ECOTOX experimental",
      parity_both: "Ambos",
      parity_test: "Somente US EPA T.E.S.T.",
      parity_ecotox: "Somente ECOTOX Experimental",
      ov_bench_title: "Métricas Consolidadas do Comitê Preditivo",
      ov_bench_sub: "Resultados reais no conjunto de teste independente sem sobreposição de InChIKey",
      ov_ad_title: "Desempenho Estratificado por Domínio de Aplicabilidade",
      ov_ad_sub: "Similaridade máxima de Tanimoto (Morgan 2048 bits) e faixas de massa molar/LogP do conjunto de treino",
      ov_evo_title: "Comparativo de Evolução do Modelo (Antes vs. Depois)",
      d3_title: "Espaço Interativo 3D de Ecotoxicidade Aguda em <em>Daphnia magna</em> (48 h)",
      d3_gen_label: "Geração na Cascata",
      d3_gen_all: "Todas as gerações (G0 + G1 + G2)",
      d3_gen_g0: "Somente precursores (G0)",
      d3_gen_g1: "Somente metabólitos G1",
      d3_gen_g2: "Somente metabólitos G2",
      d3_gen_tps: "Todos os metabólitos (G1 + G2)",
      d3_ad_label: "Domínio de Aplicabilidade (AD)",
      d3_ad_all: "Todos os domínios",
      ad_IN_DOMAIN: "Dentro do Domínio (IN_DOMAIN)",
      ad_BORDERLINE: "Limítrofe (BORDERLINE)",
      ad_OUT_OF_DOMAIN: "Fora do Domínio (OUT_OF_DOMAIN)",
      ad_OUT_OF_DOMAIN_3D: "Fora do Domínio (cascatas com nós OUT_OF_DOMAIN)",
      d3_ax_x: "Eixo X (Dimensão Estrutural)",
      d3_ax_y: "Eixo Y (Toxicidade em Daphnia magna 48 h)",
      d3_ax_z: "Eixo Z (Incerteza / Probabilidade)",
      ax_mw: "Massa Molar (Da)",
      ax_logp: "Lipofilicidade (LogP)",
      ax_generation: "Geração na Cascata (G0, G1, G2)",
      ax_cascade_size: "Complexidade da Cascata (nº de nós)",
      ax_plc50_pred: "Toxicidade Predita — pLC50 (−log10 mol/L)",
      ax_log10_lc50: "Concentração Letal — log10 LC50 (mg/L)",
      ax_uncertainty_std: "Incerteza Bayesiana (σ em pLC50)",
      ax_pathway_prob: "Probabilidade Acumulada de Rota (P)",
      ax_tpsa: "Área de Superfície Polar — TPSA (Å²)",
      filter_risk_label: "Classe de Risco GHS/EPA",
      risk_all: "Todas as classes",
      risk_crit_opt: "Crítico (LC50 ≤ 1 mg/L)",
      risk_high_opt: "Alto (1–10 mg/L)",
      risk_mod_opt: "Moderado (10–100 mg/L)",
      risk_low_opt: "Baixo (> 100 mg/L)",
      risk_esc_opt: "Somente amplificação tóxica",
      d3_hl_label: "Destacar Trajetória do Composto",
      d3_hl_none: "Nenhum destaque (nuvem completa)",
      cam_iso: "Isométrica",
      cam_xy: "Frontal (X–Y)",
      cam_zy: "Lateral (Z–Y)",
      cam_xz: "Topo (X–Z)",
      d3_links_btn: "Ligações Pai–Filho",
      zoom_in: "Zoom +",
      zoom_out: "Zoom −",
      d3_autorotate: "Rotação Automática",
      d3_reset: "Resetar Câmera",
      d3_hint: "Arraste para rotacionar · Roda do mouse para zoom · Shift + arraste para mover · Clique em um ponto para inspecionar",
      exp_status_label: "Status da Cascata",
      flt_all: "Todos",
      flt_with_tp: "Cascata ativa",
      flt_no_tp: "Apenas precursor",
      exp_pw_label: "Via de Transformação Ativa",
      pw_all: "Todas as vias",
      pw_photolysis: "Fotólise Direta",
      pw_hydrolysis: "Hidrólise",
      pw_oxidation: "Oxidação",
      pw_envmicro: "Microbiana Ambiental",
      exp_sort_label: "Ordenação",
      sort_name: "Ordem alfabética (A–Z)",
      sort_delta: "Maior amplificação tóxica (ΔpLC50)",
      sort_nodes: "Maior tamanho da cascata (nós)",
      sort_tox: "Maior toxicidade do precursor (pLC50 G0)",
      exp_search_label: "Busca Instantânea (Nome, CASRN, DTXSID ou SMILES)",
      search_placeholder: "Ex.: Diclofenac, 80-05-7, MCPA, c1ccc...",
      btn_export_csv: "Baixar CSV",
      btn_export_csv_filtered: "Baixar CSV (Recorte Filtrado)",
      btn_lineage_toggle: "Destacar Linhagem",
      btn_view_3d: "Ver trajetória em 3D",
      btn_reset: "Resetar",
      exp_nodes_title: "Nós da Cascata — Precursor e Metabólitos (Clique para inspecionar)",
      exp_nodes_sub: "Atributos físico-químicos, pLC50 &plusmn; &sigma;, LC50 (mg/L), probabilidade acumulada e classe de risco GHS/EPA",
      exp_edges_title: "Arestas e Reações de Transformação (Clique para inspecionar)",
      exp_edges_sub: "Regras SMARTS/SMIRKS aplicadas, via ambiental, probabilidade bayesiana e rendimento empírico CTS",
      cmp_title: "Comparador Interativo de Moléculas (Até 3 Precursores ou Metabólitos)",
      cmp_sub: "Fixe moléculas diretamente pelo Explorador de Cascatas, pela Ficha 3D ou pelo seletor rápido abaixo para comparar ecotoxicidade, incerteza, propriedades físico-químicas e AD lado a lado",
      cmp_export_csv: "Baixar CSV da Comparação",
      cmp_clear: "Limpar Seleção",
      cmp_pick_comp: "1. Selecionar Composto",
      cmp_pick_node: "2. Selecionar Nó (Precursor G0 ou Metabólito G1/G2)",
      cmp_add_btn: "+ Fixar na Comparação",
      cmp_preset_btn: "Exemplo (3 Moléculas)",
      cmp_chart_title: "Comparação Quantitativa Lado a Lado",
      cmp_chart_sub: "Comparação visual de pLC50 (com ±1σ), Massa Molar (Da), LogP e TPSA (Å²) entre as moléculas fixadas",
      pan_title: "Filtros Analíticos da Base Consolidada",
      pan_sub: "Clique em qualquer composto nos gráficos ou na tabela para abrir sua cascata completa",
      pan_flt_all: "Todos",
      pan_flt_with_tp: "Com cascata ativa",
      pan_flt_esc: "Com amplificação tóxica",
      pan_flt_no_tp: "Apenas precursor (0 produtos)",
      pan_flt_ph: "Via: Fotólise",
      pan_flt_hy: "Via: Hidrólise",
      pan_flt_ox: "Via: Oxidação",
      pan_flt_em: "Via: Microbiana",
      pan_bars_title: "Tamanho das Cascatas e Perfil de Risco GHS/EPA",
      pan_bars_sub: "Total de nós (G0 + G1 + G2) segmentados por classe de risco agudo aquático",
      pan_shift_title: "Deslocamento de Ecotoxicidade Secundária (Precursor G0 vs. Metabólito de Pico)",
      pan_shift_sub: "&Delta;pLC50 = máx(pLC50 dos metabólitos) &minus; pLC50 do precursor (ordenado pela maior amplificação)",
      pan_uq_tox_title: "Incerteza Bayesiana (σ) vs. Toxicidade Predita (pLC50)",
      pan_uq_tox_sub: "Relação entre incerteza preditiva e toxicidade aguda em Daphnia magna (48 h) nos nós do recorte filtrado (losangos = G0 | círculos = G1/G2)",
      pan_exp_title: "Predito vs. Experimental US EPA ECOTOX (48 h)",
      pan_exp_sub: "Concordância do Comitê Bayesiano (±1σ) frente aos compostos com valor experimental real no recorte filtrado",
      pan_pw_title: "Vias de Transformação Ativas por Classe de Risco do Produto",
      pan_pw_sub: "Contagem de arestas dirigidas por mecanismo ambiental e geração (G1 / G2)",
      pan_phys_title: "Espaço Físico-Químico (LogP vs. Massa Molar)",
      pan_phys_sub: "Losangos = precursores G0 | Círculos = metabólitos G1/G2 coloridos por risco GHS/EPA",
      pan_table_title: "Tabela Consolidada dos Compostos Avaliados",
      pan_table_sub: "Clique em qualquer linha para abrir o composto no Explorador de Cascatas ou fixe no Comparador",
      aud_rules_title: "Regras SMARTS/SMIRKS Ativas por Via Ambiental",
      aud_rules_sub: "Proveniência técnica registrada em <code>outputs/reports/loaded_rules_audit.json</code>",
      aud_sources_title: "Fontes Científicas e Volume de Dados Integrados",
      aud_sources_sub: "Auditoria de dados consolidados para <em>Daphnia magna</em> (48 h)",
      aud_notp_title: "Transparência sobre Compostos sem Produtos de Transformação",
      aud_notp_sub: "Compostos mantidos estritamente com 1 nó (precursor) e 0 arestas sob o conjunto atual de regras, sem fabricação de rotas",
      footer_html: "ABCChem 2026 — Inferência de risco em sistemas químicos dinâmicos: modelagem computacional de transformações ambientais e ecotoxicidade emergente em <em>Daphnia magna</em> (48 h). Painel HTML autocontido gerado por <code>scripts/build_interactive_html.py</code>.",
      risk: { CRITICAL: "Crítico", HIGH: "Alto", MODERATE: "Moderado", LOW: "Baixo", UNDETERMINED: "Indeterminado" },
      ad: { IN_DOMAIN: "Dentro do Domínio", BORDERLINE: "Limítrofe", OUT_OF_DOMAIN: "Fora do Domínio", UNDETERMINED: "Indeterminado" },
      pw: { photolysis: "Fotólise Direta", hydrolysis: "Hidrólise", oxidation: "Oxidação", envmicro: "Microbiana Ambiental" },
      pw_short: { photolysis: "Fotólise", hydrolysis: "Hidrólise", oxidation: "Oxidação", envmicro: "Microbiana" },
      axis_meta: {
        mw: { label: "Massa Molar (Da)", unit: "Da", digits: 1 },
        logp: { label: "LogP", unit: "", digits: 2 },
        generation: { label: "Geração na Cascata", unit: "", digits: 0 },
        cascade_size: { label: "Complexidade da Cascata (nós)", unit: "nós", digits: 0 },
        plc50_pred: { label: "pLC50 Predito (Daphnia magna 48 h)", unit: "−log10 mol/L", digits: 2 },
        log10_lc50: { label: "log10 LC50 (mg/L)", unit: "log10 mg/L", digits: 2 },
        uncertainty_std: { label: "Incerteza Bayesiana (σ)", unit: "pLC50", digits: 2 },
        pathway_prob: { label: "Probabilidade de Rota (P)", unit: "", digits: 2 },
        tpsa: { label: "TPSA (Å²)", unit: "Å²", digits: 1 }
      },
      na: "Indisponível",
      not_applicable: "Não aplicável",
      committee_full: "Comitê Bayesiano Calibrado",
      committee_short: "Comitê Calibrado",
      node_s: "nó",
      node_p: "nós",
      edge_s: "aresta",
      edge_p: "arestas",
      precursor_g0: "Precursor (G0)",
      metabolite_g: "Metabólito (G{g})",
      g0_col: "G0 — Precursor",
      g_col: "G{g} — Metabólitos ({n})",
      hb_ecotox: "{n} compostos ECOTOX 48 h",
      hb_rules: "{n} regras SMARTS/SMIRKS",
      hb_comps: "{n} compostos avaliados",
      hb_graph: "{nodes} nós · {edges} arestas",
      kpi_train_l: "Base de Treino (Daphnia magna 48 h)",
      kpi_train_s: "{n} registros experimentais deduplicados",
      kpi_r2_l: "Melhor R² no Teste Independente",
      kpi_uq_l: "Cobertura Bayesiana IC 95% (Comitê)",
      kpi_uq_s: "Alvo nominal 0,950 (escala = {s})",
      kpi_rules_l: "Regras SMARTS/SMIRKS Ativas",
      kpi_rules_s: "{ph} fotólise + {hy} hidrólise CTS integradas",
      kpi_cohort_l: "Base Consolidada Avaliada",
      kpi_cohort_v: "{n} compostos",
      kpi_cohort_s: "{nodes} nós ({edges} arestas dirigidas)",
      kpi_esc_l: "Amplificações de Risco GHS/EPA",
      kpi_esc_s: "{tr} com cascata ativa · {no} apenas precursor",
      bench_sub: "Avaliação em teste independente (n = {n}, sem sobreposição de InChIKey) em pLC50 (−log10 mol/L)",
      rmse_leg: "RMSE (menor melhor)",
      mae_leg: "MAE (menor melhor)",
      r2_leg: "R² (maior melhor)",
      target_95: "Alvo nominal 0,95",
      th_model: "Modelo",
      th_ntest: "n (teste)",
      th_ad_band: "Faixa de Domínio",
      ad_unavailable: "Estratificação por domínio indisponível.",
      evo_sub: "Ciclo #{id} (semente = {seed}, épocas = {epochs}, n_validados = {nv}) — comparação direta no mesmo conjunto de teste independente (n = {nt})",
      th_before_after: "Antes → Depois / Δ",
      parity_x: "Referência 48 h — pLC50 (−log10 mol/L)",
      parity_y: "Comitê Predito (pLC50)",
      parity_exp_lbl: "ECOTOX Experimental",
      parity_ref_test: "Referência T.E.S.T.",
      parity_committee: "Comitê",
      struct_unavail: "Estrutura 2D indisponível",
      d3_sub: "Exibindo {n} de {tot} moléculas reais ({c} compostos consolidados) — Eixo X: {x} | Eixo Y: {y} | Eixo Z: {z}",
      d3_ood_note: " · Filtro OUT_OF_DOMAIN exibe as {casc} cascatas com {cnt} metabólitos fora do domínio auditados em node_ad_breakdown",
      d3_size_enc: "Tamanho",
      d3_size_val: "Losango fixo (G0) · Raio ∝ pLC50 (G1/G2)",
      d3_color_enc: "Cor",
      d3_color_val: "Classe de risco agudo GHS/EPA",
      d3_sel_coords: "Ponto Selecionado (X, Y, Z)",
      d3_links_label: "Ligações 3D",
      d3_links_on: "Ativas ({n} arestas visíveis)",
      d3_links_off: "Ocultas",
      d3_no_pts: "Nenhum ponto disponível nos filtros atuais.",
      d3_card_title: "Ficha Técnica 3D",
      d3_open_explorer: "Abrir cascata completa no Explorador",
      kv_compound: "Composto",
      kv_role: "Papel",
      kv_plc50: "pLC50 (48 h)",
      kv_ci95: "IC 95% pLC50",
      kv_lc50: "LC50 Predita",
      kv_prob: "Prob. de Rota",
      kv_mw: "Massa Molar",
      kv_logp_tpsa: "LogP / TPSA",
      kv_ad: "Domínio (AD)",
      kv_ecotox_exp: "ECOTOX Exp.",
      kv_test_ref: "US EPA T.E.S.T.",
      kv_identifier: "Identificador",
      kv_solubility: "Solubilidade",
      kv_pathway: "Via Ambiental",
      kv_rule_id: "Código da Regra",
      kv_reaction: "Reação",
      kv_bayes_prob: "Prob. Bayesiana",
      kv_cts_yield: "Produção CTS",
      kv_cts_mean: "média empírica",
      kv_reactant: "Reagente",
      kv_product: "Produto",
      showing_comps: "Exibindo {n} de {tot} compostos",
      no_match_comps: "Nenhum composto corresponde aos filtros aplicados.",
      none_selected: "Nenhum composto selecionado",
      tag_notp: "0 produtos",
      tag_esc: "Escalada",
      badge_esc_detail: "Amplificação Tóxica ({from} → {to})",
      kpi_cascade_l: "Estrutura da Cascata",
      kpi_cascade_tp: "{n} produtos de transformação (até G{g})",
      kpi_cascade_only: "Apenas composto precursor (G0)",
      kpi_g0_l: "Toxicidade Precursor (G0)",
      kpi_peak_l: "Metabólito Mais Tóxico",
      kpi_notp_l: "Produtos de Transformação",
      kpi_notp_s: "Sem rotas comprovadas sob as regras ativas",
      kpi_ref_l: "Referências 48 h (Daphnia magna)",
      kpi_ref_none: "Sem registro 48 h não-censurado",
      kpi_ref_recs: "{n} registros experimentais",
      alert_notp: "<strong>Sem produtos de transformação comprovados:</strong> <b>{name}</b> apresenta exclusivamente o composto precursor (<code>1 nó / 0 arestas / 0 produtos</code>) sob as {rules} regras SMARTS/SMIRKS ativas e os dados disponíveis. Sua predição em <em>Daphnia magna</em> (48 h) é exibida integralmente sem fabricação de rotas.",
      alert_esc: "<strong>Alerta de amplificação tóxica:</strong> pelo menos um produto de transformação de <b>{name}</b> eleva a classificação aguda GHS/EPA de <b>{from}</b> para <b>{to}</b> (&Delta;pLC50 = +{delta}).",
      edge_selected: "Aresta Selecionada",
      node_label_h: "Nó {id}",
      th_node: "Nó",
      th_gen: "Geração",
      th_id: "Identificador",
      th_risk: "Risco GHS/EPA",
      th_action: "Ação",
      th_transition: "Transição",
      th_pathway: "Via Ambiental",
      th_rule: "Regra SMARTS/SMIRKS",
      th_prob: "Probabilidade",
      th_cts: "Produção CTS",
      no_edges_msg: "Nenhuma aresta registrada — apenas o composto precursor está presente sob o conjunto atual de regras.",
      lin_title: "Rastreamento de Rota Ancestral (G0 → G1 → G2)",
      lin_notp: "Composto sem produtos de transformação (0 arestas): apenas o precursor G0 está presente; não há caminhos ancestrais ou descendentes.",
      lin_g0_summary: "Nó precursor selecionado ({id} · G0). Existem {descNodes} metabólitos descendentes alcançáveis em {descEdges} arestas dirigidas.",
      lin_tp_summary: "Nó selecionado: {id} (G{g}) · Probabilidade acumulada real (P): {pp} [IC 95%: {lo}; {hi}] · ΔpLC50 vs. G0: {delta} · {nPaths} rota(s) ancestral(is) a partir de G0 e {descCount} nó(s) descendente(s).",
      lin_anc_heading: "Rotas ancestrais de G0 até {id}",
      lin_desc_heading: "Descendentes diretos a partir de {id}",
      lin_step_prod: "Produto das etapas",
      lin_real_acc: "Prob. acumulada real do nó",
      lin_no_desc: "Nó terminal (sem descendentes gerados em gerações subsequentes).",
      btn_pin: "+ Comparar",
      btn_pinned: "Fixado ✓",
      btn_remove: "Remover",
      cmp_limit_msg: "Limite de 3 moléculas atingido. Remova um item no Comparador para fixar outro.",
      cmp_status: "{n} de 3 posições preenchidas no Comparador.",
      cmp_empty_slot: "Posição livre ({idx}/3) — fixe um precursor ou metabólito pelo seletor acima, pelo Explorador ou pela cena 3D.",
      cmp_ad_parent_note: "AD do precursor da cascata",
      cmp_ecotox_parent_note: "Ref. ECOTOX do precursor",
      cmp_open_exp: "Abrir no Explorador",
      cmp_chart_empty: "Fixe pelo menos 2 moléculas para visualizar o gráfico comparativo lado a lado.",
      pan_kpi_sel: "Compostos na Seleção",
      pan_kpi_sel_s: "De {tot} compostos consolidados",
      pan_kpi_act: "Cascata Ativa / Apenas Precursor",
      pan_kpi_act_no: "{n} sem produtos comprovados",
      pan_kpi_act_all: "Todos com transformação ativa",
      pan_kpi_esc: "Amplificações de Risco",
      pan_kpi_esc_s: "Elevação de classe GHS/EPA em metabólitos",
      pan_kpi_space: "Espaço Químico Gerado",
      pan_kpi_space_s: "Nós únicos / arestas dirigidas",
      no_tp_in_sel: "Nenhum composto com produtos de transformação nesta seleção.",
      uq_tox_x: "Toxicidade Predita — pLC50 (−log10 mol/L)",
      uq_tox_y: "Incerteza Bayesiana — σ (pLC50)",
      uq_tox_mean: "σ médio = {v}",
      exp_par_x: "Experimental US EPA ECOTOX — pLC50 (48 h)",
      exp_par_y: "Predito pelo Comitê — pLC50 (±1σ)",
      exp_par_none: "Nenhum composto com valor experimental ECOTOX 48 h nesta seleção.",
      exp_stat_in95: "No IC 95%",
      phys_x: "Massa Molar (Da)",
      th_comp: "Composto",
      th_nodes_edges: "Nós / Arestas",
      th_active_pw: "Vias Ativas",
      th_risk_g0: "Risco G0",
      th_peak_tp: "Metabólito de Pico",
      th_ad: "Domínio (AD)",
      th_ecotox: "ECOTOX Exp.",
      aud_kpi_ecotox: "Registros ECOTOX Consolidados",
      aud_kpi_ecotox_s: "{n} duplicatas removidas",
      aud_kpi_leak: "Validação Sem Vazamento",
      aud_kpi_leak_v: "{n} sobreposições",
      aud_kpi_leak_s: "Treino {tr} · Validação {va} · Teste {te}",
      aud_kpi_rules: "Regras SMARTS/SMIRKS Ativas",
      aud_kpi_rules_s: "{ph} fotólise + {hy} hidrólise CTS validadas",
      aud_kpi_ad: "Domínio de Aplicabilidade (Nós)",
      aud_kpi_ad_s: "Limítrofe: {b} · Fora: {o}",
      th_status: "Situação",
      th_active_rules: "Regras Ativas",
      th_source_files: "Arquivos Fonte",
      status_ok: "Ativo e validado",
      th_sci_source: "Fonte Científica",
      th_volume: "Volume Integrado",
      th_audit_note: "Observação de Auditoria",
      src_rows: [
        ["US EPA ECOTOX (CSV)", "{ec_k} registros válidos 48 h", "{ec_c} CASRN únicos"],
        ["US EPA ECOTOX (Planilhas Aquáticas)", "{ex_k} registros válidos 48 h", "{ex_d} valores censurados descartados"],
        ["Base QSAR Consolidada (48 h)", "{qc} compostos válidos", "{eu} registros experimentais deduplicados"],
        ["US EPA DSSTox / CompTox", "{dm}/{dr} CASRN resolvidos", "Padronização de SMILES, InChIKey e massa molar"],
        ["ECHA IUCLID (ToxValDB)", "{em} compostos vinculados", "Metadados regulatórios cruzados"],
        ["US EPA CTS (Transformação Ambiental)", "{cf} arquivos processados", "{cp} regras de fotólise + {ch} de hidrólise validadas no RDKit"]
      ],
      th_graph_struct: "Estrutura no Grafo",
      th_plc50_pred: "pLC50 Predito (48 h)",
      notp_struct_val: "1 nó / 0 arestas",
      csv_comp_headers: ["Composto", "CASRN", "DTXSID", "InChIKey", "SMILES", "Nos", "Arestas", "Geracao_Max", "Possui_Produtos", "Vias_Ativas", "Risco_G0", "pLC50_G0", "Incerteza_Sigma_G0", "LC50_G0_mg_L", "pLC50_Metabolito_Pico", "Risco_Metabolito_Pico", "Delta_pLC50", "Amplificacao_Toxica", "Dominio_Aplicabilidade", "Max_Tanimoto", "ECOTOX_Experimental_pLC50", "US_EPA_TEST_pLC50"],
      csv_cmp_headers: ["Composto", "No", "Geracao", "Identificador", "CASRN", "InChIKey", "SMILES", "pLC50", "Incerteza_Sigma", "IC95_Inf", "IC95_Sup", "LC50_mg_L", "Risco_GHS_EPA", "LogP", "Massa_Molar_Da", "TPSA_A2", "Prob_Rota", "Dominio_Aplicabilidade", "Max_Tanimoto", "ECOTOX_Experimental_pLC50"],
      yes: "Sim",
      no: "Não",
      syn_title: "Sinergia do Comitê Híbrido (GNN, DNN, RF, GBM) e Calibração Bayesiana",
      syn_sub: "Ganho real da combinação híbrida frente aos modelos individuais, salto de cobertura empírica (PICP) via calibração bayesiana e comportamento no Domínio de Aplicabilidade",
      syn_pareto_title: "Precisão Preditiva (R²) vs. Cobertura Bayesiana (PICP 95%)",
      syn_pareto_sub: "Comparação direta entre arquiteturas individuais e o Comitê Calibrado frente ao alvo nominal de 0,95",
      syn_ad_title: "Comportamento do Comitê no Domínio de Aplicabilidade (AD)",
      syn_ad_sub: "Erro (RMSE), R², cobertura (PICP) e largura adaptativa do intervalo (MPIW) por estrato de similaridade Tanimoto",
      syn_k_gain: "Ganho Híbrido vs. Média Individual",
      syn_k_gain_s: "RMSE {c_rmse} vs. média {m_rmse} ({d_rmse}) · R² {c_r2} vs. {m_r2}",
      syn_k_cal: "Salto de Cobertura Bayesiana (PICP)",
      syn_k_cal_s: "Comitê {c_picp} vs. média individual {m_picp} (escala = {scale})",
      syn_k_ad_in: "Fidelidade em IN_DOMAIN",
      syn_k_ad_in_s: "n = {n} · RMSE {rmse} · PICP {picp} · MPIW {mpiw}",
      syn_k_ad_ood: "Proteção Conservadora em OUT_OF_DOMAIN",
      syn_k_ad_ood_s: "n = {n} · MPIW ampliado para {mpiw} (Δ {d_mpiw} vs. IN_DOMAIN)",
      syn_pareto_x: "Cobertura Empírica no IC 95% (PICP — alvo 0,95)",
      syn_pareto_y: "Coeficiente de Determinação (R² no teste)",
      syn_ad_axis_l: "RMSE / R² / PICP",
      syn_ad_axis_r: "MPIW",
      btn_focus_peak: "Focar Pico Tóxico",
      btn_focus_tp: "Focar Pico",
      btn_copy: "Copiar",
      btn_copied: "Copiado ✓",
      toast_copied: "{label} copiado para a área de transferência.",
      toast_csv: "CSV exportado ({n} registros): {file}",
      toast_pinned: "Molécula fixada no Comparador ({n}/3).",
      toast_unpinned: "Molécula removida do Comparador ({n}/3).",
      toast_focus_peak: "Foco aplicado no metabólito mais tóxico: {id} (pLC50 {val}).",
      mat_title: "Matriz de Transição de Risco (G0 → Metabólito de Pico)",
      mat_sub: "Transições entre classes GHS/EPA após transformação ambiental (clique em uma célula para focar os compostos; compostos sem TPs permanecem na diagonal)",
      mat_clear: "Limpar Foco",
      mat_row_hdr: "Precursor (G0)",
      mat_col_hdr: "Metabólito de Pico (G1/G2)",
      mat_cell_esc: "Escalada",
      mat_cell_same: "Estável",
      mat_cell_low: "Atenuado",
      mat_cell_empty: "Nenhum composto nesta transição.",
      mat_focus_hdr: "Transição {from} → {to}: {n} composto(s) ({notp} apenas precursor)",
      wpot_title: "Potência de Pico vs. Potência Ponderada pela Probabilidade da Rota",
      wpot_sub: "Contraste entre max(pLC50) dos metabólitos e a potência esperada ponderada por pathway_prob em relação ao precursor G0 (clique para focar o metabólito de pico)",
      wpot_leg_g0: "Precursor G0",
      wpot_leg_w: "Ponderada (pathway_prob)",
      wpot_leg_pk: "Pico (máx. TP)",
      wpot_tip_w: "Potência ponderada (P)",
      wpot_tip_pk: "Metabólito de pico",
      sim_title: "Simulador Interativo de Limiar de Concentração Aquática (LC<sub>50</sub> — <em>Daphnia magna</em> 48 h)",
      sim_sub: "Ajuste o limiar regulatório de LC50 para identificar compostos aparentemente seguros pelo precursor (G0) que cruzam o limite crítico via produtos de transformação (G1/G2)",
      sim_slider_lbl: "Limiar de LC50 (escala logarítmica)",
      sim_ci_opt: "Usar limite conservador do IC 95%",
      sim_mode_pt: "Estimativa pontual (LC50)",
      sim_mode_ci: "Limite conservador IC 95% (LC50 inf.)",
      sim_kpi_hidden: "Risco Oculto (G0 Seguro → TP Crítico)",
      sim_kpi_hidden_s: "Pareceriam seguros por G0, mas ultrapassam {thr} mg/L em G1/G2",
      sim_kpi_parent: "Crítico Já no Precursor (G0 ≤ Limiar)",
      sim_kpi_parent_s: "Ultrapassam {thr} mg/L antes da transformação",
      sim_kpi_safe: "Abaixo do Limiar em Toda a Cascata",
      sim_kpi_safe_s: "Precursor e metabólitos acima de {thr} mg/L",
      sim_kpi_notp: "Sem Produtos de Transformação (0 TPs)",
      sim_kpi_notp_s: "Avaliados estritamente no precursor G0",
      sim_none_hidden: "Nenhum composto em risco oculto sob o limiar de {thr} mg/L neste modo.",
      sim_th_g0_lc50: "LC50 G0 (mg/L)",
      sim_th_tp_lc50: "Menor LC50 TP (mg/L)",
      sim_th_factor: "Fator (G0 / TP)",
      sim_th_crit_tp: "Metabólito Crítico",
      bio_title: "Análise Mecanística de Bioativação (ΔLogP / ΔTPSA vs. ΔpLC50)",
      bio_sub: "Relação físico-química em cada etapa dirigida de transformação (clique em um ponto para abrir a reação no Explorador)",
      bio_x_logp: "Variação de Lipofilicidade — ΔLogP (Produto − Reagente)",
      bio_x_tpsa: "Variação de Área Polar — ΔTPSA (Å², Produto − Reagente)",
      bio_y_plc50: "Ganho de Toxicidade — ΔpLC50 (Produto − Reagente)",
      bio_q_lip: "Bioativação lipofílica",
      bio_q_pol: "Bioativação polar/específica",
      bio_q_det: "Detoxificação",
      bio_stat_edges: "{n} arestas",
      bio_stat_pos: "Bioativadoras (ΔpLC50 > 0): {n} ({pct}%)",
      bio_none: "Nenhuma aresta dirigida disponível nesta seleção.",
      rules_rank_title: "Ranking de Vias e Regras SMARTS/SMIRKS Associadas à Amplificação Tóxica",
      rules_rank_sub: "Regras e mecanismos ordenados pela frequência de etapas bioativadoras (ΔpLC50 > 0) no recorte filtrado",
      rank_by_rules: "Por Regra",
      rank_by_pw: "Por Via",
      th_bio_count: "Bioativadoras / Total",
      th_bio_rate: "Taxa (%)",
      th_mean_delta: "ΔpLC50 Médio",
      th_max_delta: "ΔpLC50 Máx.",
      th_top_case: "Maior Amplificação",
      btn_pres_enter: "Modo Apresentação",
      btn_pres_exit: "Sair da Apresentação",
      btn_dl_svg: "SVG ↓",
      toast_svg: "Gráfico SVG exportado: {file}",
      toast_pres_on: "Modo Apresentação ativado (pressione Esc para sair).",
      toast_pres_off: "Modo Apresentação desativado.",
      gen_dyn_title: "Dinâmica Geracional (G0 → G1 → G2) e Pico Tardio de 2ª Geração",
      gen_dyn_sub: "Evolução da toxicidade (pLC50) e da incerteza bayesiana (σ) por profundidade da cascata, destacando compostos com pico tardio estrito (G2 > G1 > G0)",
      gen_metric_sigma: "σ (Incerteza)",
      gen_axis_y_plc: "pLC50 Máximo por Geração (−log10 mol/L)",
      gen_axis_y_std: "Incerteza Bayesiana Média por Geração (σ)",
      gen_mean_lbl: "Média ± 1 DP",
      gen_late_hdr: "Pico Tardio Estrito em 2ª Geração (G2 > G1 > G0): {n} composto(s) — clique para focar o metabólito G2",
      gen_late_none: "Nenhum composto com pico tardio estrito (G2 > G1 > G0) nesta seleção.",
      quad_title: "Quadrante de Priorização Ambiental (P Acumulada vs. pLC50)",
      quad_sub: "Probabilidade acumulada de formação (pathway_prob) cruzada com toxicidade aguda (pLC50) e incerteza (σ, raio) dos metabólitos G1/G2",
      quad_show_all: "Todos os Quadrantes",
      quad_x: "Probabilidade Acumulada de Formação — P (pathway_prob)",
      quad_y: "Toxicidade Aguda Predita — pLC50 (−log10 mol/L)",
      quad_q1_t: "Q1 · Prioridade Máxima",
      quad_q1_s: "P ≥ 0,25 · pLC50 ≥ 5,0",
      quad_q2_t: "Q2 · Risco Oculto",
      quad_q2_s: "P < 0,25 · pLC50 ≥ 5,0",
      quad_q3_t: "Q3 · Alta Formação",
      quad_q3_s: "P ≥ 0,25 · pLC50 < 5,0",
      quad_q4_t: "Q4 · Menor Prioridade",
      quad_q4_s: "P < 0,25 · pLC50 < 5,0",
      quad_size_note: "Raio proporcional à incerteza σ · Clique em um ponto para abrir no Explorador",
      quad_list_hdr: "Principais metabólitos em {q} ({n} no recorte)",
      hubs_title: "Convergência Multi-Via e Hubs Metabólicos",
      hubs_sub: "Metabólitos convergentes com maior grau de entrada e formação simultânea por múltiplas vias ambientais distintas",
      hubs_flt_all: "Todos Convergentes (≥2)",
      hubs_flt_multi: "Multi-Via (≥2 vias)",
      hubs_flt_tri: "3 Vias Simultâneas",
      hubs_kpi_conv: "Nós Convergentes (Grau ≥ 2)",
      hubs_kpi_conv_s: "Metabólitos formados por ≥ 2 rotas na seleção",
      hubs_kpi_multi: "Hubs Multi-Via (≥ 2 Vias)",
      hubs_kpi_multi_s: "Convergência entre mecanismos distintos",
      hubs_kpi_tri: "Hubs de 3 Vias Simultâneas",
      hubs_kpi_tri_s: "Convergência máxima de vias ambientais",
      hubs_kpi_maxdeg: "Maior Grau de Entrada",
      hubs_kpi_maxdeg_s: "{comp} · {nid} ({pws})",
      hubs_none: "Nenhum hub metabólico corresponde ao filtro nesta seleção.",
      th_in_deg: "Grau de Entrada",
      th_n_pws: "Vias Distintas",
      kv_convergence: "Convergência",
      conv_hub_val: "Grau de entrada {deg} · {n} via(s): {pws}",
      conv_hub_tag: "Hub Multi-Via",
      conv_root: "Precursor (nó de origem)",
      cases_bar_lbl: "Roteiro de Casos-Chave:",
      case_diclo: "Bioativação Fotolítica: Diclofenac",
      case_cbz: "Pico Tardio G2: Carbamazepine",
      case_cpf: "Rede Multi-Via: Chlorpyrifos",
      case_bpa: "Controle sem TPs: Bisphenol A",
      toast_case_loaded: "Caso-chave carregado: {label} (foco em {nid}).",
      mix_kpi_shared: "InChIKeys Compartilhados (Base)",
      mix_kpi_shared_s: "{ge80} metabólitos ≥ 80 Da ({all} no total)",
      mix_kpi_crit_sh: "Convergentes Críticos / Altos",
      mix_kpi_crit_sh_s: "Metabólitos compartilhados ≥ 80 Da em risco Crítico ou Alto",
      mix_kpi_sel: "Mistura Ativa (Precursores)",
      mix_kpi_sel_s: "{conv} metabólito(s) convergente(s) compartilhado(s) na mistura",
      mix_kpi_voi: "Prioridade Experimental (VoI Alto)",
      mix_kpi_voi_s: "Metabólitos com pLC50 ≥ 5,0 e σ ≥ 1,0 em Daphnia magna",
      mix_global_title: "Convergência Inter-Cascatas (InChIKey Compartilhados na Base)",
      mix_global_sub: "Metabólitos (G1/G2) idênticos formados por 2 ou mais precursores distintos entre os 66 compostos consolidados",
      mix_hide_small: "Ocultar fragmentos < 80 Da",
      mix_none_shared: "Nenhum metabólito compartilhado corresponde aos filtros atuais.",
      mix_th_ik: "InChIKey do Metabólito",
      mix_th_parents: "Precursores Convergentes",
      mix_eval_title: "Avaliador Interativo de Misturas Co-ocorrentes (2 a 5 Precursores)",
      mix_eval_sub: "Combine precursores co-ocorrentes ou escolha um cenário pré-definido para detectar metabólitos convergentes compartilhados e avaliar o risco cumulativo",
      mix_pre_tri: "Triazinas & Fenilureias",
      mix_pre_op: "Organofosforados",
      mix_pre_ph: "Fármacos & Antibióticos",
      mix_add_btn: "+ Adicionar à Mistura",
      mix_limit_msg: "A mistura suporta entre 2 e 5 precursores simultâneos.",
      mix_conv_hdr: "Metabólitos Convergentes Compartilhados na Mistura ({n})",
      mix_conv_none: "Nenhum InChIKey de metabólito (G1/G2) é compartilhado entre os precursores desta mistura sob o filtro atual de massa molar.",
      tu_title: "Simulador de Unidades Tóxicas (∑ TU) em <em>Daphnia magna</em> (48 h)",
      tu_sub: "Decomposição em tempo real da fração de Unidades Tóxicas (TU = C / LC50) atribuída aos precursores (G0) frente aos metabólitos (G1/G2) ponderados por pathway_prob",
      tu_reset_10: "Igualar em 10 μg/L",
      tu_export_csv: "Baixar CSV da Mistura",
      tu_disclaimer: "Nota metodológica: as concentrações ambientais em μg/L abaixo são parâmetros de cenário ajustados livremente pelo usuário, aplicados sobre as LC50 (mg/L) e probabilidades de rota (pathway_prob) reais preditas pelo comitê.",
      tu_kpi_total: "∑ TU Total da Mistura",
      tu_kpi_total_s: "Soma aditiva de concentração (Precursores + Metabólitos)",
      tu_kpi_g0: "∑ TU dos Precursores (G0)",
      tu_kpi_g0_s: "{pct}% da carga tóxica total da mistura",
      tu_kpi_tp: "∑ TU dos Metabólitos (G1/G2)",
      tu_kpi_tp_s: "{pct}% da carga tóxica total (ponderado por pathway_prob)",
      tu_kpi_driver: "Principal Contribuinte (TP)",
      tu_kpi_driver_s: "{comp} · {nid} (TU = {val})",
      tu_leg_g0: "Precursor (G0)",
      tu_leg_tp: "Metabólitos (G1/G2 ponderados)",
      tu_axis_x: "Unidades Tóxicas (TU = C / LC50)",
      tu_csv_headers: ["Composto", "Concentracao_ug_L", "LC50_G0_mg_L", "TU_Precursor_G0", "TU_Metabolitos_Ponderado", "TU_Total", "Fracao_Metabolitos_Pct", "Possui_Produtos"],
      voi_title: "Matriz de Priorização Experimental (Valor de Informação — Risco vs. Incerteza Bayesiana)",
      voi_sub: "Cruza toxicidade aguda predita (pLC50), dispersão bayesiana (σ) e Domínio de Aplicabilidade (AD) para apontar os metabólitos com maior ganho de informação em ensaios laboratoriais direcionados em Daphnia magna",
      voi_sort_voi: "Ordenar: VoI (pLC50 × σ)",
      voi_sort_std: "Ordenar: Maior σ",
      voi_sort_plc: "Ordenar: Maior pLC50",
      voi_x: "Incerteza Bayesiana Predita — σ (pLC50)",
      voi_y: "Toxicidade Aguda Predita — pLC50 (−log10 mol/L)",
      voi_q_top: "Prioridade Máxima de Ensaio (Alto Risco + Alta Incerteza)",
      voi_stat_n: "{n} metabólitos (G1/G2)",
      voi_stat_hi: "Zona de ensaio prioritário (pLC50 ≥ 5,0 e σ ≥ 1,0): {n}",
      voi_stat_ood: "Cascatas com nós OUT_OF_DOMAIN exibidas",
      voi_th_score: "Índice VoI (pLC50×σ)",
      voi_none: "Nenhum metabólito disponível para o filtro de domínio selecionado."
    },
    en: {
      page_title: "ABCChem 2026 — Interactive Environmental Transformation & Ecotoxicity Dashboard (Daphnia magna 48 h)",
      header_title: "ABCChem 2026 — Risk Inference in Dynamic Chemical Systems",
      header_subtitle: "Self-contained interactive dashboard (100% offline) for environmental transformation modeling and acute ecotoxicity in <em>Daphnia magna</em> (48 h)",
      nav_aria: "Primary navigation",
      tab_overview: "1. Executive Summary & QSAR Committee",
      tab_3d: "2. 3D Exploration — Daphnia magna (48 h)",
      tab_explorer: "3. Cascade Explorer",
      tab_compare: "4. Molecule Comparator",
      tab_panorama: "5. Analytical Overview",
      tab_mixtures: "6. Cumulative Risk, Mixtures & Regulatory Decision",
      tab_audit: "7. Audit & Traceability",
      compare_shortcut: "Comparator",
      ov_perf_title: "Predictive Performance on Held-Out Test Set (<em>Daphnia magna</em> 48 h)",
      ov_uq_title: "Bayesian Uncertainty Calibration (95% CI — PICP vs. MPIW)",
      ov_uq_sub: "Empirical coverage (PICP) relative to the 0.95 nominal target and mean prediction interval width (MPIW)",
      ov_parity_title: "External and Experimental Parity (pLC50 — 48 h)",
      ov_parity_sub: "Calibrated Bayesian Committee (&plusmn;1&sigma;) versus external US EPA T.E.S.T. benchmark and experimental US EPA ECOTOX",
      parity_both: "Both",
      parity_test: "US EPA T.E.S.T. Only",
      parity_ecotox: "Experimental ECOTOX Only",
      ov_bench_title: "Consolidated Predictive Committee Metrics",
      ov_bench_sub: "Real evaluation metrics on the independent held-out test set with zero InChIKey overlap",
      ov_ad_title: "Stratified Performance by Applicability Domain",
      ov_ad_sub: "Maximum Tanimoto similarity (Morgan 2048-bit) and training-set molecular weight / LogP bounds",
      ov_evo_title: "Model Evolution Comparison (Before vs. After)",
      d3_title: "Interactive 3D Acute Ecotoxicity Space in <em>Daphnia magna</em> (48 h)",
      d3_gen_label: "Cascade Generation",
      d3_gen_all: "All generations (G0 + G1 + G2)",
      d3_gen_g0: "Parents only (G0)",
      d3_gen_g1: "G1 metabolites only",
      d3_gen_g2: "G2 metabolites only",
      d3_gen_tps: "All metabolites (G1 + G2)",
      d3_ad_label: "Applicability Domain (AD)",
      d3_ad_all: "All domains",
      ad_IN_DOMAIN: "In Domain (IN_DOMAIN)",
      ad_BORDERLINE: "Borderline (BORDERLINE)",
      ad_OUT_OF_DOMAIN: "Out of Domain (OUT_OF_DOMAIN)",
      ad_OUT_OF_DOMAIN_3D: "Out of Domain (cascades with OUT_OF_DOMAIN nodes)",
      d3_ax_x: "X-Axis (Structural Dimension)",
      d3_ax_y: "Y-Axis (Daphnia magna 48 h Toxicity)",
      d3_ax_z: "Z-Axis (Uncertainty / Probability)",
      ax_mw: "Molecular Weight (Da)",
      ax_logp: "Lipophilicity (LogP)",
      ax_generation: "Cascade Generation (G0, G1, G2)",
      ax_cascade_size: "Cascade Complexity (node count)",
      ax_plc50_pred: "Predicted Toxicity — pLC50 (−log10 mol/L)",
      ax_log10_lc50: "Lethal Concentration — log10 LC50 (mg/L)",
      ax_uncertainty_std: "Bayesian Uncertainty (σ in pLC50)",
      ax_pathway_prob: "Cumulative Pathway Probability (P)",
      ax_tpsa: "Topological Polar Surface Area — TPSA (Å²)",
      filter_risk_label: "GHS/EPA Risk Class",
      risk_all: "All classes",
      risk_crit_opt: "Critical (LC50 ≤ 1 mg/L)",
      risk_high_opt: "High (1–10 mg/L)",
      risk_mod_opt: "Moderate (10–100 mg/L)",
      risk_low_opt: "Low (> 100 mg/L)",
      risk_esc_opt: "Toxicity escalation only",
      d3_hl_label: "Highlight Compound Trajectory",
      d3_hl_none: "No highlight (full cloud)",
      cam_iso: "Isometric",
      cam_xy: "Front (X–Y)",
      cam_zy: "Side (Z–Y)",
      cam_xz: "Top (X–Z)",
      d3_links_btn: "Parent–Child Links",
      zoom_in: "Zoom +",
      zoom_out: "Zoom −",
      d3_autorotate: "Auto-Rotate",
      d3_reset: "Reset Camera",
      d3_hint: "Drag to rotate · Scroll to zoom · Shift + drag to pan · Click any point to inspect",
      exp_status_label: "Cascade Status",
      flt_all: "All",
      flt_with_tp: "Active cascade",
      flt_no_tp: "Parent only",
      exp_pw_label: "Active Transformation Pathway",
      pw_all: "All pathways",
      pw_photolysis: "Direct Photolysis",
      pw_hydrolysis: "Hydrolysis",
      pw_oxidation: "Oxidation",
      pw_envmicro: "Environmental Microbial",
      exp_sort_label: "Sort By",
      sort_name: "Alphabetical (A–Z)",
      sort_delta: "Largest toxicity escalation (ΔpLC50)",
      sort_nodes: "Largest cascade size (nodes)",
      sort_tox: "Highest parent toxicity (G0 pLC50)",
      exp_search_label: "Instant Search (Name, CASRN, DTXSID, or SMILES)",
      search_placeholder: "e.g., Diclofenac, 80-05-7, MCPA, c1ccc...",
      btn_export_csv: "Download CSV",
      btn_export_csv_filtered: "Download CSV (Filtered Slice)",
      btn_lineage_toggle: "Highlight Lineage",
      btn_view_3d: "View trajectory in 3D",
      btn_reset: "Reset",
      exp_nodes_title: "Cascade Nodes — Parent and Transformation Products (Click to inspect)",
      exp_nodes_sub: "Physicochemical descriptors, pLC50 &plusmn; &sigma;, LC50 (mg/L), cumulative pathway probability, and GHS/EPA risk class",
      exp_edges_title: "Transformation Edges and Reactions (Click to inspect)",
      exp_edges_sub: "Applied SMARTS/SMIRKS rules, environmental pathway, Bayesian step probability, and empirical CTS yield",
      cmp_title: "Interactive Molecule Comparator (Up to 3 Parents or Metabolites)",
      cmp_sub: "Pin molecules directly from the Cascade Explorer, the 3D Inspector, or the quick picker below to compare ecotoxicity, uncertainty, physicochemical properties, and AD side by side",
      cmp_export_csv: "Download Comparison CSV",
      cmp_clear: "Clear Selection",
      cmp_pick_comp: "1. Select Compound",
      cmp_pick_node: "2. Select Node (Parent G0 or Metabolite G1/G2)",
      cmp_add_btn: "+ Pin to Comparator",
      cmp_preset_btn: "Load Example (3 Molecules)",
      cmp_chart_title: "Side-by-Side Quantitative Comparison",
      cmp_chart_sub: "Visual comparison of pLC50 (with ±1σ), Molecular Weight (Da), LogP, and TPSA (Å²) across pinned molecules",
      pan_title: "Analytical Filters for the Consolidated Dataset",
      pan_sub: "Click any compound in the charts or table to open its full transformation cascade",
      pan_flt_all: "All",
      pan_flt_with_tp: "With active cascade",
      pan_flt_esc: "With toxicity escalation",
      pan_flt_no_tp: "Parent only (0 products)",
      pan_flt_ph: "Pathway: Photolysis",
      pan_flt_hy: "Pathway: Hydrolysis",
      pan_flt_ox: "Pathway: Oxidation",
      pan_flt_em: "Pathway: Microbial",
      pan_bars_title: "Cascade Size and GHS/EPA Risk Profile",
      pan_bars_sub: "Total nodes (G0 + G1 + G2) segmented by acute aquatic hazard class",
      pan_shift_title: "Secondary Ecotoxicity Shift (Parent G0 vs. Peak Metabolite)",
      pan_shift_sub: "&Delta;pLC50 = max(metabolite pLC50) &minus; parent pLC50 (sorted by largest escalation)",
      pan_uq_tox_title: "Bayesian Uncertainty (σ) vs. Predicted Toxicity (pLC50)",
      pan_uq_tox_sub: "Relationship between predictive uncertainty and acute Daphnia magna (48 h) toxicity across filtered nodes (diamonds = G0 | circles = G1/G2)",
      pan_exp_title: "Predicted vs. Experimental US EPA ECOTOX (48 h)",
      pan_exp_sub: "Calibrated Bayesian Committee (±1σ) agreement against compounds with experimental ECOTOX records in the filtered slice",
      pan_pw_title: "Active Transformation Pathways by Product Risk Class",
      pan_pw_sub: "Directed reaction edge counts by environmental mechanism and generation (G1 / G2)",
      pan_phys_title: "Physicochemical Space (LogP vs. Molecular Weight)",
      pan_phys_sub: "Diamonds = G0 parents | Circles = G1/G2 metabolites colored by GHS/EPA hazard class",
      pan_table_title: "Consolidated Table of Evaluated Compounds",
      pan_table_sub: "Click any row to open the compound in the Cascade Explorer or pin it to the Comparator",
      aud_rules_title: "Active SMARTS/SMIRKS Rules by Environmental Pathway",
      aud_rules_sub: "Technical provenance recorded in <code>outputs/reports/loaded_rules_audit.json</code>",
      aud_sources_title: "Scientific Data Sources and Integrated Volume",
      aud_sources_sub: "Consolidated data audit for <em>Daphnia magna</em> (48 h)",
      aud_notp_title: "Transparency on Compounds Without Transformation Products",
      aud_notp_sub: "Compounds strictly retained as 1 node (parent) and 0 edges under the active rule set, with zero fabricated pathways",
      footer_html: "ABCChem 2026 — Risk inference in dynamic chemical systems: computational modeling of environmental transformations and emerging ecotoxicity in <em>Daphnia magna</em> (48 h). Self-contained HTML dashboard generated by <code>scripts/build_interactive_html.py</code>.",
      risk: { CRITICAL: "Critical", HIGH: "High", MODERATE: "Moderate", LOW: "Low", UNDETERMINED: "Undetermined" },
      ad: { IN_DOMAIN: "In Domain", BORDERLINE: "Borderline", OUT_OF_DOMAIN: "Out of Domain", UNDETERMINED: "Undetermined" },
      pw: { photolysis: "Direct Photolysis", hydrolysis: "Hydrolysis", oxidation: "Oxidation", envmicro: "Environmental Microbial" },
      pw_short: { photolysis: "Photolysis", hydrolysis: "Hydrolysis", oxidation: "Oxidation", envmicro: "Microbial" },
      axis_meta: {
        mw: { label: "Molecular Weight (Da)", unit: "Da", digits: 1 },
        logp: { label: "LogP", unit: "", digits: 2 },
        generation: { label: "Cascade Generation", unit: "", digits: 0 },
        cascade_size: { label: "Cascade Complexity (nodes)", unit: "nodes", digits: 0 },
        plc50_pred: { label: "Predicted pLC50 (Daphnia magna 48 h)", unit: "−log10 mol/L", digits: 2 },
        log10_lc50: { label: "log10 LC50 (mg/L)", unit: "log10 mg/L", digits: 2 },
        uncertainty_std: { label: "Bayesian Uncertainty (σ)", unit: "pLC50", digits: 2 },
        pathway_prob: { label: "Pathway Probability (P)", unit: "", digits: 2 },
        tpsa: { label: "TPSA (Å²)", unit: "Å²", digits: 1 }
      },
      na: "Unavailable",
      not_applicable: "Not applicable",
      committee_full: "Calibrated Bayesian Committee",
      committee_short: "Calibrated Committee",
      node_s: "node",
      node_p: "nodes",
      edge_s: "edge",
      edge_p: "edges",
      precursor_g0: "Parent (G0)",
      metabolite_g: "Metabolite (G{g})",
      g0_col: "G0 — Parent",
      g_col: "G{g} — Metabolites ({n})",
      hb_ecotox: "{n} ECOTOX 48 h compounds",
      hb_rules: "{n} SMARTS/SMIRKS rules",
      hb_comps: "{n} evaluated compounds",
      hb_graph: "{nodes} nodes · {edges} edges",
      kpi_train_l: "Training Set (Daphnia magna 48 h)",
      kpi_train_s: "{n} deduplicated experimental records",
      kpi_r2_l: "Best Held-Out Test R²",
      kpi_uq_l: "Bayesian 95% CI Coverage (Committee)",
      kpi_uq_s: "Nominal target 0.950 (scale = {s})",
      kpi_rules_l: "Active SMARTS/SMIRKS Rules",
      kpi_rules_s: "{ph} photolysis + {hy} CTS hydrolysis integrated",
      kpi_cohort_l: "Consolidated Evaluated Base",
      kpi_cohort_v: "{n} compounds",
      kpi_cohort_s: "{nodes} nodes ({edges} directed edges)",
      kpi_esc_l: "GHS/EPA Risk Escalations",
      kpi_esc_s: "{tr} active cascades · {no} parent only",
      bench_sub: "Independent held-out test evaluation (n = {n}, zero InChIKey overlap) in pLC50 (−log10 mol/L)",
      rmse_leg: "RMSE (lower better)",
      mae_leg: "MAE (lower better)",
      r2_leg: "R² (higher better)",
      target_95: "Nominal target 0.95",
      th_model: "Model",
      th_ntest: "n (test)",
      th_ad_band: "AD Stratum",
      ad_unavailable: "Applicability domain stratification unavailable.",
      evo_sub: "Cycle #{id} (seed = {seed}, epochs = {epochs}, n_validated = {nv}) — direct comparison on the same held-out test set (n = {nt})",
      th_before_after: "Before → After / Δ",
      parity_x: "48 h Reference — pLC50 (−log10 mol/L)",
      parity_y: "Committee Predicted (pLC50)",
      parity_exp_lbl: "Experimental ECOTOX",
      parity_ref_test: "T.E.S.T. Reference",
      parity_committee: "Committee",
      struct_unavail: "2D structure unavailable",
      d3_sub: "Displaying {n} of {tot} real molecules ({c} consolidated compounds) — X-Axis: {x} | Y-Axis: {y} | Z-Axis: {z}",
      d3_ood_note: " · OUT_OF_DOMAIN filter displays the {casc} cascades containing {cnt} out-of-domain metabolites audited in node_ad_breakdown",
      d3_size_enc: "Size",
      d3_size_val: "Fixed diamond (G0) · Radius ∝ pLC50 (G1/G2)",
      d3_color_enc: "Color",
      d3_color_val: "GHS/EPA acute hazard class",
      d3_sel_coords: "Selected Point (X, Y, Z)",
      d3_links_label: "3D Links",
      d3_links_on: "Visible ({n} edges)",
      d3_links_off: "Hidden",
      d3_no_pts: "No molecules match the current filters.",
      d3_card_title: "3D Technical Sheet",
      d3_open_explorer: "Open full cascade in Explorer",
      kv_compound: "Compound",
      kv_role: "Role",
      kv_plc50: "pLC50 (48 h)",
      kv_ci95: "95% CI pLC50",
      kv_lc50: "Predicted LC50",
      kv_prob: "Pathway Prob.",
      kv_mw: "Molecular Weight",
      kv_logp_tpsa: "LogP / TPSA",
      kv_ad: "Domain (AD)",
      kv_ecotox_exp: "Exp. ECOTOX",
      kv_test_ref: "US EPA T.E.S.T.",
      kv_identifier: "Identifier",
      kv_solubility: "Solubility",
      kv_pathway: "Pathway",
      kv_rule_id: "Rule ID",
      kv_reaction: "Reaction",
      kv_bayes_prob: "Bayesian Prob.",
      kv_cts_yield: "CTS Yield",
      kv_cts_mean: "empirical mean",
      kv_reactant: "Reactant",
      kv_product: "Product",
      showing_comps: "Showing {n} of {tot} compounds",
      no_match_comps: "No compounds match the current filters.",
      none_selected: "No compound selected",
      tag_notp: "0 products",
      tag_esc: "Escalated",
      badge_esc_detail: "Toxicity Escalation ({from} → {to})",
      kpi_cascade_l: "Cascade Structure",
      kpi_cascade_tp: "{n} transformation products (up to G{g})",
      kpi_cascade_only: "Parent compound only (G0)",
      kpi_g0_l: "Parent Toxicity (G0)",
      kpi_peak_l: "Most Toxic Metabolite",
      kpi_notp_l: "Transformation Products",
      kpi_notp_s: "No validated pathways under active rules",
      kpi_ref_l: "48 h References (Daphnia magna)",
      kpi_ref_none: "No uncensored 48 h record",
      kpi_ref_recs: "{n} experimental records",
      alert_notp: "<strong>No validated transformation products:</strong> <b>{name}</b> is retained strictly as the parent compound (<code>1 node / 0 edges / 0 products</code>) under the {rules} active SMARTS/SMIRKS rules and available data. Its <em>Daphnia magna</em> (48 h) prediction is reported transparently with zero fabricated pathways.",
      alert_esc: "<strong>Toxicity escalation alert:</strong> at least one transformation product of <b>{name}</b> elevates the acute GHS/EPA hazard class from <b>{from}</b> to <b>{to}</b> (&Delta;pLC50 = +{delta}).",
      edge_selected: "Selected Edge",
      node_label_h: "Node {id}",
      th_node: "Node",
      th_gen: "Gen.",
      th_id: "Identifier",
      th_risk: "GHS/EPA Risk",
      th_action: "Action",
      th_transition: "Transition",
      th_pathway: "Pathway",
      th_rule: "SMARTS/SMIRKS Rule",
      th_prob: "Probability",
      th_cts: "CTS Yield",
      no_edges_msg: "No reaction edges recorded — only the parent compound is present under the current rule set.",
      lin_title: "Ancestral Pathway Trace (G0 → G1 → G2)",
      lin_notp: "Compound without transformation products (0 edges): only the G0 parent is present; no ancestral or descendant pathways exist.",
      lin_g0_summary: "Parent node selected ({id} · G0). There are {descNodes} reachable descendant metabolites across {descEdges} directed edges.",
      lin_tp_summary: "Selected node: {id} (G{g}) · Real cumulative probability (P): {pp} [95% CI: {lo}; {hi}] · ΔpLC50 vs. G0: {delta} · {nPaths} ancestral route(s) from G0 and {descCount} descendant node(s).",
      lin_anc_heading: "Ancestral routes from G0 to {id}",
      lin_desc_heading: "Direct descendants from {id}",
      lin_step_prod: "Step probability product",
      lin_real_acc: "Real node cumulative prob.",
      lin_no_desc: "Terminal node (no descendants generated in subsequent generations).",
      btn_pin: "+ Compare",
      btn_pinned: "Pinned ✓",
      btn_remove: "Remove",
      cmp_limit_msg: "Maximum of 3 molecules reached. Remove one item in the Comparator to pin another.",
      cmp_status: "{n} of 3 Comparator slots filled.",
      cmp_empty_slot: "Open slot ({idx}/3) — pin a parent or metabolite using the picker above, the Cascade Explorer, or the 3D scene.",
      cmp_ad_parent_note: "Cascade parent AD",
      cmp_ecotox_parent_note: "Parent ECOTOX ref.",
      cmp_open_exp: "Open in Explorer",
      cmp_chart_empty: "Pin at least 2 molecules to display the side-by-side quantitative chart.",
      pan_kpi_sel: "Compounds in Selection",
      pan_kpi_sel_s: "Out of {tot} consolidated compounds",
      pan_kpi_act: "Active Cascade / Parent Only",
      pan_kpi_act_no: "{n} without validated products",
      pan_kpi_act_all: "All with active transformations",
      pan_kpi_esc: "Risk Escalations",
      pan_kpi_esc_s: "GHS/EPA class elevation in metabolites",
      pan_kpi_space: "Generated Chemical Space",
      pan_kpi_space_s: "Unique nodes / directed edges",
      no_tp_in_sel: "No compounds with transformation products in this selection.",
      uq_tox_x: "Predicted Toxicity — pLC50 (−log10 mol/L)",
      uq_tox_y: "Bayesian Uncertainty — σ (pLC50)",
      uq_tox_mean: "Mean σ = {v}",
      exp_par_x: "Experimental US EPA ECOTOX — pLC50 (48 h)",
      exp_par_y: "Committee Predicted — pLC50 (±1σ)",
      exp_par_none: "No compounds with experimental 48 h ECOTOX values in this selection.",
      exp_stat_in95: "Within 95% CI",
      phys_x: "Molecular Weight (Da)",
      th_comp: "Compound",
      th_nodes_edges: "Nodes / Edges",
      th_active_pw: "Active Pathways",
      th_risk_g0: "G0 Risk",
      th_peak_tp: "Peak Metabolite",
      th_ad: "Domain (AD)",
      th_ecotox: "Exp. ECOTOX",
      aud_kpi_ecotox: "Consolidated ECOTOX Records",
      aud_kpi_ecotox_s: "{n} duplicates removed",
      aud_kpi_leak: "Leakage-Free Validation",
      aud_kpi_leak_v: "{n} overlaps",
      aud_kpi_leak_s: "Train {tr} · Val {va} · Test {te}",
      aud_kpi_rules: "Active SMARTS/SMIRKS Rules",
      aud_kpi_rules_s: "{ph} photolysis + {hy} validated CTS hydrolysis",
      aud_kpi_ad: "Applicability Domain (Nodes)",
      aud_kpi_ad_s: "Borderline: {b} · Out: {o}",
      th_status: "Status",
      th_active_rules: "Active Rules",
      th_source_files: "Source Files",
      status_ok: "Active & validated",
      th_sci_source: "Scientific Source",
      th_volume: "Integrated Volume",
      th_audit_note: "Audit Note",
      src_rows: [
        ["US EPA ECOTOX (CSV)", "{ec_k} valid 48 h records", "{ec_c} unique CASRNs"],
        ["US EPA ECOTOX (Aquatic Spreadsheets)", "{ex_k} valid 48 h records", "{ex_d} censored values excluded"],
        ["Consolidated QSAR Dataset (48 h)", "{qc} valid compounds", "{eu} deduplicated experimental records"],
        ["US EPA DSSTox / CompTox", "{dm}/{dr} CASRNs resolved", "SMILES, InChIKey, and MW standardization"],
        ["ECHA IUCLID (ToxValDB)", "{em} linked compounds", "Cross-referenced regulatory metadata"],
        ["US EPA CTS (Environmental Transformation)", "{cf} files processed", "{cp} photolysis + {ch} hydrolysis rules RDKit-validated"]
      ],
      th_graph_struct: "Graph Structure",
      th_plc50_pred: "Predicted pLC50 (48 h)",
      notp_struct_val: "1 node / 0 edges",
      csv_comp_headers: ["Compound", "CASRN", "DTXSID", "InChIKey", "SMILES", "Nodes", "Edges", "Max_Generation", "Has_Products", "Active_Pathways", "G0_Risk", "G0_pLC50", "G0_Uncertainty_Sigma", "G0_LC50_mg_L", "Peak_Metabolite_pLC50", "Peak_Metabolite_Risk", "Delta_pLC50", "Toxicity_Escalation", "Applicability_Domain", "Max_Tanimoto", "Experimental_ECOTOX_pLC50", "US_EPA_TEST_pLC50"],
      csv_cmp_headers: ["Compound", "Node", "Generation", "Identifier", "CASRN", "InChIKey", "SMILES", "pLC50", "Uncertainty_Sigma", "CI95_Low", "CI95_High", "LC50_mg_L", "GHS_EPA_Risk", "LogP", "Molecular_Weight_Da", "TPSA_A2", "Pathway_Prob", "Applicability_Domain", "Max_Tanimoto", "Experimental_ECOTOX_pLC50"],
      yes: "Yes",
      no: "No",
      syn_title: "Hybrid Committee Synergy (GNN, DNN, RF, GBM) & Bayesian Calibration",
      syn_sub: "Real performance gain of the hybrid ensemble over individual architectures, empirical coverage jump (PICP) via Bayesian calibration, and Applicability Domain behavior",
      syn_pareto_title: "Predictive Accuracy (R²) vs. Bayesian Coverage (95% PICP)",
      syn_pareto_sub: "Direct comparison of individual architectures against the Calibrated Committee relative to the 0.95 nominal target",
      syn_ad_title: "Committee Behavior Across Applicability Domain (AD) Strata",
      syn_ad_sub: "Error (RMSE), R², empirical coverage (PICP), and adaptive interval width (MPIW) by Tanimoto similarity stratum",
      syn_k_gain: "Hybrid Gain vs. Individual Mean",
      syn_k_gain_s: "RMSE {c_rmse} vs. mean {m_rmse} ({d_rmse}) · R² {c_r2} vs. {m_r2}",
      syn_k_cal: "Bayesian Coverage Jump (PICP)",
      syn_k_cal_s: "Committee {c_picp} vs. individual mean {m_picp} (scale = {scale})",
      syn_k_ad_in: "Fidelity in IN_DOMAIN",
      syn_k_ad_in_s: "n = {n} · RMSE {rmse} · PICP {picp} · MPIW {mpiw}",
      syn_k_ad_ood: "Conservative Guardrail in OUT_OF_DOMAIN",
      syn_k_ad_ood_s: "n = {n} · MPIW widened to {mpiw} (Δ {d_mpiw} vs. IN_DOMAIN)",
      syn_pareto_x: "Empirical 95% CI Coverage (PICP — 0.95 target)",
      syn_pareto_y: "Coefficient of Determination (Held-Out Test R²)",
      syn_ad_axis_l: "RMSE / R² / PICP",
      syn_ad_axis_r: "MPIW",
      btn_focus_peak: "Focus Toxic Peak",
      btn_focus_tp: "Focus Peak",
      btn_copy: "Copy",
      btn_copied: "Copied ✓",
      toast_copied: "{label} copied to clipboard.",
      toast_csv: "CSV exported ({n} rows): {file}",
      toast_pinned: "Molecule pinned to Comparator ({n}/3).",
      toast_unpinned: "Molecule removed from Comparator ({n}/3).",
      toast_focus_peak: "Focused on most toxic metabolite: {id} (pLC50 {val}).",
      mat_title: "Risk Transition Matrix (G0 → Peak Metabolite)",
      mat_sub: "GHS/EPA class transitions following environmental transformation (click any cell to focus compounds; zero-TP compounds remain on the diagonal)",
      mat_clear: "Clear Focus",
      mat_row_hdr: "Parent (G0)",
      mat_col_hdr: "Peak Metabolite (G1/G2)",
      mat_cell_esc: "Escalated",
      mat_cell_same: "Stable",
      mat_cell_low: "Attenuated",
      mat_cell_empty: "No compounds in this transition.",
      mat_focus_hdr: "Transition {from} → {to}: {n} compound(s) ({notp} parent only)",
      wpot_title: "Peak Potency vs. Pathway-Probability-Weighted Potency",
      wpot_sub: "Contrast between max(pLC50) of metabolites and expected potency weighted by pathway_prob relative to parent G0 (click to focus peak metabolite)",
      wpot_leg_g0: "Parent G0",
      wpot_leg_w: "Weighted (pathway_prob)",
      wpot_leg_pk: "Peak (max TP)",
      wpot_tip_w: "Weighted potency (P)",
      wpot_tip_pk: "Peak metabolite",
      sim_title: "Interactive Aquatic Concentration Threshold Simulator (LC<sub>50</sub> — <em>Daphnia magna</em> 48 h)",
      sim_sub: "Adjust the regulatory LC50 threshold to identify compounds that appear safe as parents (G0) but breach the critical limit via transformation products (G1/G2)",
      sim_slider_lbl: "LC50 Threshold (logarithmic scale)",
      sim_ci_opt: "Use conservative 95% CI lower bound",
      sim_mode_pt: "Point estimate (LC50)",
      sim_mode_ci: "Conservative 95% CI bound (LC50 low)",
      sim_kpi_hidden: "Hidden Risk (Safe G0 → Critical TP)",
      sim_kpi_hidden_s: "Appear safe as G0, but breach {thr} mg/L in G1/G2",
      sim_kpi_parent: "Critical Already as Parent (G0 ≤ Threshold)",
      sim_kpi_parent_s: "Exceed {thr} mg/L prior to transformation",
      sim_kpi_safe: "Below Threshold Across Full Cascade",
      sim_kpi_safe_s: "Parent and metabolites remain above {thr} mg/L",
      sim_kpi_notp: "No Transformation Products (0 TPs)",
      sim_kpi_notp_s: "Evaluated strictly on parent G0",
      sim_none_hidden: "No hidden-risk compounds under the {thr} mg/L threshold in this mode.",
      sim_th_g0_lc50: "G0 LC50 (mg/L)",
      sim_th_tp_lc50: "Min TP LC50 (mg/L)",
      sim_th_factor: "Factor (G0 / TP)",
      sim_th_crit_tp: "Critical Metabolite",
      bio_title: "Mechanistic Bioactivation Analysis (ΔLogP / ΔTPSA vs. ΔpLC50)",
      bio_sub: "Physicochemical shift per directed transformation step (click any point to inspect the exact reaction in the Explorer)",
      bio_x_logp: "Lipophilicity Shift — ΔLogP (Product − Reactant)",
      bio_x_tpsa: "Polar Surface Area Shift — ΔTPSA (Å², Product − Reactant)",
      bio_y_plc50: "Toxicity Gain — ΔpLC50 (Product − Reactant)",
      bio_q_lip: "Lipophilic bioactivation",
      bio_q_pol: "Polar/specific bioactivation",
      bio_q_det: "Detoxification",
      bio_stat_edges: "{n} edges",
      bio_stat_pos: "Bioactivating (ΔpLC50 > 0): {n} ({pct}%)",
      bio_none: "No directed reaction edges available in this selection.",
      rules_rank_title: "Ranking of Pathways & SMARTS/SMIRKS Rules Linked to Toxicity Amplification",
      rules_rank_sub: "Rules and environmental mechanisms ranked by frequency of bioactivating steps (ΔpLC50 > 0) in the filtered slice",
      rank_by_rules: "By Rule",
      rank_by_pw: "By Pathway",
      th_bio_count: "Bioactivating / Total",
      th_bio_rate: "Rate (%)",
      th_mean_delta: "Mean ΔpLC50",
      th_max_delta: "Max ΔpLC50",
      th_top_case: "Top Escalation",
      btn_pres_enter: "Presentation Mode",
      btn_pres_exit: "Exit Presentation",
      btn_dl_svg: "SVG ↓",
      toast_svg: "SVG chart exported: {file}",
      toast_pres_on: "Presentation Mode enabled (press Esc to exit).",
      toast_pres_off: "Presentation Mode disabled.",
      gen_dyn_title: "Generational Dynamics (G0 → G1 → G2) & Late 2nd-Generation Peaks",
      gen_dyn_sub: "Evolution of toxicity (pLC50) and Bayesian uncertainty (σ) across cascade depth, highlighting compounds with strict late peaks (G2 > G1 > G0)",
      gen_metric_sigma: "σ (Uncertainty)",
      gen_axis_y_plc: "Peak pLC50 by Generation (−log10 mol/L)",
      gen_axis_y_std: "Mean Bayesian Uncertainty by Generation (σ)",
      gen_mean_lbl: "Mean ± 1 SD",
      gen_late_hdr: "Strict 2nd-Generation Late Peaks (G2 > G1 > G0): {n} compound(s) — click to focus the G2 metabolite",
      gen_late_none: "No compounds with strict late peaks (G2 > G1 > G0) in this selection.",
      quad_title: "Environmental Prioritization Quadrant (Cumulative P vs. pLC50)",
      quad_sub: "Cumulative formation probability (pathway_prob) crossed with acute toxicity (pLC50) and uncertainty (σ, radius) of G1/G2 metabolites",
      quad_show_all: "All Quadrants",
      quad_x: "Cumulative Formation Probability — P (pathway_prob)",
      quad_y: "Predicted Acute Toxicity — pLC50 (−log10 mol/L)",
      quad_q1_t: "Q1 · Top Priority",
      quad_q1_s: "P ≥ 0.25 · pLC50 ≥ 5.0",
      quad_q2_t: "Q2 · Hidden Risk",
      quad_q2_s: "P < 0.25 · pLC50 ≥ 5.0",
      quad_q3_t: "Q3 · High Formation",
      quad_q3_s: "P ≥ 0.25 · pLC50 < 5.0",
      quad_q4_t: "Q4 · Lower Priority",
      quad_q4_s: "P < 0.25 · pLC50 < 5.0",
      quad_size_note: "Radius proportional to uncertainty σ · Click any point to open in Explorer",
      quad_list_hdr: "Top metabolites in {q} ({n} in slice)",
      hubs_title: "Multi-Pathway Convergence & Metabolic Hubs",
      hubs_sub: "Convergent metabolites with the highest in-degree and simultaneous formation across multiple distinct environmental pathways",
      hubs_flt_all: "All Convergent (≥2)",
      hubs_flt_multi: "Multi-Pathway (≥2 pathways)",
      hubs_flt_tri: "3 Simultaneous Pathways",
      hubs_kpi_conv: "Convergent Nodes (In-Degree ≥ 2)",
      hubs_kpi_conv_s: "Metabolites formed via ≥ 2 routes in selection",
      hubs_kpi_multi: "Multi-Pathway Hubs (≥ 2 Pathways)",
      hubs_kpi_multi_s: "Convergence across distinct mechanisms",
      hubs_kpi_tri: "3-Pathway Simultaneous Hubs",
      hubs_kpi_tri_s: "Maximum environmental pathway convergence",
      hubs_kpi_maxdeg: "Highest In-Degree",
      hubs_kpi_maxdeg_s: "{comp} · {nid} ({pws})",
      hubs_none: "No metabolic hubs match this filter in the current selection.",
      th_in_deg: "In-Degree",
      th_n_pws: "Distinct Pathways",
      kv_convergence: "Convergence",
      conv_hub_val: "In-degree {deg} · {n} pathway(s): {pws}",
      conv_hub_tag: "Multi-Pathway Hub",
      conv_root: "Parent (origin node)",
      cases_bar_lbl: "Key Case Walkthrough:",
      case_diclo: "Photolytic Bioactivation: Diclofenac",
      case_cbz: "Late G2 Peak: Carbamazepine",
      case_cpf: "Multi-Pathway Network: Chlorpyrifos",
      case_bpa: "Zero-TP Control: Bisphenol A",
      toast_case_loaded: "Key case loaded: {label} (focused on {nid}).",
      mix_kpi_shared: "Shared InChIKeys (Full Base)",
      mix_kpi_shared_s: "{ge80} metabolites ≥ 80 Da ({all} total)",
      mix_kpi_crit_sh: "Critical / High Convergents",
      mix_kpi_crit_sh_s: "Shared metabolites ≥ 80 Da in Critical or High risk",
      mix_kpi_sel: "Active Mixture (Parents)",
      mix_kpi_sel_s: "{conv} shared convergent metabolite(s) in mixture",
      mix_kpi_voi: "Experimental Priority (High VoI)",
      mix_kpi_voi_s: "Metabolites with pLC50 ≥ 5.0 and σ ≥ 1.0 in Daphnia magna",
      mix_global_title: "Cross-Cascade Convergence (Shared InChIKeys Across Base)",
      mix_global_sub: "Identical metabolites (G1/G2) formed by 2 or more distinct parents across the 66 consolidated compounds",
      mix_hide_small: "Hide fragments < 80 Da",
      mix_none_shared: "No shared metabolites match the current filters.",
      mix_th_ik: "Metabolite InChIKey",
      mix_th_parents: "Convergent Parents",
      mix_eval_title: "Interactive Co-occurring Mixture Evaluator (2 to 5 Parents)",
      mix_eval_sub: "Combine co-occurring parents or select a preset scenario to detect shared convergent metabolites and evaluate cumulative risk",
      mix_pre_tri: "Triazines & Phenylureas",
      mix_pre_op: "Organophosphates",
      mix_pre_ph: "Pharmaceuticals & Antibiotics",
      mix_add_btn: "+ Add to Mixture",
      mix_limit_msg: "Mixture supports between 2 and 5 simultaneous parents.",
      mix_conv_hdr: "Shared Convergent Metabolites in Mixture ({n})",
      mix_conv_none: "No metabolite InChIKey (G1/G2) is shared among the parents in this mixture under the current MW filter.",
      tu_title: "Toxic Units Simulator (∑ TU) in <em>Daphnia magna</em> (48 h)",
      tu_sub: "Real-time decomposition of the Toxic Unit fraction (TU = C / LC50) attributable to parents (G0) versus pathway_prob-weighted metabolites (G1/G2)",
      tu_reset_10: "Reset All to 10 μg/L",
      tu_export_csv: "Download Mixture CSV",
      tu_disclaimer: "Methodological note: environmental concentrations in μg/L below are user-adjusted scenario parameters applied to the committee-predicted LC50 (mg/L) and pathway_prob values.",
      tu_kpi_total: "Mixture Total ∑ TU",
      tu_kpi_total_s: "Concentration-addition sum (Parents + Metabolites)",
      tu_kpi_g0: "Parents ∑ TU (G0)",
      tu_kpi_g0_s: "{pct}% of total mixture toxic load",
      tu_kpi_tp: "Metabolites ∑ TU (G1/G2)",
      tu_kpi_tp_s: "{pct}% of total toxic load (weighted by pathway_prob)",
      tu_kpi_driver: "Top Metabolite Driver (TP)",
      tu_kpi_driver_s: "{comp} · {nid} (TU = {val})",
      tu_leg_g0: "Parent (G0)",
      tu_leg_tp: "Metabolites (weighted G1/G2)",
      tu_axis_x: "Toxic Units (TU = C / LC50)",
      tu_csv_headers: ["Compound", "Concentration_ug_L", "G0_LC50_mg_L", "Parent_TU_G0", "Weighted_Metabolite_TU", "Total_TU", "Metabolite_Fraction_Pct", "Has_Products"],
      voi_title: "Experimental Prioritization Matrix (Value of Information — Risk vs. Bayesian Uncertainty)",
      voi_sub: "Crosses predicted acute toxicity (pLC50), Bayesian dispersion (σ), and Applicability Domain (AD) to identify metabolites offering the highest information gain for targeted Daphnia magna bioassays",
      voi_sort_voi: "Sort: VoI (pLC50 × σ)",
      voi_sort_std: "Sort: Highest σ",
      voi_sort_plc: "Sort: Highest pLC50",
      voi_x: "Predicted Bayesian Uncertainty — σ (pLC50)",
      voi_y: "Predicted Acute Toxicity — pLC50 (−log10 mol/L)",
      voi_q_top: "Top Bioassay Priority (High Risk + High Uncertainty)",
      voi_stat_n: "{n} metabolites (G1/G2)",
      voi_stat_hi: "Priority testing zone (pLC50 ≥ 5.0 & σ ≥ 1.0): {n}",
      voi_stat_ood: "Cascades containing OUT_OF_DOMAIN nodes shown",
      voi_th_score: "VoI Index (pLC50×σ)",
      voi_none: "No metabolites available for the selected applicability domain filter."
    }
  };

  const MODEL_LABELS = {
    bayesian_ridge_meta: "Bayesian Ridge (meta)",
    gradient_boosting: "Gradient Boosting (LightGBM)",
    random_forest: "Random Forest",
    gnn: "GNN (GINEConv + MC Dropout)",
    dnn: "DNN (PyTorch + MC Dropout)"
  };

  function loadSavedLang() {
    try {
      const saved = window.localStorage.getItem("abcchem_dashboard_lang");
      if (saved === "pt" || saved === "en") return saved;
    } catch (e) {}
    return "pt";
  }

  const state = {
    lang: loadSavedLang(),
    cascadeFilter: "ALL",
    riskFilter: "ALL",
    pathwayFilter: "ALL",
    sortMode: "name",
    searchText: "",
    selectedCompoundId: null,
    selectedNodeId: "N000",
    selectedEdgeIdx: null,
    highlightLineage: true,
    zoom: 1.0,
    panoramaFilter: "ALL",
    parityMode: "both",
    compareKeys: [],
    matrixCell: null,
    simThreshold: 1.0,
    simConservativeCi: false,
    bioAxis: "logp",
    bioPathway: "ALL",
    rankMode: "rules",
    genMetric: "plc50",
    quadFilter: "ALL",
    hubsFilter: "ALL",
    presentationMode: false,
    activeKeyCase: null,
    mixGlobalRisk: "ALL",
    mixHideSmall: true,
    mixSelectedIds: [],
    mixConcUgL: {},
    voiAdFilter: "ALL",
    voiSort: "voi"
  };

  const state3d = {
    scope: "ALL",
    adFilter: "ALL",
    axisX: "mw",
    axisY: "plc50_pred",
    axisZ: "uncertainty_std",
    risk: "ALL",
    highlightCid: "",
    showLinks: true,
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

  function dict() {
    return I18N[state.lang] || I18N.pt;
  }

  function t(key, vars) {
    let val = dict()[key];
    if (val == null) val = I18N.pt[key] || key;
    if (typeof val !== "string" || !vars) return val;
    return val.replace(/\{(\w+)\}/g, (_, k) => (vars[k] != null ? String(vars[k]) : ""));
  }

  function localeTag() {
    return state.lang === "en" ? "en-US" : "pt-BR";
  }

  function fmtInt(v) {
    return typeof v === "number" && isFinite(v) ? Math.round(v).toLocaleString(localeTag()) : t("na");
  }

  function fmt(v, d = 2) {
    if (typeof v !== "number" || !isFinite(v)) return t("na");
    const s = v.toFixed(d);
    return state.lang === "pt" ? s.replace(".", ",") : s;
  }

  function fmtSigned(v, d = 2) {
    if (typeof v !== "number" || !isFinite(v)) return t("na");
    return (v >= 0 ? "+" : "") + fmt(v, d);
  }

  function plural(n, sk, pk) {
    return n === 1 ? t(sk) : t(pk);
  }

  function axisMeta(k) {
    return (dict().axis_meta || I18N.pt.axis_meta)[k] || { label: k, unit: "", digits: 2 };
  }

  const ALL_3D_POINTS = [];
  const NODE_LOOKUP = {};
  DATA.compounds.forEach(comp => {
    comp.nodes.forEach(n => {
      const pt = {
        key: `${comp.id}::${n.id}`,
        cid: comp.id,
        compName: comp.name,
        casrn: comp.casrn,
        dtxsid: comp.dtxsid,
        ad_status: comp.ad_status,
        max_tanimoto: comp.max_tanimoto,
        node_ad_breakdown: comp.node_ad_breakdown || {},
        ecotox_experimental_pLC50: comp.ecotox_experimental_pLC50,
        test_daphnia_48h_pLC50: comp.test_daphnia_48h_pLC50,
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
        pka: n.pka,
        plc50_pred: n.plc50_pred,
        lc50_pred: n.lc50_pred,
        log10_lc50: n.log10_lc50,
        ci_low: n.ci_low,
        ci_high: n.ci_high,
        uncertainty_std: n.uncertainty_std,
        pathway_prob: n.pathway_prob,
        pathway_prob_ci_low: n.pathway_prob_ci_low,
        pathway_prob_ci_high: n.pathway_prob_ci_high,
        risk_level: n.risk_level
      };
      ALL_3D_POINTS.push(pt);
      NODE_LOOKUP[pt.key] = pt;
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

  let toastTimer = null;
  function showToast(msg) {
    const el = document.getElementById("toast");
    if (!el) return;
    el.textContent = msg;
    el.classList.add("show");
    if (toastTimer) clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.classList.remove("show"), 2600);
  }

  function copyToClipboard(text, label, btnEl) {
    const done = () => {
      showToast(t("toast_copied", { label }));
      if (btnEl) {
        btnEl.classList.add("copied");
        btnEl.textContent = t("btn_copied");
        setTimeout(() => {
          btnEl.classList.remove("copied");
          btnEl.textContent = t("btn_copy");
        }, 1600);
      }
    };
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(text).then(done).catch(() => {
        const ta = document.createElement("textarea");
        ta.value = text;
        ta.style.position = "fixed";
        ta.style.opacity = "0";
        document.body.appendChild(ta);
        ta.select();
        try { document.execCommand("copy"); } catch (e) {}
        document.body.removeChild(ta);
        done();
      });
    } else {
      const ta = document.createElement("textarea");
      ta.value = text;
      ta.style.position = "fixed";
      ta.style.opacity = "0";
      document.body.appendChild(ta);
      ta.select();
      try { document.execCommand("copy"); } catch (e) {}
      document.body.removeChild(ta);
      done();
    }
  }

  function copyInlineHtml(value, label) {
    if (!value) return esc(t("na"));
    return `<span class="copy-inline"><span class="mono">${esc(value)}</span><button type="button" class="copy-btn" data-copy="${esc(value)}" data-label="${esc(label)}">${esc(t("btn_copy"))}</button></span>`;
  }

  function bindCopyButtons(container) {
    if (!container) return;
    container.querySelectorAll(".copy-btn").forEach(btn => {
      btn.addEventListener("click", e => {
        e.stopPropagation();
        copyToClipboard(btn.dataset.copy || "", btn.dataset.label || "Texto", btn);
      });
    });
  }

  function esc(s) {
    return String(s == null ? "" : s)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function riskLabel(r) {
    const map = dict().risk;
    return map[r] || map.UNDETERMINED;
  }

  function riskBadge(r) {
    const k = r || "UNDETERMINED";
    return `<span class="risk-badge risk-${esc(k)}">${esc(riskLabel(k))}</span>`;
  }

  function adLabel(status) {
    const map = dict().ad;
    return map[status] || map.UNDETERMINED;
  }

  function adBadge(status) {
    const k = status || "UNDETERMINED";
    return `<span class="ad-badge ad-${esc(k)}">${esc(adLabel(k))}</span>`;
  }

  function pwLabel(pw) {
    return dict().pw[pw] || pw;
  }

  function pwShort(pw) {
    return dict().pw_short[pw] || pw;
  }

  function genRoleLabel(gen) {
    return gen === 0 ? t("precursor_g0") : t("metabolite_g", { g: gen });
  }

  function csvCell(val) {
    const s = val == null ? "" : String(val);
    if (/[",\r\n;]/.test(s)) return `"${s.replace(/"/g, '""')}"`;
    return s;
  }

  function downloadCsv(filename, headers, rows) {
    const lines = [headers.map(csvCell).join(",")];
    rows.forEach(r => lines.push(r.map(csvCell).join(",")));
    const blob = new Blob(["\uFEFF" + lines.join("\r\n")], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    setTimeout(() => URL.revokeObjectURL(url), 500);
    showToast(t("toast_csv", { n: rows.length, file: filename }));
  }

  function exportCompoundsCsv(items, tag) {
    const rows = items.map(c => [
      c.name,
      c.casrn || "",
      c.dtxsid || "",
      c.inchikey || "",
      c.smiles || "",
      c.n_nodes,
      c.n_edges,
      c.max_generation,
      c.has_tps ? t("yes") : t("no"),
      c.active_pathways.map(p => pwShort(p)).join("; "),
      riskLabel(c.g0_risk),
      c.g0_plc50 != null ? c.g0_plc50 : "",
      c.g0_std != null ? c.g0_std : "",
      c.g0_lc50 != null ? c.g0_lc50 : "",
      c.peak_tp_plc50 != null ? c.peak_tp_plc50 : "",
      c.peak_tp_risk ? riskLabel(c.peak_tp_risk) : "",
      c.delta_plc50 != null ? c.delta_plc50 : "",
      c.risk_escalated ? t("yes") : t("no"),
      adLabel(c.ad_status),
      c.max_tanimoto != null ? c.max_tanimoto : "",
      c.ecotox_experimental_pLC50 != null ? c.ecotox_experimental_pLC50 : "",
      c.test_daphnia_48h_pLC50 != null ? c.test_daphnia_48h_pLC50 : ""
    ]);
    downloadCsv(`abcchem_${tag}_${state.lang}.csv`, dict().csv_comp_headers, rows);
  }

  function exportSvgElement(svgEl, baseName) {
    if (!svgEl) return;
    const clone = svgEl.cloneNode(true);
    clone.setAttribute("xmlns", "http://www.w3.org/2000/svg");
    const bg = document.createElementNS("http://www.w3.org/2000/svg", "rect");
    bg.setAttribute("width", "100%");
    bg.setAttribute("height", "100%");
    bg.setAttribute("fill", "#ffffff");
    clone.insertBefore(bg, clone.firstChild);
    const xml = '<?xml version="1.0" encoding="UTF-8"?>\n' + new XMLSerializer().serializeToString(clone);
    const filename = `abcchem_${baseName}_${state.lang}.svg`;
    const blob = new Blob([xml], { type: "image/svg+xml;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    setTimeout(() => URL.revokeObjectURL(url), 500);
    showToast(t("toast_svg", { file: filename }));
  }

  function ensureSvgExportButton(container) {
    if (!container || !container.id || container.id === "graph-svg-container") return;
    const svg = container.querySelector("svg");
    if (!svg) return;
    const wrap = document.createElement("div");
    wrap.className = "svg-dl-wrap";
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "svg-dl-btn";
    btn.textContent = t("btn_dl_svg");
    const cleanName = container.id.replace(/^chart-/, "");
    btn.addEventListener("click", () => exportSvgElement(svg, cleanName));
    wrap.appendChild(btn);
    container.insertBefore(wrap, container.firstChild);
  }

  function setPresentationMode(active, silent) {
    state.presentationMode = Boolean(active);
    document.body.classList.toggle("presentation-mode", state.presentationMode);
    const btn = document.getElementById("btn-presentation");
    btn.classList.toggle("active", state.presentationMode);
    btn.textContent = state.presentationMode ? t("btn_pres_exit") : t("btn_pres_enter");
    if (document.getElementById("tab-3d").classList.contains("active")) {
      requestAnimationFrame(() => {
        resizeCanvas3D();
        draw3DScene();
      });
    }
    if (!silent) {
      showToast(state.presentationMode ? t("toast_pres_on") : t("toast_pres_off"));
    }
  }

  document.getElementById("btn-presentation").addEventListener("click", () => {
    setPresentationMode(!state.presentationMode, false);
  });
  window.addEventListener("keydown", e => {
    if (e.key === "Escape" && state.presentationMode) {
      setPresentationMode(false, false);
    }
  });

  function switchTab(tabId) {
    document.querySelectorAll(".tab-btn").forEach(b => {
      const isActive = b.dataset.tab === tabId;
      b.classList.toggle("active", isActive);
      b.setAttribute("aria-selected", isActive ? "true" : "false");
      if (isActive && typeof b.scrollIntoView === "function" && window.innerWidth <= 960) {
        b.scrollIntoView({ behavior: "smooth", inline: "center", block: "nearest" });
      }
    });
    document.querySelectorAll(".tab-panel").forEach(p => p.classList.toggle("active", p.id === tabId));
    if (tabId === "tab-3d") {
      requestAnimationFrame(() => {
        resizeCanvas3D();
        draw3DScene();
      });
    }
    if (tabId === "tab-compare") {
      renderCompareTab();
    }
  }

  const tabBtns = Array.from(document.querySelectorAll(".tab-btn"));
  tabBtns.forEach((btn, idx) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
    btn.addEventListener("keydown", e => {
      if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
        e.preventDefault();
        const nextIdx = (idx + (e.key === "ArrowRight" ? 1 : -1) + tabBtns.length) % tabBtns.length;
        tabBtns[nextIdx].focus();
        switchTab(tabBtns[nextIdx].dataset.tab);
      }
    });
  });
  document.getElementById("btn-open-compare").addEventListener("click", () => switchTab("tab-compare"));

  function updateCompareShortcut() {
    document.getElementById("btn-open-compare").textContent = `${t("compare_shortcut")} (${state.compareKeys.length}/3)`;
  }

  function applyStaticTranslations() {
    document.documentElement.lang = state.lang === "en" ? "en" : "pt-BR";
    document.title = t("page_title");
    document.getElementById("main-nav").setAttribute("aria-label", t("nav_aria"));
    document.getElementById("search-input").setAttribute("placeholder", t("search_placeholder"));
    document.querySelectorAll("[data-i18n]").forEach(el => {
      const k = el.getAttribute("data-i18n");
      if (k === "pan_flt_all") {
        el.textContent = `${t(k)} (${DATA.summary.total_compounds})`;
      } else {
        el.textContent = t(k);
      }
    });
    document.querySelectorAll("[data-i18n-html]").forEach(el => {
      el.innerHTML = t(el.getAttribute("data-i18n-html"));
    });
    document.getElementById("lang-pt").classList.toggle("active", state.lang === "pt");
    document.getElementById("lang-en").classList.toggle("active", state.lang === "en");
    document.getElementById("legend-3d-float").innerHTML =
      `<span><span class="leg-dot" style="background:#ef4444;"></span>${esc(riskLabel("CRITICAL"))}</span>` +
      `<span><span class="leg-dot" style="background:#f97316;"></span>${esc(riskLabel("HIGH"))}</span>` +
      `<span><span class="leg-dot" style="background:#eab308;"></span>${esc(riskLabel("MODERATE"))}</span>` +
      `<span><span class="leg-dot" style="background:#22c55e;"></span>${esc(riskLabel("LOW"))}</span>` +
      `<span>&#9670; ${esc(t("precursor_g0"))}</span>` +
      `<span>&#9679; ${esc(state.lang === "en" ? "Metabolite (G1/G2)" : "Metabólito (G1/G2)")}</span>`;
    document.getElementById("graph-legend-inline").innerHTML =
      `<span><span class="leg-dot" style="background:#2563eb;"></span>${esc(pwShort("photolysis"))}</span>` +
      `<span><span class="leg-dot" style="background:#0d9488;"></span>${esc(pwShort("hydrolysis"))}</span>` +
      `<span><span class="leg-dot" style="background:#9333ea;"></span>${esc(pwShort("oxidation"))}</span>` +
      `<span><span class="leg-dot" style="background:#475569;"></span>${esc(pwLabel("envmicro"))}</span>`;
    document.getElementById("sim-preset-btns").querySelectorAll("button[data-val]").forEach(btn => {
      const v = Number(btn.dataset.val);
      btn.textContent = `${fmt(v, 1)} mg/L`;
    });
    const presBtn = document.getElementById("btn-presentation");
    if (presBtn) presBtn.textContent = state.presentationMode ? t("btn_pres_exit") : t("btn_pres_enter");
    updateCompareShortcut();
  }

  function setLanguage(lang) {
    state.lang = lang === "en" ? "en" : "pt";
    try {
      window.localStorage.setItem("abcchem_dashboard_lang", state.lang);
    } catch (e) {}
    applyStaticTranslations();
    populate3DHighlightSelect();
    populateComparePickers();
    populateMixtureSelect();
    renderHeaderAndOverview();
    renderExplorerList();
    renderCompareTab();
    renderPanorama();
    renderMixturesTab();
    renderAuditTab();
    draw3DScene();
    renderInspector3D();
  }

  document.getElementById("lang-pt").addEventListener("click", () => setLanguage("pt"));
  document.getElementById("lang-en").addEventListener("click", () => setLanguage("en"));

  function bindSvgTips(container) {
    ensureSvgExportButton(container);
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
      t("hb_ecotox", { n: fmtInt(s.qsar_compounds) }),
      t("hb_rules", { n: fmtInt(s.total_active_rules) }),
      t("hb_comps", { n: fmtInt(s.total_compounds) }),
      t("hb_graph", { nodes: fmtInt(s.total_nodes), edges: fmtInt(s.total_edges) })
    ].map(txt => `<span class="hbadge">${esc(txt)}</span>`).join("");

    const candidateModels = [
      { name: t("committee_full"), data: comm },
      { name: "Bayesian Ridge (meta)", data: indiv.bayesian_ridge_meta },
      { name: "GNN (GINEConv)", data: indiv.gnn },
      { name: "Random Forest", data: indiv.random_forest },
      { name: "LightGBM", data: indiv.gradient_boosting },
      { name: "DNN (PyTorch)", data: indiv.dnn }
    ].filter(m => m.data && m.data.test_metrics && typeof m.data.test_metrics.r2 === "number");
    candidateModels.sort((a, b) => b.data.test_metrics.r2 - a.data.test_metrics.r2);
    const bestM = candidateModels[0] || { name: t("na"), data: { test_metrics: {} } };

    const kpis = [
      {
        l: t("kpi_train_l"),
        v: fmtInt(s.qsar_compounds),
        sub: t("kpi_train_s", { n: fmtInt(s.ecotox_unique_rows) })
      },
      {
        l: t("kpi_r2_l"),
        v: fmt(bestM.data.test_metrics.r2, 3),
        sub: `${bestM.name} (RMSE = ${fmt(bestM.data.test_metrics.rmse, 3)})`
      },
      {
        l: t("kpi_uq_l"),
        v: fmt(comm.test_uq_metrics && comm.test_uq_metrics.picp, 3),
        sub: t("kpi_uq_s", { s: fmt(comm.calibration_scale, 3) })
      },
      {
        l: t("kpi_rules_l"),
        v: fmtInt(s.total_active_rules),
        sub: t("kpi_rules_s", { ph: fmtInt(s.cts_photolysis_rules), hy: fmtInt(s.cts_hydrolysis_rules) })
      },
      {
        l: t("kpi_cohort_l"),
        v: t("kpi_cohort_v", { n: fmtInt(s.total_compounds) }),
        sub: t("kpi_cohort_s", { nodes: fmtInt(s.total_nodes), edges: fmtInt(s.total_edges) })
      },
      {
        l: t("kpi_esc_l"),
        v: `${s.total_escalations}/${s.total_compounds}`,
        sub: t("kpi_esc_s", { tr: s.transforming_compounds, no: s.zero_tp_count })
      }
    ];
    document.getElementById("overview-kpis").innerHTML = kpis.map(k =>
      `<div class="kpi-card"><div class="kpi-label">${esc(k.l)}</div><div class="kpi-val">${esc(k.v)}</div><div class="kpi-sub">${esc(k.sub)}</div></div>`
    ).join("");

    const nTest = comm.test_metrics ? Math.round(comm.test_metrics.n_samples) : 0;
    document.getElementById("bench-sub").textContent = t("bench_sub", { n: nTest });

    const models = [
      { label: t("committee_short"), data: comm },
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
    renderCommitteeSynergy(models, comm, indiv);
    renderEvolutionBlock("overview");
  }

  function renderCommitteeSynergy(models, comm, indiv) {
    const baseKeys = ["gnn", "dnn", "random_forest", "gradient_boosting"];
    const baseList = baseKeys.map(k => indiv[k]).filter(m => m && m.test_metrics);
    const cTm = comm.test_metrics || {};
    const cUq = comm.test_uq_metrics || {};
    const meanRmse = baseList.length ? baseList.reduce((a, m) => a + m.test_metrics.rmse, 0) / baseList.length : null;
    const meanR2 = baseList.length ? baseList.reduce((a, m) => a + m.test_metrics.r2, 0) / baseList.length : null;
    const meanPicp = baseList.length ? baseList.reduce((a, m) => a + ((m.test_uq_metrics || {}).picp || 0), 0) / baseList.length : null;

    const byAd = comm.test_metrics_by_ad || {};
    const adIn = byAd.IN_DOMAIN || {};
    const adOod = byAd.OUT_OF_DOMAIN || {};
    const dRmse = (cTm.rmse != null && meanRmse != null) ? (cTm.rmse - meanRmse) : null;
    const dR2 = (cTm.r2 != null && meanR2 != null) ? (cTm.r2 - meanR2) : null;
    const dPicp = (cUq.picp != null && meanPicp != null) ? (cUq.picp - meanPicp) : null;
    const dMpiw = ((adOod.uq || {}).mpiw != null && (adIn.uq || {}).mpiw != null) ? (adOod.uq.mpiw - adIn.uq.mpiw) : null;

    document.getElementById("synergy-kpis").innerHTML = [
      {
        cls: "",
        k: t("syn_k_gain"),
        v: dR2 != null ? `${fmtSigned(dR2, 3)} R²` : t("na"),
        s: t("syn_k_gain_s", { c_rmse: fmt(cTm.rmse, 3), m_rmse: fmt(meanRmse, 3), d_rmse: fmtSigned(dRmse, 3), c_r2: fmt(cTm.r2, 3), m_r2: fmt(meanR2, 3) })
      },
      {
        cls: "teal",
        k: t("syn_k_cal"),
        v: dPicp != null ? `${fmtSigned(dPicp * 100, 1)} pp` : t("na"),
        s: t("syn_k_cal_s", { c_picp: fmt(cUq.picp, 3), m_picp: fmt(meanPicp, 3), scale: fmt(comm.calibration_scale, 3) })
      },
      {
        cls: "purple",
        k: t("syn_k_ad_in"),
        v: (adIn.regression || {}).r2 != null ? `R² = ${fmt(adIn.regression.r2, 3)}` : t("na"),
        s: t("syn_k_ad_in_s", { n: adIn.count || 0, rmse: fmt((adIn.regression || {}).rmse, 3), picp: fmt((adIn.uq || {}).picp, 3), mpiw: fmt((adIn.uq || {}).mpiw, 3) })
      },
      {
        cls: "amber",
        k: t("syn_k_ad_ood"),
        v: (adOod.uq || {}).picp != null ? `PICP = ${fmt(adOod.uq.picp, 3)}` : t("na"),
        s: t("syn_k_ad_ood_s", { n: adOod.count || 0, mpiw: fmt((adOod.uq || {}).mpiw, 3), d_mpiw: fmtSigned(dMpiw, 3) })
      }
    ].map(b => `<div class="synergy-box ${b.cls}"><div class="synergy-k">${esc(b.k)}</div><div class="synergy-v">${esc(b.v)}</div><div class="synergy-s">${esc(b.s)}</div></div>`).join("");

    const W = 600, H = 250, ml = 50, mr = 24, mt = 18, mb = 40;
    const pw = W - ml - mr, ph = H - mt - mb;
    const xMin = 0.3, xMax = 1.0, yMin = 0.3, yMax = 0.65;
    const sx = v => ml + ((Math.min(xMax, Math.max(xMin, v)) - xMin) / (xMax - xMin)) * pw;
    const sy = v => mt + ph - ((Math.min(yMax, Math.max(yMin, v)) - yMin) / (yMax - yMin)) * ph;
    let svgP = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;">`;
    svgP += `<rect x="${sx(0.9).toFixed(1)}" y="${mt}" width="${(sx(1.0) - sx(0.9)).toFixed(1)}" height="${ph}" fill="#f0fdfa"/>`;
    [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0].forEach(xv => {
      const gx = sx(xv);
      svgP += `<line x1="${gx.toFixed(1)}" y1="${mt}" x2="${gx.toFixed(1)}" y2="${mt + ph}" stroke="#e2e8f0" stroke-width="1"/>`;
      svgP += `<text x="${gx.toFixed(1)}" y="${mt + ph + 15}" text-anchor="middle" font-size="10" fill="#475569">${fmt(xv, 1)}</text>`;
    });
    [0.35, 0.45, 0.55, 0.65].forEach(yv => {
      const gy = sy(yv);
      svgP += `<line x1="${ml}" y1="${gy.toFixed(1)}" x2="${W - mr}" y2="${gy.toFixed(1)}" stroke="#e2e8f0" stroke-width="1"/>`;
      svgP += `<text x="${ml - 8}" y="${(gy + 3).toFixed(1)}" text-anchor="end" font-size="10" fill="#475569">${fmt(yv, 2)}</text>`;
    });
    const x95 = sx(0.95);
    svgP += `<line x1="${x95.toFixed(1)}" y1="${mt}" x2="${x95.toFixed(1)}" y2="${mt + ph}" stroke="#dc2626" stroke-width="1.5" stroke-dasharray="5,4"/>`;
    svgP += `<text x="${(x95 - 4).toFixed(1)}" y="${mt + 12}" text-anchor="end" font-size="9.5" font-weight="700" fill="#dc2626">${esc(t("target_95"))}</text>`;
    svgP += `<line x1="${ml}" y1="${mt}" x2="${ml}" y2="${mt + ph}" stroke="#475569" stroke-width="1.3"/>`;
    svgP += `<line x1="${ml}" y1="${mt + ph}" x2="${W - mr}" y2="${mt + ph}" stroke="#475569" stroke-width="1.3"/>`;

    const mColors = ["#2563eb", "#7c3aed", "#0d9488", "#ea580c", "#0284c7", "#64748b"];
    models.forEach((m, idx) => {
      const tm = m.data.test_metrics || {};
      const uq = m.data.test_uq_metrics || {};
      if (typeof tm.r2 !== "number" || typeof uq.picp !== "number") return;
      const cx = sx(uq.picp), cy = sy(tm.r2);
      const isComm = idx === 0;
      const col = mColors[idx % mColors.length];
      const tip = `<b>${esc(m.label)}</b><br>R²: <b>${fmt(tm.r2, 3)}</b> · RMSE: <b>${fmt(tm.rmse, 3)}</b><br>PICP (95%): <b>${fmt(uq.picp, 3)}</b> · MPIW: <b>${fmt(uq.mpiw, 3)}</b>`;
      if (isComm) {
        svgP += `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="12" fill="none" stroke="#2563eb" stroke-width="2" stroke-dasharray="3,2"/>`;
        svgP += `<polygon points="${cx.toFixed(1)},${(cy - 8).toFixed(1)} ${(cx + 8).toFixed(1)},${cy.toFixed(1)} ${cx.toFixed(1)},${(cy + 8).toFixed(1)} ${(cx - 8).toFixed(1)},${cy.toFixed(1)}" fill="${col}" stroke="#0f172a" stroke-width="1.5" class="tip-target" data-tip="${esc(tip)}"/>`;
      } else {
        svgP += `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="6" fill="${col}" stroke="#0f172a" stroke-width="1.1" class="tip-target" data-tip="${esc(tip)}"/>`;
      }
      const lx = cx > W - 125 ? cx - 10 : cx + 10;
      const anchor = cx > W - 125 ? "end" : "start";
      const ly = cy + (idx % 2 === 0 ? -9 : 14);
      svgP += `<text x="${lx.toFixed(1)}" y="${ly.toFixed(1)}" text-anchor="${anchor}" font-size="9.5" font-weight="${isComm ? 800 : 600}" fill="${isComm ? "#1e3a8a" : "#334155"}">${esc(m.label)}</text>`;
    });
    svgP += `<text x="${ml + pw / 2}" y="${H - 6}" text-anchor="middle" font-size="10.5" font-weight="700" fill="#334155">${esc(t("syn_pareto_x"))}</text>`;
    svgP += `<text x="14" y="${mt + ph / 2}" text-anchor="middle" font-size="10.5" font-weight="700" fill="#334155" transform="rotate(-90 14 ${mt + ph / 2})">${esc(t("syn_pareto_y"))}</text>`;
    svgP += `</svg>`;
    const hostP = document.getElementById("chart-synergy-pareto");
    hostP.innerHTML = svgP;
    bindSvgTips(hostP);

    const strata = ["IN_DOMAIN", "BORDERLINE", "OUT_OF_DOMAIN"].filter(k => byAd[k]);
    const hostA = document.getElementById("chart-synergy-ad");
    if (!strata.length) {
      hostA.innerHTML = `<div style="padding:12px;font-size:0.82rem;color:var(--text-soft);">${esc(t("ad_unavailable"))}</div>`;
      return;
    }
    const WA = 600, HA = 250, mla = 46, mra = 46, mta = 32, mba = 44;
    const pwa = WA - mla - mra, pha = HA - mta - mba;
    const syL = v => mta + pha - (Math.min(1.5, Math.max(0, v)) / 1.5) * pha;
    const syR = v => mta + pha - (Math.min(6.0, Math.max(0, v)) / 6.0) * pha;
    let svgA = `<svg viewBox="0 0 ${WA} ${HA}" style="width:100%;height:auto;display:block;">`;
    [0, 0.5, 1.0, 1.5].forEach(v => {
      const y = syL(v);
      svgA += `<line x1="${mla}" y1="${y.toFixed(1)}" x2="${WA - mra}" y2="${y.toFixed(1)}" stroke="#e2e8f0" stroke-width="1"/>`;
      svgA += `<text x="${mla - 6}" y="${(y + 3).toFixed(1)}" text-anchor="end" font-size="10" fill="#475569">${fmt(v, 1)}</text>`;
    });
    [0, 2, 4, 6].forEach(v => {
      const y = syR(v);
      svgA += `<text x="${WA - mra + 6}" y="${(y + 3).toFixed(1)}" text-anchor="start" font-size="10" fill="#7c3aed">${fmt(v, 1)}</text>`;
    });
    svgA += `<line x1="${mla}" y1="${mta}" x2="${mla}" y2="${mta + pha}" stroke="#475569" stroke-width="1.3"/>`;
    svgA += `<line x1="${WA - mra}" y1="${mta}" x2="${WA - mra}" y2="${mta + pha}" stroke="#7c3aed" stroke-width="1.2"/>`;
    svgA += `<line x1="${mla}" y1="${mta + pha}" x2="${WA - mra}" y2="${mta + pha}" stroke="#475569" stroke-width="1.3"/>`;

    const adMets = [
      { k: "rmse", lbl: "RMSE", c: "#2563eb", right: false },
      { k: "r2", lbl: "R²", c: "#10b981", right: false },
      { k: "picp", lbl: "PICP", c: "#0d9488", right: false },
      { k: "mpiw", lbl: "MPIW", c: "#7c3aed", right: true }
    ];
    let alx = mla + 8;
    adMets.forEach(m => {
      svgA += `<rect x="${alx}" y="8" width="10" height="10" rx="2" fill="${m.c}"/>`;
      svgA += `<text x="${alx + 14}" y="17" font-size="10" font-weight="700" fill="#334155">${m.lbl}</text>`;
      alx += 92;
    });

    const sgw = pwa / strata.length;
    const sbw = Math.min(24, sgw * 0.18);
    strata.forEach((sk, i) => {
      const st = byAd[sk];
      const vals = {
        rmse: (st.regression || {}).rmse || 0,
        r2: Math.max(0, (st.regression || {}).r2 || 0),
        picp: (st.uq || {}).picp || 0,
        mpiw: (st.uq || {}).mpiw || 0
      };
      const cx = mla + (i + 0.5) * sgw;
      const xStart = cx - (4 * sbw + 9) / 2;
      adMets.forEach((m, j) => {
        const val = vals[m.k];
        const bx = xStart + j * (sbw + 3);
        const by = m.right ? syR(val) : syL(val);
        const bh = mta + pha - by;
        const tip = `<b>${esc(adLabel(sk))}</b> (n=${st.count})<br>${m.lbl}: <b>${fmt(val, 3)}</b>`;
        svgA += `<rect x="${bx.toFixed(1)}" y="${by.toFixed(1)}" width="${sbw.toFixed(1)}" height="${bh.toFixed(1)}" rx="3" fill="${m.c}" class="tip-target" data-tip="${esc(tip)}"/>`;
        svgA += `<text x="${(bx + sbw / 2).toFixed(1)}" y="${(by - 3).toFixed(1)}" text-anchor="middle" font-size="8.8" font-weight="700" fill="#0f172a">${fmt(val, 2)}</text>`;
      });
      svgA += `<text x="${cx.toFixed(1)}" y="${mta + pha + 16}" text-anchor="middle" font-size="10" font-weight="700" fill="#0f172a">${esc(adLabel(sk))}</text>`;
      svgA += `<text x="${cx.toFixed(1)}" y="${mta + pha + 29}" text-anchor="middle" font-size="9" fill="#64748b">n = ${st.count}</text>`;
    });
    svgA += `<text x="12" y="${mta + pha / 2}" text-anchor="middle" font-size="9.5" font-weight="700" fill="#334155" transform="rotate(-90 12 ${mta + pha / 2})">${esc(t("syn_ad_axis_l"))}</text>`;
    svgA += `<text x="${WA - 10}" y="${mta + pha / 2}" text-anchor="middle" font-size="9.5" font-weight="700" fill="#7c3aed" transform="rotate(90 ${WA - 10} ${mta + pha / 2})">${esc(t("syn_ad_axis_r"))}</text>`;
    svgA += `</svg>`;
    hostA.innerHTML = svgA;
    bindSvgTips(hostA);
  }

  function renderPerformanceSvg(models) {
    const W = 640, H = 315, ml = 46, mr = 18, mt = 34, mb = 56;
    const pw = W - ml - mr, ph = H - mt - mb;
    const ymax = 1.8;
    const sy = v => mt + ph - (Math.max(0, v) / ymax) * ph;
    let svg = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;">`;
    [0, 0.5, 1.0, 1.5].forEach(tVal => {
      const y = sy(tVal);
      svg += `<line x1="${ml}" y1="${y}" x2="${W - mr}" y2="${y}" stroke="#e2e8f0" stroke-width="1"/>`;
      svg += `<text x="${ml - 8}" y="${y + 4}" text-anchor="end" font-size="11" fill="#475569">${fmt(tVal, 1)}</text>`;
    });
    svg += `<line x1="${ml}" y1="${mt}" x2="${ml}" y2="${mt + ph}" stroke="#475569" stroke-width="1.5"/>`;
    svg += `<line x1="${ml}" y1="${mt + ph}" x2="${W - mr}" y2="${mt + ph}" stroke="#475569" stroke-width="1.5"/>`;

    const metrics = [
      { k: "rmse", n: t("rmse_leg"), c: "#2563eb" },
      { k: "mae", n: t("mae_leg"), c: "#0ea5e9" },
      { k: "r2", n: t("r2_leg"), c: "#10b981" }
    ];
    let lx = ml + 6;
    metrics.forEach(m => {
      svg += `<rect x="${lx}" y="7" width="11" height="11" rx="2" fill="${m.c}"/>`;
      svg += `<text x="${lx + 15}" y="16" font-size="10.5" font-weight="600" fill="#334155">${esc(m.n)}</text>`;
      lx += 165;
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
        const tip = `<b>${esc(m.label)}</b><br>${esc(met.n)}: <b>${fmt(val, 3)}</b>`;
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
    [0, 0.25, 0.5, 0.75, 1.0].forEach(tVal => {
      const y = sy(tVal);
      svg += `<line x1="${ml}" y1="${y}" x2="${W - mr}" y2="${y}" stroke="#e2e8f0" stroke-width="1"/>`;
      svg += `<text x="${ml - 8}" y="${y + 4}" text-anchor="end" font-size="11" fill="#475569">${fmt(tVal, 2)}</text>`;
    });
    const y95 = sy(0.95);
    svg += `<line x1="${ml}" y1="${y95}" x2="${W - mr}" y2="${y95}" stroke="#dc2626" stroke-width="1.8" stroke-dasharray="6,4"/>`;
    svg += `<text x="${W - mr - 4}" y="${y95 - 5}" text-anchor="end" font-size="10" font-weight="700" fill="#dc2626">${esc(t("target_95"))}</text>`;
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
      const tip = `<b>${esc(m.label)}</b><br>PICP (95%): <b>${fmt(picp, 3)}</b><br>MPIW: <b>${fmt(mpiw, 3)}</b>`;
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
    let html = `<table><thead><tr><th>${esc(t("th_model"))}</th><th>RMSE</th><th>MAE</th><th>R²</th><th>PICP (95%)</th><th>MPIW</th><th>${esc(t("th_ntest"))}</th></tr></thead><tbody>`;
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
      document.getElementById("ad-strat-table-wrap").innerHTML = `<div style="padding:10px;font-size:0.82rem;color:var(--text-soft);">${esc(t("ad_unavailable"))}</div>`;
      return;
    }
    let html = `<table><thead><tr><th>${esc(t("th_ad_band"))}</th><th>n</th><th>RMSE</th><th>MAE</th><th>R²</th><th>PICP (95%)</th><th>MPIW</th></tr></thead><tbody>`;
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
    document.getElementById(prefix + "-evolution-sub").textContent = t("evo_sub", {
      id: evo.cycle_id,
      seed: evo.seed,
      epochs: evo.epochs,
      nv: fmtInt(evo.validated_compounds),
      nt: evo.after.committee.n_test
    });
    const bC = evo.before.committee || {};
    const aC = evo.after.committee || {};
    const dC = (evo.delta || {}).committee || {};
    const ba = t("th_before_after");
    let html = `<table><thead><tr><th>${esc(t("th_model"))}</th><th>RMSE (${esc(ba)})</th><th>MAE (${esc(ba)})</th><th>R² (${esc(ba)})</th><th>PICP 95% (${esc(ba)})</th><th>MPIW (${esc(ba)})</th></tr></thead><tbody>`;
    html += `<tr><td><b>${esc(t("committee_full"))}</b></td>` +
      `<td>${fmt(bC.rmse, 3)} &rarr; <b>${fmt(aC.rmse, 3)}</b> (${fmtSigned(dC.rmse, 4)})</td>` +
      `<td>${fmt(bC.mae, 3)} &rarr; <b>${fmt(aC.mae, 3)}</b> (${fmtSigned(dC.mae, 4)})</td>` +
      `<td>${fmt(bC.r2, 3)} &rarr; <b>${fmt(aC.r2, 3)}</b> (${fmtSigned(dC.r2, 4)})</td>` +
      `<td>${fmt(bC.picp, 3)} &rarr; <b>${fmt(aC.picp, 3)}</b> (${fmtSigned(dC.picp, 4)})</td>` +
      `<td>${fmt(bC.mpiw, 3)} &rarr; <b>${fmt(aC.mpiw, 3)}</b> (${fmtSigned(dC.mpiw, 4)})</td></tr>`;
    Object.keys((evo.delta || {}).individual_models || {}).forEach(mn => {
      const bm = (evo.before.individual_models || {})[mn] || {};
      const am = (evo.after.individual_models || {})[mn] || {};
      const dm = ((evo.delta || {}).individual_models || {})[mn] || {};
      html += `<tr><td>${esc(MODEL_LABELS[mn] || mn)}</td>` +
        `<td>${fmt(bm.rmse, 3)} &rarr; ${fmt(am.rmse, 3)} (${fmtSigned(dm.rmse, 4)})</td>` +
        `<td>${fmt(bm.mae, 3)} &rarr; ${fmt(am.mae, 3)} (${fmtSigned(dm.mae, 4)})</td>` +
        `<td>${fmt(bm.r2, 3)} &rarr; ${fmt(am.r2, 3)} (${fmtSigned(dm.r2, 4)})</td>` +
        `<td>${fmt(bm.picp, 3)} &rarr; ${fmt(am.picp, 3)} (${fmtSigned(dm.picp, 4)})</td>` +
        `<td>${fmt(bm.mpiw, 3)} &rarr; ${fmt(am.mpiw, 3)} (${fmtSigned(dm.mpiw, 4)})</td></tr>`;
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
    [2, 3, 4, 5, 6, 7, 8, 9].forEach(tVal => {
      const gx = sx(tVal), gy = sy(tVal);
      svg += `<line x1="${gx}" y1="${mt}" x2="${gx}" y2="${mt + ph}" stroke="#e2e8f0" stroke-width="1"/>`;
      svg += `<line x1="${ml}" y1="${gy}" x2="${W - mr}" y2="${gy}" stroke="#e2e8f0" stroke-width="1"/>`;
      svg += `<text x="${gx}" y="${mt + ph + 16}" text-anchor="middle" font-size="10.5" fill="#475569">${tVal}</text>`;
      svg += `<text x="${ml - 8}" y="${gy + 4}" text-anchor="end" font-size="10.5" fill="#475569">${tVal}</text>`;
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
        const tip = `<b>${esc(c.name)}</b> (${esc(t("parity_exp_lbl"))})<br>${esc(t("parity_exp_lbl"))}: <b>${fmt(c.ecotox_experimental_pLC50, 2)}</b><br>${esc(t("parity_committee"))}: <b>${fmt(c.g0_plc50, 2)} &plusmn; ${fmt(c.g0_std, 2)}</b>`;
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
        const tip = `<b>${esc(c.name)}</b> (US EPA T.E.S.T.)<br>${esc(t("parity_ref_test"))}: <b>${fmt(c.test_daphnia_48h_pLC50, 2)}</b><br>${esc(t("parity_committee"))}: <b>${fmt(c.g0_plc50, 2)} &plusmn; ${fmt(c.g0_std, 2)}</b>`;
        svg += `<circle cx="${cx}" cy="${cy}" r="5.5" fill="${col}" stroke="#0f172a" stroke-width="1.2" class="tip-target" data-tip="${esc(tip)}"/>`;
      });
    }
    svg += `<text x="${ml + pw / 2}" y="${H - 8}" text-anchor="middle" font-size="11" font-weight="700" fill="#334155">${esc(t("parity_x"))}</text>`;
    svg += `<text x="14" y="${mt + ph / 2}" text-anchor="middle" font-size="11" font-weight="700" fill="#334155" transform="rotate(-90 14 ${mt + ph / 2})">${esc(t("parity_y"))}</text>`;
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
      return `<div style="font-size:0.78rem;color:var(--text-soft);">${esc(t("struct_unavail"))}</div>`;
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

  function populate3DHighlightSelect() {
    const sel = document.getElementById("highlight-3d");
    const prev = state3d.highlightCid || "";
    sel.innerHTML = `<option value="">${esc(t("d3_hl_none"))}</option>`;
    DATA.compounds.forEach(c => {
      const opt = document.createElement("option");
      opt.value = c.id;
      opt.textContent = `${c.name} (${c.n_nodes} ${plural(c.n_nodes, "node_s", "node_p")} · ${riskLabel(c.peak_tp_risk || c.g0_risk)})`;
      sel.appendChild(opt);
    });
    sel.value = prev;
  }

  function init3DControls() {
    populate3DHighlightSelect();
    if (ALL_3D_POINTS.length) {
      const diclo = ALL_3D_POINTS.find(p => p.compName === "Diclofenac" && p.generation === 0);
      state3d.selectedPointKey = diclo ? diclo.key : ALL_3D_POINTS[0].key;
    }

    ["scope-3d", "ad-3d", "axis-x-3d", "axis-y-3d", "axis-z-3d", "risk-3d", "highlight-3d"].forEach(id => {
      document.getElementById(id).addEventListener("change", () => {
        state3d.scope = document.getElementById("scope-3d").value;
        state3d.adFilter = document.getElementById("ad-3d").value;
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

    document.getElementById("btn-3d-links").addEventListener("click", () => {
      state3d.showLinks = !state3d.showLinks;
      document.getElementById("btn-3d-links").classList.toggle("active", state3d.showLinks);
      draw3DScene();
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

    const activePointers = new Map();
    let pinchStartDist = 0;
    let pinchStartZoom = 1.08;
    let pointerMovedDist = 0;

    canvas3d.addEventListener("pointerdown", e => {
      if (e.pointerType === "mouse" && e.button !== 0 && e.button !== 2) return;
      canvas3d.setPointerCapture(e.pointerId);
      activePointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
      pointerMovedDist = 0;
      if (activePointers.size === 2) {
        const pts = Array.from(activePointers.values());
        pinchStartDist = Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y) || 1;
        pinchStartZoom = state3d.zoom;
        state3d.dragging = false;
      } else {
        state3d.dragging = true;
        state3d.panning = e.shiftKey || e.button === 2;
        state3d.lastX = e.clientX;
        state3d.lastY = e.clientY;
        canvas3d.style.cursor = "grabbing";
      }
    });
    canvas3d.addEventListener("contextmenu", e => e.preventDefault());

    function releasePointer(e) {
      activePointers.delete(e.pointerId);
      if (activePointers.size < 2) {
        pinchStartDist = 0;
      }
      if (activePointers.size === 1) {
        const [rem] = activePointers.values();
        state3d.dragging = true;
        state3d.lastX = rem.x;
        state3d.lastY = rem.y;
      } else {
        state3d.dragging = false;
        state3d.panning = false;
        canvas3d.style.cursor = "grab";
      }
    }
    canvas3d.addEventListener("pointerup", releasePointer);
    canvas3d.addEventListener("pointercancel", releasePointer);

    canvas3d.addEventListener("pointermove", e => {
      if (activePointers.has(e.pointerId)) {
        activePointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
      }
      if (activePointers.size === 2 && pinchStartDist > 0) {
        const pts = Array.from(activePointers.values());
        const dist = Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y);
        state3d.zoom = Math.max(0.55, Math.min(2.8, pinchStartZoom * (dist / pinchStartDist)));
        draw3DScene();
        hideTip();
        return;
      }
      if (state3d.dragging) {
        const dx = e.clientX - state3d.lastX;
        const dy = e.clientY - state3d.lastY;
        pointerMovedDist += Math.hypot(dx, dy);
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
      if (e.pointerType !== "mouse") return;
      if (!document.getElementById("tab-3d").classList.contains("active")) return;
      const hit = pickPoint3D(e);
      if (hit) {
        canvas3d.style.cursor = "pointer";
        const p = hit.pt;
        showTip(e,
          `<b>${esc(p.compName)}</b> · ${esc(p.id)} (${esc(genRoleLabel(p.generation))})<br>` +
          `${esc(t("th_risk"))}: <b>${esc(riskLabel(p.risk_level))}</b> | AD: <b>${esc(adLabel(p.ad_status))}</b><br>` +
          `pLC50 (48 h): <b>${fmt(p.plc50_pred, 2)} &plusmn; ${fmt(p.uncertainty_std, 2)}</b><br>` +
          `LC50: <b>${fmt(p.lc50_pred, 2)} mg/L</b> | ${esc(t("kv_prob"))}: ${fmt(p.pathway_prob, 2)}<br>` +
          `${esc(t("kv_mw"))}: ${fmt(p.mw, 1)} Da | LogP: ${fmt(p.logp, 2)} | TPSA: ${fmt(p.tpsa, 1)} Å²`
        );
      } else {
        canvas3d.style.cursor = "grab";
        hideTip();
      }
    });
    canvas3d.addEventListener("pointerleave", hideTip);
    canvas3d.addEventListener("wheel", e => {
      e.preventDefault();
      const factor = e.deltaY < 0 ? 1.1 : 0.91;
      state3d.zoom = Math.max(0.55, Math.min(2.8, state3d.zoom * factor));
      draw3DScene();
    }, { passive: false });
    canvas3d.addEventListener("click", e => {
      if (pointerMovedDist > 8) return;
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
    canvas3d.width = Math.max(200, Math.round(rect.width * dpr));
    canvas3d.height = Math.max(220, Math.round(rect.height * dpr));
    ctx3d.setTransform(dpr, 0, 0, dpr, 0, 0);
  }

  function getFiltered3DPoints() {
    return ALL_3D_POINTS.filter(p => {
      if (state3d.scope === "G0" && p.generation !== 0) return false;
      if (state3d.scope === "G1" && p.generation !== 1) return false;
      if (state3d.scope === "G2" && p.generation !== 2) return false;
      if (state3d.scope === "TPS" && p.generation === 0) return false;
      if (state3d.adFilter === "IN_DOMAIN" && p.ad_status !== "IN_DOMAIN") return false;
      if (state3d.adFilter === "BORDERLINE" && p.ad_status !== "BORDERLINE") return false;
      if (state3d.adFilter === "OUT_OF_DOMAIN") {
        const hasOod = p.ad_status === "OUT_OF_DOMAIN" || ((p.node_ad_breakdown || {}).OUT_OF_DOMAIN || 0) > 0;
        if (!hasOod) return false;
      }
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
    const H = canvas3d.clientHeight || 570;
    ctx3d.clearRect(0, 0, W, H);

    const pts = getFiltered3DPoints();
    const xm = axisMeta(state3d.axisX), ym = axisMeta(state3d.axisY), zm = axisMeta(state3d.axisZ);
    const oodTotal = (DATA.summary.ad_node_totals || {}).OUT_OF_DOMAIN || 0;
    const oodCascades = DATA.compounds.filter(c => ((c.node_ad_breakdown || {}).OUT_OF_DOMAIN || 0) > 0).length;
    document.getElementById("subtitle-3d").textContent =
      t("d3_sub", { n: pts.length, tot: ALL_3D_POINTS.length, c: DATA.summary.total_compounds, x: xm.label, y: ym.label, z: zm.label }) +
      (state3d.adFilter === "OUT_OF_DOMAIN" ? t("d3_ood_note", { casc: oodCascades, cnt: oodTotal }) : "");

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
    for (let gStep = -0.5; gStep <= 0.5; gStep += 0.5) {
      const a1 = project3D(gStep, -1, -1, W, H), b1 = project3D(gStep, -1, 1, W, H);
      ctx3d.beginPath(); ctx3d.moveTo(a1.sx, a1.sy); ctx3d.lineTo(b1.sx, b1.sy); ctx3d.stroke();
      const a2 = project3D(-1, -1, gStep, W, H), b2 = project3D(1, -1, gStep, W, H);
      ctx3d.beginPath(); ctx3d.moveTo(a2.sx, a2.sy); ctx3d.lineTo(b2.sx, b2.sy); ctx3d.stroke();
      const a3 = project3D(-1, gStep, -1, W, H), b3 = project3D(1, gStep, -1, W, H);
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
    drawAxisLine(xEnd, "#60a5fa", "X: " + xm.label);
    drawAxisLine(yEnd, "#34d399", "Y: " + ym.label);
    drawAxisLine(zEnd, "#c084fc", "Z: " + zm.label);

    ctx3d.fillStyle = "rgba(203, 213, 225, 0.72)";
    ctx3d.font = "10px ui-monospace, Menlo, monospace";
    [0, 0.5, 1].forEach(f => {
      const tx = project3D(-1 + 2 * f, -1.08, -1, W, H);
      ctx3d.fillText(fmt(xMin + f * (xMax - xMin), xm.digits), tx.sx, tx.sy);
      const ty = project3D(-1.12, -1 + 2 * f, -1, W, H);
      ctx3d.fillText(fmt(yMin + f * (yMax - yMin), ym.digits), ty.sx, ty.sy);
      const tz = project3D(-1, -1.08, -1 + 2 * f, W, H);
      ctx3d.fillText(fmt(zMin + f * (zMax - zMin), zm.digits), tz.sx, tz.sy);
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

    let drawnEdges = 0;
    if (state3d.showLinks) {
      DATA.compounds.forEach(comp => {
        if (!comp.edges.length) return;
        const isHlComp = state3d.highlightCid && comp.id === state3d.highlightCid;
        if (state3d.highlightCid && !isHlComp) return;
        comp.edges.forEach(e => {
          const a = projMap[`${comp.id}::${e.source}`];
          const b = projMap[`${comp.id}::${e.target}`];
          if (!a || !b) return;
          drawnEdges += 1;
          ctx3d.strokeStyle = PATHWAY_COLORS[e.pathway_type] || "#38bdf8";
          ctx3d.lineWidth = isHlComp ? 2.1 : 1.0;
          ctx3d.globalAlpha = isHlComp ? 0.9 : 0.28;
          ctx3d.beginPath();
          ctx3d.moveTo(a.sx, a.sy);
          ctx3d.lineTo(b.sx, b.sy);
          ctx3d.stroke();
        });
      });
      ctx3d.globalAlpha = 1.0;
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

    const selPt = NODE_LOOKUP[state3d.selectedPointKey];
    const selCoordsHtml = selPt
      ? `${esc(selPt.compName)} (${esc(selPt.id)}) → (${fmt(selPt[state3d.axisX], xm.digits)}, ${fmt(selPt[state3d.axisY], ym.digits)}, ${fmt(selPt[state3d.axisZ], zm.digits)})`
      : t("na");
    document.getElementById("coords-3d-bar").innerHTML = `
      <div class="coord-pill"><strong style="color:#60a5fa;">X · ${esc(xm.label)}</strong>${fmt(xMin, xm.digits)} — ${fmt(xMax, xm.digits)} ${esc(xm.unit)}</div>
      <div class="coord-pill"><strong style="color:#34d399;">Y · ${esc(ym.label)}</strong>${fmt(yMin, ym.digits)} — ${fmt(yMax, ym.digits)} ${esc(ym.unit)}</div>
      <div class="coord-pill"><strong style="color:#c084fc;">Z · ${esc(zm.label)}</strong>${fmt(zMin, zm.digits)} — ${fmt(zMax, zm.digits)} ${esc(zm.unit)}</div>
      <div class="coord-pill"><strong style="color:#38bdf8;">${esc(t("d3_size_enc"))} / ${esc(t("d3_color_enc"))}</strong>${esc(t("d3_size_val"))} · ${esc(t("d3_color_val"))}</div>
      <div class="coord-pill"><strong style="color:#f8fafc;">${esc(t("d3_sel_coords"))} · ${esc(t("d3_links_label"))}: ${esc(state3d.showLinks ? t("d3_links_on", { n: drawnEdges }) : t("d3_links_off"))}</strong>${selCoordsHtml}</div>
    `;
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
      box.innerHTML = `<div style="font-size:0.84rem;color:var(--text-soft);">${esc(t("d3_no_pts"))}</div>`;
      return;
    }
    const isPinned = state.compareKeys.includes(pt.key);
    box.innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;margin-bottom:8px;">
        <h3 style="margin:0;">${esc(t("d3_card_title"))} — ${esc(pt.id)}</h3>
        ${riskBadge(pt.risk_level)}
      </div>
      <div class="mol-canvas">${renderMolecule2DSvg(pt.inchikey)}</div>
      <div class="kv-list">
        <div class="kv-k">${esc(t("kv_compound"))}</div><div class="kv-v"><b>${esc(pt.compName)}</b></div>
        <div class="kv-k">${esc(t("kv_role"))}</div><div class="kv-v">${esc(genRoleLabel(pt.generation))} · ${pt.cascade_size} ${plural(pt.cascade_size, "node_s", "node_p")} (${pt.cascade_edges} ${plural(pt.cascade_edges, "edge_s", "edge_p")})</div>
        <div class="kv-k">CASRN</div><div class="kv-v">${esc(pt.casrn || t("na"))}</div>
        <div class="kv-k">${esc(t("kv_plc50"))}</div><div class="kv-v"><b>${fmt(pt.plc50_pred, 3)} &plusmn; ${fmt(pt.uncertainty_std, 3)}</b></div>
        <div class="kv-k">${esc(t("kv_ci95"))}</div><div class="kv-v">[${fmt(pt.ci_low, 2)}; ${fmt(pt.ci_high, 2)}]</div>
        <div class="kv-k">${esc(t("kv_lc50"))}</div><div class="kv-v"><b>${fmt(pt.lc50_pred, 3)} mg/L</b></div>
        <div class="kv-k">${esc(t("kv_prob"))}</div><div class="kv-v">${fmt(pt.pathway_prob, 3)}</div>
        <div class="kv-k">${esc(t("kv_mw"))}</div><div class="kv-v">${fmt(pt.mw, 1)} Da</div>
        <div class="kv-k">${esc(t("kv_logp_tpsa"))}</div><div class="kv-v">${fmt(pt.logp, 2)} / ${fmt(pt.tpsa, 1)} Å²</div>
        <div class="kv-k">${esc(t("kv_ad"))}</div><div class="kv-v">${adBadge(pt.ad_status)} ${pt.max_tanimoto != null ? `(T = ${fmt(pt.max_tanimoto, 2)})` : ""}</div>
        <div class="kv-k">${esc(t("kv_ecotox_exp"))}</div><div class="kv-v">${pt.ecotox_experimental_pLC50 != null ? fmt(pt.ecotox_experimental_pLC50, 2) + " pLC50" : t("na")}</div>
        <div class="kv-k">InChIKey</div><div class="kv-v">${copyInlineHtml(pt.inchikey, "InChIKey")}</div>
        <div class="kv-k">SMILES</div><div class="kv-v">${copyInlineHtml(pt.smiles, "SMILES")}</div>
      </div>
      <button class="action-btn-secondary ${isPinned ? "pinned" : ""}" id="btn-3d-pin-cmp" type="button">${esc(isPinned ? t("btn_pinned") : t("btn_pin"))}</button>
      <button class="action-btn" id="btn-3d-open-explorer" type="button">${esc(t("d3_open_explorer"))}</button>
    `;
    bindCopyButtons(box);
    document.getElementById("btn-3d-pin-cmp").addEventListener("click", () => {
      toggleCompareKey(pt.key);
    });
    document.getElementById("btn-3d-open-explorer").addEventListener("click", () => {
      openCompoundInExplorer(pt.cid, pt.id);
    });
  }

  function computeNodeLineage(comp, targetId) {
    const ancestors = new Set([targetId]);
    const descendants = new Set([targetId]);
    const ancEdges = new Set();
    const descEdges = new Set();
    const inAdj = {};
    const outAdj = {};
    comp.edges.forEach((e, idx) => {
      if (!inAdj[e.target]) inAdj[e.target] = [];
      inAdj[e.target].push({ edge: e, idx });
      if (!outAdj[e.source]) outAdj[e.source] = [];
      outAdj[e.source].push({ edge: e, idx });
    });

    const qUp = [targetId];
    while (qUp.length) {
      const cur = qUp.shift();
      (inAdj[cur] || []).forEach(({ edge, idx }) => {
        ancEdges.add(idx);
        if (!ancestors.has(edge.source)) {
          ancestors.add(edge.source);
          qUp.push(edge.source);
        }
      });
    }

    const qDn = [targetId];
    while (qDn.length) {
      const cur = qDn.shift();
      (outAdj[cur] || []).forEach(({ edge, idx }) => {
        descEdges.add(idx);
        if (!descendants.has(edge.target)) {
          descendants.add(edge.target);
          qDn.push(edge.target);
        }
      });
    }

    const pathsFromG0 = [];
    const rootId = comp.nodes[0] ? comp.nodes[0].id : "N000";
    if (targetId !== rootId) {
      const dfs = (cur, visited, edgeTrail) => {
        if (pathsFromG0.length >= 24) return;
        if (cur === targetId) {
          pathsFromG0.push([...edgeTrail]);
          return;
        }
        if (edgeTrail.length >= 4) return;
        (outAdj[cur] || []).forEach(({ edge }) => {
          if (!ancestors.has(edge.target) || visited.has(edge.target)) return;
          visited.add(edge.target);
          edgeTrail.push(edge);
          dfs(edge.target, visited, edgeTrail);
          edgeTrail.pop();
          visited.delete(edge.target);
        });
      };
      dfs(rootId, new Set([rootId]), []);
    }

    const directDesc = outAdj[targetId] || [];
    const activeNodes = new Set([...ancestors, ...descendants]);
    const activeEdges = new Set([...ancEdges, ...descEdges]);
    return {
      ancestors,
      descendants,
      ancEdges,
      descEdges,
      activeNodes,
      activeEdges,
      pathsFromG0,
      directDesc
    };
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
      list.sort((a, b) => a.name.localeCompare(b.name, localeTag()));
    }
    return list;
  }

  function renderExplorerList() {
    const items = getFilteredExplorerCompounds();
    document.getElementById("compound-count-lbl").textContent =
      t("showing_comps", { n: items.length, tot: DATA.compounds.length });
    if (!items.some(c => c.id === state.selectedCompoundId)) {
      state.selectedCompoundId = items.length ? items[0].id : null;
      state.selectedNodeId = "N000";
      state.selectedEdgeIdx = null;
    }
    const listEl = document.getElementById("compound-list");
    if (!items.length) {
      listEl.innerHTML = `<div style="padding:12px;font-size:0.84rem;color:var(--text-soft);">${esc(t("no_match_comps"))}</div>`;
      renderSelectedCompound();
      return;
    }
    listEl.innerHTML = items.map(c => {
      const act = c.id === state.selectedCompoundId ? "active" : "";
      const topRisk = c.peak_tp_risk || c.g0_risk || "UNDETERMINED";
      const noTpTag = !c.has_tps ? `<span class="tag-notp">${esc(t("tag_notp"))}</span>` : "";
      const escTag = c.risk_escalated ? `<span class="tag-esc">${esc(t("tag_esc"))}</span>` : "";
      return `<div class="compound-item ci-risk-${esc(topRisk)} ${act}" data-cid="${esc(c.id)}">
        <div class="ci-top"><span>${esc(c.name)} ${escTag} ${noTpTag}</span>${riskBadge(topRisk)}</div>
        <div class="ci-meta"><span>CASRN: ${esc(c.casrn || t("na"))}</span><span>${c.n_nodes} ${plural(c.n_nodes, "node_s", "node_p")} · ${c.n_edges} ${plural(c.n_edges, "edge_s", "edge_p")}</span></div>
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
      document.getElementById("sel-title").textContent = t("none_selected");
      document.getElementById("sel-subtitle").textContent = "";
      document.getElementById("sel-badges").innerHTML = "";
      document.getElementById("sel-kpis").innerHTML = "";
      document.getElementById("sel-alerts").innerHTML = "";
      document.getElementById("graph-svg-container").innerHTML = "";
      document.getElementById("inspector-panel").innerHTML = "";
      document.getElementById("lineage-panel").innerHTML = "";
      document.getElementById("sel-nodes-table").innerHTML = "";
      document.getElementById("sel-edges-table").innerHTML = "";
      return;
    }

    const detailCard = document.getElementById("compound-detail-card");
    detailCard.className = "card card-risk-" + (comp.peak_tp_risk || comp.g0_risk || "UNDETERMINED");
    const focusPeakBtn = document.getElementById("btn-focus-peak");
    focusPeakBtn.style.display = comp.has_tps && comp.peak_tp_id ? "inline-block" : "none";

    document.getElementById("sel-title").textContent = comp.name;
    document.getElementById("sel-subtitle").textContent =
      `CASRN: ${comp.casrn || t("na")} | DTXSID: ${comp.dtxsid || t("na")} | InChIKey: ${comp.inchikey || t("na")}`;

    document.getElementById("sel-badges").innerHTML = [
      riskBadge(comp.g0_risk),
      adBadge(comp.ad_status),
      comp.risk_escalated
        ? `<span class="risk-badge risk-CRITICAL">${esc(t("badge_esc_detail", { from: riskLabel(comp.g0_risk), to: riskLabel(comp.peak_tp_risk) }))}</span>`
        : ""
    ].join("");

    const kpis = [
      {
        l: t("kpi_cascade_l"),
        v: `${comp.n_nodes} ${plural(comp.n_nodes, "node_s", "node_p")} / ${comp.n_edges} ${plural(comp.n_edges, "edge_s", "edge_p")}`,
        sub: comp.has_tps ? t("kpi_cascade_tp", { n: comp.n_nodes - 1, g: comp.max_generation }) : t("kpi_cascade_only")
      },
      {
        l: t("kpi_g0_l"),
        v: `${fmt(comp.g0_plc50, 2)} ± ${fmt(comp.g0_std, 2)}`,
        sub: `LC50 = ${fmt(comp.g0_lc50, 2)} mg/L (${riskLabel(comp.g0_risk)})`
      },
      {
        l: comp.has_tps ? t("kpi_peak_l") : t("kpi_notp_l"),
        v: comp.has_tps ? `pLC50 ${fmt(comp.peak_tp_plc50, 2)}` : t("tag_notp"),
        sub: comp.has_tps
          ? `ΔpLC50 = ${fmtSigned(comp.delta_plc50, 2)} (${riskLabel(comp.peak_tp_risk)})`
          : t("kpi_notp_s")
      },
      {
        l: t("kpi_ref_l"),
        v: comp.ecotox_experimental_pLC50 != null ? `ECOTOX ${fmt(comp.ecotox_experimental_pLC50, 2)}` : `ECOTOX ${t("na")}`,
        sub: comp.test_daphnia_48h_pLC50 != null
          ? `US EPA T.E.S.T.: ${fmt(comp.test_daphnia_48h_pLC50, 2)}`
          : (comp.ecotox_n_records ? t("kpi_ref_recs", { n: comp.ecotox_n_records }) : t("kpi_ref_none"))
      }
    ];
    document.getElementById("sel-kpis").innerHTML = kpis.map(k =>
      `<div class="kpi-card" style="padding:12px 14px;"><div class="kpi-label">${esc(k.l)}</div><div class="kpi-val" style="font-size:1.22rem;">${esc(k.v)}</div><div class="kpi-sub">${esc(k.sub)}</div></div>`
    ).join("");

    let alertHtml = "";
    if (!comp.has_tps) {
      alertHtml = `<div class="alert-notp">${t("alert_notp", { name: esc(comp.name), rules: DATA.summary.total_active_rules })}</div>`;
    } else if (comp.risk_escalated) {
      alertHtml = `<div class="alert-esc">${t("alert_esc", { name: esc(comp.name), from: esc(riskLabel(comp.g0_risk)), to: esc(riskLabel(comp.peak_tp_risk)), delta: fmt(comp.delta_plc50, 2) })}</div>`;
    }
    document.getElementById("sel-alerts").innerHTML = alertHtml;

    renderGraphSvg(comp);
    renderInspector(comp);
    renderLineagePanel(comp);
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

    const focusNodeId = state.selectedEdgeIdx !== null && comp.edges[state.selectedEdgeIdx]
      ? comp.edges[state.selectedEdgeIdx].target
      : (state.selectedNodeId || "N000");
    const lineage = computeNodeLineage(comp, focusNodeId);
    const useDim = state.highlightLineage && comp.edges.length > 0 && (focusNodeId !== "N000" || state.selectedEdgeIdx !== null);

    let svg = `<svg width="${W}" height="${H}" viewBox="0 0 ${baseW} ${baseH}" style="display:block;">`;
    svg += `<defs>`;
    Object.entries(PATHWAY_COLORS).forEach(([pw, col]) => {
      svg += `<marker id="arr-${pw}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="${col}"/></marker>`;
    });
    svg += `</defs>`;

    activeGens.forEach((g, colIdx) => {
      const cx = activeGens.length === 1 ? baseW / 2 : 135 + colIdx * ((baseW - 270) / (activeGens.length - 1));
      const gName = g === 0 ? t("g0_col") : t("g_col", { g, n: byGen[g].length });
      svg += `<text x="${cx}" y="24" text-anchor="middle" font-size="12" font-weight="700" fill="#64748b">${esc(gName)}</text>`;
    });

    comp.edges.forEach((e, idx) => {
      const p1 = pos[e.source], p2 = pos[e.target];
      if (!p1 || !p2) return;
      const col = PATHWAY_COLORS[e.pathway_type] || "#64748b";
      const isSel = state.selectedEdgeIdx === idx;
      const inLin = lineage.activeEdges.has(idx);
      const isAnc = lineage.ancEdges.has(idx);
      const edgeOpacity = isSel ? 1 : (useDim ? (inLin ? 0.96 : 0.14) : 0.78);
      const strokeW = isSel ? 4.0 : (useDim && isAnc ? 3.2 : (useDim && inLin ? 2.5 : 2.0));
      const dx = p2.x - p1.x, dy = p2.y - p1.y;
      const dist = Math.hypot(dx, dy) || 1;
      const rPad = 24;
      const x1 = p1.x + (dx / dist) * rPad;
      const y1 = p1.y + (dy / dist) * rPad;
      const x2 = p2.x - (dx / dist) * (rPad + 4);
      const y2 = p2.y - (dy / dist) * (rPad + 4);
      const mx = (x1 + x2) / 2;
      const my = (y1 + y2) / 2 - (dx === 0 ? 0 : 12);
      const tip = `<b>${esc(e.source)} &rarr; ${esc(e.target)}</b><br>${esc(t("kv_pathway"))}: ${esc(pwLabel(e.pathway_type))}<br>${esc(t("kv_reaction"))}: ${esc(e.rule_name)}<br>${esc(t("th_prob"))}: ${fmt(e.step_prob_mean, 2)}${e.cts_production_pct != null ? `<br>${esc(t("kv_cts_yield"))}: ${fmt(e.cts_production_pct, 1)}%` : ""}`;
      svg += `<path d="M ${x1.toFixed(1)} ${y1.toFixed(1)} Q ${mx.toFixed(1)} ${my.toFixed(1)} ${x2.toFixed(1)} ${y2.toFixed(1)}" fill="none" stroke="${col}" stroke-width="${strokeW}" opacity="${edgeOpacity}" marker-end="url(#arr-${e.pathway_type})" style="cursor:pointer;" class="edge-hit tip-target" data-eidx="${idx}" data-tip="${esc(tip)}"/>`;
      if (comp.edges.length <= 16 || isSel || (useDim && inLin)) {
        svg += `<text x="${mx.toFixed(1)}" y="${(my - 4).toFixed(1)}" text-anchor="middle" font-size="9.5" font-weight="700" fill="${col}" opacity="${edgeOpacity}">${esc(pwShort(e.pathway_type))} (${fmt(e.step_prob_mean, 2)})</text>`;
      }
    });

    const convMap = {};
    comp.edges.forEach(e => {
      if (!convMap[e.target]) convMap[e.target] = { deg: 0, pws: new Set() };
      convMap[e.target].deg += 1;
      convMap[e.target].pws.add(e.pathway_type);
    });

    comp.nodes.forEach(n => {
      const p = pos[n.id];
      if (!p) return;
      const col = RISK_COLORS[n.risk_level] || "#64748b";
      const isSel = state.selectedNodeId === n.id && state.selectedEdgeIdx === null;
      const inLin = lineage.activeNodes.has(n.id);
      const nodeOpacity = !useDim || inLin ? 1.0 : 0.22;
      const shortLbl = n.generation === 0 ? comp.name : n.id;
      const cv = convMap[n.id];
      const isMultiHub = cv && cv.pws.size >= 2;
      const hubTip = isMultiHub ? `<br><b>${esc(t("conv_hub_tag"))}</b> (${cv.deg} · ${Array.from(cv.pws).map(pwShort).join(", ")})` : "";
      const tip = `<b>${esc(n.label)}</b> (${esc(n.id)} · G${n.generation})<br>pLC50: <b>${fmt(n.plc50_pred, 2)} &plusmn; ${fmt(n.uncertainty_std, 2)}</b><br>LC50: <b>${fmt(n.lc50_pred, 2)} mg/L</b> (${esc(riskLabel(n.risk_level))})<br>${esc(t("kv_prob"))}: ${fmt(n.pathway_prob, 2)}${hubTip}`;

      svg += `<g class="node-hit tip-target" data-nid="${esc(n.id)}" data-tip="${esc(tip)}" style="cursor:pointer;" opacity="${nodeOpacity}">`;
      if (n.risk_level === "CRITICAL") {
        svg += `<circle cx="${p.x}" cy="${p.y}" r="${n.generation === 0 ? 27 : 23}" fill="rgba(220, 38, 38, 0.14)" stroke="#ef4444" stroke-width="1.2" opacity="0.85"/>`;
      }
      if (isMultiHub) {
        svg += `<circle cx="${p.x}" cy="${p.y}" r="22" fill="none" stroke="#9333ea" stroke-width="2" stroke-dasharray="2.5,2.5"/>`;
      }
      if (isSel) {
        svg += `<circle cx="${p.x}" cy="${p.y}" r="28" fill="none" stroke="#2563eb" stroke-width="3" stroke-dasharray="4,3"/>`;
      } else if (useDim && inLin && n.id !== focusNodeId) {
        svg += `<circle cx="${p.x}" cy="${p.y}" r="24" fill="none" stroke="#0ea5e9" stroke-width="2" opacity="0.75"/>`;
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
        renderLineagePanel(comp);
        renderCompoundTables(comp);
      });
    });
    container.querySelectorAll(".edge-hit").forEach(el => {
      el.addEventListener("click", () => {
        state.selectedEdgeIdx = Number(el.dataset.eidx);
        renderGraphSvg(comp);
        renderInspector(comp);
        renderLineagePanel(comp);
        renderCompoundTables(comp);
      });
    });
  }

  function renderLineagePanel(comp) {
    const host = document.getElementById("lineage-panel");
    if (!comp.edges.length) {
      host.innerHTML = `<h3>${esc(t("lin_title"))}</h3><div style="font-size:0.83rem;color:var(--text-muted);">${esc(t("lin_notp"))}</div>`;
      return;
    }
    const focusId = state.selectedEdgeIdx !== null && comp.edges[state.selectedEdgeIdx]
      ? comp.edges[state.selectedEdgeIdx].target
      : (state.selectedNodeId || "N000");
    const nmap = Object.fromEntries(comp.nodes.map(n => [n.id, n]));
    const focusNode = nmap[focusId] || comp.nodes[0];
    const g0 = comp.nodes[0];
    const lin = computeNodeLineage(comp, focusNode.id);

    let html = `<h3>${esc(t("lin_title"))}</h3>`;
    if (focusNode.generation === 0) {
      html += `<div style="font-size:0.83rem;color:var(--text-muted);margin-bottom:8px;">${esc(t("lin_g0_summary", { id: focusNode.id, descNodes: lin.descendants.size - 1, descEdges: lin.descEdges.size }))}</div>`;
    } else {
      const dTox = focusNode.plc50_pred != null && g0 && g0.plc50_pred != null
        ? fmtSigned(focusNode.plc50_pred - g0.plc50_pred, 2)
        : t("na");
      html += `<div style="font-size:0.83rem;color:var(--text-muted);margin-bottom:8px;">${esc(t("lin_tp_summary", {
        id: focusNode.id,
        g: focusNode.generation,
        pp: fmt(focusNode.pathway_prob, 3),
        lo: fmt(focusNode.pathway_prob_ci_low, 3),
        hi: fmt(focusNode.pathway_prob_ci_high, 3),
        delta: dTox,
        nPaths: lin.pathsFromG0.length,
        descCount: Math.max(0, lin.descendants.size - 1)
      }))}</div>`;
    }

    if (lin.pathsFromG0.length) {
      html += `<div style="font-size:0.78rem;font-weight:700;color:var(--text-muted);text-transform:uppercase;margin-top:6px;">${esc(t("lin_anc_heading", { id: focusNode.id }))}</div>`;
      html += `<div class="lineage-path-list">`;
      lin.pathsFromG0.forEach(edgeList => {
        let stepProd = 1.0;
        let chainHtml = `<span class="lineage-node-chip">${esc(g0.id)} (G0 · ${esc(comp.name)})</span>`;
        edgeList.forEach(e => {
          const sp = typeof e.step_prob_mean === "number" ? e.step_prob_mean : 1.0;
          stepProd *= sp;
          const tn = nmap[e.target];
          const curCls = e.target === focusNode.id ? "current" : "";
          chainHtml += `<span class="lineage-step-chip">&rarr; ${esc(pwShort(e.pathway_type))} · ${esc(e.rule_name)} (p=${fmt(e.step_prob_mean, 2)}) &rarr;</span>`;
          chainHtml += `<span class="lineage-node-chip ${curCls}">${esc(e.target)} (G${tn ? tn.generation : e.generation} · pLC50 ${tn ? fmt(tn.plc50_pred, 2) : t("na")})</span>`;
        });
        html += `<div class="lineage-path-item">
          <div class="lineage-chain">${chainHtml}</div>
          <div style="font-size:0.77rem;color:var(--text-soft);">
            ${esc(t("lin_step_prod"))}: <b>${fmt(stepProd, 4)}</b> &middot;
            ${esc(t("lin_real_acc"))}: <b>${fmt(focusNode.pathway_prob, 4)}</b> [${fmt(focusNode.pathway_prob_ci_low, 3)}; ${fmt(focusNode.pathway_prob_ci_high, 3)}]
          </div>
        </div>`;
      });
      html += `</div>`;
    }

    if (lin.directDesc.length) {
      html += `<div style="font-size:0.78rem;font-weight:700;color:var(--text-muted);text-transform:uppercase;margin-top:10px;">${esc(t("lin_desc_heading", { id: focusNode.id }))} (${lin.directDesc.length})</div>`;
      html += `<div style="display:flex;flex-wrap:wrap;gap:6px;margin-top:6px;">`;
      lin.directDesc.forEach(({ edge }) => {
        const tn = nmap[edge.target];
        html += `<button type="button" class="pill-btn lin-jump-node" data-nid="${esc(edge.target)}">${esc(edge.target)} (G${tn ? tn.generation : edge.generation} · ${esc(pwShort(edge.pathway_type))} p=${fmt(edge.step_prob_mean, 2)} · pLC50 ${tn ? fmt(tn.plc50_pred, 2) : t("na")})</button>`;
      });
      html += `</div>`;
    } else if (focusNode.generation > 0) {
      html += `<div style="font-size:0.79rem;color:var(--text-soft);margin-top:8px;">${esc(t("lin_no_desc"))}</div>`;
    }

    host.innerHTML = html;
    host.querySelectorAll(".lin-jump-node").forEach(btn => {
      btn.addEventListener("click", () => {
        state.selectedNodeId = btn.dataset.nid;
        state.selectedEdgeIdx = null;
        renderGraphSvg(comp);
        renderInspector(comp);
        renderLineagePanel(comp);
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
      const tgtKey = tgt ? `${comp.id}::${tgt.id}` : null;
      const isPinned = tgtKey ? state.compareKeys.includes(tgtKey) : false;
      panel.innerHTML = `
        <h3>${esc(t("edge_selected"))}: ${esc(e.source)} &rarr; ${esc(e.target)}</h3>
        <div class="mol-canvas">${tgt ? renderMolecule2DSvg(tgt.inchikey) : ""}</div>
        <div class="kv-list">
          <div class="kv-k">${esc(t("kv_pathway"))}</div><div class="kv-v"><b>${esc(pwLabel(e.pathway_type))}</b> (G${e.generation})</div>
          <div class="kv-k">${esc(t("kv_rule_id"))}</div><div class="kv-v"><span class="mono">${esc(e.rule_id)}</span></div>
          <div class="kv-k">${esc(t("kv_reaction"))}</div><div class="kv-v">${esc(e.rule_name)}</div>
          <div class="kv-k">${esc(t("kv_bayes_prob"))}</div><div class="kv-v"><b>${fmt(e.step_prob_mean, 3)}</b> [${fmt(e.step_prob_ci_low, 3)}; ${fmt(e.step_prob_ci_high, 3)}]</div>
          <div class="kv-k">${esc(t("kv_cts_yield"))}</div><div class="kv-v">${e.cts_production_pct != null ? `${fmt(e.cts_production_pct, 1)}% (${t("kv_cts_mean")})` : t("not_applicable")}</div>
          <div class="kv-k">${esc(t("kv_reactant"))}</div><div class="kv-v">${src ? `${esc(src.label)} (pLC50 ${fmt(src.plc50_pred, 2)})` : esc(e.source)}</div>
          <div class="kv-k">${esc(t("kv_product"))}</div><div class="kv-v">${tgt ? `${esc(tgt.label)} (pLC50 ${fmt(tgt.plc50_pred, 2)}) ${riskBadge(tgt.risk_level)}` : esc(e.target)}</div>
        </div>
        ${tgtKey ? `<button class="action-btn-secondary ${isPinned ? "pinned" : ""}" id="btn-insp-pin" type="button">${esc(isPinned ? t("btn_pinned") : t("btn_pin"))} (${esc(tgt.id)})</button>` : ""}
      `;
      if (tgtKey) {
        document.getElementById("btn-insp-pin").addEventListener("click", () => toggleCompareKey(tgtKey));
      }
      return;
    }

    const n = comp.nodes.find(x => x.id === state.selectedNodeId) || comp.nodes[0];
    if (!n) {
      panel.innerHTML = "";
      return;
    }
    const nKey = `${comp.id}::${n.id}`;
    const isPinned = state.compareKeys.includes(nKey);
    const inEdges = comp.edges.filter(e => e.target === n.id);
    const inPws = Array.from(new Set(inEdges.map(e => e.pathway_type)));
    const convHtml = n.generation === 0
      ? esc(t("conv_root"))
      : `${esc(t("conv_hub_val", { deg: inEdges.length, n: inPws.length, pws: inPws.map(pwShort).join(", ") || "—" }))}${inPws.length >= 2 ? ` <span class="hub-badge">${esc(t("conv_hub_tag"))}</span>` : ""}`;
    panel.innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;margin-bottom:8px;">
        <h3 style="margin:0;">${esc(t("node_label_h", { id: n.id }))} (${esc(genRoleLabel(n.generation))})</h3>
        ${riskBadge(n.risk_level)}
      </div>
      <div class="mol-canvas">${renderMolecule2DSvg(n.inchikey)}</div>
      <div class="kv-list">
        <div class="kv-k">${esc(t("kv_identifier"))}</div><div class="kv-v"><b>${esc(n.label)}</b></div>
        <div class="kv-k">pLC50 (&plusmn;&sigma;)</div><div class="kv-v"><b>${fmt(n.plc50_pred, 3)} &plusmn; ${fmt(n.uncertainty_std, 3)}</b></div>
        <div class="kv-k">${esc(t("kv_ci95"))}</div><div class="kv-v">[${fmt(n.ci_low, 2)}; ${fmt(n.ci_high, 2)}]</div>
        <div class="kv-k">LC50 (mg/L)</div><div class="kv-v"><b>${fmt(n.lc50_pred, 3)} mg/L</b></div>
        <div class="kv-k">${esc(t("kv_prob"))}</div><div class="kv-v">${fmt(n.pathway_prob, 3)} [${fmt(n.pathway_prob_ci_low, 3)}; ${fmt(n.pathway_prob_ci_high, 3)}]</div>
        <div class="kv-k">${esc(t("kv_convergence"))}</div><div class="kv-v">${convHtml}</div>
        <div class="kv-k">${esc(t("kv_mw"))} / LogP</div><div class="kv-v">${fmt(n.mw, 1)} Da / ${fmt(n.logp, 2)}</div>
        <div class="kv-k">TPSA / pKa</div><div class="kv-v">${fmt(n.tpsa, 1)} Å² / ${n.pka != null ? fmt(n.pka, 2) : t("na")}</div>
        <div class="kv-k">${esc(t("kv_solubility"))}</div><div class="kv-v">${n.cts_ws_mg_L != null ? fmt(n.cts_ws_mg_L, 2) + " mg/L" : (n.ws != null ? n.ws.toExponential(2) + " mol/L" : t("na"))}</div>
        <div class="kv-k">InChIKey</div><div class="kv-v">${copyInlineHtml(n.inchikey, "InChIKey")}</div>
        <div class="kv-k">SMILES</div><div class="kv-v">${copyInlineHtml(n.smiles, "SMILES")}</div>
      </div>
      <button class="action-btn-secondary ${isPinned ? "pinned" : ""}" id="btn-insp-pin" type="button">${esc(isPinned ? t("btn_pinned") : t("btn_pin"))}</button>
    `;
    bindCopyButtons(panel);
    document.getElementById("btn-insp-pin").addEventListener("click", () => toggleCompareKey(nKey));
  }

  function renderCompoundTables(comp) {
    let nh = `<table><thead><tr><th>${esc(t("th_node"))}</th><th>${esc(t("th_gen"))}</th><th>${esc(t("th_id"))}</th><th>pLC50 &plusmn; &sigma;</th><th>LC50 (mg/L)</th><th>${esc(t("kv_prob"))}</th><th>${esc(t("th_risk"))}</th><th>${esc(t("th_action"))}</th></tr></thead><tbody>`;
    comp.nodes.forEach(n => {
      const sel = state.selectedNodeId === n.id && state.selectedEdgeIdx === null ? "selected-row" : "";
      const k = `${comp.id}::${n.id}`;
      const pinned = state.compareKeys.includes(k);
      nh += `<tr class="clickable ${sel}" data-nid="${esc(n.id)}"><td><b>${esc(n.id)}</b></td><td>G${n.generation}</td><td>${esc(n.label)}</td><td>${fmt(n.plc50_pred, 2)} &plusmn; ${fmt(n.uncertainty_std, 2)}</td><td>${fmt(n.lc50_pred, 2)}</td><td>${fmt(n.pathway_prob, 2)}</td><td>${riskBadge(n.risk_level)}</td><td><button type="button" class="mini-btn pin-node-btn ${pinned ? "pinned" : ""}" data-key="${esc(k)}">${esc(pinned ? t("btn_pinned") : t("btn_pin"))}</button></td></tr>`;
    });
    nh += `</tbody></table>`;
    const nt = document.getElementById("sel-nodes-table");
    nt.innerHTML = nh;
    nt.querySelectorAll("tr[data-nid]").forEach(tr => {
      tr.addEventListener("click", e => {
        if (e.target.closest(".pin-node-btn")) return;
        state.selectedNodeId = tr.dataset.nid;
        state.selectedEdgeIdx = null;
        renderGraphSvg(comp);
        renderInspector(comp);
        renderLineagePanel(comp);
        renderCompoundTables(comp);
      });
    });
    nt.querySelectorAll(".pin-node-btn").forEach(btn => {
      btn.addEventListener("click", e => {
        e.stopPropagation();
        toggleCompareKey(btn.dataset.key);
      });
    });

    const et = document.getElementById("sel-edges-table");
    if (!comp.edges.length) {
      et.innerHTML = `<div style="padding:14px;font-size:0.84rem;color:var(--text-soft);">${esc(t("no_edges_msg"))}</div>`;
      return;
    }
    let eh = `<table><thead><tr><th>${esc(t("th_transition"))}</th><th>${esc(t("th_pathway"))}</th><th>${esc(t("th_rule"))}</th><th>${esc(t("th_prob"))}</th><th>${esc(t("th_cts"))}</th></tr></thead><tbody>`;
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
        renderLineagePanel(comp);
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
  document.getElementById("btn-csv-explorer").addEventListener("click", () => {
    exportCompoundsCsv(getFilteredExplorerCompounds(), "explorer_filtered");
  });
  document.getElementById("btn-focus-peak").addEventListener("click", () => {
    const comp = DATA.compounds.find(c => c.id === state.selectedCompoundId);
    if (!comp || !comp.peak_tp_id) return;
    state.selectedNodeId = comp.peak_tp_id;
    state.selectedEdgeIdx = null;
    state.highlightLineage = true;
    document.getElementById("btn-lineage-toggle").classList.add("active");
    renderGraphSvg(comp);
    renderInspector(comp);
    renderLineagePanel(comp);
    renderCompoundTables(comp);
    showToast(t("toast_focus_peak", { id: comp.peak_tp_id, val: fmt(comp.peak_tp_plc50, 2) }));
  });
  document.getElementById("btn-lineage-toggle").addEventListener("click", () => {
    state.highlightLineage = !state.highlightLineage;
    document.getElementById("btn-lineage-toggle").classList.toggle("active", state.highlightLineage);
    const comp = DATA.compounds.find(c => c.id === state.selectedCompoundId);
    if (comp) renderGraphSvg(comp);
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
  document.getElementById("btn-export-graph-svg").addEventListener("click", () => {
    const svg = document.getElementById("graph-svg-container").querySelector("svg");
    const cid = state.selectedCompoundId || "cascade";
    exportSvgElement(svg, `cascade_${cid}`);
  });
  document.getElementById("btn-view-in-3d").addEventListener("click", () => {
    if (!state.selectedCompoundId) return;
    state3d.scope = "ALL";
    state3d.adFilter = "ALL";
    state3d.risk = "ALL";
    state3d.highlightCid = state.selectedCompoundId;
    state3d.selectedPointKey = `${state.selectedCompoundId}::${state.selectedNodeId || "N000"}`;
    document.getElementById("scope-3d").value = "ALL";
    document.getElementById("ad-3d").value = "ALL";
    document.getElementById("risk-3d").value = "ALL";
    document.getElementById("highlight-3d").value = state.selectedCompoundId;
    switchTab("tab-3d");
    renderInspector3D();
  });

  function openCompoundInExplorer(cid, nid, edgeIdx) {
    state.cascadeFilter = "ALL";
    state.riskFilter = "ALL";
    state.pathwayFilter = "ALL";
    state.searchText = "";
    state.selectedCompoundId = cid;
    state.selectedNodeId = nid || "N000";
    state.selectedEdgeIdx = typeof edgeIdx === "number" ? edgeIdx : null;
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

  const KEY_CASES = {
    diclofenac: { name: "Diclofenac", targetNode: "N006", labelKey: "case_diclo" },
    carbamazepine: { name: "Carbamazepine", targetNode: "N007", labelKey: "case_cbz" },
    chlorpyrifos: { name: "Chlorpyrifos", targetNode: "N001", labelKey: "case_cpf" },
    bpa: { name: "Bisphenol A", targetNode: "N000", labelKey: "case_bpa" }
  };

  function applyKeyCase(caseId) {
    const cfg = KEY_CASES[caseId];
    if (!cfg) return;
    const comp = DATA.compounds.find(c => c.name === cfg.name);
    if (!comp) return;
    const hasNode = comp.nodes.some(n => n.id === cfg.targetNode);
    const nid = hasNode ? cfg.targetNode : (comp.peak_tp_id || "N000");
    state.activeKeyCase = caseId;
    state.highlightLineage = true;
    document.getElementById("btn-lineage-toggle").classList.add("active");
    document.getElementById("key-cases-bar").querySelectorAll(".case-pill").forEach(b =>
      b.classList.toggle("active", b.dataset.case === caseId)
    );
    openCompoundInExplorer(comp.id, nid);
    showToast(t("toast_case_loaded", { label: t(cfg.labelKey), nid }));
  }

  document.getElementById("key-cases-bar").querySelectorAll(".case-pill").forEach(btn => {
    btn.addEventListener("click", () => applyKeyCase(btn.dataset.case));
  });

  function populateComparePickers() {
    const cSel = document.getElementById("cmp-comp-select");
    const prevCid = cSel.value || (DATA.compounds[0] ? DATA.compounds[0].id : "");
    cSel.innerHTML = DATA.compounds.map(c =>
      `<option value="${esc(c.id)}">${esc(c.name)} (${c.n_nodes} ${plural(c.n_nodes, "node_s", "node_p")})</option>`
    ).join("");
    if (DATA.compounds.some(c => c.id === prevCid)) cSel.value = prevCid;
    populateCompareNodeSelect();
  }

  function populateCompareNodeSelect() {
    const cid = document.getElementById("cmp-comp-select").value;
    const comp = DATA.compounds.find(c => c.id === cid) || DATA.compounds[0];
    const nSel = document.getElementById("cmp-node-select");
    if (!comp) {
      nSel.innerHTML = "";
      return;
    }
    nSel.innerHTML = comp.nodes.map(n =>
      `<option value="${esc(comp.id)}::${esc(n.id)}">${esc(n.id)} · ${esc(genRoleLabel(n.generation))} · ${esc(n.label)} (pLC50 ${fmt(n.plc50_pred, 2)} · ${esc(riskLabel(n.risk_level))})</option>`
    ).join("");
  }

  function toggleCompareKey(key) {
    if (!NODE_LOOKUP[key]) return;
    const idx = state.compareKeys.indexOf(key);
    let warnMsg = "";
    if (idx >= 0) {
      state.compareKeys.splice(idx, 1);
      showToast(t("toast_unpinned", { n: state.compareKeys.length }));
    } else if (state.compareKeys.length < 3) {
      state.compareKeys.push(key);
      showToast(t("toast_pinned", { n: state.compareKeys.length }));
    } else {
      warnMsg = t("cmp_limit_msg");
      showToast(warnMsg);
    }
    updateCompareShortcut();
    renderCompareTab(warnMsg);
    renderInspector3D();
    const curComp = DATA.compounds.find(c => c.id === state.selectedCompoundId);
    if (curComp) {
      renderInspector(curComp);
      renderCompoundTables(curComp);
    }
    renderPanoramaTable(getPanoramaItems());
  }

  function loadPresetCompare() {
    const picks = [];
    const diclo = DATA.compounds.find(c => c.name === "Diclofenac");
    if (diclo) {
      picks.push(`${diclo.id}::N000`);
      const peak = diclo.nodes.filter(n => n.generation > 0 && n.plc50_pred != null).sort((a, b) => b.plc50_pred - a.plc50_pred)[0];
      if (peak) picks.push(`${diclo.id}::${peak.id}`);
    }
    const bpa = DATA.compounds.find(c => c.name === "Bisphenol A") || DATA.compounds[1];
    if (bpa) picks.push(`${bpa.id}::N000`);
    state.compareKeys = picks.filter((k, i, a) => NODE_LOOKUP[k] && a.indexOf(k) === i).slice(0, 3);
    updateCompareShortcut();
    renderCompareTab();
    renderInspector3D();
    const curComp = DATA.compounds.find(c => c.id === state.selectedCompoundId);
    if (curComp) {
      renderInspector(curComp);
      renderCompoundTables(curComp);
    }
    renderPanoramaTable(getPanoramaItems());
  }

  function renderCompareTab(warnMsg) {
    const statusEl = document.getElementById("compare-status-msg");
    statusEl.innerHTML = warnMsg
      ? `<span style="color:var(--crit);font-weight:700;">${esc(warnMsg)}</span>`
      : esc(t("cmp_status", { n: state.compareKeys.length }));

    const items = state.compareKeys.map(k => NODE_LOOKUP[k]).filter(Boolean);
    const cardsHost = document.getElementById("compare-cards");
    let html = "";
    for (let slot = 0; slot < 3; slot++) {
      const pt = items[slot];
      if (!pt) {
        html += `<div class="compare-slot-empty"><div>${esc(t("cmp_empty_slot", { idx: slot + 1 }))}</div></div>`;
        continue;
      }
      const ecotoxText = pt.ecotox_experimental_pLC50 != null
        ? `${fmt(pt.ecotox_experimental_pLC50, 2)} pLC50${pt.generation > 0 ? ` (${t("cmp_ecotox_parent_note")})` : ""}`
        : t("na");
      const adNote = pt.generation > 0 ? ` (${t("cmp_ad_parent_note")})` : "";
      html += `<div class="compare-card" style="border-top-color:${RISK_COLORS[pt.risk_level] || "#2563eb"};">
        <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:8px;margin-bottom:8px;">
          <div>
            <div style="font-size:0.98rem;font-weight:800;">${esc(pt.compName)} · ${esc(pt.id)}</div>
            <div style="font-size:0.76rem;color:var(--text-soft);">${esc(genRoleLabel(pt.generation))} · ${esc(pt.label)}</div>
          </div>
          <button type="button" class="mini-btn cmp-remove-btn" data-key="${esc(pt.key)}">${esc(t("btn_remove"))}</button>
        </div>
        <div class="mol-canvas">${renderMolecule2DSvg(pt.inchikey)}</div>
        <div class="kv-list">
          <div class="kv-k">pLC50 (&plusmn;&sigma;)</div><div class="kv-v"><b>${fmt(pt.plc50_pred, 3)} &plusmn; ${fmt(pt.uncertainty_std, 3)}</b></div>
          <div class="kv-k">${esc(t("kv_ci95"))}</div><div class="kv-v">[${fmt(pt.ci_low, 2)}; ${fmt(pt.ci_high, 2)}]</div>
          <div class="kv-k">LC50 (mg/L)</div><div class="kv-v"><b>${fmt(pt.lc50_pred, 3)} mg/L</b></div>
          <div class="kv-k">${esc(t("th_risk"))}</div><div class="kv-v">${riskBadge(pt.risk_level)}</div>
          <div class="kv-k">LogP</div><div class="kv-v">${fmt(pt.logp, 3)}</div>
          <div class="kv-k">${esc(t("kv_mw"))}</div><div class="kv-v">${fmt(pt.mw, 2)} Da</div>
          <div class="kv-k">TPSA</div><div class="kv-v">${fmt(pt.tpsa, 2)} Å²</div>
          <div class="kv-k">${esc(t("kv_prob"))}</div><div class="kv-v">${fmt(pt.pathway_prob, 3)}</div>
          <div class="kv-k">${esc(t("kv_ad"))}</div><div class="kv-v">${adBadge(pt.ad_status)}${pt.max_tanimoto != null ? ` (T=${fmt(pt.max_tanimoto, 2)})` : ""}${esc(adNote)}</div>
          <div class="kv-k">${esc(t("kv_ecotox_exp"))}</div><div class="kv-v">${esc(ecotoxText)}</div>
          <div class="kv-k">CASRN</div><div class="kv-v">${esc(pt.casrn || t("na"))}</div>
          <div class="kv-k">InChIKey</div><div class="kv-v">${copyInlineHtml(pt.inchikey, "InChIKey")}</div>
          <div class="kv-k">SMILES</div><div class="kv-v">${copyInlineHtml(pt.smiles, "SMILES")}</div>
        </div>
        <button type="button" class="action-btn-secondary cmp-open-btn" data-cid="${esc(pt.cid)}" data-nid="${esc(pt.id)}">${esc(t("cmp_open_exp"))}</button>
      </div>`;
    }
    cardsHost.innerHTML = html;
    bindCopyButtons(cardsHost);
    cardsHost.querySelectorAll(".cmp-remove-btn").forEach(btn => {
      btn.addEventListener("click", () => toggleCompareKey(btn.dataset.key));
    });
    cardsHost.querySelectorAll(".cmp-open-btn").forEach(btn => {
      btn.addEventListener("click", () => openCompoundInExplorer(btn.dataset.cid, btn.dataset.nid));
    });
    renderCompareChartSvg(items);
  }

  function renderCompareChartSvg(items) {
    const host = document.getElementById("chart-compare-bars");
    if (items.length < 2) {
      host.innerHTML = `<div style="padding:14px;font-size:0.84rem;color:var(--text-soft);">${esc(t("cmp_chart_empty"))}</div>`;
      return;
    }
    const palette = ["#2563eb", "#0d9488", "#9333ea"];
    const panels = [
      { key: "plc50_pred", title: "pLC50 (±1σ)", max: Math.max(8.5, ...items.map(p => (p.plc50_pred || 0) + (p.uncertainty_std || 0) + 0.4)), min: 0, digits: 2, err: true },
      { key: "mw", title: t("kv_mw") + " (Da)", max: Math.max(400, ...items.map(p => (p.mw || 0) * 1.15)), min: 0, digits: 1, err: false },
      { key: "logp", title: "LogP", max: Math.max(6, ...items.map(p => (p.logp || 0) + 1)), min: Math.min(-2, ...items.map(p => (p.logp || 0) - 0.5)), digits: 2, err: false },
      { key: "tpsa", title: "TPSA (Å²)", max: Math.max(120, ...items.map(p => (p.tpsa || 0) * 1.15)), min: 0, digits: 1, err: false }
    ];
    const W = 980, H = 225, padX = 16;
    const panelW = (W - padX * 5) / 4;
    let svg = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;">`;
    let lx = 16;
    items.forEach((p, idx) => {
      const lbl = `${p.compName} (${p.id})`;
      svg += `<rect x="${lx}" y="6" width="11" height="11" rx="2" fill="${palette[idx]}"/>`;
      svg += `<text x="${lx + 15}" y="15" font-size="11" font-weight="700" fill="#0f172a">${esc(lbl.length > 28 ? lbl.slice(0, 26) + "…" : lbl)}</text>`;
      lx += 240;
    });

    panels.forEach((pan, pi) => {
      const x0 = padX + pi * (panelW + padX);
      const yTop = 44, yBot = 192, ph = yBot - yTop;
      const sy = v => yBot - ((v - pan.min) / Math.max(1e-6, pan.max - pan.min)) * ph;
      svg += `<rect x="${x0}" y="${yTop - 16}" width="${panelW}" height="${ph + 42}" rx="8" fill="#f8fafc" stroke="#e2e8f0"/>`;
      svg += `<text x="${x0 + panelW / 2}" y="${yTop - 2}" text-anchor="middle" font-size="11" font-weight="700" fill="#334155">${esc(pan.title)}</text>`;
      const zeroY = sy(Math.max(pan.min, 0));
      svg += `<line x1="${x0 + 12}" y1="${zeroY.toFixed(1)}" x2="${x0 + panelW - 12}" y2="${zeroY.toFixed(1)}" stroke="#94a3b8" stroke-width="1"/>`;
      const bw = Math.min(44, (panelW - 36) / items.length - 8);
      const step = (panelW - 24) / items.length;
      items.forEach((p, idx) => {
        const val = typeof p[pan.key] === "number" ? p[pan.key] : 0;
        const cx = x0 + 12 + (idx + 0.5) * step;
        const yv = sy(val);
        const by = Math.min(yv, zeroY);
        const bh = Math.max(2, Math.abs(zeroY - yv));
        const tip = `<b>${esc(p.compName)} · ${esc(p.id)}</b><br>${esc(pan.title)}: <b>${fmt(val, pan.digits)}</b>${pan.err ? ` &plusmn; ${fmt(p.uncertainty_std, 2)}` : ""}`;
        svg += `<rect x="${(cx - bw / 2).toFixed(1)}" y="${by.toFixed(1)}" width="${bw.toFixed(1)}" height="${bh.toFixed(1)}" rx="3" fill="${palette[idx]}" class="tip-target" data-tip="${esc(tip)}"/>`;
        if (pan.err && typeof p.uncertainty_std === "number") {
          const ylo = sy(Math.max(pan.min, val - p.uncertainty_std));
          const yhi = sy(Math.min(pan.max, val + p.uncertainty_std));
          svg += `<line x1="${cx.toFixed(1)}" y1="${yhi.toFixed(1)}" x2="${cx.toFixed(1)}" y2="${ylo.toFixed(1)}" stroke="#0f172a" stroke-width="1.6"/>`;
        }
        svg += `<text x="${cx.toFixed(1)}" y="${(by - 4).toFixed(1)}" text-anchor="middle" font-size="9.5" font-weight="700" fill="#0f172a">${fmt(val, pan.digits)}</text>`;
        svg += `<text x="${cx.toFixed(1)}" y="${yBot + 15}" text-anchor="middle" font-size="9" font-weight="600" fill="#475569">${esc(p.id)}</text>`;
      });
    });
    svg += `</svg>`;
    host.innerHTML = svg;
    bindSvgTips(host);
  }

  document.getElementById("cmp-comp-select").addEventListener("change", populateCompareNodeSelect);
  document.getElementById("btn-add-compare").addEventListener("click", () => {
    const key = document.getElementById("cmp-node-select").value;
    if (key && !state.compareKeys.includes(key)) {
      toggleCompareKey(key);
    } else if (key) {
      renderCompareTab();
    }
  });
  document.getElementById("btn-preset-compare").addEventListener("click", loadPresetCompare);
  document.getElementById("btn-clear-compare").addEventListener("click", () => {
    state.compareKeys = [];
    updateCompareShortcut();
    renderCompareTab();
    renderInspector3D();
    const curComp = DATA.compounds.find(c => c.id === state.selectedCompoundId);
    if (curComp) {
      renderInspector(curComp);
      renderCompoundTables(curComp);
    }
    renderPanoramaTable(getPanoramaItems());
  });
  document.getElementById("btn-csv-compare").addEventListener("click", () => {
    const items = state.compareKeys.map(k => NODE_LOOKUP[k]).filter(Boolean);
    const rows = items.map(pt => [
      pt.compName,
      pt.id,
      `G${pt.generation}`,
      pt.label,
      pt.casrn || "",
      pt.inchikey || "",
      pt.smiles || "",
      pt.plc50_pred != null ? pt.plc50_pred : "",
      pt.uncertainty_std != null ? pt.uncertainty_std : "",
      pt.ci_low != null ? pt.ci_low : "",
      pt.ci_high != null ? pt.ci_high : "",
      pt.lc50_pred != null ? pt.lc50_pred : "",
      riskLabel(pt.risk_level),
      pt.logp != null ? pt.logp : "",
      pt.mw != null ? pt.mw : "",
      pt.tpsa != null ? pt.tpsa : "",
      pt.pathway_prob != null ? pt.pathway_prob : "",
      adLabel(pt.ad_status),
      pt.max_tanimoto != null ? pt.max_tanimoto : "",
      pt.ecotox_experimental_pLC50 != null ? pt.ecotox_experimental_pLC50 : ""
    ]);
    downloadCsv(`abcchem_comparison_${state.lang}.csv`, dict().csv_cmp_headers, rows);
  });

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
      { l: t("pan_kpi_sel"), v: items.length, sub: t("pan_kpi_sel_s", { tot: DATA.summary.total_compounds }) },
      { l: t("pan_kpi_act"), v: `${nTp} / ${nNoTp}`, sub: nNoTp ? t("pan_kpi_act_no", { n: nNoTp }) : t("pan_kpi_act_all") },
      { l: t("pan_kpi_esc"), v: nEsc, sub: t("pan_kpi_esc_s") },
      { l: t("pan_kpi_space"), v: `${totNodes} / ${fmtInt(totEdges)}`, sub: t("pan_kpi_space_s") }
    ].map(k =>
      `<div class="kpi-card"><div class="kpi-label">${esc(k.l)}</div><div class="kpi-val">${esc(k.v)}</div><div class="kpi-sub">${esc(k.sub)}</div></div>`
    ).join("");

    renderPanoramaBarsSvg(items);
    renderPanoramaShiftSvg(items);
    renderUncertaintyVsToxSvg(items);
    renderPredVsExpEcotoxSvg(items);
    renderPathwaysSvg(items);
    renderPhyschemSvg(items);
    renderRiskTransitionMatrix(items);
    renderWeightedPotencySvg(items);
    renderThresholdSimulator(items);
    renderBioactivationSvg(items);
    renderRulesRanking(items);
    renderGenerationalDynamics(items);
    renderPriorityQuadrant(items);
    renderMetabolicHubs(items);
    renderPanoramaTable(items);
  }

  function renderPanoramaBarsSvg(items) {
    const sorted = [...items].sort((a, b) => b.n_nodes - a.n_nodes || b.n_edges - a.n_edges);
    const rowH = 22, ml = 165, mr = 75, mt = 14, mb = 28;
    const W = 620, H = Math.max(200, mt + mb + sorted.length * rowH);
    const pw = W - ml - mr;
    const maxN = Math.max(10, ...sorted.map(c => c.n_nodes));
    const nSuffix = state.lang === "en" ? "n" : "n";
    const eSuffix = state.lang === "en" ? "e" : "a";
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
        const tip = `<b>${esc(c.name)}</b><br>${esc(riskLabel(rk))}: <b>${cnt}</b> ${plural(cnt, "node_s", "node_p")}<br>Total: ${c.n_nodes} ${plural(c.n_nodes, "node_s", "node_p")}, ${c.n_edges} ${plural(c.n_edges, "edge_s", "edge_p")}`;
        svg += `<rect x="${x.toFixed(1)}" y="${y + 4}" width="${Math.max(2, bw).toFixed(1)}" height="13" fill="${RISK_COLORS[rk]}" style="cursor:pointer;" class="jump-comp tip-target" data-cid="${esc(c.id)}" data-tip="${esc(tip)}"/>`;
        x += bw;
      });
      svg += `<text x="${(x + 6).toFixed(1)}" y="${y + 14}" font-size="10" fill="#475569">${c.n_nodes}${nSuffix} / ${c.n_edges}${eSuffix}</text>`;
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
      document.getElementById("chart-panorama-shift").innerHTML = `<div style="padding:14px;font-size:0.84rem;color:var(--text-soft);">${esc(t("no_tp_in_sel"))}</div>`;
      return;
    }
    const rowH = 22, ml = 165, mr = 72, mt = 14, mb = 32;
    const W = 620, H = Math.max(200, mt + mb + tItems.length * rowH);
    const pw = W - ml - mr;
    const xmin = 2.5, xmax = 8.5;
    const sx = v => ml + ((Math.min(xmax, Math.max(xmin, v)) - xmin) / (xmax - xmin)) * pw;
    let svg = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;">`;
    [3, 4, 5, 6, 7, 8].forEach(tVal => {
      const gx = sx(tVal);
      svg += `<line x1="${gx}" y1="${mt}" x2="${gx}" y2="${H - mb}" stroke="#e2e8f0" stroke-width="1"/>`;
      svg += `<text x="${gx}" y="${H - 12}" text-anchor="middle" font-size="10" fill="#475569">${tVal}</text>`;
    });
    tItems.forEach((c, i) => {
      const y = mt + i * rowH + 11;
      const lbl = c.name.length > 22 ? c.name.slice(0, 20) + "…" : c.name;
      const xg0 = sx(c.g0_plc50), xtp = sx(c.peak_tp_plc50);
      const lcol = c.delta_plc50 > 0.05 ? "#dc2626" : c.delta_plc50 < -0.05 ? "#16a34a" : "#64748b";
      const tip = `<b>${esc(c.name)}</b><br>${esc(t("precursor_g0"))}: ${fmt(c.g0_plc50, 2)} (${esc(riskLabel(c.g0_risk))})<br>${esc(t("th_peak_tp"))}: ${fmt(c.peak_tp_plc50, 2)} (${esc(riskLabel(c.peak_tp_risk))})<br>&Delta;pLC50: <b>${fmtSigned(c.delta_plc50, 2)}</b>`;
      svg += `<text x="${ml - 8}" y="${y + 3}" text-anchor="end" font-size="10.5" font-weight="600" fill="#0f172a" style="cursor:pointer;" class="jump-comp" data-cid="${esc(c.id)}">${esc(lbl)}</text>`;
      svg += `<line x1="${xg0}" y1="${y}" x2="${xtp}" y2="${y}" stroke="${lcol}" stroke-width="3" class="tip-target" data-tip="${esc(tip)}"/>`;
      svg += `<circle cx="${xg0}" cy="${y}" r="4.5" fill="#ffffff" stroke="${RISK_COLORS[c.g0_risk]}" stroke-width="2" class="tip-target" data-tip="${esc(tip)}"/>`;
      svg += `<circle cx="${xtp}" cy="${y}" r="5" fill="${RISK_COLORS[c.peak_tp_risk]}" stroke="#0f172a" stroke-width="1" style="cursor:pointer;" class="jump-comp tip-target" data-cid="${esc(c.id)}" data-tip="${esc(tip)}"/>`;
      svg += `<text x="${W - mr + 6}" y="${y + 3}" font-size="10" font-weight="700" fill="${lcol}">${fmtSigned(c.delta_plc50, 2)}</text>`;
    });
    svg += `</svg>`;
    const host = document.getElementById("chart-panorama-shift");
    host.innerHTML = svg;
    bindSvgTips(host);
    host.querySelectorAll(".jump-comp").forEach(el => el.addEventListener("click", () => openCompoundInExplorer(el.dataset.cid)));
  }

  function renderUncertaintyVsToxSvg(items) {
    const pts = [];
    items.forEach(c => {
      c.nodes.forEach(n => {
        if (typeof n.plc50_pred === "number" && typeof n.uncertainty_std === "number") {
          pts.push({ cid: c.id, compName: c.name, id: n.id, generation: n.generation, plc50: n.plc50_pred, std: n.uncertainty_std, risk: n.risk_level, ad: c.ad_status });
        }
      });
    });
    const host = document.getElementById("chart-uq-vs-tox");
    if (!pts.length) {
      host.innerHTML = `<div style="padding:14px;font-size:0.84rem;color:var(--text-soft);">${esc(t("d3_no_pts"))}</div>`;
      return;
    }
    const W = 620, H = 290, ml = 52, mr = 18, mt = 18, mb = 42;
    const pw = W - ml - mr, ph = H - mt - mb;
    const xMin = Math.floor(Math.min(2.0, ...pts.map(p => p.plc50)));
    const xMax = Math.ceil(Math.max(8.5, ...pts.map(p => p.plc50)));
    const yMax = Math.max(1.4, Math.ceil(Math.max(...pts.map(p => p.std)) * 5) / 5);
    const sx = v => ml + ((v - xMin) / Math.max(1e-6, xMax - xMin)) * pw;
    const sy = v => mt + ph - (Math.max(0, v) / yMax) * ph;
    const meanStd = pts.reduce((a, p) => a + p.std, 0) / pts.length;

    let svg = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;">`;
    for (let xv = xMin; xv <= xMax; xv += 1) {
      const gx = sx(xv);
      svg += `<line x1="${gx.toFixed(1)}" y1="${mt}" x2="${gx.toFixed(1)}" y2="${mt + ph}" stroke="#e2e8f0" stroke-width="1"/>`;
      svg += `<text x="${gx.toFixed(1)}" y="${mt + ph + 15}" text-anchor="middle" font-size="10" fill="#475569">${xv}</text>`;
    }
    for (let i = 0; i <= 4; i++) {
      const yv = (yMax * i) / 4;
      const gy = sy(yv);
      svg += `<line x1="${ml}" y1="${gy.toFixed(1)}" x2="${W - mr}" y2="${gy.toFixed(1)}" stroke="#e2e8f0" stroke-width="1"/>`;
      svg += `<text x="${ml - 8}" y="${(gy + 3).toFixed(1)}" text-anchor="end" font-size="10" fill="#475569">${fmt(yv, 2)}</text>`;
    }
    const yMean = sy(meanStd);
    svg += `<line x1="${ml}" y1="${yMean.toFixed(1)}" x2="${W - mr}" y2="${yMean.toFixed(1)}" stroke="#6366f1" stroke-width="1.4" stroke-dasharray="5,4"/>`;
    svg += `<text x="${W - mr - 4}" y="${(yMean - 5).toFixed(1)}" text-anchor="end" font-size="9.5" font-weight="700" fill="#4f46e5">${esc(t("uq_tox_mean", { v: fmt(meanStd, 2) }))}</text>`;
    svg += `<line x1="${ml}" y1="${mt}" x2="${ml}" y2="${mt + ph}" stroke="#475569" stroke-width="1.3"/>`;
    svg += `<line x1="${ml}" y1="${mt + ph}" x2="${W - mr}" y2="${mt + ph}" stroke="#475569" stroke-width="1.3"/>`;

    pts.forEach(p => {
      const cx = sx(p.plc50), cy = sy(p.std);
      const col = RISK_COLORS[p.risk] || "#64748b";
      const tip = `<b>${esc(p.compName)}</b> · ${esc(p.id)} (G${p.generation})<br>pLC50: <b>${fmt(p.plc50, 2)}</b> | &sigma;: <b>${fmt(p.std, 3)}</b><br>${esc(t("th_risk"))}: ${esc(riskLabel(p.risk))} | AD: ${esc(adLabel(p.ad))}`;
      if (p.generation === 0) {
        svg += `<polygon points="${cx.toFixed(1)},${(cy - 5.2).toFixed(1)} ${(cx + 5.2).toFixed(1)},${cy.toFixed(1)} ${cx.toFixed(1)},${(cy + 5.2).toFixed(1)} ${(cx - 5.2).toFixed(1)},${cy.toFixed(1)}" fill="${col}" stroke="#0f172a" stroke-width="1" style="cursor:pointer;" class="jump-node tip-target" data-cid="${esc(p.cid)}" data-nid="${esc(p.id)}" data-tip="${esc(tip)}"/>`;
      } else {
        svg += `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="3.2" fill="${col}" opacity="0.78" style="cursor:pointer;" class="jump-node tip-target" data-cid="${esc(p.cid)}" data-nid="${esc(p.id)}" data-tip="${esc(tip)}"/>`;
      }
    });
    svg += `<text x="${ml + pw / 2}" y="${H - 6}" text-anchor="middle" font-size="10.5" font-weight="700" fill="#334155">${esc(t("uq_tox_x"))}</text>`;
    svg += `<text x="14" y="${mt + ph / 2}" text-anchor="middle" font-size="10.5" font-weight="700" fill="#334155" transform="rotate(-90 14 ${mt + ph / 2})">${esc(t("uq_tox_y"))}</text>`;
    svg += `</svg>`;
    host.innerHTML = svg;
    bindSvgTips(host);
    host.querySelectorAll(".jump-node").forEach(el => el.addEventListener("click", () => openCompoundInExplorer(el.dataset.cid, el.dataset.nid)));
  }

  function renderPredVsExpEcotoxSvg(items) {
    const valid = items.filter(c => c.ecotox_experimental_pLC50 != null && c.g0_plc50 != null);
    const statsHost = document.getElementById("ecotox-parity-stats");
    const host = document.getElementById("chart-pred-vs-exp");
    if (!valid.length) {
      statsHost.innerHTML = "";
      host.innerHTML = `<div style="padding:14px;font-size:0.84rem;color:var(--text-soft);">${esc(t("exp_par_none"))}</div>`;
      return;
    }
    const n = valid.length;
    const xs = valid.map(c => c.ecotox_experimental_pLC50);
    const ys = valid.map(c => c.g0_plc50);
    const mx = xs.reduce((a, v) => a + v, 0) / n;
    const my = ys.reduce((a, v) => a + v, 0) / n;
    let num = 0, dx2 = 0, dy2 = 0, sqErr = 0, absErr = 0, in95 = 0;
    valid.forEach(c => {
      const x = c.ecotox_experimental_pLC50, y = c.g0_plc50;
      const g0 = c.nodes[0] || {};
      num += (x - mx) * (y - my);
      dx2 += (x - mx) ** 2;
      dy2 += (y - my) ** 2;
      sqErr += (y - x) ** 2;
      absErr += Math.abs(y - x);
      if (g0.ci_low != null && g0.ci_high != null && x >= g0.ci_low && x <= g0.ci_high) in95 += 1;
    });
    const r = dx2 > 0 && dy2 > 0 ? num / Math.sqrt(dx2 * dy2) : null;
    const rmse = Math.sqrt(sqErr / n);
    const mae = absErr / n;
    statsHost.innerHTML = [
      `n = ${n}`,
      `r = ${r != null ? fmt(r, 3) : t("na")}`,
      `RMSE = ${fmt(rmse, 3)}`,
      `MAE = ${fmt(mae, 3)}`,
      `${t("exp_stat_in95")}: ${in95}/${n}`
    ].map(s => `<span class="stat-chip">${esc(s)}</span>`).join("");

    const W = 620, H = 265, ml = 52, mr = 18, mt = 14, mb = 40;
    const pw = W - ml - mr, ph = H - mt - mb;
    const pmin = 2.0, pmax = 9.2;
    const sx = v => ml + ((Math.min(pmax, Math.max(pmin, v)) - pmin) / (pmax - pmin)) * pw;
    const sy = v => mt + ph - ((Math.min(pmax, Math.max(pmin, v)) - pmin) / (pmax - pmin)) * ph;

    let svg = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;">`;
    const band = [
      [sx(2), sy(3)], [sx(8.2), sy(9.2)], [sx(9.2), sy(9.2)],
      [sx(9.2), sy(8.2)], [sx(3), sy(2)], [sx(2), sy(2)]
    ].map(p => p.map(x => x.toFixed(1)).join(",")).join(" ");
    svg += `<polygon points="${band}" fill="#f0fdfa"/>`;
    [2, 3, 4, 5, 6, 7, 8, 9].forEach(tVal => {
      const gx = sx(tVal), gy = sy(tVal);
      svg += `<line x1="${gx.toFixed(1)}" y1="${mt}" x2="${gx.toFixed(1)}" y2="${mt + ph}" stroke="#e2e8f0" stroke-width="1"/>`;
      svg += `<line x1="${ml}" y1="${gy.toFixed(1)}" x2="${W - mr}" y2="${gy.toFixed(1)}" stroke="#e2e8f0" stroke-width="1"/>`;
      svg += `<text x="${gx.toFixed(1)}" y="${mt + ph + 15}" text-anchor="middle" font-size="10" fill="#475569">${tVal}</text>`;
      svg += `<text x="${ml - 8}" y="${(gy + 3).toFixed(1)}" text-anchor="end" font-size="10" fill="#475569">${tVal}</text>`;
    });
    svg += `<line x1="${ml}" y1="${mt}" x2="${ml}" y2="${mt + ph}" stroke="#475569" stroke-width="1.3"/>`;
    svg += `<line x1="${ml}" y1="${mt + ph}" x2="${W - mr}" y2="${mt + ph}" stroke="#475569" stroke-width="1.3"/>`;
    svg += `<line x1="${sx(2).toFixed(1)}" y1="${sy(2).toFixed(1)}" x2="${sx(9.2).toFixed(1)}" y2="${sy(9.2).toFixed(1)}" stroke="#0d9488" stroke-width="1.6" stroke-dasharray="6,4"/>`;

    valid.forEach(c => {
      const cx = sx(c.ecotox_experimental_pLC50), cy = sy(c.g0_plc50);
      const ylo = Math.min(mt + ph, sy(c.g0_plc50 - (c.g0_std || 0)));
      const yhi = Math.max(mt, sy(c.g0_plc50 + (c.g0_std || 0)));
      const col = RISK_COLORS[c.g0_risk] || "#0d9488";
      const err = c.g0_plc50 - c.ecotox_experimental_pLC50;
      const tip = `<b>${esc(c.name)}</b><br>${esc(t("parity_exp_lbl"))}: <b>${fmt(c.ecotox_experimental_pLC50, 2)}</b><br>${esc(t("parity_committee"))}: <b>${fmt(c.g0_plc50, 2)} &plusmn; ${fmt(c.g0_std, 2)}</b><br>&Delta; = ${fmtSigned(err, 2)}`;
      svg += `<line x1="${cx.toFixed(1)}" y1="${yhi.toFixed(1)}" x2="${cx.toFixed(1)}" y2="${ylo.toFixed(1)}" stroke="#94a3b8" stroke-width="1.2"/>`;
      svg += `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="4.8" fill="${col}" stroke="#0f172a" stroke-width="1" style="cursor:pointer;" class="jump-comp tip-target" data-cid="${esc(c.id)}" data-tip="${esc(tip)}"/>`;
    });
    svg += `<text x="${ml + pw / 2}" y="${H - 6}" text-anchor="middle" font-size="10.5" font-weight="700" fill="#334155">${esc(t("exp_par_x"))}</text>`;
    svg += `<text x="14" y="${mt + ph / 2}" text-anchor="middle" font-size="10.5" font-weight="700" fill="#334155" transform="rotate(-90 14 ${mt + ph / 2})">${esc(t("exp_par_y"))}</text>`;
    svg += `</svg>`;
    host.innerHTML = svg;
    bindSvgTips(host);
    host.querySelectorAll(".jump-comp").forEach(el => el.addEventListener("click", () => openCompoundInExplorer(el.dataset.cid)));
  }

  function renderPathwaysSvg(items) {
    const pwOrder = ["envmicro", "photolysis", "oxidation", "hydrolysis"].map(k => [k, pwLabel(k)]);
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
    const W = 620, H = 240, ml = 165, mr = 115, mt = 18, mb = 24;
    const pw = W - ml - mr;
    const slot = (H - mt - mb) / pwOrder.length;
    let svg = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;">`;
    pwOrder.forEach(([k, lbl], i) => {
      const s = stats[k];
      const y = mt + i * slot + 10;
      svg += `<text x="${ml - 10}" y="${y + 17}" text-anchor="end" font-size="11.2" font-weight="700" fill="#0f172a">${esc(lbl)}</text>`;
      let x = ml;
      ["CRITICAL", "HIGH", "MODERATE", "LOW"].forEach(rk => {
        const cnt = s[rk];
        if (!cnt) return;
        const bw = (cnt / maxV) * pw;
        const tip = `<b>${esc(lbl)}</b><br>${esc(riskLabel(rk))}: <b>${cnt}</b> ${plural(cnt, "edge_s", "edge_p")}<br>Total: ${s.tot} (G1: ${s.g1}, G2: ${s.g2})`;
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
    for (let tv = 0; tv <= mwMax; tv += mwStep) {
      const gx = sx(tv);
      svg += `<line x1="${gx}" y1="${mt}" x2="${gx}" y2="${mt + ph}" stroke="#e2e8f0" stroke-width="1"/>`;
      svg += `<text x="${gx}" y="${mt + ph + 15}" text-anchor="middle" font-size="10" fill="#475569">${tv}</text>`;
    }
    [-2, 0, 2, 4, 6, 8].forEach(tv => {
      const gy = sy(tv);
      svg += `<line x1="${ml}" y1="${gy}" x2="${W - mr}" y2="${gy}" stroke="#e2e8f0" stroke-width="1"/>`;
      svg += `<text x="${ml - 8}" y="${gy + 3}" text-anchor="end" font-size="10" fill="#475569">${tv}</text>`;
    });
    svg += `<line x1="${ml}" y1="${mt}" x2="${ml}" y2="${mt + ph}" stroke="#475569" stroke-width="1.3"/>`;
    svg += `<line x1="${ml}" y1="${mt + ph}" x2="${W - mr}" y2="${mt + ph}" stroke="#475569" stroke-width="1.3"/>`;

    items.forEach(c => {
      c.nodes.forEach(n => {
        if (n.mw == null || n.logp == null) return;
        const cx = sx(n.mw), cy = sy(n.logp);
        const col = RISK_COLORS[n.risk_level] || "#64748b";
        const tip = `<b>${esc(c.name)}</b> · ${esc(n.id)} (G${n.generation})<br>${esc(t("kv_mw"))}: ${fmt(n.mw, 1)} Da | LogP: ${fmt(n.logp, 2)}<br>pLC50: ${fmt(n.plc50_pred, 2)} (${esc(riskLabel(n.risk_level))})`;
        if (n.generation === 0) {
          svg += `<polygon points="${cx},${cy - 5.5} ${cx + 5.5},${cy} ${cx},${cy + 5.5} ${cx - 5.5},${cy}" fill="${col}" stroke="#0f172a" stroke-width="1.1" class="tip-target" data-tip="${esc(tip)}"/>`;
        } else {
          svg += `<circle cx="${cx}" cy="${cy}" r="3.2" fill="${col}" opacity="0.82" class="tip-target" data-tip="${esc(tip)}"/>`;
        }
      });
    });
    svg += `<text x="${ml + pw / 2}" y="${H - 4}" text-anchor="middle" font-size="10.5" font-weight="700" fill="#334155">${esc(t("phys_x"))}</text>`;
    svg += `</svg>`;
    const host = document.getElementById("chart-physchem");
    host.innerHTML = svg;
    bindSvgTips(host);
  }

  function renderPanoramaTable(items) {
    let html = `<table><thead><tr><th>${esc(t("th_comp"))}</th><th>CASRN</th><th>${esc(t("th_nodes_edges"))}</th><th>${esc(t("th_active_pw"))}</th><th>${esc(t("th_risk_g0"))}</th><th>pLC50 G0</th><th>${esc(t("th_peak_tp"))}</th><th>&Delta;pLC50</th><th>${esc(t("th_ad"))}</th><th>${esc(t("th_ecotox"))}</th><th>${esc(t("th_action"))}</th></tr></thead><tbody>`;
    items.forEach(c => {
      const pws = c.active_pathways.length
        ? c.active_pathways.map(p => pwShort(p)).join(", ")
        : t("flt_no_tp");
      const g0Key = `${c.id}::N000`;
      const pinned = state.compareKeys.includes(g0Key);
      html += `<tr class="clickable jump-comp" data-cid="${esc(c.id)}">
        <td><b>${esc(c.name)}</b>${!c.has_tps ? ` <span class="tag-notp">${esc(t("tag_notp"))}</span>` : ""}</td>
        <td>${esc(c.casrn || t("na"))}</td>
        <td>${c.n_nodes} / ${c.n_edges}</td>
        <td>${esc(pws)}</td>
        <td>${riskBadge(c.g0_risk)}</td>
        <td>${fmt(c.g0_plc50, 2)}</td>
        <td>${c.has_tps ? `${fmt(c.peak_tp_plc50, 2)} ${riskBadge(c.peak_tp_risk)}` : "—"}</td>
        <td>${c.delta_plc50 != null ? fmtSigned(c.delta_plc50, 2) : "—"}</td>
        <td>${adBadge(c.ad_status)}</td>
        <td>${c.ecotox_experimental_pLC50 != null ? fmt(c.ecotox_experimental_pLC50, 2) : "—"}</td>
        <td><button type="button" class="mini-btn pan-pin-btn ${pinned ? "pinned" : ""}" data-key="${esc(g0Key)}">${esc(pinned ? t("btn_pinned") : t("btn_pin"))}</button>${c.has_tps && c.peak_tp_id ? ` <button type="button" class="mini-btn pan-peak-btn" data-cid="${esc(c.id)}" data-nid="${esc(c.peak_tp_id)}">${esc(t("btn_focus_tp"))}</button>` : ""}</td>
      </tr>`;
    });
    html += `</tbody></table>`;
    const wrap = document.getElementById("panorama-table-wrap");
    wrap.innerHTML = html;
    wrap.querySelectorAll(".jump-comp").forEach(tr => {
      tr.addEventListener("click", e => {
        if (e.target.closest(".pan-pin-btn") || e.target.closest(".pan-peak-btn")) return;
        openCompoundInExplorer(tr.dataset.cid);
      });
    });
    wrap.querySelectorAll(".pan-pin-btn").forEach(btn => {
      btn.addEventListener("click", e => {
        e.stopPropagation();
        toggleCompareKey(btn.dataset.key);
      });
    });
    wrap.querySelectorAll(".pan-peak-btn").forEach(btn => {
      btn.addEventListener("click", e => {
        e.stopPropagation();
        openCompoundInExplorer(btn.dataset.cid, btn.dataset.nid);
      });
    });
  }

  function renderRiskTransitionMatrix(items) {
    const order = ["LOW", "MODERATE", "HIGH", "CRITICAL"];
    const rank = { LOW: 0, MODERATE: 1, HIGH: 2, CRITICAL: 3 };
    const buckets = {};
    order.forEach(r => order.forEach(c => { buckets[`${r}->${c}`] = []; }));
    items.forEach(comp => {
      const fromR = comp.g0_risk || "MODERATE";
      const toR = comp.has_tps && comp.peak_tp_risk ? comp.peak_tp_risk : fromR;
      const key = `${fromR}->${toR}`;
      if (buckets[key]) buckets[key].push(comp);
    });

    const maxCnt = Math.max(1, ...Object.values(buckets).map(a => a.length));
    const hasFocus = Boolean(state.matrixCell && buckets[state.matrixCell]);
    document.getElementById("btn-matrix-clear").style.display = hasFocus ? "inline-block" : "none";

    let html = `<div style="font-size:0.74rem;color:var(--text-soft);margin-bottom:6px;"><b>${esc(t("mat_row_hdr"))}</b> &darr; &nbsp;|&nbsp; <b>${esc(t("mat_col_hdr"))}</b> &rarr;</div>`;
    html += `<table class="matrix-table"><thead><tr><th></th>${order.map(c => `<th>${riskBadge(c)}</th>`).join("")}</tr></thead><tbody>`;
    order.forEach(r => {
      html += `<tr><th class="row-hdr">${riskBadge(r)}</th>`;
      order.forEach(c => {
        const key = `${r}->${c}`;
        const arr = buckets[key];
        const cnt = arr.length;
        const isEsc = rank[c] > rank[r];
        const isSame = rank[c] === rank[r];
        const intensity = cnt ? (0.14 + 0.56 * (cnt / maxCnt)) : 0.04;
        const bg = !cnt
          ? "#f8fafc"
          : (isEsc ? `rgba(220, 38, 38, ${intensity.toFixed(2)})` : (isSame ? `rgba(37, 99, 235, ${(intensity * 0.72).toFixed(2)})` : `rgba(22, 163, 74, ${(intensity * 0.78).toFixed(2)})`));
        const fg = cnt && intensity > 0.45 && isEsc ? "#ffffff" : "#0f172a";
        const subLbl = !cnt ? "—" : (isEsc ? t("mat_cell_esc") : (isSame ? t("mat_cell_same") : t("mat_cell_low")));
        const cls = hasFocus ? (state.matrixCell === key ? "active-cell" : "dim-cell") : "";
        html += `<td class="matrix-cell ${cls}" data-mcell="${esc(key)}" style="background:${bg};color:${fg};">${cnt}<small>${esc(subLbl)}</small></td>`;
      });
      html += `</tr>`;
    });
    html += `</tbody></table>`;
    const host = document.getElementById("chart-risk-matrix");
    host.innerHTML = html;
    host.querySelectorAll(".matrix-cell").forEach(td => {
      td.addEventListener("click", () => {
        const k = td.dataset.mcell;
        state.matrixCell = state.matrixCell === k ? null : k;
        renderRiskTransitionMatrix(items);
      });
    });

    const detail = document.getElementById("matrix-focus-detail");
    if (!hasFocus) {
      detail.innerHTML = "";
      return;
    }
    const [fromR, toR] = state.matrixCell.split("->");
    const list = buckets[state.matrixCell] || [];
    const nNoTp = list.filter(c => !c.has_tps).length;
    if (!list.length) {
      detail.innerHTML = `<div class="matrix-detail-list">${esc(t("mat_cell_empty"))}</div>`;
      return;
    }
    let dh = `<div class="matrix-detail-list"><div style="font-weight:700;margin-bottom:6px;">${esc(t("mat_focus_hdr", { from: riskLabel(fromR), to: riskLabel(toR), n: list.length, notp: nNoTp }))}</div><div style="display:flex;flex-wrap:wrap;gap:6px;">`;
    list.forEach(c => {
      const targetNode = c.has_tps && c.peak_tp_id ? c.peak_tp_id : "N000";
      dh += `<button type="button" class="mini-btn mat-jump-btn" data-cid="${esc(c.id)}" data-nid="${esc(targetNode)}">${esc(c.name)}${c.has_tps ? ` · ${esc(c.peak_tp_id)} (${fmtSigned(c.delta_plc50, 2)})` : ` (${esc(t("tag_notp"))})`}</button>`;
    });
    dh += `</div></div>`;
    detail.innerHTML = dh;
    detail.querySelectorAll(".mat-jump-btn").forEach(btn => {
      btn.addEventListener("click", () => openCompoundInExplorer(btn.dataset.cid, btn.dataset.nid));
    });
  }

  function renderWeightedPotencySvg(items) {
    const tItems = items
      .filter(c => c.has_tps && c.peak_tp_plc50 != null && c.weighted_tp_plc50 != null)
      .sort((a, b) => (b.peak_tp_plc50 - b.weighted_tp_plc50) - (a.peak_tp_plc50 - a.weighted_tp_plc50));
    const host = document.getElementById("chart-weighted-potency");
    if (!tItems.length) {
      host.innerHTML = `<div style="padding:14px;font-size:0.84rem;color:var(--text-soft);">${esc(t("no_tp_in_sel"))}</div>`;
      return;
    }
    const rowH = 22, ml = 158, mr = 58, mt = 30, mb = 28;
    const W = 620, H = Math.max(220, mt + mb + tItems.length * rowH);
    const pw = W - ml - mr;
    const xmin = 2.5, xmax = 8.6;
    const sx = v => ml + ((Math.min(xmax, Math.max(xmin, v)) - xmin) / (xmax - xmin)) * pw;
    let svg = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;">`;
    svg += `<circle cx="${ml + 8}" cy="12" r="4" fill="#ffffff" stroke="#475569" stroke-width="2"/><text x="${ml + 17}" y="16" font-size="10" font-weight="700" fill="#334155">${esc(t("wpot_leg_g0"))}</text>`;
    svg += `<rect x="${ml + 125}" y="8" width="8" height="8" rx="1.5" fill="#2563eb"/><text x="${ml + 138}" y="16" font-size="10" font-weight="700" fill="#1d4ed8">${esc(t("wpot_leg_w"))}</text>`;
    svg += `<circle cx="${ml + 308}" cy="12" r="4.5" fill="#dc2626"/><text x="${ml + 317}" y="16" font-size="10" font-weight="700" fill="#b91c1c">${esc(t("wpot_leg_pk"))}</text>`;
    [3, 4, 5, 6, 7, 8].forEach(tv => {
      const gx = sx(tv);
      svg += `<line x1="${gx.toFixed(1)}" y1="${mt}" x2="${gx.toFixed(1)}" y2="${H - mb}" stroke="#e2e8f0" stroke-width="1"/>`;
      svg += `<text x="${gx.toFixed(1)}" y="${H - 10}" text-anchor="middle" font-size="10" fill="#475569">${tv}</text>`;
    });
    tItems.forEach((c, i) => {
      const y = mt + i * rowH + 11;
      const lbl = c.name.length > 21 ? c.name.slice(0, 19) + "…" : c.name;
      const xg0 = sx(c.g0_plc50), xw = sx(c.weighted_tp_plc50), xpk = sx(c.peak_tp_plc50);
      const tip = `<b>${esc(c.name)}</b><br>${esc(t("precursor_g0"))}: <b>${fmt(c.g0_plc50, 2)}</b><br>${esc(t("wpot_tip_w"))}: <b>${fmt(c.weighted_tp_plc50, 2)}</b><br>${esc(t("wpot_tip_pk"))} (${esc(c.peak_tp_id)}): <b>${fmt(c.peak_tp_plc50, 2)}</b> (P = ${fmt(c.peak_tp_prob, 2)})`;
      svg += `<text x="${ml - 8}" y="${y + 3}" text-anchor="end" font-size="10.2" font-weight="600" fill="#0f172a" style="cursor:pointer;" class="jump-peak" data-cid="${esc(c.id)}" data-nid="${esc(c.peak_tp_id)}">${esc(lbl)}</text>`;
      svg += `<line x1="${Math.min(xg0, xw, xpk).toFixed(1)}" y1="${y}" x2="${Math.max(xg0, xw, xpk).toFixed(1)}" y2="${y}" stroke="#cbd5e1" stroke-width="2.2" class="tip-target" data-tip="${esc(tip)}"/>`;
      svg += `<line x1="${xw.toFixed(1)}" y1="${y}" x2="${xpk.toFixed(1)}" y2="${y}" stroke="#f87171" stroke-width="2.8" class="tip-target" data-tip="${esc(tip)}"/>`;
      svg += `<circle cx="${xg0.toFixed(1)}" cy="${y}" r="4" fill="#ffffff" stroke="#475569" stroke-width="1.8" class="tip-target" data-tip="${esc(tip)}"/>`;
      svg += `<rect x="${(xw - 4).toFixed(1)}" y="${(y - 4).toFixed(1)}" width="8" height="8" rx="1.5" fill="#2563eb" class="tip-target" data-tip="${esc(tip)}"/>`;
      svg += `<circle cx="${xpk.toFixed(1)}" cy="${y}" r="4.8" fill="${RISK_COLORS[c.peak_tp_risk] || "#dc2626"}" stroke="#0f172a" stroke-width="1" style="cursor:pointer;" class="jump-peak tip-target" data-cid="${esc(c.id)}" data-nid="${esc(c.peak_tp_id)}" data-tip="${esc(tip)}"/>`;
      svg += `<text x="${W - mr + 6}" y="${y + 3}" font-size="9.5" font-weight="700" fill="#475569">${fmt(c.weighted_tp_plc50, 1)} / ${fmt(c.peak_tp_plc50, 1)}</text>`;
    });
    svg += `</svg>`;
    host.innerHTML = svg;
    bindSvgTips(host);
    host.querySelectorAll(".jump-peak").forEach(el => {
      el.addEventListener("click", () => openCompoundInExplorer(el.dataset.cid, el.dataset.nid));
    });
  }

  function renderThresholdSimulator(items) {
    const thr = state.simThreshold;
    const useCi = state.simConservativeCi;
    const thrFmt = thr < 1 ? fmt(thr, 2) : fmt(thr, 1);
    document.getElementById("sim-threshold-readout").textContent =
      `LC50 ≤ ${thrFmt} mg/L (${useCi ? t("sim_mode_ci") : t("sim_mode_pt")})`;

    const hidden = [];
    let parentCrit = 0, safeAll = 0, noTpCnt = 0;
    items.forEach(c => {
      if (!c.has_tps) noTpCnt += 1;
      const g0 = c.nodes[0];
      if (!g0) return;
      const valOf = n => (useCi ? n.lc50_ci_low_mg_L : n.lc50_pred);
      const g0Val = valOf(g0);
      if (typeof g0Val !== "number" || !isFinite(g0Val)) return;
      if (g0Val <= thr) {
        parentCrit += 1;
        return;
      }
      const critTps = c.nodes.filter(n => n.generation > 0 && typeof valOf(n) === "number" && isFinite(valOf(n)) && valOf(n) <= thr);
      if (critTps.length) {
        critTps.sort((a, b) => valOf(a) - valOf(b));
        const worst = critTps[0];
        hidden.push({
          comp: c,
          g0Val,
          tpNode: worst,
          tpVal: valOf(worst),
          factor: g0Val / Math.max(valOf(worst), 1e-6),
          nBreach: critTps.length
        });
      } else {
        safeAll += 1;
      }
    });
    hidden.sort((a, b) => a.tpVal - b.tpVal);

    document.getElementById("sim-kpis").innerHTML = [
      { l: t("sim_kpi_hidden"), v: hidden.length, sub: t("sim_kpi_hidden_s", { thr: thrFmt }) },
      { l: t("sim_kpi_parent"), v: parentCrit, sub: t("sim_kpi_parent_s", { thr: thrFmt }) },
      { l: t("sim_kpi_safe"), v: safeAll, sub: t("sim_kpi_safe_s", { thr: thrFmt }) },
      { l: t("sim_kpi_notp"), v: noTpCnt, sub: t("sim_kpi_notp_s") }
    ].map((k, idx) =>
      `<div class="kpi-card" style="${idx === 0 && hidden.length ? "border-left:4px solid var(--crit);background:#fef2f2;" : ""}"><div class="kpi-label">${esc(k.l)}</div><div class="kpi-val">${esc(k.v)}</div><div class="kpi-sub">${esc(k.sub)}</div></div>`
    ).join("");

    const tbl = document.getElementById("sim-hidden-table");
    if (!hidden.length) {
      tbl.innerHTML = `<div style="padding:14px;font-size:0.84rem;color:var(--text-soft);">${esc(t("sim_none_hidden", { thr: thrFmt }))}</div>`;
      return;
    }
    let html = `<table><thead><tr><th>${esc(t("th_comp"))}</th><th>${esc(t("sim_th_g0_lc50"))}</th><th>${esc(t("sim_th_tp_lc50"))}</th><th>${esc(t("sim_th_factor"))}</th><th>${esc(t("sim_th_crit_tp"))}</th><th>${esc(t("kv_prob"))}</th><th>${esc(t("th_risk"))}</th><th>${esc(t("th_action"))}</th></tr></thead><tbody>`;
    hidden.forEach(h => {
      html += `<tr class="clickable sim-jump-row" data-cid="${esc(h.comp.id)}" data-nid="${esc(h.tpNode.id)}">
        <td><b>${esc(h.comp.name)}</b></td>
        <td>${fmt(h.g0Val, 2)}</td>
        <td><b style="color:var(--crit);">${fmt(h.tpVal, 3)}</b></td>
        <td><b>${fmt(h.factor, 1)}&times;</b></td>
        <td>${esc(h.tpNode.id)} (G${h.tpNode.generation} · ${h.nBreach} TP${h.nBreach > 1 ? "s" : ""})</td>
        <td>${fmt(h.tpNode.pathway_prob, 2)}</td>
        <td>${riskBadge(h.tpNode.risk_level)}</td>
        <td><button type="button" class="mini-btn sim-focus-btn" data-cid="${esc(h.comp.id)}" data-nid="${esc(h.tpNode.id)}">${esc(t("btn_focus_tp"))}</button></td>
      </tr>`;
    });
    html += `</tbody></table>`;
    tbl.innerHTML = html;
    tbl.querySelectorAll(".sim-jump-row, .sim-focus-btn").forEach(el => {
      el.addEventListener("click", e => {
        e.stopPropagation();
        openCompoundInExplorer(el.dataset.cid, el.dataset.nid);
      });
    });
  }

  function renderBioactivationSvg(items) {
    const pts = [];
    items.forEach(c => {
      const nmap = Object.fromEntries(c.nodes.map(n => [n.id, n]));
      c.edges.forEach((e, idx) => {
        if (state.bioPathway !== "ALL" && e.pathway_type !== state.bioPathway) return;
        const u = nmap[e.source], v = nmap[e.target];
        if (!u || !v) return;
        if (u.plc50_pred == null || v.plc50_pred == null || u.logp == null || v.logp == null || u.tpsa == null || v.tpsa == null) return;
        pts.push({
          cid: c.id,
          compName: c.name,
          edgeIdx: idx,
          source: e.source,
          target: e.target,
          ruleName: e.rule_name,
          pathway: e.pathway_type,
          dLogp: v.logp - u.logp,
          dTpsa: v.tpsa - u.tpsa,
          dPlc50: v.plc50_pred - u.plc50_pred,
          prob: e.step_prob_mean
        });
      });
    });
    const statsHost = document.getElementById("bio-stats");
    const host = document.getElementById("chart-bioactivation");
    if (!pts.length) {
      statsHost.innerHTML = "";
      host.innerHTML = `<div style="padding:14px;font-size:0.84rem;color:var(--text-soft);">${esc(t("bio_none"))}</div>`;
      return;
    }
    const isLogp = state.bioAxis === "logp";
    const xVals = pts.map(p => (isLogp ? p.dLogp : p.dTpsa));
    const yVals = pts.map(p => p.dPlc50);
    const n = pts.length;
    const posCnt = pts.filter(p => p.dPlc50 > 0).length;
    const mx = xVals.reduce((a, v) => a + v, 0) / n;
    const my = yVals.reduce((a, v) => a + v, 0) / n;
    let num = 0, dx2 = 0, dy2 = 0;
    for (let i = 0; i < n; i++) {
      num += (xVals[i] - mx) * (yVals[i] - my);
      dx2 += (xVals[i] - mx) ** 2;
      dy2 += (yVals[i] - my) ** 2;
    }
    const r = dx2 > 0 && dy2 > 0 ? num / Math.sqrt(dx2 * dy2) : null;
    statsHost.innerHTML = [
      t("bio_stat_edges", { n }),
      t("bio_stat_pos", { n: posCnt, pct: fmt((100 * posCnt) / n, 1) }),
      `Pearson r = ${r != null ? fmt(r, 3) : t("na")}`
    ].map(s => `<span class="stat-chip">${esc(s)}</span>`).join("");

    const W = 620, H = 290, ml = 52, mr = 18, mt = 18, mb = 42;
    const pw = W - ml - mr, ph = H - mt - mb;
    const xAbs = Math.max(isLogp ? 3.5 : 80, ...xVals.map(v => Math.abs(v))) * 1.08;
    const yAbs = Math.max(2.0, ...yVals.map(v => Math.abs(v))) * 1.08;
    const sx = v => ml + ((v + xAbs) / (2 * xAbs)) * pw;
    const sy = v => mt + ph - ((v + yAbs) / (2 * yAbs)) * ph;
    const x0 = sx(0), y0 = sy(0);

    let svg = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;">`;
    svg += `<rect x="${x0.toFixed(1)}" y="${mt}" width="${(W - mr - x0).toFixed(1)}" height="${(y0 - mt).toFixed(1)}" fill="rgba(239, 68, 68, 0.055)"/>`;
    svg += `<rect x="${ml}" y="${mt}" width="${(x0 - ml).toFixed(1)}" height="${(y0 - mt).toFixed(1)}" fill="rgba(249, 115, 22, 0.045)"/>`;
    svg += `<rect x="${ml}" y="${y0.toFixed(1)}" width="${pw.toFixed(1)}" height="${(mt + ph - y0).toFixed(1)}" fill="rgba(34, 197, 94, 0.04)"/>`;
    [-1, -0.5, 0, 0.5, 1].forEach(f => {
      const gx = sx(f * xAbs), gy = sy(f * yAbs);
      svg += `<line x1="${gx.toFixed(1)}" y1="${mt}" x2="${gx.toFixed(1)}" y2="${mt + ph}" stroke="${f === 0 ? "#475569" : "#e2e8f0"}" stroke-width="${f === 0 ? 1.4 : 1}" ${f === 0 ? 'stroke-dasharray="4,3"' : ""}/>`;
      svg += `<line x1="${ml}" y1="${gy.toFixed(1)}" x2="${W - mr}" y2="${gy.toFixed(1)}" stroke="${f === 0 ? "#475569" : "#e2e8f0"}" stroke-width="${f === 0 ? 1.4 : 1}" ${f === 0 ? 'stroke-dasharray="4,3"' : ""}/>`;
      svg += `<text x="${gx.toFixed(1)}" y="${mt + ph + 15}" text-anchor="middle" font-size="9.5" fill="#475569">${fmt(f * xAbs, isLogp ? 1 : 0)}</text>`;
      svg += `<text x="${ml - 8}" y="${(gy + 3).toFixed(1)}" text-anchor="end" font-size="9.5" fill="#475569">${fmt(f * yAbs, 1)}</text>`;
    });
    svg += `<text x="${W - mr - 6}" y="${mt + 13}" text-anchor="end" font-size="9.5" font-weight="700" fill="#b91c1c">${esc(isLogp ? t("bio_q_lip") : t("bio_q_pol"))}</text>`;
    svg += `<text x="${ml + 6}" y="${mt + 13}" text-anchor="start" font-size="9.5" font-weight="700" fill="#c2410c">${esc(isLogp ? t("bio_q_pol") : t("bio_q_lip"))}</text>`;
    svg += `<text x="${W - mr - 6}" y="${mt + ph - 6}" text-anchor="end" font-size="9.5" font-weight="700" fill="#15803d">${esc(t("bio_q_det"))}</text>`;

    pts.forEach(p => {
      const xv = isLogp ? p.dLogp : p.dTpsa;
      const cx = sx(xv), cy = sy(p.dPlc50);
      const col = PATHWAY_COLORS[p.pathway] || "#475569";
      const tip = `<b>${esc(p.compName)}</b> (${esc(p.source)} &rarr; ${esc(p.target)})<br>${esc(pwLabel(p.pathway))} · ${esc(p.ruleName)}<br>&Delta;pLC50: <b>${fmtSigned(p.dPlc50, 2)}</b> | &Delta;LogP: ${fmtSigned(p.dLogp, 2)} | &Delta;TPSA: ${fmtSigned(p.dTpsa, 1)} Å²`;
      svg += `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${p.dPlc50 > 0 ? 3.8 : 2.9}" fill="${col}" opacity="${p.dPlc50 > 0 ? 0.85 : 0.45}" stroke="${p.dPlc50 > 0.5 ? "#0f172a" : "none"}" stroke-width="0.7" style="cursor:pointer;" class="bio-jump-edge tip-target" data-cid="${esc(p.cid)}" data-nid="${esc(p.target)}" data-eidx="${p.edgeIdx}" data-tip="${esc(tip)}"/>`;
    });
    svg += `<text x="${ml + pw / 2}" y="${H - 6}" text-anchor="middle" font-size="10.5" font-weight="700" fill="#334155">${esc(isLogp ? t("bio_x_logp") : t("bio_x_tpsa"))}</text>`;
    svg += `<text x="14" y="${mt + ph / 2}" text-anchor="middle" font-size="10.5" font-weight="700" fill="#334155" transform="rotate(-90 14 ${mt + ph / 2})">${esc(t("bio_y_plc50"))}</text>`;
    svg += `</svg>`;
    host.innerHTML = svg;
    bindSvgTips(host);
    host.querySelectorAll(".bio-jump-edge").forEach(el => {
      el.addEventListener("click", () => openCompoundInExplorer(el.dataset.cid, el.dataset.nid, Number(el.dataset.eidx)));
    });
  }

  function renderRulesRanking(items) {
    const groups = {};
    items.forEach(c => {
      const nmap = Object.fromEntries(c.nodes.map(n => [n.id, n]));
      c.edges.forEach((e, idx) => {
        const u = nmap[e.source], v = nmap[e.target];
        if (!u || !v || u.plc50_pred == null || v.plc50_pred == null) return;
        const delta = v.plc50_pred - u.plc50_pred;
        const key = state.rankMode === "rules" ? e.rule_name : e.pathway_type;
        if (!groups[key]) {
          groups[key] = {
            key,
            label: state.rankMode === "rules" ? e.rule_name : pwLabel(e.pathway_type),
            pathway: e.pathway_type,
            total: 0,
            pos: 0,
            sumDelta: 0,
            maxDelta: -Infinity,
            topCase: null
          };
        }
        const g = groups[key];
        g.total += 1;
        g.sumDelta += delta;
        if (delta > 0) g.pos += 1;
        if (delta > g.maxDelta) {
          g.maxDelta = delta;
          g.topCase = { cid: c.id, compName: c.name, target: e.target, edgeIdx: idx, delta };
        }
      });
    });

    const rows = Object.values(groups).sort((a, b) => b.pos - a.pos || b.maxDelta - a.maxDelta).slice(0, 20);
    const host = document.getElementById("rules-ranking-table");
    if (!rows.length) {
      host.innerHTML = `<div style="padding:14px;font-size:0.84rem;color:var(--text-soft);">${esc(t("bio_none"))}</div>`;
      return;
    }
    let html = `<table><thead><tr><th>${esc(state.rankMode === "rules" ? t("th_rule") : t("th_pathway"))}</th><th>${esc(t("th_bio_count"))}</th><th>${esc(t("th_bio_rate"))}</th><th>${esc(t("th_mean_delta"))}</th><th>${esc(t("th_max_delta"))}</th><th>${esc(t("th_top_case"))}</th></tr></thead><tbody>`;
    rows.forEach(r => {
      const rate = (100 * r.pos) / r.total;
      const meanD = r.sumDelta / r.total;
      const tc = r.topCase;
      html += `<tr class="clickable rank-jump-row" data-cid="${esc(tc.cid)}" data-nid="${esc(tc.target)}" data-eidx="${tc.edgeIdx}">
        <td><span class="leg-dot" style="background:${PATHWAY_COLORS[r.pathway] || "#475569"};"></span><b>${esc(r.label)}</b></td>
        <td><b>${r.pos}</b> / ${r.total}</td>
        <td>${fmt(rate, 1)}%</td>
        <td>${fmtSigned(meanD, 2)}</td>
        <td style="color:${r.maxDelta > 0 ? "var(--crit)" : "var(--low)"};font-weight:700;">${fmtSigned(r.maxDelta, 2)}</td>
        <td>${esc(tc.compName)} (${esc(tc.target)})</td>
      </tr>`;
    });
    html += `</tbody></table>`;
    host.innerHTML = html;
    host.querySelectorAll(".rank-jump-row").forEach(tr => {
      tr.addEventListener("click", () => openCompoundInExplorer(tr.dataset.cid, tr.dataset.nid, Number(tr.dataset.eidx)));
    });
  }

  document.getElementById("btn-matrix-clear").addEventListener("click", () => {
    state.matrixCell = null;
    renderRiskTransitionMatrix(getPanoramaItems());
  });
  document.getElementById("sim-threshold-slider").addEventListener("input", e => {
    state.simThreshold = Math.pow(10, Number(e.target.value));
    document.getElementById("sim-preset-btns").querySelectorAll("button[data-val]").forEach(b => {
      b.classList.toggle("active", Math.abs(Number(b.dataset.val) - state.simThreshold) / Math.max(state.simThreshold, 0.01) < 0.06);
    });
    renderThresholdSimulator(getPanoramaItems());
  });
  document.getElementById("sim-preset-btns").querySelectorAll("button[data-val]").forEach(btn => {
    btn.addEventListener("click", () => {
      const v = Number(btn.dataset.val);
      state.simThreshold = v;
      document.getElementById("sim-threshold-slider").value = Math.log10(v).toFixed(2);
      document.getElementById("sim-preset-btns").querySelectorAll("button[data-val]").forEach(b => b.classList.toggle("active", b === btn));
      renderThresholdSimulator(getPanoramaItems());
    });
  });
  document.getElementById("sim-conservative-ci").addEventListener("change", e => {
    state.simConservativeCi = Boolean(e.target.checked);
    renderThresholdSimulator(getPanoramaItems());
  });
  document.getElementById("bio-axis-logp").addEventListener("click", () => {
    state.bioAxis = "logp";
    document.getElementById("bio-axis-logp").classList.add("active");
    document.getElementById("bio-axis-tpsa").classList.remove("active");
    renderBioactivationSvg(getPanoramaItems());
  });
  document.getElementById("bio-axis-tpsa").addEventListener("click", () => {
    state.bioAxis = "tpsa";
    document.getElementById("bio-axis-tpsa").classList.add("active");
    document.getElementById("bio-axis-logp").classList.remove("active");
    renderBioactivationSvg(getPanoramaItems());
  });
  document.getElementById("bio-pw-filter").querySelectorAll("button[data-pw]").forEach(btn => {
    btn.addEventListener("click", () => {
      state.bioPathway = btn.dataset.pw;
      document.getElementById("bio-pw-filter").querySelectorAll("button[data-pw]").forEach(b => b.classList.toggle("active", b === btn));
      renderBioactivationSvg(getPanoramaItems());
    });
  });
  document.getElementById("rank-mode-rules").addEventListener("click", () => {
    state.rankMode = "rules";
    document.getElementById("rank-mode-rules").classList.add("active");
    document.getElementById("rank-mode-pathways").classList.remove("active");
    renderRulesRanking(getPanoramaItems());
  });
  document.getElementById("rank-mode-pathways").addEventListener("click", () => {
    state.rankMode = "pathways";
    document.getElementById("rank-mode-pathways").classList.add("active");
    document.getElementById("rank-mode-rules").classList.remove("active");
    renderRulesRanking(getPanoramaItems());
  });

  document.getElementById("panorama-filter-btns").querySelectorAll("button[data-filter]").forEach(btn => {
    btn.addEventListener("click", () => {
      state.panoramaFilter = btn.dataset.filter;
      document.getElementById("panorama-filter-btns").querySelectorAll("button[data-filter]").forEach(b => b.classList.toggle("active", b === btn));
      renderPanorama();
    });
  });
  document.getElementById("btn-csv-panorama").addEventListener("click", () => {
    exportCompoundsCsv(getPanoramaItems(), `panorama_${state.panoramaFilter.toLowerCase()}`);
  });

  function renderGenerationalDynamics(items) {
    const isPlc = state.genMetric === "plc50";
    const series = [];
    const byGen = { 0: [], 1: [], 2: [] };
    const latePeaks = [];

    items.forEach(c => {
      const g0 = c.nodes.find(n => n.generation === 0);
      const g1s = c.nodes.filter(n => n.generation === 1);
      const g2s = c.nodes.filter(n => n.generation === 2);
      c.nodes.forEach(n => {
        const v = isPlc ? n.plc50_pred : n.uncertainty_std;
        if (typeof v === "number" && isFinite(v) && byGen[n.generation]) byGen[n.generation].push(v);
      });
      if (!g0 || !g1s.length || !g2s.length) return;
      const v0 = isPlc ? g0.plc50_pred : g0.uncertainty_std;
      const g1Vals = g1s.map(n => (isPlc ? n.plc50_pred : n.uncertainty_std)).filter(v => typeof v === "number" && isFinite(v));
      const g2Vals = g2s.map(n => (isPlc ? n.plc50_pred : n.uncertainty_std)).filter(v => typeof v === "number" && isFinite(v));
      if (v0 == null || !g1Vals.length || !g2Vals.length) return;
      const v1 = isPlc ? Math.max(...g1Vals) : g1Vals.reduce((a, b) => a + b, 0) / g1Vals.length;
      const v2 = isPlc ? Math.max(...g2Vals) : g2Vals.reduce((a, b) => a + b, 0) / g2Vals.length;

      const p0 = g0.plc50_pred;
      const p1Nodes = g1s.filter(n => typeof n.plc50_pred === "number");
      const p2Nodes = g2s.filter(n => typeof n.plc50_pred === "number");
      let isLateStrict = false;
      let peakG2Node = null;
      if (p0 != null && p1Nodes.length && p2Nodes.length) {
        const m1 = Math.max(...p1Nodes.map(n => n.plc50_pred));
        peakG2Node = p2Nodes.reduce((a, b) => (b.plc50_pred > a.plc50_pred ? b : a));
        if (peakG2Node.plc50_pred > m1 && m1 > p0) {
          isLateStrict = true;
          latePeaks.push({ comp: c, g0: p0, g1: m1, g2: peakG2Node.plc50_pred, g2Node: peakG2Node });
        }
      }
      series.push({ comp: c, v0, v1, v2, isLateStrict, peakG2Node });
    });

    const host = document.getElementById("chart-gen-dynamics");
    if (!series.length && !byGen[0].length) {
      host.innerHTML = `<div style="padding:14px;font-size:0.84rem;color:var(--text-soft);">${esc(t("no_tp_in_sel"))}</div>`;
      document.getElementById("late-peak-list").innerHTML = "";
      return;
    }

    const W = 600, H = 265, ml = 52, mr = 24, mt = 20, mb = 36;
    const pw = W - ml - mr, ph = H - mt - mb;
    const yMin = isPlc ? 2.5 : 0.3;
    const yMax = isPlc ? 8.6 : 1.75;
    const gx = g => ml + (g / 2) * pw;
    const sy = v => mt + ph - ((Math.min(yMax, Math.max(yMin, v)) - yMin) / (yMax - yMin)) * ph;

    let svg = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;">`;
    const yTicks = isPlc ? [3, 4, 5, 6, 7, 8] : [0.4, 0.8, 1.2, 1.6];
    yTicks.forEach(yv => {
      const y = sy(yv);
      svg += `<line x1="${ml}" y1="${y.toFixed(1)}" x2="${W - mr}" y2="${y.toFixed(1)}" stroke="#e2e8f0" stroke-width="1"/>`;
      svg += `<text x="${ml - 8}" y="${(y + 3).toFixed(1)}" text-anchor="end" font-size="10" fill="#475569">${fmt(yv, isPlc ? 0 : 1)}</text>`;
    });
    [0, 1, 2].forEach(g => {
      const x = gx(g);
      svg += `<line x1="${x.toFixed(1)}" y1="${mt}" x2="${x.toFixed(1)}" y2="${mt + ph}" stroke="#cbd5e1" stroke-width="1" stroke-dasharray="3,3"/>`;
      svg += `<text x="${x.toFixed(1)}" y="${mt + ph + 18}" text-anchor="middle" font-size="11" font-weight="700" fill="#0f172a">G${g}</text>`;
    });

    series.forEach(s => {
      const col = s.isLateStrict ? "#ea580c" : "#94a3b8";
      const op = s.isLateStrict ? 0.88 : 0.24;
      const sw = s.isLateStrict ? 2.1 : 1.1;
      const tip = `<b>${esc(s.comp.name)}</b>${s.isLateStrict ? " ★ G2 &gt; G1 &gt; G0" : ""}<br>G0: <b>${fmt(s.v0, 2)}</b> &rarr; G1: <b>${fmt(s.v1, 2)}</b> &rarr; G2: <b>${fmt(s.v2, 2)}</b>`;
      const targetNid = s.peakG2Node ? s.peakG2Node.id : "N000";
      svg += `<polyline points="${gx(0).toFixed(1)},${sy(s.v0).toFixed(1)} ${gx(1).toFixed(1)},${sy(s.v1).toFixed(1)} ${gx(2).toFixed(1)},${sy(s.v2).toFixed(1)}" fill="none" stroke="${col}" stroke-width="${sw}" opacity="${op}" style="cursor:pointer;" class="gen-jump tip-target" data-cid="${esc(s.comp.id)}" data-nid="${esc(targetNid)}" data-tip="${esc(tip)}"/>`;
      if (s.isLateStrict) {
        svg += `<circle cx="${gx(2).toFixed(1)}" cy="${sy(s.v2).toFixed(1)}" r="4.2" fill="#dc2626" stroke="#ffffff" stroke-width="1" style="cursor:pointer;" class="gen-jump tip-target" data-cid="${esc(s.comp.id)}" data-nid="${esc(targetNid)}" data-tip="${esc(tip)}"/>`;
      }
    });

    const statsGen = [0, 1, 2].map(g => {
      const arr = byGen[g];
      if (!arr.length) return null;
      const mean = arr.reduce((a, b) => a + b, 0) / arr.length;
      const sd = Math.sqrt(arr.reduce((a, b) => a + (b - mean) ** 2, 0) / arr.length);
      return { g, mean, sd, n: arr.length };
    }).filter(Boolean);

    if (statsGen.length >= 2) {
      const meanPts = statsGen.map(st => `${gx(st.g).toFixed(1)},${sy(st.mean).toFixed(1)}`).join(" ");
      svg += `<polyline points="${meanPts}" fill="none" stroke="#1d4ed8" stroke-width="3.2"/>`;
      statsGen.forEach(st => {
        const x = gx(st.g), ym = sy(st.mean), ylo = sy(st.mean - st.sd), yhi = sy(st.mean + st.sd);
        const tip = `<b>G${st.g} (${esc(t("gen_mean_lbl"))})</b><br>n = ${st.n} · ${fmt(st.mean, 3)} &plusmn; ${fmt(st.sd, 3)}`;
        svg += `<line x1="${x.toFixed(1)}" y1="${yhi.toFixed(1)}" x2="${x.toFixed(1)}" y2="${ylo.toFixed(1)}" stroke="#1d4ed8" stroke-width="2"/>`;
        svg += `<circle cx="${x.toFixed(1)}" cy="${ym.toFixed(1)}" r="5.5" fill="#1d4ed8" stroke="#ffffff" stroke-width="1.5" class="tip-target" data-tip="${esc(tip)}"/>`;
        svg += `<text x="${(x + (st.g === 2 ? -8 : 8)).toFixed(1)}" y="${(ym - 8).toFixed(1)}" text-anchor="${st.g === 2 ? "end" : "start"}" font-size="10" font-weight="800" fill="#1e3a8a">${fmt(st.mean, 2)}</text>`;
      });
    }
    svg += `<text x="14" y="${mt + ph / 2}" text-anchor="middle" font-size="10.2" font-weight="700" fill="#334155" transform="rotate(-90 14 ${mt + ph / 2})">${esc(isPlc ? t("gen_axis_y_plc") : t("gen_axis_y_std"))}</text>`;
    svg += `</svg>`;
    host.innerHTML = svg;
    bindSvgTips(host);
    host.querySelectorAll(".gen-jump").forEach(el => {
      el.addEventListener("click", () => openCompoundInExplorer(el.dataset.cid, el.dataset.nid));
    });

    latePeaks.sort((a, b) => (b.g2 - b.g0) - (a.g2 - a.g0));
    const lpHost = document.getElementById("late-peak-list");
    if (!latePeaks.length) {
      lpHost.innerHTML = `<div class="late-peak-strip">${esc(t("gen_late_none"))}</div>`;
      return;
    }
    let lph = `<div class="late-peak-strip"><div style="font-weight:700;color:#9a3412;margin-bottom:6px;">${esc(t("gen_late_hdr", { n: latePeaks.length }))}</div><div style="display:flex;flex-wrap:wrap;gap:6px;">`;
    latePeaks.forEach(lp => {
      lph += `<button type="button" class="mini-btn lp-jump-btn" data-cid="${esc(lp.comp.id)}" data-nid="${esc(lp.g2Node.id)}">${esc(lp.comp.name)} (${fmt(lp.g0, 1)} &rarr; ${fmt(lp.g1, 1)} &rarr; <b>${fmt(lp.g2, 1)}</b>)</button>`;
    });
    lph += `</div></div>`;
    lpHost.innerHTML = lph;
    lpHost.querySelectorAll(".lp-jump-btn").forEach(btn => {
      btn.addEventListener("click", () => openCompoundInExplorer(btn.dataset.cid, btn.dataset.nid));
    });
  }

  function renderPriorityQuadrant(items) {
    const pCut = 0.25, tCut = 5.0;
    const tps = [];
    items.forEach(c => {
      c.nodes.forEach(n => {
        if (n.generation === 0) return;
        if (typeof n.pathway_prob !== "number" || typeof n.plc50_pred !== "number") return;
        const q = n.pathway_prob >= pCut
          ? (n.plc50_pred >= tCut ? "Q1" : "Q3")
          : (n.plc50_pred >= tCut ? "Q2" : "Q4");
        tps.push({ cid: c.id, compName: c.name, id: n.id, generation: n.generation, prob: n.pathway_prob, plc50: n.plc50_pred, std: n.uncertainty_std || 0.5, risk: n.risk_level, q });
      });
    });

    const counts = { Q1: 0, Q2: 0, Q3: 0, Q4: 0 };
    tps.forEach(p => { counts[p.q] += 1; });

    const qDefs = [
      { id: "Q1", t: t("quad_q1_t"), s: t("quad_q1_s"), col: "#dc2626" },
      { id: "Q2", t: t("quad_q2_t"), s: t("quad_q2_s"), col: "#ea580c" },
      { id: "Q3", t: t("quad_q3_t"), s: t("quad_q3_s"), col: "#2563eb" },
      { id: "Q4", t: t("quad_q4_t"), s: t("quad_q4_s"), col: "#64748b" }
    ];
    const gridEl = document.getElementById("quad-filter-grid");
    gridEl.innerHTML = qDefs.map(qd =>
      `<button type="button" class="quad-btn ${state.quadFilter === qd.id ? "active" : ""}" data-q="${qd.id}" style="border-top:3px solid ${qd.col};"><strong>${esc(qd.t)} (${counts[qd.id]})</strong><span>${esc(qd.s)}</span></button>`
    ).join("");
    gridEl.querySelectorAll(".quad-btn").forEach(btn => {
      btn.addEventListener("click", () => {
        state.quadFilter = state.quadFilter === btn.dataset.q ? "ALL" : btn.dataset.q;
        renderPriorityQuadrant(items);
      });
    });
    document.getElementById("btn-quad-all").classList.toggle("active", state.quadFilter === "ALL");

    const host = document.getElementById("chart-priority-quadrant");
    if (!tps.length) {
      host.innerHTML = `<div style="padding:14px;font-size:0.84rem;color:var(--text-soft);">${esc(t("no_tp_in_sel"))}</div>`;
      document.getElementById("quad-top-list").innerHTML = "";
      return;
    }

    const W = 600, H = 265, ml = 52, mr = 18, mt = 16, mb = 40;
    const pw = W - ml - mr, ph = H - mt - mb;
    const yMin = 2.0, yMax = 8.8;
    const sx = v => ml + Math.min(1, Math.max(0, v)) * pw;
    const sy = v => mt + ph - ((Math.min(yMax, Math.max(yMin, v)) - yMin) / (yMax - yMin)) * ph;
    const xc = sx(pCut), yc = sy(tCut);

    let svg = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;">`;
    svg += `<rect x="${xc.toFixed(1)}" y="${mt}" width="${(W - mr - xc).toFixed(1)}" height="${(yc - mt).toFixed(1)}" fill="rgba(220, 38, 38, 0.06)"/>`;
    svg += `<rect x="${ml}" y="${mt}" width="${(xc - ml).toFixed(1)}" height="${(yc - mt).toFixed(1)}" fill="rgba(234, 88, 12, 0.05)"/>`;
    [0, 0.25, 0.5, 0.75, 1.0].forEach(xv => {
      const gx = sx(xv);
      svg += `<line x1="${gx.toFixed(1)}" y1="${mt}" x2="${gx.toFixed(1)}" y2="${mt + ph}" stroke="${xv === pCut ? "#dc2626" : "#e2e8f0"}" stroke-width="${xv === pCut ? 1.5 : 1}" ${xv === pCut ? 'stroke-dasharray="5,3"' : ""}/>`;
      svg += `<text x="${gx.toFixed(1)}" y="${mt + ph + 15}" text-anchor="middle" font-size="9.5" fill="#475569">${fmt(xv, 2)}</text>`;
    });
    [2, 3, 4, 5, 6, 7, 8].forEach(yv => {
      const gy = sy(yv);
      svg += `<line x1="${ml}" y1="${gy.toFixed(1)}" x2="${W - mr}" y2="${gy.toFixed(1)}" stroke="${yv === tCut ? "#dc2626" : "#e2e8f0"}" stroke-width="${yv === tCut ? 1.5 : 1}" ${yv === tCut ? 'stroke-dasharray="5,3"' : ""}/>`;
      svg += `<text x="${ml - 8}" y="${(gy + 3).toFixed(1)}" text-anchor="end" font-size="9.5" fill="#475569">${yv}</text>`;
    });

    tps.forEach(p => {
      const inFocus = state.quadFilter === "ALL" || p.q === state.quadFilter;
      const cx = sx(p.prob), cy = sy(p.plc50);
      const r = Math.max(2.6, Math.min(7.5, 2.2 + p.std * 3.1));
      const col = RISK_COLORS[p.risk] || "#64748b";
      const tip = `<b>${esc(p.compName)}</b> · ${esc(p.id)} (G${p.generation} · ${p.q})<br>P = <b>${fmt(p.prob, 3)}</b> | pLC50 = <b>${fmt(p.plc50, 2)} &plusmn; ${fmt(p.std, 2)}</b><br>${esc(t("th_risk"))}: ${esc(riskLabel(p.risk))}`;
      svg += `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${r.toFixed(1)}" fill="${col}" opacity="${inFocus ? 0.78 : 0.1}" stroke="${inFocus && p.q === "Q1" ? "#0f172a" : "none"}" stroke-width="0.7" style="cursor:pointer;" class="quad-jump tip-target" data-cid="${esc(p.cid)}" data-nid="${esc(p.id)}" data-tip="${esc(tip)}"/>`;
    });
    svg += `<text x="${ml + pw / 2}" y="${H - 6}" text-anchor="middle" font-size="10.2" font-weight="700" fill="#334155">${esc(t("quad_x"))}</text>`;
    svg += `<text x="14" y="${mt + ph / 2}" text-anchor="middle" font-size="10.2" font-weight="700" fill="#334155" transform="rotate(-90 14 ${mt + ph / 2})">${esc(t("quad_y"))}</text>`;
    svg += `</svg>`;
    host.innerHTML = svg;
    bindSvgTips(host);
    host.querySelectorAll(".quad-jump").forEach(el => {
      el.addEventListener("click", () => openCompoundInExplorer(el.dataset.cid, el.dataset.nid));
    });

    const activeQ = state.quadFilter === "ALL" ? "Q1" : state.quadFilter;
    const qInfo = qDefs.find(d => d.id === activeQ) || qDefs[0];
    const topPts = tps.filter(p => p.q === activeQ).sort((a, b) => (b.prob * b.plc50) - (a.prob * a.plc50)).slice(0, 8);
    const listHost = document.getElementById("quad-top-list");
    let qh = `<div class="matrix-detail-list"><div style="font-size:0.75rem;color:var(--text-soft);margin-bottom:5px;">${esc(t("quad_size_note"))}</div><div style="font-weight:700;margin-bottom:6px;">${esc(t("quad_list_hdr", { q: qInfo.t, n: counts[activeQ] }))}</div><div style="display:flex;flex-wrap:wrap;gap:6px;">`;
    topPts.forEach(p => {
      qh += `<button type="button" class="mini-btn quad-chip-btn" data-cid="${esc(p.cid)}" data-nid="${esc(p.id)}">${esc(p.compName)} · ${esc(p.id)} (P=${fmt(p.prob, 2)}, pLC50 ${fmt(p.plc50, 1)})</button>`;
    });
    qh += `</div></div>`;
    listHost.innerHTML = qh;
    listHost.querySelectorAll(".quad-chip-btn").forEach(btn => {
      btn.addEventListener("click", () => openCompoundInExplorer(btn.dataset.cid, btn.dataset.nid));
    });
  }

  function renderMetabolicHubs(items) {
    const allHubs = [];
    items.forEach(c => {
      const inMap = {};
      c.edges.forEach(e => {
        if (!inMap[e.target]) inMap[e.target] = [];
        inMap[e.target].push(e);
      });
      const nmap = Object.fromEntries(c.nodes.map(n => [n.id, n]));
      Object.entries(inMap).forEach(([nid, elist]) => {
        if (elist.length < 2) return;
        const n = nmap[nid];
        if (!n) return;
        const pws = Array.from(new Set(elist.map(e => e.pathway_type))).sort();
        allHubs.push({
          cid: c.id,
          compName: c.name,
          nid,
          label: n.label,
          generation: n.generation,
          inDeg: elist.length,
          pws,
          nPws: pws.length,
          plc50: n.plc50_pred,
          std: n.uncertainty_std,
          prob: n.pathway_prob,
          risk: n.risk_level
        });
      });
    });

    allHubs.sort((a, b) => b.nPws - a.nPws || b.inDeg - a.inDeg || (b.plc50 || 0) - (a.plc50 || 0));
    const multiHubs = allHubs.filter(h => h.nPws >= 2);
    const triHubs = allHubs.filter(h => h.nPws >= 3);
    const maxDegHub = allHubs.length ? [...allHubs].sort((a, b) => b.inDeg - a.inDeg || b.nPws - a.nPws)[0] : null;

    document.getElementById("hubs-kpis").innerHTML = [
      { l: t("hubs_kpi_conv"), v: allHubs.length, sub: t("hubs_kpi_conv_s") },
      { l: t("hubs_kpi_multi"), v: multiHubs.length, sub: t("hubs_kpi_multi_s") },
      { l: t("hubs_kpi_tri"), v: triHubs.length, sub: t("hubs_kpi_tri_s") },
      {
        l: t("hubs_kpi_maxdeg"),
        v: maxDegHub ? maxDegHub.inDeg : 0,
        sub: maxDegHub ? t("hubs_kpi_maxdeg_s", { comp: maxDegHub.compName, nid: maxDegHub.nid, pws: maxDegHub.pws.map(pwShort).join(" + ") }) : t("na")
      }
    ].map(k =>
      `<div class="kpi-card" style="padding:12px 14px;"><div class="kpi-label">${esc(k.l)}</div><div class="kpi-val" style="font-size:1.3rem;">${esc(k.v)}</div><div class="kpi-sub">${esc(k.sub)}</div></div>`
    ).join("");

    const filtered = state.hubsFilter === "TRI"
      ? triHubs
      : (state.hubsFilter === "MULTI" ? multiHubs : allHubs);
    const wrap = document.getElementById("hubs-table-wrap");
    if (!filtered.length) {
      wrap.innerHTML = `<div style="padding:14px;font-size:0.84rem;color:var(--text-soft);">${esc(t("hubs_none"))}</div>`;
      return;
    }
    let html = `<table><thead><tr><th>${esc(t("th_comp"))}</th><th>${esc(t("th_node"))}</th><th>${esc(t("th_gen"))}</th><th>${esc(t("th_in_deg"))}</th><th>${esc(t("th_n_pws"))}</th><th>pLC50 &plusmn; &sigma;</th><th>${esc(t("kv_prob"))}</th><th>${esc(t("th_risk"))}</th><th>${esc(t("th_action"))}</th></tr></thead><tbody>`;
    filtered.slice(0, 30).forEach(h => {
      html += `<tr class="clickable hub-jump-row" data-cid="${esc(h.cid)}" data-nid="${esc(h.nid)}">
        <td><b>${esc(h.compName)}</b></td>
        <td><b>${esc(h.nid)}</b></td>
        <td>G${h.generation}</td>
        <td><b>${h.inDeg}</b></td>
        <td>${h.nPws >= 2 ? `<span class="hub-badge">${h.nPws}</span> ` : ""}${esc(h.pws.map(pwShort).join(", "))}</td>
        <td>${fmt(h.plc50, 2)} &plusmn; ${fmt(h.std, 2)}</td>
        <td>${fmt(h.prob, 2)}</td>
        <td>${riskBadge(h.risk)}</td>
        <td><button type="button" class="mini-btn hub-open-btn" data-cid="${esc(h.cid)}" data-nid="${esc(h.nid)}">${esc(t("cmp_open_exp"))}</button></td>
      </tr>`;
    });
    html += `</tbody></table>`;
    wrap.innerHTML = html;
    wrap.querySelectorAll(".hub-jump-row, .hub-open-btn").forEach(el => {
      el.addEventListener("click", e => {
        e.stopPropagation();
        openCompoundInExplorer(el.dataset.cid, el.dataset.nid);
      });
    });
  }

  document.getElementById("gen-metric-plc50").addEventListener("click", () => {
    state.genMetric = "plc50";
    document.getElementById("gen-metric-plc50").classList.add("active");
    document.getElementById("gen-metric-std").classList.remove("active");
    renderGenerationalDynamics(getPanoramaItems());
  });
  document.getElementById("gen-metric-std").addEventListener("click", () => {
    state.genMetric = "std";
    document.getElementById("gen-metric-std").classList.add("active");
    document.getElementById("gen-metric-plc50").classList.remove("active");
    renderGenerationalDynamics(getPanoramaItems());
  });
  document.getElementById("btn-quad-all").addEventListener("click", () => {
    state.quadFilter = "ALL";
    renderPriorityQuadrant(getPanoramaItems());
  });
  document.getElementById("hubs-filter-btns").querySelectorAll("button[data-hmode]").forEach(btn => {
    btn.addEventListener("click", () => {
      state.hubsFilter = btn.dataset.hmode;
      document.getElementById("hubs-filter-btns").querySelectorAll("button[data-hmode]").forEach(b => b.classList.toggle("active", b === btn));
      renderMetabolicHubs(getPanoramaItems());
    });
  });

  function renderAuditTab() {
    const s = DATA.summary;
    const src = DATA.data_audit_sources || {};
    const adTot = s.ad_node_totals || {};
    document.getElementById("audit-kpis").innerHTML = [
      { l: t("aud_kpi_ecotox"), v: fmtInt(s.ecotox_unique_rows), sub: t("aud_kpi_ecotox_s", { n: fmtInt(s.ecotox_duplicates_removed) }) },
      { l: t("aud_kpi_leak"), v: t("aud_kpi_leak_v", { n: s.inchikey_overlap }), sub: t("aud_kpi_leak_s", { tr: s.train_size, va: s.val_size, te: s.test_size }) },
      { l: t("aud_kpi_rules"), v: fmtInt(s.total_active_rules), sub: t("aud_kpi_rules_s", { ph: s.cts_photolysis_rules, hy: s.cts_hydrolysis_rules }) },
      { l: t("aud_kpi_ad"), v: `${adTot.IN_DOMAIN || 0} / ${s.total_nodes}`, sub: t("aud_kpi_ad_s", { b: adTot.BORDERLINE || 0, o: adTot.OUT_OF_DOMAIN || 0 }) }
    ].map(k =>
      `<div class="kpi-card"><div class="kpi-label">${esc(k.l)}</div><div class="kpi-val" style="font-size:1.35rem;">${esc(k.v)}</div><div class="kpi-sub">${esc(k.sub)}</div></div>`
    ).join("");

    let rh = `<table><thead><tr><th>${esc(t("th_pathway"))}</th><th>${esc(t("th_status"))}</th><th>${esc(t("th_active_rules"))}</th><th>${esc(t("th_source_files"))}</th></tr></thead><tbody>`;
    Object.entries(DATA.rules_audit || {}).forEach(([pw, info]) => {
      const files = info.files ? info.files.join(", ") : (info.file || t("na"));
      rh += `<tr><td><b>${esc(pwLabel(pw))}</b></td><td>${info.status === "ok" ? esc(t("status_ok")) : esc(info.status)}</td><td>${info.rule_count || 0}</td><td><span class="mono">${esc(files)}</span></td></tr>`;
    });
    rh += `</tbody></table>`;
    document.getElementById("audit-rules-table").innerHTML = rh;

    const srcVars = {
      ec_k: fmtInt((src.ecotox || {}).kept_rows || 0),
      ec_c: fmtInt((src.ecotox || {}).unique_cas_kept || 0),
      ex_k: fmtInt((src.ecotox_aquatic_xlsx || {}).kept_rows || 0),
      ex_d: fmtInt(((src.ecotox_aquatic_xlsx || {}).dropped_reasons || {}).censored_operator || 0),
      qc: fmtInt(s.qsar_compounds),
      eu: fmtInt(s.ecotox_unique_rows),
      dm: fmtInt((src.dsstox || {}).matched_unique_cas || 0),
      dr: fmtInt((src.dsstox || {}).requested_unique_cas || 0),
      em: fmtInt((src.echa || {}).regulatory_metadata_compounds_matched || 0),
      cf: fmtInt(s.cts_gentrans_files_scanned),
      cp: fmtInt(s.cts_photolysis_rules),
      ch: fmtInt(s.cts_hydrolysis_rules)
    };
    const fillVars = str => str.replace(/\{(\w+)\}/g, (_, k) => (srcVars[k] != null ? srcVars[k] : ""));
    let sh = `<table><thead><tr><th>${esc(t("th_sci_source"))}</th><th>${esc(t("th_volume"))}</th><th>${esc(t("th_audit_note"))}</th></tr></thead><tbody>`;
    (dict().src_rows || I18N.pt.src_rows).forEach(([a, b, c]) => {
      sh += `<tr><td><b>${esc(a)}</b></td><td>${esc(fillVars(b))}</td><td>${esc(fillVars(c))}</td></tr>`;
    });
    sh += `</tbody></table>`;
    document.getElementById("audit-sources-table").innerHTML = sh;

    const noTpComps = DATA.compounds.filter(c => !c.has_tps);
    let nh = `<table><thead><tr><th>${esc(t("th_comp"))}</th><th>CASRN</th><th>${esc(t("th_graph_struct"))}</th><th>${esc(t("th_plc50_pred"))}</th><th>LC50 (mg/L)</th><th>${esc(t("th_risk"))}</th><th>${esc(t("th_ad"))}</th></tr></thead><tbody>`;
    noTpComps.forEach(c => {
      nh += `<tr class="clickable jump-comp" data-cid="${esc(c.id)}"><td><b>${esc(c.name)}</b></td><td>${esc(c.casrn || t("na"))}</td><td>${esc(t("notp_struct_val"))}</td><td>${fmt(c.g0_plc50, 2)} &plusmn; ${fmt(c.g0_std, 2)}</td><td>${fmt(c.g0_lc50, 2)}</td><td>${riskBadge(c.g0_risk)}</td><td>${adBadge(c.ad_status)}</td></tr>`;
    });
    nh += `</tbody></table>`;
    const notpEl = document.getElementById("audit-notp-table");
    notpEl.innerHTML = nh;
    notpEl.querySelectorAll(".jump-comp").forEach(tr => tr.addEventListener("click", () => openCompoundInExplorer(tr.dataset.cid)));
  }

  const MIX_PRESETS = {
    triazines: ["Atrazine", "Simazine", "Terbuthylazine", "Diuron", "Linuron"],
    organophosphates: ["Chlorpyrifos", "Diazinon", "Malathion"],
    pharma: ["Acetaminophen", "Sulfamethoxazole", "Atenolol", "Metoprolol", "Propranolol"]
  };

  function buildSharedInchiKeyIndex(compList) {
    const map = {};
    compList.forEach(c => {
      const seenInComp = new Set();
      c.nodes.forEach(n => {
        if (n.generation === 0 || !n.inchikey) return;
        if (seenInComp.has(n.inchikey)) return;
        seenInComp.add(n.inchikey);
        if (!map[n.inchikey]) {
          map[n.inchikey] = {
            inchikey: n.inchikey,
            smiles: n.smiles,
            mw: n.mw,
            plc50: n.plc50_pred,
            std: n.uncertainty_std,
            lc50: n.lc50_pred,
            risk: n.risk_level,
            parents: []
          };
        }
        map[n.inchikey].parents.push({
          cid: c.id,
          name: c.name,
          nid: n.id,
          generation: n.generation,
          prob: n.pathway_prob
        });
      });
    });
    return Object.values(map)
      .filter(entry => entry.parents.length >= 2)
      .sort((a, b) => b.parents.length - a.parents.length || (b.plc50 || 0) - (a.plc50 || 0));
  }

  const GLOBAL_SHARED_IK = buildSharedInchiKeyIndex(DATA.compounds);

  function populateMixtureSelect() {
    const sel = document.getElementById("mix-add-select");
    const prev = sel.value;
    sel.innerHTML = DATA.compounds.map(c =>
      `<option value="${esc(c.id)}">${esc(c.name)} (${riskLabel(c.peak_tp_risk || c.g0_risk)} · ${c.n_nodes} ${plural(c.n_nodes, "node_s", "node_p")})</option>`
    ).join("");
    if (prev && DATA.compounds.some(c => c.id === prev)) sel.value = prev;
  }

  function applyMixPreset(presetKey) {
    const names = MIX_PRESETS[presetKey] || [];
    const ids = names.map(nm => {
      const hit = DATA.compounds.find(c => c.name === nm);
      return hit ? hit.id : null;
    }).filter(Boolean).slice(0, 5);
    state.mixSelectedIds = ids;
    ids.forEach(cid => {
      if (state.mixConcUgL[cid] == null) state.mixConcUgL[cid] = 10;
    });
    document.getElementById("mix-preset-btns").querySelectorAll("button[data-preset]").forEach(b =>
      b.classList.toggle("active", b.dataset.preset === presetKey)
    );
    renderMixturesTab();
  }

  function initMixturesControls() {
    populateMixtureSelect();
    applyMixPreset("triazines");

    document.getElementById("mix-global-risk").addEventListener("change", e => {
      state.mixGlobalRisk = e.target.value;
      renderGlobalSharedInchiKeys();
    });
    document.getElementById("mix-hide-small").addEventListener("change", e => {
      state.mixHideSmall = Boolean(e.target.checked);
      renderGlobalSharedInchiKeys();
      renderMixtureEvaluator();
    });
    document.getElementById("mix-preset-btns").querySelectorAll("button[data-preset]").forEach(btn => {
      btn.addEventListener("click", () => applyMixPreset(btn.dataset.preset));
    });
    document.getElementById("btn-mix-add").addEventListener("click", () => {
      const cid = document.getElementById("mix-add-select").value;
      if (!cid) return;
      if (state.mixSelectedIds.includes(cid)) return;
      if (state.mixSelectedIds.length >= 5) {
        showToast(t("mix_limit_msg"));
        return;
      }
      state.mixSelectedIds.push(cid);
      if (state.mixConcUgL[cid] == null) state.mixConcUgL[cid] = 10;
      document.getElementById("mix-preset-btns").querySelectorAll("button[data-preset]").forEach(b => b.classList.remove("active"));
      renderMixturesTab();
    });
    document.getElementById("btn-tu-reset-10").addEventListener("click", () => {
      state.mixSelectedIds.forEach(cid => { state.mixConcUgL[cid] = 10; });
      renderTuSimulator();
    });
    document.getElementById("btn-csv-mixture").addEventListener("click", () => {
      const selComps = state.mixSelectedIds.map(id => DATA.compounds.find(c => c.id === id)).filter(Boolean);
      const rows = selComps.map(c => {
        const concUg = state.mixConcUgL[c.id] != null ? state.mixConcUgL[c.id] : 10;
        const concMg = concUg / 1000.0;
        const tuG0 = c.g0_lc50 && c.g0_lc50 > 0 ? concMg / c.g0_lc50 : 0;
        let tuTp = 0;
        c.nodes.forEach(n => {
          if (n.generation > 0 && n.lc50_pred && n.lc50_pred > 0 && n.pathway_prob != null) {
            tuTp += n.pathway_prob * (concMg / n.lc50_pred);
          }
        });
        const tot = tuG0 + tuTp;
        const pct = tot > 0 ? (100 * tuTp) / tot : 0;
        return [c.name, concUg, c.g0_lc50 != null ? c.g0_lc50 : "", Number(tuG0.toFixed(6)), Number(tuTp.toFixed(6)), Number(tot.toFixed(6)), Number(pct.toFixed(2)), c.has_tps ? t("yes") : t("no")];
      });
      downloadCsv(`abcchem_mixture_tu_${state.lang}.csv`, dict().tu_csv_headers, rows);
    });
    document.getElementById("voi-ad-filter").addEventListener("change", e => {
      state.voiAdFilter = e.target.value;
      renderVoiMatrix();
    });
    document.getElementById("voi-sort-select").addEventListener("change", e => {
      state.voiSort = e.target.value;
      renderVoiMatrix();
    });
  }

  function renderMixturesTab() {
    const sharedGe80 = GLOBAL_SHARED_IK.filter(x => (x.mw || 0) >= 80);
    const critHighShared = sharedGe80.filter(x => x.risk === "CRITICAL" || x.risk === "HIGH");
    const selComps = state.mixSelectedIds.map(id => DATA.compounds.find(c => c.id === id)).filter(Boolean);
    const mixShared = buildSharedInchiKeyIndex(selComps).filter(x => !state.mixHideSmall || (x.mw || 0) >= 80);
    const highVoiCount = ALL_3D_POINTS.filter(p => p.generation > 0 && (p.plc50_pred || 0) >= 5.0 && (p.uncertainty_std || 0) >= 1.0).length;

    document.getElementById("mix-top-kpis").innerHTML = [
      { l: t("mix_kpi_shared"), v: sharedGe80.length, sub: t("mix_kpi_shared_s", { ge80: sharedGe80.length, all: GLOBAL_SHARED_IK.length }) },
      { l: t("mix_kpi_crit_sh"), v: critHighShared.length, sub: t("mix_kpi_crit_sh_s") },
      { l: t("mix_kpi_sel"), v: `${selComps.length}/5`, sub: t("mix_kpi_sel_s", { conv: mixShared.length }) },
      { l: t("mix_kpi_voi"), v: highVoiCount, sub: t("mix_kpi_voi_s") }
    ].map(k =>
      `<div class="kpi-card"><div class="kpi-label">${esc(k.l)}</div><div class="kpi-val">${esc(k.v)}</div><div class="kpi-sub">${esc(k.sub)}</div></div>`
    ).join("");

    renderGlobalSharedInchiKeys();
    renderMixtureEvaluator();
    renderTuSimulator();
    renderVoiMatrix();
  }

  function renderGlobalSharedInchiKeys() {
    const list = GLOBAL_SHARED_IK.filter(x => {
      if (state.mixHideSmall && (x.mw || 0) < 80) return false;
      if (state.mixGlobalRisk !== "ALL" && x.risk !== state.mixGlobalRisk) return false;
      return true;
    });
    const host = document.getElementById("mix-global-table");
    if (!list.length) {
      host.innerHTML = `<div style="padding:14px;font-size:0.84rem;color:var(--text-soft);">${esc(t("mix_none_shared"))}</div>`;
      return;
    }
    let html = `<table><thead><tr><th>${esc(t("mix_th_ik"))}</th><th>${esc(t("kv_mw"))}</th><th>pLC50</th><th>${esc(t("th_risk"))}</th><th>${esc(t("mix_th_parents"))}</th></tr></thead><tbody>`;
    list.forEach(item => {
      const pBtns = item.parents.map(p =>
        `<button type="button" class="mini-btn mix-jump-parent" data-cid="${esc(p.cid)}" data-nid="${esc(p.nid)}">${esc(p.name)} (${esc(p.nid)})</button>`
      ).join(" ");
      html += `<tr>
        <td><span class="mono">${esc(item.inchikey.slice(0, 14))}</span></td>
        <td>${fmt(item.mw, 1)} Da</td>
        <td><b>${fmt(item.plc50, 2)}</b></td>
        <td>${riskBadge(item.risk)}</td>
        <td style="white-space:normal;min-width:210px;">${pBtns}</td>
      </tr>`;
    });
    html += `</tbody></table>`;
    host.innerHTML = html;
    host.querySelectorAll(".mix-jump-parent").forEach(btn => {
      btn.addEventListener("click", () => openCompoundInExplorer(btn.dataset.cid, btn.dataset.nid));
    });
  }

  function renderMixtureEvaluator() {
    const selComps = state.mixSelectedIds.map(id => DATA.compounds.find(c => c.id === id)).filter(Boolean);
    const chipsHost = document.getElementById("mix-selected-chips");
    chipsHost.innerHTML = selComps.map(c =>
      `<span class="mix-chip">${esc(c.name)}${!c.has_tps ? ` (${esc(t("tag_notp"))})` : ""}<button type="button" class="mix-rm-btn" data-cid="${esc(c.id)}" aria-label="${esc(t("btn_remove"))}">&times;</button></span>`
    ).join("");
    chipsHost.querySelectorAll(".mix-rm-btn").forEach(btn => {
      btn.addEventListener("click", () => {
        if (state.mixSelectedIds.length <= 2) {
          showToast(t("mix_limit_msg"));
          return;
        }
        state.mixSelectedIds = state.mixSelectedIds.filter(id => id !== btn.dataset.cid);
        document.getElementById("mix-preset-btns").querySelectorAll("button[data-preset]").forEach(b => b.classList.remove("active"));
        renderMixturesTab();
      });
    });

    const conv = buildSharedInchiKeyIndex(selComps).filter(x => !state.mixHideSmall || (x.mw || 0) >= 80);
    const box = document.getElementById("mix-convergent-box");
    if (!conv.length) {
      box.innerHTML = `<div class="matrix-detail-list">${esc(t("mix_conv_none"))}</div>`;
      return;
    }
    let html = `<div class="matrix-detail-list"><div style="font-weight:700;margin-bottom:8px;">${esc(t("mix_conv_hdr", { n: conv.length }))}</div><div style="display:flex;flex-direction:column;gap:7px;">`;
    conv.forEach(item => {
      const pLinks = item.parents.map(p =>
        `<button type="button" class="mini-btn mix-open-p" data-cid="${esc(p.cid)}" data-nid="${esc(p.nid)}">${esc(p.name)} &rarr; ${esc(p.nid)} (P=${fmt(p.prob, 2)})</button>`
      ).join(" ");
      html += `<div style="background:#ffffff;border:1px solid var(--border);border-left:4px solid ${RISK_COLORS[item.risk] || "#2563eb"};border-radius:8px;padding:8px 10px;">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;flex-wrap:wrap;margin-bottom:5px;">
          <span class="mono">${esc(item.inchikey)}</span>
          <span><b>pLC50 ${fmt(item.plc50, 2)}</b> · ${fmt(item.mw, 1)} Da · ${riskBadge(item.risk)}</span>
        </div>
        <div style="display:flex;flex-wrap:wrap;gap:5px;">${pLinks}</div>
      </div>`;
    });
    html += `</div></div>`;
    box.innerHTML = html;
    box.querySelectorAll(".mix-open-p").forEach(btn => {
      btn.addEventListener("click", () => openCompoundInExplorer(btn.dataset.cid, btn.dataset.nid));
    });
  }

  function renderTuSimulator() {
    const selComps = state.mixSelectedIds.map(id => DATA.compounds.find(c => c.id === id)).filter(Boolean);
    const breakdown = [];
    let sumG0 = 0, sumTp = 0;
    let topDriver = null;

    selComps.forEach(c => {
      const concUg = state.mixConcUgL[c.id] != null ? state.mixConcUgL[c.id] : 10;
      const concMg = concUg / 1000.0;
      const tuG0 = c.g0_lc50 && c.g0_lc50 > 0 ? concMg / c.g0_lc50 : 0;
      let tuTp = 0;
      c.nodes.forEach(n => {
        if (n.generation > 0 && n.lc50_pred && n.lc50_pred > 0 && n.pathway_prob != null) {
          const contribution = n.pathway_prob * (concMg / n.lc50_pred);
          tuTp += contribution;
          if (!topDriver || contribution > topDriver.val) {
            topDriver = { comp: c.name, cid: c.id, nid: n.id, val: contribution };
          }
        }
      });
      sumG0 += tuG0;
      sumTp += tuTp;
      breakdown.push({ comp: c, concUg, tuG0, tuTp, total: tuG0 + tuTp });
    });

    const sumTot = sumG0 + sumTp;
    const pctG0 = sumTot > 0 ? (100 * sumG0) / sumTot : 0;
    const pctTp = sumTot > 0 ? (100 * sumTp) / sumTot : 0;

    document.getElementById("tu-kpis").innerHTML = [
      { l: t("tu_kpi_total"), v: fmt(sumTot, 4), sub: t("tu_kpi_total_s") },
      { l: t("tu_kpi_g0"), v: fmt(sumG0, 4), sub: t("tu_kpi_g0_s", { pct: fmt(pctG0, 1) }) },
      { l: t("tu_kpi_tp"), v: fmt(sumTp, 4), sub: t("tu_kpi_tp_s", { pct: fmt(pctTp, 1) }) },
      {
        l: t("tu_kpi_driver"),
        v: topDriver ? `${topDriver.comp} (${topDriver.nid})` : t("na"),
        sub: topDriver ? t("tu_kpi_driver_s", { comp: topDriver.comp, nid: topDriver.nid, val: fmt(topDriver.val, 4) }) : t("kpi_notp_s")
      }
    ].map((k, i) =>
      `<div class="kpi-card" style="${i === 2 && pctTp >= 50 ? "border-left:4px solid var(--crit);background:#fef2f2;" : ""}"><div class="kpi-label">${esc(k.l)}</div><div class="kpi-val" style="font-size:1.25rem;">${esc(k.v)}</div><div class="kpi-sub">${esc(k.sub)}</div></div>`
    ).join("");

    const slidersHost = document.getElementById("tu-sliders-host");
    slidersHost.innerHTML = breakdown.map(b => {
      const logVal = Math.log10(Math.max(0.1, b.concUg));
      return `<div class="tu-slider-row">
        <div><b>${esc(b.comp.name)}</b><div style="font-size:0.72rem;color:var(--text-soft);">LC50 G0: ${fmt(b.comp.g0_lc50, 2)} mg/L</div></div>
        <input type="range" class="sim-slider tu-conc-slider" data-cid="${esc(b.comp.id)}" min="-1" max="3" step="0.05" value="${logVal.toFixed(2)}">
        <div style="text-align:right;font-weight:700;color:var(--primary);">${fmt(b.concUg, b.concUg < 1 ? 2 : 1)} &mu;g/L</div>
      </div>`;
    }).join("");
    slidersHost.querySelectorAll(".tu-conc-slider").forEach(inp => {
      inp.addEventListener("input", e => {
        const cid = e.target.dataset.cid;
        state.mixConcUgL[cid] = Math.pow(10, Number(e.target.value));
        renderTuSimulator();
      });
    });

    const maxTu = Math.max(0.001, ...breakdown.map(b => b.total));
    const W = 580, rowH = 38, ml = 138, mr = 74, mt = 32, mb = 34;
    const H = Math.max(190, mt + mb + breakdown.length * rowH);
    const pw = W - ml - mr;
    let svg = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;">`;
    svg += `<rect x="${ml}" y="8" width="11" height="11" rx="2" fill="#2563eb"/><text x="${ml + 15}" y="17" font-size="10.2" font-weight="700" fill="#1e3a8a">${esc(t("tu_leg_g0"))}</text>`;
    svg += `<rect x="${ml + 145}" y="8" width="11" height="11" rx="2" fill="#dc2626"/><text x="${ml + 160}" y="17" font-size="10.2" font-weight="700" fill="#991b1b">${esc(t("tu_leg_tp"))}</text>`;
    breakdown.forEach((b, i) => {
      const y = mt + i * rowH + 8;
      const wG0 = (b.tuG0 / maxTu) * pw;
      const wTp = (b.tuTp / maxTu) * pw;
      const lbl = b.comp.name.length > 18 ? b.comp.name.slice(0, 16) + "…" : b.comp.name;
      const tip = `<b>${esc(b.comp.name)}</b> (${fmt(b.concUg, 1)} &mu;g/L)<br>${esc(t("tu_leg_g0"))}: <b>${fmt(b.tuG0, 5)}</b><br>${esc(t("tu_leg_tp"))}: <b>${fmt(b.tuTp, 5)}</b><br>Total TU: <b>${fmt(b.total, 5)}</b>`;
      svg += `<text x="${ml - 8}" y="${y + 14}" text-anchor="end" font-size="10.5" font-weight="700" fill="#0f172a" style="cursor:pointer;" class="tu-jump" data-cid="${esc(b.comp.id)}">${esc(lbl)}</text>`;
      if (wG0 > 0) svg += `<rect x="${ml}" y="${y}" width="${Math.max(2, wG0).toFixed(1)}" height="20" rx="2" fill="#2563eb" class="tip-target" data-tip="${esc(tip)}"/>`;
      if (wTp > 0) svg += `<rect x="${(ml + wG0).toFixed(1)}" y="${y}" width="${Math.max(2, wTp).toFixed(1)}" height="20" rx="2" fill="#dc2626" class="tip-target" data-tip="${esc(tip)}"/>`;
      svg += `<text x="${(ml + wG0 + wTp + 6).toFixed(1)}" y="${y + 14}" font-size="9.8" font-weight="700" fill="#334155">${fmt(b.total, 4)}</text>`;
    });
    svg += `<text x="${ml + pw / 2}" y="${H - 8}" text-anchor="middle" font-size="10.5" font-weight="700" fill="#334155">${esc(t("tu_axis_x"))}</text>`;
    svg += `</svg>`;
    const chartHost = document.getElementById("chart-tu-breakdown");
    chartHost.innerHTML = svg;
    bindSvgTips(chartHost);
    chartHost.querySelectorAll(".tu-jump").forEach(el => el.addEventListener("click", () => openCompoundInExplorer(el.dataset.cid)));
  }

  function renderVoiMatrix() {
    const tps = ALL_3D_POINTS.filter(p => {
      if (p.generation === 0) return false;
      if (typeof p.plc50_pred !== "number" || typeof p.uncertainty_std !== "number") return false;
      if (state.voiAdFilter === "IN_DOMAIN" && p.ad_status !== "IN_DOMAIN") return false;
      if (state.voiAdFilter === "BORDERLINE" && p.ad_status !== "BORDERLINE") return false;
      if (state.voiAdFilter === "OUT_OF_DOMAIN") {
        const hasOod = p.ad_status === "OUT_OF_DOMAIN" || ((p.node_ad_breakdown || {}).OUT_OF_DOMAIN || 0) > 0;
        if (!hasOod) return false;
      }
      return true;
    }).map(p => ({ ...p, voi: p.plc50_pred * p.uncertainty_std }));

    const statsHost = document.getElementById("voi-stats");
    const chartHost = document.getElementById("chart-voi-matrix");
    const tblHost = document.getElementById("voi-ranking-table");
    if (!tps.length) {
      statsHost.innerHTML = "";
      chartHost.innerHTML = `<div style="padding:14px;font-size:0.84rem;color:var(--text-soft);">${esc(t("voi_none"))}</div>`;
      tblHost.innerHTML = "";
      return;
    }

    const hiZone = tps.filter(p => p.plc50_pred >= 5.0 && p.uncertainty_std >= 1.0).length;
    const chips = [t("voi_stat_n", { n: tps.length }), t("voi_stat_hi", { n: hiZone })];
    if (state.voiAdFilter === "OUT_OF_DOMAIN") chips.push(t("voi_stat_ood"));
    statsHost.innerHTML = chips.map(s => `<span class="stat-chip">${esc(s)}</span>`).join("");

    const W = 590, H = 290, ml = 50, mr = 18, mt = 18, mb = 40;
    const pw = W - ml - mr, ph = H - mt - mb;
    const xMin = 0.2, xMax = Math.max(1.8, Math.ceil(Math.max(...tps.map(p => p.uncertainty_std)) * 5) / 5);
    const yMin = 2.0, yMax = 8.8;
    const sx = v => ml + ((Math.min(xMax, Math.max(xMin, v)) - xMin) / (xMax - xMin)) * pw;
    const sy = v => mt + ph - ((Math.min(yMax, Math.max(yMin, v)) - yMin) / (yMax - yMin)) * ph;
    const xCut = sx(1.0), yCut = sy(5.0);
    const adCols = { IN_DOMAIN: "#0d9488", BORDERLINE: "#d97706", OUT_OF_DOMAIN: "#dc2626", UNDETERMINED: "#64748b" };

    let svg = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;">`;
    svg += `<rect x="${xCut.toFixed(1)}" y="${mt}" width="${(W - mr - xCut).toFixed(1)}" height="${(yCut - mt).toFixed(1)}" fill="rgba(220, 38, 38, 0.08)"/>`;
    [0.4, 0.8, 1.0, 1.4, 1.8].filter(v => v <= xMax).forEach(xv => {
      const gx = sx(xv);
      svg += `<line x1="${gx.toFixed(1)}" y1="${mt}" x2="${gx.toFixed(1)}" y2="${mt + ph}" stroke="${xv === 1.0 ? "#dc2626" : "#e2e8f0"}" stroke-width="${xv === 1.0 ? 1.5 : 1}" ${xv === 1.0 ? 'stroke-dasharray="5,3"' : ""}/>`;
      svg += `<text x="${gx.toFixed(1)}" y="${mt + ph + 15}" text-anchor="middle" font-size="9.5" fill="#475569">${fmt(xv, 1)}</text>`;
    });
    [2, 3, 4, 5, 6, 7, 8].forEach(yv => {
      const gy = sy(yv);
      svg += `<line x1="${ml}" y1="${gy.toFixed(1)}" x2="${W - mr}" y2="${gy.toFixed(1)}" stroke="${yv === 5 ? "#dc2626" : "#e2e8f0"}" stroke-width="${yv === 5 ? 1.5 : 1}" ${yv === 5 ? 'stroke-dasharray="5,3"' : ""}/>`;
      svg += `<text x="${ml - 8}" y="${(gy + 3).toFixed(1)}" text-anchor="end" font-size="9.5" fill="#475569">${yv}</text>`;
    });
    svg += `<text x="${W - mr - 6}" y="${mt + 13}" text-anchor="end" font-size="9.2" font-weight="700" fill="#b91c1c">${esc(t("voi_q_top"))}</text>`;

    tps.forEach(p => {
      const cx = sx(p.uncertainty_std), cy = sy(p.plc50_pred);
      const col = adCols[p.ad_status] || "#64748b";
      const inPri = p.plc50_pred >= 5.0 && p.uncertainty_std >= 1.0;
      const tip = `<b>${esc(p.compName)}</b> · ${esc(p.id)} (G${p.generation})<br>pLC50: <b>${fmt(p.plc50_pred, 2)}</b> | &sigma;: <b>${fmt(p.uncertainty_std, 3)}</b><br>VoI (pLC50&times;&sigma;): <b>${fmt(p.voi, 2)}</b> | AD: ${esc(adLabel(p.ad_status))}`;
      svg += `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${inPri ? 4.4 : 3.0}" fill="${col}" opacity="${inPri ? 0.88 : 0.55}" stroke="${inPri ? "#0f172a" : "none"}" stroke-width="0.8" style="cursor:pointer;" class="voi-jump tip-target" data-cid="${esc(p.cid)}" data-nid="${esc(p.id)}" data-tip="${esc(tip)}"/>`;
    });
    svg += `<text x="${ml + pw / 2}" y="${H - 6}" text-anchor="middle" font-size="10.2" font-weight="700" fill="#334155">${esc(t("voi_x"))}</text>`;
    svg += `<text x="14" y="${mt + ph / 2}" text-anchor="middle" font-size="10.2" font-weight="700" fill="#334155" transform="rotate(-90 14 ${mt + ph / 2})">${esc(t("voi_y"))}</text>`;
    svg += `</svg>`;
    chartHost.innerHTML = svg;
    bindSvgTips(chartHost);
    chartHost.querySelectorAll(".voi-jump").forEach(el => el.addEventListener("click", () => openCompoundInExplorer(el.dataset.cid, el.dataset.nid)));

    const sorted = [...tps].sort((a, b) => {
      if (state.voiSort === "std") return b.uncertainty_std - a.uncertainty_std || b.plc50_pred - a.plc50_pred;
      if (state.voiSort === "plc50") return b.plc50_pred - a.plc50_pred || b.uncertainty_std - a.uncertainty_std;
      return b.voi - a.voi;
    }).slice(0, 20);

    let th = `<table><thead><tr><th>${esc(t("th_comp"))}</th><th>${esc(t("th_node"))}</th><th>pLC50</th><th>&sigma;</th><th>${esc(t("voi_th_score"))}</th><th>${esc(t("th_ad"))}</th><th>${esc(t("th_action"))}</th></tr></thead><tbody>`;
    sorted.forEach(p => {
      const pinned = state.compareKeys.includes(p.key);
      th += `<tr class="clickable voi-row" data-cid="${esc(p.cid)}" data-nid="${esc(p.id)}">
        <td><b>${esc(p.compName)}</b></td>
        <td>${esc(p.id)} (G${p.generation})</td>
        <td><b>${fmt(p.plc50_pred, 2)}</b></td>
        <td>${fmt(p.uncertainty_std, 2)}</td>
        <td><b style="color:var(--primary);">${fmt(p.voi, 2)}</b></td>
        <td>${adBadge(p.ad_status)}</td>
        <td><button type="button" class="mini-btn voi-pin-btn ${pinned ? "pinned" : ""}" data-key="${esc(p.key)}">${esc(pinned ? t("btn_pinned") : t("btn_pin"))}</button></td>
      </tr>`;
    });
    th += `</tbody></table>`;
    tblHost.innerHTML = th;
    tblHost.querySelectorAll(".voi-row").forEach(tr => {
      tr.addEventListener("click", e => {
        if (e.target.closest(".voi-pin-btn")) return;
        openCompoundInExplorer(tr.dataset.cid, tr.dataset.nid);
      });
    });
    tblHost.querySelectorAll(".voi-pin-btn").forEach(btn => {
      btn.addEventListener("click", e => {
        e.stopPropagation();
        toggleCompareKey(btn.dataset.key);
        renderVoiMatrix();
      });
    });
  }

  applyStaticTranslations();
  init3DControls();
  populateComparePickers();
  initMixturesControls();
  renderHeaderAndOverview();
  renderInspector3D();
  renderExplorerList();
  renderCompareTab();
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
