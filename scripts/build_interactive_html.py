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
    """Assemble all real metrics, reports, cohort metadata, 2D structures, and transformation graphs."""
    bench_report = _load_json_if_exists(reports_dir / "qsar_benchmark_report.json")
    data_audit = _load_json_if_exists(reports_dir / "data_audit_report.json")
    rules_audit = _load_json_if_exists(reports_dir / "loaded_rules_audit.json")
    cts_report = _load_json_if_exists(reports_dir / "cts_photolysis_extraction_report.json")
    inc_report = _load_json_if_exists(reports_dir / "incremental_batch_report.json")
    evo_log = _load_json_if_exists(reports_dir / "model_evolution_log.json")

    cts_rule_prod: Dict[str, float] = {}
    for detail in cts_report.get("details", []) + cts_report.get("hydrolysis_details", []):
        rid = detail.get("rule_id")
        pct = detail.get("cts_mean_production_pct")
        if rid and pct is not None:
            cts_rule_prod[str(rid)] = round(float(pct), 2)

    expansion_names = set(
        data_audit.get("sources", {}).get("cts_expansion_compounds", {}).get("names", [])
    )
    pilot_meta_by_name: Dict[str, Dict[str, Any]] = {}
    if pilots_path.is_file():
        for rec in json.loads(pilots_path.read_text(encoding="utf-8")):
            if isinstance(rec, dict) and rec.get("name"):
                pilot_meta_by_name[str(rec["name"])] = rec

    structures: Dict[str, Dict[str, Any]] = {}
    compounds: List[Dict[str, Any]] = []

    for gpath in sorted(graphs_dir.glob("*.json")):
        raw = json.loads(gpath.read_text(encoding="utf-8"))
        name = str(raw.get("parent_name") or gpath.stem)
        pmeta = pilot_meta_by_name.get(name, {})
        raw_cohort = pmeta.get("cohort")
        if raw_cohort == "cts_expansion" or (raw_cohort is None and name in expansion_names):
            cohort = "Expansão CTS"
        elif raw_cohort == "incremental_batch":
            cohort = "Expansão Incremental"
        else:
            cohort = "Piloto CompTox"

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
                    "lc50_pred": _round_opt(n.get("lc50_pred"), 4),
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
            delta_plc50 = round(peak_plc50 - float(g0["plc50_pred"]), 4) if g0.get("plc50_pred") is not None else None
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

        compounds.append(
            {
                "id": gpath.stem,
                "name": name,
                "cohort": cohort,
                "casrn": pmeta.get("casrn"),
                "dtxsid": pmeta.get("dtxsid"),
                "inchikey": g0.get("inchikey"),
                "smiles": g0.get("smiles"),
                "echa_ec_numbers": pmeta.get("echa_ec_numbers") or [],
                "ecotox_experimental_pLC50": _round_opt(pmeta.get("ecotox_experimental_pLC50"), 4),
                "ecotox_n_records": int(pmeta.get("ecotox_n_records") or 0),
                "test_daphnia_48h_pLC50": _round_opt(pmeta.get("test_daphnia_48h_pLC50"), 4),
                "cts_gentrans_routes": pmeta.get("cts_gentrans_routes") or [],
                "cts_gentrans_max_tp_rows": int(pmeta.get("cts_gentrans_max_tp_rows") or 0),
                "n_nodes": len(nodes),
                "n_edges": len(edges),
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
                "pathway_counts": dict(Counter(e["pathway_type"] for e in edges)),
                "risk_standard": raw.get("risk_classification_standard"),
                "risk_thresholds": raw.get("risk_thresholds_mg_L"),
                "nodes": nodes,
                "edges": edges,
            }
        )

    ecotox_merged = data_audit.get("sources", {}).get("ecotox_merged", {})
    cts_parents_audit = data_audit.get("sources", {}).get("us_epa_cts_gentrans_parents", {})
    qsar_trained_rows = int(
        bench_report.get("dataset_counts", {}).get("input_rows")
        or data_audit.get("summary", {}).get("aggregated_qsar_compounds", 0)
    )
    summary_stats = {
        "qsar_compounds": qsar_trained_rows,
        "ecotox_unique_rows": int(ecotox_merged.get("merged_unique_rows", 0)),
        "ecotox_csv_rows": int(ecotox_merged.get("csv_kept_rows", 0)),
        "ecotox_xlsx_rows": int(ecotox_merged.get("xlsx_kept_rows", 0)),
        "ecotox_duplicates_removed": int(ecotox_merged.get("duplicates_removed", 0)),
        "pilot_ccd_count": sum(1 for c in compounds if c["cohort"] == "Piloto CompTox"),
        "cts_expansion_count": sum(1 for c in compounds if c["cohort"] == "Expansão CTS"),
        "incremental_batch_count": sum(1 for c in compounds if c["cohort"] == "Expansão Incremental"),
        "total_compounds": len(compounds),
        "total_nodes": sum(c["n_nodes"] for c in compounds),
        "total_edges": sum(c["n_edges"] for c in compounds),
        "total_escalations": sum(1 for c in compounds if c["risk_escalated"]),
        "zero_tp_compounds": [c["name"] for c in compounds if not c["has_tps"]],
        "cts_gentrans_files_scanned": int(cts_parents_audit.get("files_scanned", 0)),
        "cts_photolysis_rules": int(cts_report.get("validated_photolysis_rules", 0)),
        "cts_hydrolysis_rules": int(cts_report.get("validated_cts_hydrolysis_rules", 0)),
        "total_active_rules": sum(int(v.get("rule_count", 0)) for v in rules_audit.values() if isinstance(v, dict)),
    }

    return {
        "project_title": "ABCChem 2026 — Risk Inference in Dynamic Chemical Systems",
        "summary": summary_stats,
        "benchmark": bench_report,
        "rules_audit": rules_audit,
        "incremental_report": inc_report,
        "evolution_log": evo_log,
        "data_audit_sources": {
            "dsstox": data_audit.get("sources", {}).get("dsstox", {}),
            "ecotox": data_audit.get("sources", {}).get("ecotox", {}),
            "ecotox_aquatic_xlsx": data_audit.get("sources", {}).get("ecotox_aquatic_xlsx", {}),
            "ecotox_merged": ecotox_merged,
            "echa": data_audit.get("sources", {}).get("echa", {}),
            "us_epa_cts_gentrans_parents": cts_parents_audit,
            "cts_expansion_compounds": data_audit.get("sources", {}).get("cts_expansion_compounds", {}),
        },
        "compounds": compounds,
        "structures": structures,
    }


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="pt-BR">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>ABCChem 2026 — Painel Interativo de Transformação Ambiental e Ecotoxicidade</title>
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
    --purple: #9333ea;
    --crit: #dc2626;
    --crit-bg: #fee2e2;
    --high: #ea580c;
    --high-bg: #ffedd5;
    --mod: #ca8a04;
    --mod-bg: #fef9c3;
    --low: #16a34a;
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
    background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 100%);
    color: #fff;
    padding: 20px 28px;
    border-bottom: 3px solid #3b82f6;
  }
  .header-inner {
    max-width: 1440px;
    margin: 0 auto;
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
  }
  header h1 {
    margin: 0;
    font-size: 1.45rem;
    letter-spacing: -0.01em;
  }
  header p {
    margin: 4px 0 0 0;
    font-size: 0.9rem;
    color: #cbd5e1;
  }
  .header-badges {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
  }
  .hbadge {
    background: rgba(255, 255, 255, 0.14);
    border: 1px solid rgba(255, 255, 255, 0.25);
    color: #f8fafc;
    padding: 5px 11px;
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
    max-width: 1440px;
    margin: 0 auto;
    display: flex;
    flex-wrap: wrap;
    gap: 4px;
    padding: 0 24px;
  }
  .tab-btn {
    border: none;
    background: transparent;
    padding: 14px 18px;
    font-size: 0.92rem;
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
    max-width: 1440px;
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
    font-size: 0.78rem;
    font-weight: 600;
    color: var(--text-soft);
    text-transform: uppercase;
    letter-spacing: 0.03em;
  }
  .kpi-val {
    font-size: 1.65rem;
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
    font-size: 1.08rem;
    color: var(--text);
  }
  .card-sub {
    margin: 0 0 14px 0;
    font-size: 0.84rem;
    color: var(--text-soft);
  }
  .explorer-layout {
    display: grid;
    grid-template-columns: 320px 1fr;
    gap: 18px;
    align-items: start;
  }
  @media (max-width: 1020px) {
    .explorer-layout { grid-template-columns: 1fr; }
    .grid-2 { grid-template-columns: 1fr; }
  }
  .sidebar {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 14px;
    box-shadow: var(--shadow);
  }
  .filter-group {
    margin-bottom: 12px;
  }
  .filter-group label {
    display: block;
    font-size: 0.76rem;
    font-weight: 700;
    color: var(--text-muted);
    margin-bottom: 5px;
    text-transform: uppercase;
    letter-spacing: 0.03em;
  }
  .btn-group {
    display: flex;
    flex-wrap: wrap;
    gap: 5px;
  }
  .pill-btn {
    border: 1px solid var(--border);
    background: var(--surface-2);
    color: var(--text-muted);
    padding: 5px 10px;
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
    color: #fff;
  }
  input[type="text"], select {
    width: 100%;
    padding: 8px 10px;
    border: 1px solid var(--border);
    border-radius: 8px;
    font-size: 0.86rem;
    background: #fff;
    color: var(--text);
  }
  .compound-list {
    max-height: 540px;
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
    background: #fff;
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
    font-size: 0.86rem;
  }
  .ci-meta {
    font-size: 0.75rem;
    color: var(--text-soft);
    margin-top: 3px;
    display: flex;
    justify-content: space-between;
    gap: 6px;
    flex-wrap: wrap;
  }
  .risk-badge {
    display: inline-block;
    padding: 2px 7px;
    border-radius: 6px;
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.02em;
  }
  .risk-CRITICAL { background: var(--crit-bg); color: var(--crit); border: 1px solid #fecaca; }
  .risk-HIGH { background: var(--high-bg); color: var(--high); border: 1px solid #fed7aa; }
  .risk-MODERATE { background: var(--mod-bg); color: #a16207; border: 1px solid #fde047; }
  .risk-LOW { background: var(--low-bg); color: var(--low); border: 1px solid #bbf7d0; }
  .risk-UNDETERMINED { background: var(--surface-2); color: var(--text-soft); border: 1px solid var(--border); }
  .tag-exp {
    background: #dbeafe;
    color: #1d4ed8;
    font-size: 0.67rem;
    font-weight: 700;
    padding: 1px 6px;
    border-radius: 4px;
  }
  .tag-inc {
    background: #ede9fe;
    color: #6d28d9;
    font-size: 0.67rem;
    font-weight: 700;
    padding: 1px 6px;
    border-radius: 4px;
  }
  .tag-notp {
    background: #f1f5f9;
    color: #475569;
    border: 1px solid #cbd5e1;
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
    font-size: 0.88rem;
  }
  .graph-workspace {
    display: grid;
    grid-template-columns: 1fr 330px;
    gap: 14px;
    align-items: start;
  }
  @media (max-width: 1240px) {
    .graph-workspace { grid-template-columns: 1fr; }
  }
  .svg-stage-wrap {
    border: 1px solid var(--border);
    border-radius: 10px;
    background: #fcfdff;
    position: relative;
    overflow: hidden;
  }
  .stage-toolbar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 8px 12px;
    background: var(--surface-2);
    border-bottom: 1px solid var(--border);
    font-size: 0.78rem;
    flex-wrap: wrap;
    gap: 8px;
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
    background: #fff;
    margin-bottom: 10px;
    display: flex;
    align-items: center;
    justify-content: center;
  }
  .kv-list {
    display: grid;
    grid-template-columns: 112px 1fr;
    gap: 5px 8px;
    font-size: 0.8rem;
  }
  .kv-k { color: var(--text-soft); font-weight: 600; }
  .kv-v { color: var(--text); word-break: break-word; }
  .mono {
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 0.76rem;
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
    font-size: 0.76rem;
    text-transform: uppercase;
    letter-spacing: 0.02em;
  }
  tbody tr:hover { background: #f8fafc; }
  tbody tr.clickable { cursor: pointer; }
  tbody tr.selected-row { background: #eff6ff; }
  .tooltip-float {
    position: fixed;
    pointer-events: none;
    background: rgba(15, 23, 42, 0.94);
    color: #f8fafc;
    padding: 8px 11px;
    border-radius: 8px;
    font-size: 0.78rem;
    line-height: 1.4;
    z-index: 999;
    max-width: 300px;
    box-shadow: 0 8px 20px rgba(0, 0, 0, 0.2);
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
      <h1>ABCChem 2026 — Risk Inference in Dynamic Chemical Systems</h1>
      <p>Painel HTML interativo autocontido (100% offline) gerado diretamente dos artefatos reais em <code>outputs/</code></p>
    </div>
    <div class="header-badges" id="header-badges"></div>
  </div>
</header>

<nav class="tabs" aria-label="Navegação principal">
  <div class="tabs-inner">
    <button class="tab-btn active" data-tab="tab-overview">1. Visão Geral &amp; Comitê QSAR</button>
    <button class="tab-btn" data-tab="tab-explorer">2. Explorador de Compostos &amp; Grafo</button>
    <button class="tab-btn" data-tab="tab-cohorts">3. Panorama Comparativo das Coortes</button>
    <button class="tab-btn" data-tab="tab-audit">4. Auditoria &amp; Proveniência</button>
  </div>
</nav>

<main>
  <section id="tab-overview" class="tab-panel active">
    <div class="kpi-grid" id="overview-kpis"></div>

    <div class="grid-2">
      <div class="card">
        <h2>Desempenho Preditivo Held-Out (Daphnia magna 48 h)</h2>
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
        <h2>Paridade Externa e Experimental (48 h pLC50)</h2>
        <p class="card-sub">Comitê Bayesiano Calibrado (±1σ) vs. US EPA T.E.S.T. (independente) e US EPA ECOTOX experimental</p>
        <div class="btn-group" style="margin-bottom:10px;">
          <button class="pill-btn active" id="parity-both">Ambos</button>
          <button class="pill-btn" id="parity-test">Somente T.E.S.T.</button>
          <button class="pill-btn" id="parity-ecotox">Somente ECOTOX Exp.</button>
        </div>
        <div id="chart-parity"></div>
      </div>
      <div class="card">
        <h2>Tabela Completa de Métricas do Comitê</h2>
        <p class="card-sub">Valores exatos de <code>outputs/reports/qsar_benchmark_report.json</code></p>
        <div class="table-wrap" id="bench-table-wrap"></div>
      </div>
    </div>
  </section>

  <section id="tab-explorer" class="tab-panel">
    <div class="explorer-layout">
      <aside class="sidebar">
        <div class="filter-group">
          <label>Coorte</label>
          <div class="btn-group" id="cohort-filter-btns">
            <button class="pill-btn active" data-cohort="Todas">Todas</button>
            <button class="pill-btn" data-cohort="Piloto CompTox">Piloto CompTox</button>
            <button class="pill-btn" data-cohort="Expansão CTS">Expansão CTS</button>
            <button class="pill-btn" data-cohort="Expansão Incremental">Expansão Incremental</button>
          </div>
        </div>
        <div class="filter-group">
          <label for="risk-filter">Classe de Risco GHS/EPA</label>
          <select id="risk-filter">
            <option value="ALL">Todas as classes</option>
            <option value="CRITICAL">CRITICAL (&le; 1 mg/L)</option>
            <option value="HIGH">HIGH (1–10 mg/L)</option>
            <option value="MODERATE">MODERATE (10–100 mg/L)</option>
            <option value="LOW">LOW (&gt; 100 mg/L)</option>
            <option value="ESCALATED">Somente escaladas de risco</option>
            <option value="NO_TP">Somente sem produtos (0 TPs)</option>
          </select>
        </div>
        <div class="filter-group">
          <label for="search-input">Buscar (Nome, CASRN, DTXSID ou SMILES)</label>
          <input type="text" id="search-input" placeholder="Ex.: Caffeine, 80-05-7, Bisphenol...">
        </div>
        <div style="font-size:0.78rem;color:var(--text-soft);" id="compound-count-lbl"></div>
        <div class="compound-list" id="compound-list"></div>
      </aside>

      <div>
        <div class="card" id="compound-detail-card">
          <div style="display:flex;justify-content:space-between;align-items:flex-start;flex-wrap:wrap;gap:10px;margin-bottom:10px;">
            <div>
              <h2 id="sel-title" style="font-size:1.22rem;"></h2>
              <p class="card-sub" id="sel-subtitle" style="margin-bottom:0;"></p>
            </div>
            <div id="sel-badges" style="display:flex;gap:6px;flex-wrap:wrap;"></div>
          </div>

          <div class="kpi-grid" id="sel-kpis" style="margin-bottom:14px;"></div>
          <div id="sel-notp-banner"></div>

          <div class="graph-workspace">
            <div class="svg-stage-wrap">
              <div class="stage-toolbar">
                <div class="legend-inline">
                  <span><span class="leg-dot" style="background:#2563eb;"></span>Photolysis</span>
                  <span><span class="leg-dot" style="background:#0d9488;"></span>Hydrolysis</span>
                  <span><span class="leg-dot" style="background:#9333ea;"></span>Oxidation</span>
                  <span><span class="leg-dot" style="background:#475569;"></span>ENVMICRO</span>
                </div>
                <div class="btn-group">
                  <button class="pill-btn" id="btn-zoom-in">Zoom +</button>
                  <button class="pill-btn" id="btn-zoom-out">Zoom &minus;</button>
                  <button class="pill-btn" id="btn-zoom-reset">Reset</button>
                </div>
              </div>
              <div id="graph-svg-container" style="width:100%;height:500px;overflow:auto;"></div>
            </div>

            <div class="inspector-box" id="inspector-panel"></div>
          </div>
        </div>

        <div class="grid-2">
          <div class="card">
            <h2>Nós do Grafo (Clique para inspecionar)</h2>
            <p class="card-sub">Atributos físico-químicos, pLC50 &plusmn; &sigma;, LC50 (mg/L) e probabilidade acumulada</p>
            <div class="table-wrap" id="sel-nodes-table"></div>
          </div>
          <div class="card">
            <h2>Arestas &amp; Rotas Ativas (Clique para inspecionar)</h2>
            <p class="card-sub">Regras SMARTS/SMIRKS, probabilidade bayesiana e produção CTS empírica</p>
            <div class="table-wrap" id="sel-edges-table"></div>
          </div>
        </div>
      </div>
    </div>
  </section>

  <section id="tab-cohorts" class="tab-panel">
    <div class="card" style="padding:14px 20px;">
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:12px;">
        <div>
          <h2 style="margin:0;">Filtro da Visão Comparativa</h2>
          <p class="card-sub" style="margin:2px 0 0 0;">Clique em qualquer composto nos gráficos para abrir sua cascata no Explorador</p>
        </div>
        <div class="btn-group" id="cohort-overview-btns">
          <button class="pill-btn active" data-cohort="Todas">Todas</button>
          <button class="pill-btn" data-cohort="Piloto CompTox">Piloto CompTox</button>
          <button class="pill-btn" data-cohort="Expansão CTS">Expansão CTS</button>
          <button class="pill-btn" data-cohort="Expansão Incremental">Expansão Incremental</button>
        </div>
      </div>
    </div>

    <div class="kpi-grid" id="cohort-kpis"></div>

    <div class="grid-2">
      <div class="card">
        <h2>Tamanho das Cascatas e Perfil de Risco GHS/EPA</h2>
        <p class="card-sub">Total de nós (G0 + G1 + G2) segmentados por classe de risco agudo aquático</p>
        <div id="chart-cohort-bars"></div>
      </div>
      <div class="card">
        <h2>Deslocamento de Toxicidade Secundária (Precursor G0 vs. Pico TP)</h2>
        <p class="card-sub">&Delta;pLC50 = max(pLC50_TP) &minus; pLC50_G0 (compostos com transformação)</p>
        <div id="chart-cohort-shift"></div>
      </div>
    </div>

    <div class="grid-2">
      <div class="card">
        <h2>Vias de Transformação Ativas por Classe de Risco do Produto</h2>
        <p class="card-sub">Contagem de arestas dirigidas por mecanismo e geração (G1 / G2)</p>
        <div id="chart-pathways"></div>
      </div>
      <div class="card">
        <h2>Espaço Físico-Químico (LogP vs. Massa Molar)</h2>
        <p class="card-sub">Losangos = precursores G0 | Círculos = metabólitos G1/G2 coloridos por risco GHS/EPA</p>
        <div id="chart-physchem"></div>
      </div>
    </div>

    <div class="card">
      <h2>Tabela Comparativa das Coortes</h2>
      <p class="card-sub">Clique em qualquer linha para inspecionar o composto no Explorador</p>
      <div class="table-wrap" id="cohort-table-wrap"></div>
    </div>
  </section>

  <section id="tab-audit" class="tab-panel">
    <div class="kpi-grid" id="audit-kpis"></div>
    <div class="grid-2">
      <div class="card">
        <h2>Regras SMARTS/SMIRKS Ativas por Via</h2>
        <p class="card-sub">Proveniência de <code>outputs/reports/loaded_rules_audit.json</code></p>
        <div class="table-wrap" id="audit-rules-table"></div>
      </div>
      <div class="card">
        <h2>Integração Offline das Bases Locais</h2>
        <p class="card-sub">Resumo de <code>outputs/reports/data_audit_report.json</code></p>
        <div class="table-wrap" id="audit-sources-table"></div>
      </div>
    </div>
    <div class="card" id="audit-evolution-card" style="display:none;">
      <h2>Evolução Incremental do Modelo (Antes vs. Depois)</h2>
      <p class="card-sub" id="audit-evolution-sub"></p>
      <div class="table-wrap" id="audit-evolution-table"></div>
    </div>
  </section>
</main>

<footer>
  ABCChem 2026 — Risk inference in dynamic chemical systems: computational modeling of environmental transformations and emerging ecotoxicity. Artefato HTML estático gerado por <code>scripts/build_interactive_html.py</code>.
</footer>

<div class="tooltip-float" id="tooltip"></div>

<script id="dashboard-data" type="application/json">__PAYLOAD_JSON__</script>
<script>
(function() {
  const DATA = JSON.parse(document.getElementById("dashboard-data").textContent);
  const RISK_COLORS = {
    CRITICAL: "#dc2626",
    HIGH: "#ea580c",
    MODERATE: "#d99f06",
    LOW: "#16a34a",
    UNDETERMINED: "#64748b"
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

  const state = {
    cohortExplorer: "Todas",
    riskFilter: "ALL",
    searchText: "",
    selectedCompoundId: null,
    selectedNodeId: "N000",
    selectedEdgeIdx: null,
    zoom: 1.0,
    cohortOverview: "Todas",
    parityMode: "both"
  };

  const tooltipEl = document.getElementById("tooltip");
  function showTip(evt, html) {
    tooltipEl.innerHTML = html;
    tooltipEl.style.display = "block";
    const x = Math.min(window.innerWidth - 320, evt.clientX + 14);
    const y = Math.min(window.innerHeight - 140, evt.clientY + 14);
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
    return typeof v === "number" && isFinite(v) ? v.toFixed(d) : "N/A";
  }

  function riskBadge(r) {
    const k = r || "UNDETERMINED";
    return `<span class="risk-badge risk-${esc(k)}">${esc(k)}</span>`;
  }

  function switchTab(tabId) {
    document.querySelectorAll(".tab-btn").forEach(b => b.classList.toggle("active", b.dataset.tab === tabId));
    document.querySelectorAll(".tab-panel").forEach(p => p.classList.toggle("active", p.id === tabId));
  }

  document.querySelectorAll(".tab-btn").forEach(btn => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });

  function renderHeaderAndOverview() {
    const s = DATA.summary;
    const bench = DATA.benchmark;
    const comm = bench.committee || {};
    const indiv = bench.individual_models || {};

    const cohortSummary = s.incremental_batch_count > 0
      ? `${s.total_compounds} compostos (${s.pilot_ccd_count} Piloto + ${s.cts_expansion_count} CTS + ${s.incremental_batch_count} Incremental)`
      : `${s.total_compounds} compostos (${s.pilot_ccd_count} Piloto + ${s.cts_expansion_count} Expansão)`;

    document.getElementById("header-badges").innerHTML = [
      `${s.qsar_compounds.toLocaleString("pt-BR")} compostos ECOTOX 48 h`,
      `${s.total_active_rules} regras SMARTS/SMIRKS`,
      cohortSummary,
      `${s.total_nodes} nós · ${s.total_edges} arestas`
    ].map(t => `<span class="hbadge">${esc(t)}</span>`).join("");

    const candidateModels = [
      { name: "Comitê Calibrado", data: comm },
      { name: "Bayesian Ridge", data: indiv.bayesian_ridge_meta },
      { name: "GNN (GINEConv)", data: indiv.gnn },
      { name: "Random Forest", data: indiv.random_forest },
      { name: "LightGBM", data: indiv.gradient_boosting },
      { name: "DNN (PyTorch)", data: indiv.dnn }
    ].filter(m => m.data && m.data.test_metrics && typeof m.data.test_metrics.r2 === "number");
    candidateModels.sort((a, b) => b.data.test_metrics.r2 - a.data.test_metrics.r2);
    const bestM = candidateModels[0] || { name: "N/A", data: { test_metrics: {} } };

    const kpis = [
      { l: "Dataset ECOTOX 48 h", v: s.qsar_compounds.toLocaleString("pt-BR"), sub: `${s.ecotox_unique_rows.toLocaleString("pt-BR")} registros deduplicados` },
      { l: "Melhor R² Held-Out", v: fmt(bestM.data.test_metrics.r2, 3), sub: `${bestM.name} (RMSE = ${fmt(bestM.data.test_metrics.rmse, 3)})` },
      { l: "Cobertura IC 95% (Comitê)", v: fmt(comm.test_uq_metrics && comm.test_uq_metrics.picp, 3), sub: `Alvo nominal 0.950 (escala = ${fmt(comm.calibration_scale, 3)})` },
      { l: "Regras SMARTS/SMIRKS", v: s.total_active_rules, sub: `${s.cts_photolysis_rules} fotólise CTS + ${s.cts_hydrolysis_rules} hidrólise CTS` },
      { l: "Coorte Avaliada", v: `${s.total_compounds}`, sub: `${s.pilot_ccd_count} Piloto + ${s.cts_expansion_count} CTS + ${s.incremental_batch_count} Inc.` },
      { l: "Escaladas de Risco GHS/EPA", v: `${s.total_escalations}/${s.total_compounds}`, sub: `Sem TPs: ${s.zero_tp_compounds.length} (${s.zero_tp_compounds.slice(0, 3).join(", ")}${s.zero_tp_compounds.length > 3 ? "…" : ""})` }
    ];
    document.getElementById("overview-kpis").innerHTML = kpis.map(k =>
      `<div class="kpi-card"><div class="kpi-label">${esc(k.l)}</div><div class="kpi-val">${esc(k.v)}</div><div class="kpi-sub">${esc(k.sub)}</div></div>`
    ).join("");

    const nTest = comm.test_metrics ? Math.round(comm.test_metrics.n_samples) : 0;
    document.getElementById("bench-sub").textContent =
      `Avaliação held-out (n_test = ${nTest}) em pLC50 (−log10 mol/L) para Daphnia magna 48 h`;

    const models = [
      { label: "Bayesian Ridge", data: indiv.bayesian_ridge_meta },
      { label: "LightGBM", data: indiv.gradient_boosting },
      { label: "Random Forest", data: indiv.random_forest },
      { label: "Comitê Calib.", data: comm },
      { label: "DNN (MC)", data: indiv.dnn },
      { label: "GNN (MC)", data: indiv.gnn }
    ].filter(m => m.data && m.data.test_metrics);

    renderPerformanceSvg(models);
    renderUqSvg(models);
    renderBenchTable(models);
    renderParitySvg();
  }

  function renderPerformanceSvg(models) {
    const W = 620, H = 310, ml = 46, mr = 18, mt = 32, mb = 56;
    const pw = W - ml - mr, ph = H - mt - mb;
    const ymax = 1.8;
    const sy = v => mt + ph - (Math.max(0, v) / ymax) * ph;
    let svg = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;">`;
    [0, 0.5, 1.0, 1.5].forEach(t => {
      const y = sy(t);
      svg += `<line x1="${ml}" y1="${y}" x2="${W - mr}" y2="${y}" stroke="#e2e8f0" stroke-width="1"/>`;
      svg += `<text x="${ml - 8}" y="${y + 4}" text-anchor="end" font-size="11" fill="#475569">${t.toFixed(1)}</text>`;
    });
    svg += `<line x1="${ml}" y1="${mt}" x2="${ml}" y2="${mt + ph}" stroke="#475569" stroke-width="1.5"/>`;
    svg += `<line x1="${ml}" y1="${mt + ph}" x2="${W - mr}" y2="${mt + ph}" stroke="#475569" stroke-width="1.5"/>`;

    const metrics = [
      { k: "rmse", n: "RMSE (↓)", c: "#2563eb" },
      { k: "mae", n: "MAE (↓)", c: "#0ea5e9" },
      { k: "r2", n: "R² (↑)", c: "#10b981" }
    ];
    let lx = ml + 10;
    metrics.forEach(m => {
      svg += `<rect x="${lx}" y="6" width="11" height="11" rx="2" fill="${m.c}"/>`;
      svg += `<text x="${lx + 15}" y="15" font-size="11" font-weight="600" fill="#334155">${m.n}</text>`;
      lx += 95;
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
        const tip = `<b>${esc(m.label)}</b><br>${met.n}: <b>${val.toFixed(3)}</b>`;
        svg += `<rect x="${bx.toFixed(1)}" y="${by.toFixed(1)}" width="${bw.toFixed(1)}" height="${bh.toFixed(1)}" rx="3" fill="${met.c}" class="tip-target" data-tip="${esc(tip)}"/>`;
        svg += `<text x="${(bx + bw / 2).toFixed(1)}" y="${(by - 4).toFixed(1)}" text-anchor="middle" font-size="9.5" font-weight="700" fill="#0f172a">${val.toFixed(2)}</text>`;
      });
      svg += `<text x="${cx.toFixed(1)}" y="${mt + ph + 18}" text-anchor="middle" font-size="10.5" font-weight="600" fill="#0f172a">${esc(m.label)}</text>`;
    });
    svg += `</svg>`;
    const host = document.getElementById("chart-qsar-perf");
    host.innerHTML = svg;
    bindSvgTips(host);
  }

  function renderUqSvg(models) {
    const W = 620, H = 310, ml = 46, mr = 18, mt = 32, mb = 56;
    const pw = W - ml - mr, ph = H - mt - mb;
    const sy = v => mt + ph - Math.min(1.05, Math.max(0, v)) * ph;
    let svg = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;">`;
    [0, 0.25, 0.5, 0.75, 1.0].forEach(t => {
      const y = sy(t);
      svg += `<line x1="${ml}" y1="${y}" x2="${W - mr}" y2="${y}" stroke="#e2e8f0" stroke-width="1"/>`;
      svg += `<text x="${ml - 8}" y="${y + 4}" text-anchor="end" font-size="11" fill="#475569">${t.toFixed(2)}</text>`;
    });
    const y95 = sy(0.95);
    svg += `<line x1="${ml}" y1="${y95}" x2="${W - mr}" y2="${y95}" stroke="#dc2626" stroke-width="1.8" stroke-dasharray="6,4"/>`;
    svg += `<text x="${W - mr - 4}" y="${y95 - 5}" text-anchor="end" font-size="10" font-weight="700" fill="#dc2626">Alvo nominal 0.95</text>`;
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
      const tip = `<b>${esc(m.label)}</b><br>PICP (95%): <b>${picp.toFixed(3)}</b><br>MPIW: <b>${mpiw.toFixed(3)}</b>`;
      svg += `<rect x="${bx.toFixed(1)}" y="${by.toFixed(1)}" width="${bw.toFixed(1)}" height="${bh.toFixed(1)}" rx="4" fill="${col}" class="tip-target" data-tip="${esc(tip)}"/>`;
      svg += `<text x="${cx.toFixed(1)}" y="${Math.min(by - 5, picp >= 0.9 ? y95 - 5 : by - 5).toFixed(1)}" text-anchor="middle" font-size="10" font-weight="700" fill="#0f172a">${picp.toFixed(3)}</text>`;
      if (bh > 34) {
        svg += `<text x="${cx.toFixed(1)}" y="${(by + 16).toFixed(1)}" text-anchor="middle" font-size="9" font-weight="700" fill="#ffffff">MPIW</text>`;
        svg += `<text x="${cx.toFixed(1)}" y="${(by + 28).toFixed(1)}" text-anchor="middle" font-size="9.5" font-weight="700" fill="#ffffff">${mpiw.toFixed(2)}</text>`;
      }
      svg += `<text x="${cx.toFixed(1)}" y="${mt + ph + 18}" text-anchor="middle" font-size="10.5" font-weight="600" fill="#0f172a">${esc(m.label)}</text>`;
    });
    svg += `</svg>`;
    const host = document.getElementById("chart-qsar-uq");
    host.innerHTML = svg;
    bindSvgTips(host);
  }

  function renderBenchTable(models) {
    let html = `<table><thead><tr><th>Modelo</th><th>RMSE</th><th>MAE</th><th>R²</th><th>PICP (95%)</th><th>MPIW</th><th>N_test</th></tr></thead><tbody>`;
    models.forEach(m => {
      const tm = m.data.test_metrics || {};
      const uq = m.data.test_uq_metrics || {};
      html += `<tr><td><b>${esc(m.label)}</b></td><td>${fmt(tm.rmse, 3)}</td><td>${fmt(tm.mae, 3)}</td><td>${fmt(tm.r2, 3)}</td><td>${fmt(uq.picp, 3)}</td><td>${fmt(uq.mpiw, 3)}</td><td>${Math.round(tm.n_samples || 0)}</td></tr>`;
    });
    html += `</tbody></table>`;
    document.getElementById("bench-table-wrap").innerHTML = html;
  }

  function renderParitySvg() {
    const W = 580, H = 370, ml = 52, mr = 20, mt = 18, mb = 44;
    const pw = W - ml - mr, ph = H - mt - mb;
    const pmin = 2.0, pmax = 9.2;
    const sx = v => ml + ((v - pmin) / (pmax - pmin)) * pw;
    const sy = v => mt + ph - ((v - pmin) / (pmax - pmin)) * ph;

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
        const tip = `<b>${esc(c.name)}</b> (ECOTOX Exp.)<br>Exp. pLC50: <b>${c.ecotox_experimental_pLC50.toFixed(2)}</b><br>Comitê: <b>${c.g0_plc50.toFixed(2)} &plusmn; ${fmt(c.g0_std, 2)}</b>`;
        svg += `<polygon points="${cx},${cy - 5.5} ${cx + 5.5},${cy} ${cx},${cy + 5.5} ${cx - 5.5},${cy}" fill="#0d9488" stroke="#0f172a" stroke-width="1" class="tip-target" data-tip="${esc(tip)}"/>`;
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
        const tip = `<b>${esc(c.name)}</b> (US EPA T.E.S.T.)<br>T.E.S.T. pLC50: <b>${c.test_daphnia_48h_pLC50.toFixed(2)}</b><br>Comitê: <b>${c.g0_plc50.toFixed(2)} &plusmn; ${fmt(c.g0_std, 2)}</b>`;
        svg += `<circle cx="${cx}" cy="${cy}" r="5.5" fill="${col}" stroke="#0f172a" stroke-width="1.2" class="tip-target" data-tip="${esc(tip)}"/>`;
      });
    }
    svg += `<text x="${ml + pw / 2}" y="${H - 8}" text-anchor="middle" font-size="11" font-weight="700" fill="#334155">Referência 48 h pLC50 (−log10 mol/L)</text>`;
    svg += `<text x="14" y="${mt + ph / 2}" text-anchor="middle" font-size="11" font-weight="700" fill="#334155" transform="rotate(-90 14 ${mt + ph / 2})">Comitê pLC50</text>`;
    svg += `</svg>`;
    const host = document.getElementById("chart-parity");
    host.innerHTML = svg;
    bindSvgTips(host);
  }

  function bindSvgTips(container) {
    container.querySelectorAll(".tip-target").forEach(el => {
      el.addEventListener("mousemove", e => showTip(e, el.getAttribute("data-tip")));
      el.addEventListener("mouseleave", hideTip);
    });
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

  function getFilteredExplorerCompounds() {
    const q = state.searchText.trim().toLowerCase();
    return DATA.compounds.filter(c => {
      if (state.cohortExplorer !== "Todas" && c.cohort !== state.cohortExplorer) return false;
      if (state.riskFilter === "ESCALATED" && !c.risk_escalated) return false;
      if (state.riskFilter === "NO_TP" && c.has_tps) return false;
      if (["CRITICAL", "HIGH", "MODERATE", "LOW"].includes(state.riskFilter)) {
        if ((c.risk_counts[state.riskFilter] || 0) === 0) return false;
      }
      if (q) {
        const hay = `${c.name} ${c.casrn || ""} ${c.dtxsid || ""} ${c.smiles || ""}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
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
      listEl.innerHTML = `<div style="padding:12px;font-size:0.84rem;color:var(--text-soft);">Nenhum composto corresponde aos filtros atuais.</div>`;
      renderSelectedCompound();
      return;
    }
    listEl.innerHTML = items.map(c => {
      const act = c.id === state.selectedCompoundId ? "active" : "";
      const expTag = c.cohort === "Expansão CTS" ? `<span class="tag-exp">EXP</span>` : (c.cohort === "Expansão Incremental" ? `<span class="tag-inc">INC</span>` : "");
      const noTpTag = !c.has_tps ? `<span class="tag-notp">0 TPs</span>` : "";
      return `<div class="compound-item ${act}" data-cid="${esc(c.id)}">
        <div class="ci-top"><span>${esc(c.name)} ${expTag} ${noTpTag}</span>${riskBadge(c.peak_tp_risk || c.g0_risk)}</div>
        <div class="ci-meta"><span>CAS: ${esc(c.casrn || "N/A")}</span><span>${c.n_nodes} ${c.n_nodes === 1 ? "nó" : "nós"} · ${c.n_edges} ${c.n_edges === 1 ? "aresta" : "arestas"}</span></div>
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

  function renderSelectedCompound() {
    const comp = DATA.compounds.find(c => c.id === state.selectedCompoundId);
    if (!comp) {
      document.getElementById("sel-title").textContent = "Nenhum composto selecionado";
      document.getElementById("sel-subtitle").textContent = "";
      document.getElementById("sel-badges").innerHTML = "";
      document.getElementById("sel-kpis").innerHTML = "";
      document.getElementById("sel-notp-banner").innerHTML = "";
      document.getElementById("graph-svg-container").innerHTML = "";
      document.getElementById("inspector-panel").innerHTML = "";
      document.getElementById("sel-nodes-table").innerHTML = "";
      document.getElementById("sel-edges-table").innerHTML = "";
      return;
    }

    document.getElementById("sel-title").textContent = comp.name;
    document.getElementById("sel-subtitle").textContent =
      `CASRN: ${comp.casrn || "N/A"} | DTXSID: ${comp.dtxsid || "N/A"} | InChIKey: ${comp.inchikey || "N/A"}`;

    document.getElementById("sel-badges").innerHTML = [
      `<span class="pill-btn active" style="cursor:default;">${esc(comp.cohort)}</span>`,
      riskBadge(comp.g0_risk),
      comp.risk_escalated ? `<span class="risk-badge risk-CRITICAL">Escalada GHS/EPA (${comp.g0_risk} &rarr; ${comp.peak_tp_risk})</span>` : ""
    ].join("");

    const kpis = [
      { l: "Nós / Arestas", v: `${comp.n_nodes} / ${comp.n_edges}`, sub: comp.has_tps ? `${comp.n_nodes - 1} metabólitos gerados` : "Apenas precursor" },
      { l: "Precursor (G0)", v: `${fmt(comp.g0_plc50, 2)} ± ${fmt(comp.g0_std, 2)}`, sub: `LC50 = ${fmt(comp.g0_lc50, 2)} mg/L (${comp.g0_risk})` },
      {
        l: comp.has_tps ? "Metabólito de Pico" : "Produtos de Transformação",
        v: comp.has_tps ? `${fmt(comp.peak_tp_plc50, 2)}` : "0 TPs",
        sub: comp.has_tps ? `ΔpLC50 = ${comp.delta_plc50 >= 0 ? "+" : ""}${fmt(comp.delta_plc50, 2)} (${comp.peak_tp_risk})` : "Sem rotas ativas nos dados atuais"
      },
      {
        l: "Referências 48 h",
        v: comp.ecotox_experimental_pLC50 != null ? `ECOTOX ${fmt(comp.ecotox_experimental_pLC50, 2)}` : "ECOTOX N/A",
        sub: comp.test_daphnia_48h_pLC50 != null ? `US EPA T.E.S.T.: ${fmt(comp.test_daphnia_48h_pLC50, 2)}` : "US EPA T.E.S.T.: N/A"
      }
    ];
    document.getElementById("sel-kpis").innerHTML = kpis.map(k =>
      `<div class="kpi-card" style="padding:12px 14px;"><div class="kpi-label">${esc(k.l)}</div><div class="kpi-val" style="font-size:1.28rem;">${esc(k.v)}</div><div class="kpi-sub">${esc(k.sub)}</div></div>`
    ).join("");

    document.getElementById("sel-notp-banner").innerHTML = !comp.has_tps
      ? `<div class="alert-notp"><strong>Sem produtos de transformação comprovados:</strong> <b>${esc(comp.name)}</b> possui apenas o composto precursor (<code>1 nó / 0 arestas / 0 TPs</code>) nos dados atuais do US EPA CTS e sob as ${DATA.summary.total_active_rules} regras SMARTS/SMIRKS ativas. Nenhuma rota ou metabólito foi inventado.</div>`
      : "";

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
      const tip = `<b>${esc(e.source)} &rarr; ${esc(e.target)}</b><br>Via: ${esc(e.pathway_type)}<br>Regra: ${esc(e.rule_name)}<br>p = ${fmt(e.step_prob_mean, 2)}${e.cts_production_pct != null ? `<br>CTS production: ${e.cts_production_pct}%` : ""}`;
      svg += `<path d="M ${x1.toFixed(1)} ${y1.toFixed(1)} Q ${mx.toFixed(1)} ${my.toFixed(1)} ${x2.toFixed(1)} ${y2.toFixed(1)}" fill="none" stroke="${col}" stroke-width="${isSel ? 3.8 : 2}" opacity="${isSel ? 1 : 0.78}" marker-end="url(#arr-${e.pathway_type})" style="cursor:pointer;" class="edge-hit tip-target" data-eidx="${idx}" data-tip="${esc(tip)}"/>`;
      if (comp.edges.length <= 16 || isSel) {
        svg += `<text x="${mx.toFixed(1)}" y="${(my - 4).toFixed(1)}" text-anchor="middle" font-size="9.5" font-weight="700" fill="${col}">${esc(e.pathway_type.slice(0, 5))} (${fmt(e.step_prob_mean, 2)})</text>`;
      }
    });

    comp.nodes.forEach(n => {
      const p = pos[n.id];
      if (!p) return;
      const col = RISK_COLORS[n.risk_level] || "#64748b";
      const isSel = state.selectedNodeId === n.id && state.selectedEdgeIdx === null;
      const shortLbl = n.generation === 0 ? comp.name : n.id;
      const tip = `<b>${esc(n.label)}</b> (${esc(n.id)} · G${n.generation})<br>pLC50: <b>${fmt(n.plc50_pred, 2)} &plusmn; ${fmt(n.uncertainty_std, 2)}</b><br>LC50: <b>${fmt(n.lc50_pred, 2)} mg/L</b> (${esc(n.risk_level)})<br>Pathway P: ${fmt(n.pathway_prob, 2)}`;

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
          <div class="kv-k">Via</div><div class="kv-v"><b>${esc(e.pathway_type)}</b> (G${e.generation})</div>
          <div class="kv-k">Rule ID</div><div class="kv-v"><span class="mono">${esc(e.rule_id)}</span></div>
          <div class="kv-k">Regra</div><div class="kv-v">${esc(e.rule_name)}</div>
          <div class="kv-k">Prob. Bayesiana</div><div class="kv-v"><b>${fmt(e.step_prob_mean, 3)}</b> [${fmt(e.step_prob_ci_low, 3)}, ${fmt(e.step_prob_ci_high, 3)}]</div>
          <div class="kv-k">CTS Production</div><div class="kv-v">${e.cts_production_pct != null ? `${e.cts_production_pct}% (média empírica CTS)` : "N/A (regra BioTransformer)"}</div>
          <div class="kv-k">Origem</div><div class="kv-v">${src ? `${esc(src.label)} (pLC50 ${fmt(src.plc50_pred, 2)})` : esc(e.source)}</div>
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
        <h3 style="margin:0;">Nó ${esc(n.id)} (G${n.generation})</h3>
        ${riskBadge(n.risk_level)}
      </div>
      <div class="mol-canvas">${renderMolecule2DSvg(n.inchikey)}</div>
      <div class="kv-list">
        <div class="kv-k">Rótulo</div><div class="kv-v"><b>${esc(n.label)}</b></div>
        <div class="kv-k">pLC50 (&plusmn;&sigma;)</div><div class="kv-v"><b>${fmt(n.plc50_pred, 3)} &plusmn; ${fmt(n.uncertainty_std, 3)}</b></div>
        <div class="kv-k">IC 95% pLC50</div><div class="kv-v">[${fmt(n.ci_low, 2)}, ${fmt(n.ci_high, 2)}]</div>
        <div class="kv-k">LC50 (mg/L)</div><div class="kv-v"><b>${fmt(n.lc50_pred, 3)} mg/L</b></div>
        <div class="kv-k">Prob. Rota</div><div class="kv-v">${fmt(n.pathway_prob, 3)} [${fmt(n.pathway_prob_ci_low, 3)}, ${fmt(n.pathway_prob_ci_high, 3)}]</div>
        <div class="kv-k">MW / LogP</div><div class="kv-v">${fmt(n.mw, 1)} Da / ${fmt(n.logp, 2)}</div>
        <div class="kv-k">TPSA / pKa</div><div class="kv-v">${fmt(n.tpsa, 1)} Å² / ${n.pka != null ? fmt(n.pka, 2) : "N/A"}</div>
        <div class="kv-k">WS / CTS WS</div><div class="kv-v">${n.ws != null ? n.ws.toExponential(2) + " mol/L" : "N/A"} / ${n.cts_ws_mg_L != null ? fmt(n.cts_ws_mg_L, 2) + " mg/L" : "N/A"}</div>
        <div class="kv-k">InChIKey</div><div class="kv-v"><span class="mono">${esc(n.inchikey)}</span></div>
        <div class="kv-k">SMILES</div><div class="kv-v"><span class="mono">${esc(n.smiles)}</span></div>
      </div>
    `;
  }

  function renderCompoundTables(comp) {
    let nh = `<table><thead><tr><th>ID</th><th>Gen</th><th>Rótulo</th><th>pLC50 &plusmn; &sigma;</th><th>LC50 (mg/L)</th><th>Prob.</th><th>Risco</th></tr></thead><tbody>`;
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
      et.innerHTML = `<div style="padding:14px;font-size:0.84rem;color:var(--text-soft);">0 arestas registradas — apenas o composto precursor está presente nos dados atuais.</div>`;
      return;
    }
    let eh = `<table><thead><tr><th>Rota</th><th>Via</th><th>Regra</th><th>Prob.</th><th>CTS Prod.</th></tr></thead><tbody>`;
    comp.edges.forEach((e, idx) => {
      const sel = state.selectedEdgeIdx === idx ? "selected-row" : "";
      eh += `<tr class="clickable ${sel}" data-eidx="${idx}"><td><b>${esc(e.source)} &rarr; ${esc(e.target)}</b></td><td>${esc(e.pathway_type)}</td><td>${esc(e.rule_name)}</td><td>${fmt(e.step_prob_mean, 2)}</td><td>${e.cts_production_pct != null ? e.cts_production_pct + "%" : "N/A"}</td></tr>`;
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

  document.getElementById("cohort-filter-btns").querySelectorAll("button").forEach(btn => {
    btn.addEventListener("click", () => {
      state.cohortExplorer = btn.dataset.cohort;
      document.getElementById("cohort-filter-btns").querySelectorAll("button").forEach(b => b.classList.toggle("active", b === btn));
      renderExplorerList();
    });
  });
  document.getElementById("risk-filter").addEventListener("change", e => {
    state.riskFilter = e.target.value;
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

  function openCompoundInExplorer(cid) {
    state.cohortExplorer = "Todas";
    state.riskFilter = "ALL";
    state.searchText = "";
    state.selectedCompoundId = cid;
    state.selectedNodeId = "N000";
    state.selectedEdgeIdx = null;
    state.zoom = 1.0;
    document.getElementById("risk-filter").value = "ALL";
    document.getElementById("search-input").value = "";
    document.getElementById("cohort-filter-btns").querySelectorAll("button").forEach(b =>
      b.classList.toggle("active", b.dataset.cohort === "Todas")
    );
    renderExplorerList();
    switchTab("tab-explorer");
  }

  function renderCohortPanorama() {
    const items = DATA.compounds.filter(c => state.cohortOverview === "Todas" || c.cohort === state.cohortOverview);
    const nTp = items.filter(c => c.has_tps).length;
    const nNoTp = items.length - nTp;
    const nEsc = items.filter(c => c.risk_escalated).length;
    const totNodes = items.reduce((a, c) => a + c.n_nodes, 0);
    const totEdges = items.reduce((a, c) => a + c.n_edges, 0);

    document.getElementById("cohort-kpis").innerHTML = [
      { l: "Compostos Filtrados", v: items.length, sub: state.cohortOverview },
      { l: "Com TPs / Sem TPs", v: `${nTp} / ${nNoTp}`, sub: nNoTp ? items.filter(c => !c.has_tps).map(c => c.name).join(", ") : "Todos com rotas ativas" },
      { l: "Escaladas de Risco", v: nEsc, sub: "Aumento de classe GHS/EPA em TPs" },
      { l: "Nós / Arestas Totais", v: `${totNodes} / ${totEdges}`, sub: "Espaço químico da seleção" }
    ].map(k =>
      `<div class="kpi-card"><div class="kpi-label">${esc(k.l)}</div><div class="kpi-val">${esc(k.v)}</div><div class="kpi-sub">${esc(k.sub)}</div></div>`
    ).join("");

    renderCohortBarsSvg(items);
    renderCohortShiftSvg(items);
    renderPathwaysSvg(items);
    renderPhyschemSvg(items);
    renderCohortTable(items);
  }

  function renderCohortBarsSvg(items) {
    const sorted = [...items].sort((a, b) => b.n_nodes - a.n_nodes || b.n_edges - a.n_edges);
    const rowH = 22, ml = 155, mr = 75, mt = 14, mb = 28;
    const W = 620, H = Math.max(200, mt + mb + sorted.length * rowH);
    const pw = W - ml - mr;
    const maxN = Math.max(10, ...sorted.map(c => c.n_nodes));
    let svg = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;">`;
    sorted.forEach((c, i) => {
      const y = mt + i * rowH;
      const lbl = c.name.length > 21 ? c.name.slice(0, 19) + "…" : c.name;
      svg += `<text x="${ml - 8}" y="${y + 14}" text-anchor="end" font-size="10.5" font-weight="600" fill="${c.cohort === "Expansão CTS" ? "#1d4ed8" : "#0f172a"}" style="cursor:pointer;" class="jump-comp" data-cid="${esc(c.id)}">${esc(lbl)}</text>`;
      let x = ml;
      ["CRITICAL", "HIGH", "MODERATE", "LOW"].forEach(rk => {
        const cnt = c.risk_counts[rk] || 0;
        if (!cnt) return;
        const bw = (cnt / maxN) * pw;
        const tip = `<b>${esc(c.name)}</b> (${esc(c.cohort)})<br>${rk}: <b>${cnt}</b> nós<br>Total: ${c.n_nodes} nós, ${c.n_edges} arestas`;
        svg += `<rect x="${x.toFixed(1)}" y="${y + 4}" width="${Math.max(2, bw).toFixed(1)}" height="13" fill="${RISK_COLORS[rk]}" style="cursor:pointer;" class="jump-comp tip-target" data-cid="${esc(c.id)}" data-tip="${esc(tip)}"/>`;
        x += bw;
      });
      svg += `<text x="${(x + 6).toFixed(1)}" y="${y + 14}" font-size="10" fill="#475569">${c.n_nodes}n / ${c.n_edges}e</text>`;
    });
    svg += `</svg>`;
    const host = document.getElementById("chart-cohort-bars");
    host.innerHTML = svg;
    bindSvgTips(host);
    host.querySelectorAll(".jump-comp").forEach(el => el.addEventListener("click", () => openCompoundInExplorer(el.dataset.cid)));
  }

  function renderCohortShiftSvg(items) {
    const tItems = items.filter(c => c.has_tps && c.delta_plc50 != null).sort((a, b) => b.delta_plc50 - a.delta_plc50);
    const rowH = 22, ml = 155, mr = 70, mt = 14, mb = 32;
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
      const lbl = c.name.length > 21 ? c.name.slice(0, 19) + "…" : c.name;
      const xg0 = sx(c.g0_plc50), xtp = sx(c.peak_tp_plc50);
      const lcol = c.delta_plc50 > 0.05 ? "#dc2626" : c.delta_plc50 < -0.05 ? "#16a34a" : "#64748b";
      const tip = `<b>${esc(c.name)}</b><br>G0: ${fmt(c.g0_plc50, 2)} (${c.g0_risk})<br>Pico TP: ${fmt(c.peak_tp_plc50, 2)} (${c.peak_tp_risk})<br>&Delta;pLC50: <b>${c.delta_plc50 >= 0 ? "+" : ""}${fmt(c.delta_plc50, 2)}</b>`;
      svg += `<text x="${ml - 8}" y="${y + 3}" text-anchor="end" font-size="10.5" font-weight="600" fill="${c.cohort === "Expansão CTS" ? "#1d4ed8" : "#0f172a"}" style="cursor:pointer;" class="jump-comp" data-cid="${esc(c.id)}">${esc(lbl)}</text>`;
      svg += `<line x1="${xg0}" y1="${y}" x2="${xtp}" y2="${y}" stroke="${lcol}" stroke-width="3" class="tip-target" data-tip="${esc(tip)}"/>`;
      svg += `<circle cx="${xg0}" cy="${y}" r="4.5" fill="#ffffff" stroke="${RISK_COLORS[c.g0_risk]}" stroke-width="2" class="tip-target" data-tip="${esc(tip)}"/>`;
      svg += `<circle cx="${xtp}" cy="${y}" r="5" fill="${RISK_COLORS[c.peak_tp_risk]}" stroke="#0f172a" stroke-width="1" style="cursor:pointer;" class="jump-comp tip-target" data-cid="${esc(c.id)}" data-tip="${esc(tip)}"/>`;
      svg += `<text x="${W - mr + 6}" y="${y + 3}" font-size="10" font-weight="700" fill="${lcol}">${c.delta_plc50 >= 0 ? "+" : ""}${c.delta_plc50.toFixed(2)}</text>`;
    });
    svg += `</svg>`;
    const host = document.getElementById("chart-cohort-shift");
    host.innerHTML = svg;
    bindSvgTips(host);
    host.querySelectorAll(".jump-comp").forEach(el => el.addEventListener("click", () => openCompoundInExplorer(el.dataset.cid)));
  }

  function renderPathwaysSvg(items) {
    const pwOrder = [
      ["envmicro", "ENVMICRO"],
      ["photolysis", "Direct Photolysis"],
      ["oxidation", "Oxidation"],
      ["hydrolysis", "Hydrolysis"]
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
    const W = 600, H = 240, ml = 130, mr = 105, mt = 18, mb = 24;
    const pw = W - ml - mr;
    const slot = (H - mt - mb) / pwOrder.length;
    let svg = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;">`;
    pwOrder.forEach(([k, lbl], i) => {
      const s = stats[k];
      const y = mt + i * slot + 10;
      svg += `<text x="${ml - 10}" y="${y + 17}" text-anchor="end" font-size="11.5" font-weight="700" fill="#0f172a">${lbl}</text>`;
      let x = ml;
      ["CRITICAL", "HIGH", "MODERATE", "LOW"].forEach(rk => {
        const cnt = s[rk];
        if (!cnt) return;
        const bw = (cnt / maxV) * pw;
        const tip = `<b>${lbl}</b><br>${rk}: <b>${cnt}</b> arestas<br>Total: ${s.tot} (G1: ${s.g1}, G2: ${s.g2})`;
        svg += `<rect x="${x.toFixed(1)}" y="${y}" width="${Math.max(2, bw).toFixed(1)}" height="24" fill="${RISK_COLORS[rk]}" class="tip-target" data-tip="${esc(tip)}"/>`;
        x += bw;
      });
      svg += `<text x="${(x + 8).toFixed(1)}" y="${y + 16}" font-size="10.5" font-weight="700" fill="#334155">${s.tot} (G1:${s.g1}, G2:${s.g2})</text>`;
    });
    svg += `</svg>`;
    const host = document.getElementById("chart-pathways");
    host.innerHTML = svg;
    bindSvgTips(host);
  }

  function renderPhyschemSvg(items) {
    const W = 600, H = 260, ml = 46, mr = 18, mt = 16, mb = 36;
    const pw = W - ml - mr, ph = H - mt - mb;
    const sx = mw => ml + (Math.min(500, Math.max(0, mw)) / 500) * pw;
    const sy = lp => mt + ph - ((Math.min(7.5, Math.max(-3, lp)) + 3) / 10.5) * ph;
    let svg = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;">`;
    [0, 100, 200, 300, 400, 500].forEach(t => {
      const gx = sx(t);
      svg += `<line x1="${gx}" y1="${mt}" x2="${gx}" y2="${mt + ph}" stroke="#e2e8f0" stroke-width="1"/>`;
      svg += `<text x="${gx}" y="${mt + ph + 15}" text-anchor="middle" font-size="10" fill="#475569">${t}</text>`;
    });
    [-2, 0, 2, 4, 6].forEach(t => {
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
        const tip = `<b>${esc(c.name)}</b> · ${esc(n.id)} (G${n.generation})<br>MW: ${fmt(n.mw, 1)} Da | LogP: ${fmt(n.logp, 2)}<br>pLC50: ${fmt(n.plc50_pred, 2)} (${esc(n.risk_level)})`;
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

  function renderCohortTable(items) {
    let html = `<table><thead><tr><th>Composto</th><th>Coorte</th><th>CASRN</th><th>Nós / Arestas</th><th>Risco G0</th><th>pLC50 G0</th><th>Pico TP</th><th>&Delta;pLC50</th><th>ECOTOX Exp.</th><th>T.E.S.T.</th></tr></thead><tbody>`;
    items.forEach(c => {
      html += `<tr class="clickable jump-comp" data-cid="${esc(c.id)}">
        <td><b>${esc(c.name)}</b>${!c.has_tps ? ` <span class="tag-notp">0 TPs</span>` : ""}</td>
        <td>${esc(c.cohort)}</td>
        <td>${esc(c.casrn || "N/A")}</td>
        <td>${c.n_nodes} / ${c.n_edges}</td>
        <td>${riskBadge(c.g0_risk)}</td>
        <td>${fmt(c.g0_plc50, 2)}</td>
        <td>${c.has_tps ? `${fmt(c.peak_tp_plc50, 2)} ${riskBadge(c.peak_tp_risk)}` : "—"}</td>
        <td>${c.delta_plc50 != null ? `${c.delta_plc50 >= 0 ? "+" : ""}${c.delta_plc50.toFixed(2)}` : "—"}</td>
        <td>${fmt(c.ecotox_experimental_pLC50, 2)}</td>
        <td>${fmt(c.test_daphnia_48h_pLC50, 2)}</td>
      </tr>`;
    });
    html += `</tbody></table>`;
    const wrap = document.getElementById("cohort-table-wrap");
    wrap.innerHTML = html;
    wrap.querySelectorAll(".jump-comp").forEach(tr => tr.addEventListener("click", () => openCompoundInExplorer(tr.dataset.cid)));
  }

  document.getElementById("cohort-overview-btns").querySelectorAll("button").forEach(btn => {
    btn.addEventListener("click", () => {
      state.cohortOverview = btn.dataset.cohort;
      document.getElementById("cohort-overview-btns").querySelectorAll("button").forEach(b => b.classList.toggle("active", b === btn));
      renderCohortPanorama();
    });
  });

  function renderAuditTab() {
    const s = DATA.summary;
    const src = DATA.data_audit_sources;
    document.getElementById("audit-kpis").innerHTML = [
      { l: "Registros ECOTOX CSV + XLSX", v: `${s.ecotox_csv_rows.toLocaleString("pt-BR")} + ${s.ecotox_xlsx_rows.toLocaleString("pt-BR")}`, sub: `${s.ecotox_duplicates_removed.toLocaleString("pt-BR")} duplicatas removidas` },
      { l: "Arquivos CTS gentrans", v: s.cts_gentrans_files_scanned, sub: `${s.cts_photolysis_rules} fotólise + ${s.cts_hydrolysis_rules} hidrólise RDKit` },
      { l: "Resolução DSSTox (CAS)", v: `${(src.dsstox || {}).matched_unique_cas || 0}/${(src.dsstox || {}).requested_unique_cas || 0}`, sub: "Mapeamento offline CASRN -> SMILES/MW" },
      { l: "Precursores sem TPs no CTS", v: s.zero_tp_compounds.join(", ") || "Nenhum", sub: "Preservados estritamente em 1 nó / 0 arestas" }
    ].map(k =>
      `<div class="kpi-card"><div class="kpi-label">${esc(k.l)}</div><div class="kpi-val" style="font-size:1.35rem;">${esc(k.v)}</div><div class="kpi-sub">${esc(k.sub)}</div></div>`
    ).join("");

    let rh = `<table><thead><tr><th>Via</th><th>Status</th><th>Regras Ativas</th><th>Arquivos Fonte</th></tr></thead><tbody>`;
    Object.entries(DATA.rules_audit || {}).forEach(([pw, info]) => {
      const files = info.files ? info.files.join(", ") : (info.file || "N/A");
      rh += `<tr><td><b>${esc(pw)}</b></td><td>${esc(info.status)}</td><td>${info.rule_count || 0}</td><td><span class="mono">${esc(files)}</span></td></tr>`;
    });
    rh += `</tbody></table>`;
    document.getElementById("audit-rules-table").innerHTML = rh;

    const rows = [
      ["US EPA ECOTOX (CSV)", `${(src.ecotox || {}).kept_rows || 0} válidas 48 h`, `${(src.ecotox || {}).unique_cas_kept || 0} CAS únicos`],
      ["US EPA ECOTOX (Aquatic-Export XLSX)", `${(src.ecotox_aquatic_xlsx || {}).kept_rows || 0} válidas 48 h`, `${((src.ecotox_aquatic_xlsx || {}).dropped_reasons || {}).censored_operator || 0} operadores censurados descartados`],
      ["US EPA ECOTOX Consolidado", `${s.ecotox_unique_rows} registros únicos`, `${s.qsar_compounds} compostos únicos QSAR`],
      ["ECHA IUCLID (ToxValDB)", `${(src.echa || {}).regulatory_metadata_compounds_matched || 0} compostos vinculados`, `${(src.echa || {}).toxval_echa_daphnia_rows || 0} linhas Daphnia magna`],
      ["US EPA CTS (gentrans)", `${s.cts_gentrans_files_scanned} arquivos escaneados`, `${(src.us_epa_cts_gentrans_parents || {}).unique_parent_compounds || 0} compostos-pai únicos`]
    ];
    let sh = `<table><thead><tr><th>Fonte Local</th><th>Volume Integrado</th><th>Observação de Auditoria</th></tr></thead><tbody>`;
    rows.forEach(([a, b, c]) => { sh += `<tr><td><b>${esc(a)}</b></td><td>${esc(b)}</td><td>${esc(c)}</td></tr>`; });
    sh += `</tbody></table>`;
    document.getElementById("audit-sources-table").innerHTML = sh;

    const latestEvo = (DATA.evolution_log || {}).latest;
    if (latestEvo && latestEvo.before && latestEvo.after) {
      document.getElementById("audit-evolution-card").style.display = "block";
      const qm = latestEvo.qsar_merge_audit || {};
      document.getElementById("audit-evolution-sub").textContent =
        `Ciclo #${latestEvo.cycle_id} (seed=${latestEvo.seed}, epochs=${latestEvo.epochs}) — ` +
        `QSAR: ${qm.existing_qsar_rows || 0} → ${qm.accumulated_qsar_rows || 0} compostos (+${qm.new_qsar_rows_added || 0} novos validados) | ` +
        `Lote: ${latestEvo.target_batch_size || 0} compostos-alvo`;
      const bC = latestEvo.before.committee || {};
      const aC = latestEvo.after.committee || {};
      const dC = (latestEvo.delta || {}).committee || {};
      const fmtDelta = v => typeof v === "number" && isFinite(v) ? `${v >= 0 ? "+" : ""}${v.toFixed(4)}` : "N/A";
      let eh = `<table><thead><tr><th>Modelo</th><th>RMSE (Antes → Depois / Δ)</th><th>MAE (Antes → Depois / Δ)</th><th>R² (Antes → Depois / Δ)</th><th>PICP 95% (Antes → Depois / Δ)</th><th>MPIW (Antes → Depois / Δ)</th></tr></thead><tbody>`;
      eh += `<tr><td><b>Comitê Calibrado</b></td>` +
        `<td>${fmt(bC.rmse, 3)} → <b>${fmt(aC.rmse, 3)}</b> (${fmtDelta(dC.rmse)})</td>` +
        `<td>${fmt(bC.mae, 3)} → <b>${fmt(aC.mae, 3)}</b> (${fmtDelta(dC.mae)})</td>` +
        `<td>${fmt(bC.r2, 3)} → <b>${fmt(aC.r2, 3)}</b> (${fmtDelta(dC.r2)})</td>` +
        `<td>${fmt(bC.picp, 3)} → <b>${fmt(aC.picp, 3)}</b> (${fmtDelta(dC.picp)})</td>` +
        `<td>${fmt(bC.mpiw, 3)} → <b>${fmt(aC.mpiw, 3)}</b> (${fmtDelta(dC.mpiw)})</td></tr>`;
      Object.keys((latestEvo.delta || {}).individual_models || {}).forEach(mn => {
        const bm = (latestEvo.before.individual_models || {})[mn] || {};
        const am = (latestEvo.after.individual_models || {})[mn] || {};
        const dm = ((latestEvo.delta || {}).individual_models || {})[mn] || {};
        eh += `<tr><td>${esc(mn)}</td>` +
          `<td>${fmt(bm.rmse, 3)} → ${fmt(am.rmse, 3)} (${fmtDelta(dm.rmse)})</td>` +
          `<td>${fmt(bm.mae, 3)} → ${fmt(am.mae, 3)} (${fmtDelta(dm.mae)})</td>` +
          `<td>${fmt(bm.r2, 3)} → ${fmt(am.r2, 3)} (${fmtDelta(dm.r2)})</td>` +
          `<td>${fmt(bm.picp, 3)} → ${fmt(am.picp, 3)} (${fmtDelta(dm.picp)})</td>` +
          `<td>${fmt(bm.mpiw, 3)} → ${fmt(am.mpiw, 3)} (${fmtDelta(dm.mpiw)})</td></tr>`;
      });
      eh += `</tbody></table>`;
      document.getElementById("audit-evolution-table").innerHTML = eh;
    }
  }

  renderHeaderAndOverview();
  renderExplorerList();
  renderCohortPanorama();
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
