"""Build and export annotated chemical transformation graphs (JSON & GraphML)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..models.bayesian.prediction_uncertainty import PredictionWithUQ
from ..transformation.cascade_engine import CascadeEdge, CascadeNode
from .risk import RiskThresholds, classify_acute_aquatic_risk


def build_transformation_graph_payload(
    parent_name: str,
    nodes: List[CascadeNode],
    edges: List[CascadeEdge],
    tox_predictions: Optional[Dict[str, PredictionWithUQ]] = None,
    physicochem_lookup: Optional[Dict[str, Dict[str, Any]]] = None,
    cascade_summary: Optional[Dict[str, Any]] = None,
    risk_thresholds: Optional[RiskThresholds] = None,
) -> Dict[str, Any]:
    """Assemble a JSON-serializable transformation graph with physicochemical and toxicological node attributes.

    Missing properties (`pka`, `ws`, `lc50_pred`, etc.) are preserved as `None`.
    """
    preds = tox_predictions or {}
    phys_map = physicochem_lookup or {}
    th = risk_thresholds or RiskThresholds()

    node_records: List[Dict[str, Any]] = []
    for n in nodes:
        pred = preds.get(n.inchikey) or preds.get(n.smiles)
        ext = phys_map.get(n.inchikey) or phys_map.get(n.smiles) or {}
        lc50_mg = pred.lc50_pred_mg_L if pred else None
        node_records.append(
            {
                "id": n.node_id,
                "label": n.label,
                "smiles": n.smiles,
                "inchikey": n.inchikey,
                "generation": n.generation,
                "mw": n.mw,
                "logp": n.logp if n.logp is not None else ext.get("logp"),
                "tpsa": n.tpsa if n.tpsa is not None else ext.get("tpsa"),
                "pka": ext.get("pka"),
                "ws": ext.get("ws"),
                "cts_ws_mg_L": ext.get("cts_ws_mg_L"),
                "cts_logkow_klop": ext.get("cts_logkow_klop"),
                "lc50_pred": lc50_mg,
                "plc50_pred": pred.plc50_pred if pred else None,
                "ci_low": pred.ci_low if pred else None,
                "ci_high": pred.ci_high if pred else None,
                "uncertainty_std": pred.uncertainty_std if pred else None,
                "lc50_ci_low_mg_L": pred.lc50_ci_low_mg_L if pred else None,
                "lc50_ci_high_mg_L": pred.lc50_ci_high_mg_L if pred else None,
                "pathway_prob": n.pathway_prob,
                "pathway_prob_ci_low": n.pathway_prob_ci_low,
                "pathway_prob_ci_high": n.pathway_prob_ci_high,
                "risk_level": classify_acute_aquatic_risk(lc50_mg, thresholds=th),
            }
        )

    edge_records = [
        {
            "source": e.source_id,
            "target": e.target_id,
            "rule_id": e.rule_id,
            "rule_name": e.rule_name,
            "pathway_type": e.pathway_type,
            "step_prob_mean": e.step_prob_mean,
            "step_prob_ci_low": e.step_prob_ci_low,
            "step_prob_ci_high": e.step_prob_ci_high,
            "generation": e.generation,
        }
        for e in edges
    ]

    return {
        "parent_name": parent_name,
        "risk_classification_standard": th.standard_name,
        "risk_thresholds_mg_L": {
            "critical_max": th.critical_max_mg_L,
            "high_max": th.high_max_mg_L,
            "moderate_max": th.moderate_max_mg_L,
        },
        "cascade_summary": cascade_summary or {},
        "nodes": node_records,
        "edges": edge_records,
    }


def export_transformation_graph(
    payload: Dict[str, Any],
    output_dir: Path,
    stem: str,
) -> Dict[str, str]:
    """Write transformation graph as `.json` and (when NetworkX is installed) `.graphml`."""
    output_dir.mkdir(parents=True, exist_ok=True)
    exported: Dict[str, str] = {}

    json_path = output_dir / f"{stem}.json"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    exported["json"] = json_path.name

    try:
        import networkx as nx

        G = nx.DiGraph(parent_name=str(payload.get("parent_name", "")))
        for node in payload.get("nodes", []):
            clean_attrs = {
                k: ("" if v is None else v)
                for k, v in node.items()
                if k != "id"
            }
            G.add_node(node["id"], **clean_attrs)
        for edge in payload.get("edges", []):
            clean_e = {
                k: ("" if v is None else v)
                for k, v in edge.items()
                if k not in {"source", "target"}
            }
            G.add_edge(edge["source"], edge["target"], **clean_e)

        graphml_path = output_dir / f"{stem}.graphml"
        nx.write_graphml(G, graphml_path)
        exported["graphml"] = graphml_path.name
    except ImportError:
        exported["graphml"] = "skipped_networkx_not_installed"

    return exported
