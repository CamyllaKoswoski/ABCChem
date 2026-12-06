"""Interactive visual dashboard (Streamlit + PyVis + Plotly) for ABCChem 2026.

Reads local pipeline outputs from `outputs/graphs/*.json` and `outputs/reports/*.json`.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import plotly.express as px
import streamlit as st
from pyvis.network import Network

REPO_ROOT = Path(__file__).resolve().parents[1]
GRAPHS_DIR = REPO_ROOT / "outputs" / "graphs"
REPORTS_DIR = REPO_ROOT / "outputs" / "reports"

RISK_COLORS = {
    "CRITICAL": "#dc2626",
    "HIGH": "#ea580c",
    "MODERATE": "#eab308",
    "LOW": "#16a34a",
    "UNDETERMINED": "#64748b",
}


def _load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _render_pyvis_graph(graph_data: Dict[str, Any]) -> str:
    net = Network(
        height="560px",
        width="100%",
        directed=True,
        bgcolor="#ffffff",
        font_color="#0f172a",
        cdn_resources="in_line",
    )
    net.barnes_hut(gravity=-3500, central_gravity=0.25, spring_length=160)

    for node in graph_data.get("nodes", []):
        risk = node.get("risk_level", "UNDETERMINED")
        color = RISK_COLORS.get(risk, "#64748b")
        lc50 = node.get("lc50_pred")
        plc50 = node.get("plc50_pred")
        ci_lo = node.get("ci_low")
        ci_hi = node.get("ci_high")
        tooltip = (
            f"<b>{node.get('label')}</b> ({node.get('id')})<br>"
            f"Generation: {node.get('generation')}<br>"
            f"SMILES: {node.get('smiles')}<br>"
            f"InChIKey: {node.get('inchikey')}<br>"
            f"MW: {node.get('mw')} | LogP: {node.get('logp')} | TPSA: {node.get('tpsa')}<br>"
            f"pKa: {node.get('pka')} | WS: {node.get('ws')}<br>"
            f"pLC50: {plc50} (CI: [{ci_lo}, {ci_hi}])<br>"
            f"LC50 (mg/L): {lc50}<br>"
            f"Pathway prob: {node.get('pathway_prob')}<br>"
            f"Risk (GHS/EPA): <b>{risk}</b>"
        )
        size = 28 if node.get("generation") == 0 else 20
        net.add_node(
            node["id"],
            label=f"{node.get('label')}\n(G{node.get('generation')})",
            title=tooltip,
            color=color,
            size=size,
        )

    for edge in graph_data.get("edges", []):
        p_mean = edge.get("step_prob_mean")
        elabel = f"{edge.get('pathway_type')} ({p_mean:.2f})" if isinstance(p_mean, (int, float)) else str(edge.get("pathway_type"))
        net.add_edge(
            edge["source"],
            edge["target"],
            label=elabel,
            title=f"{edge.get('rule_id')}: {edge.get('rule_name')}",
        )

    with tempfile.NamedTemporaryFile(suffix=".html", delete=False, mode="w", encoding="utf-8") as tmp:
        net.save_graph(tmp.name)
        return Path(tmp.name).read_text(encoding="utf-8")


def main() -> None:
    st.set_page_config(
        page_title="ABCChem 2026 — Environmental Transformation & Ecotoxicity",
        layout="wide",
    )
    st.title("ABCChem 2026 — Risk Inference in Dynamic Chemical Systems")
    st.caption(
        "Interface visual pública (100% offline, sem dados sensíveis). "
        "Exibe exclusivamente artefatos reais gerados pelo pipeline local."
    )

    tab_graph, tab_bench, tab_audit = st.tabs(
        ["Grafo de Transformação", "Benchmark QSAR (GNN/DNN/RF/GBM)", "Auditoria de Dados Locais"]
    )

    with tab_graph:
        graph_files = sorted(GRAPHS_DIR.glob("*.json")) if GRAPHS_DIR.is_dir() else []
        if not graph_files:
            st.info(
                "Nenhum grafo encontrado em `outputs/graphs/`. "
                "Execute `python scripts/run_pipeline.py` localmente para gerar os grafos reais."
            )
        else:
            pilots_path = REPO_ROOT / "data" / "processed" / "pilot_compounds.json"
            cohort_by_name: Dict[str, str] = {}
            if pilots_path.is_file():
                for p in json.loads(pilots_path.read_text(encoding="utf-8")):
                    if p.get("name"):
                        cohort_by_name[str(p["name"])] = str(p.get("cohort", "pilot_ccd"))

            cohort_filter = st.radio(
                "Filtrar coorte:",
                options=["Todos", "Piloto CompTox (CCD)", "Expansão CTS"],
                horizontal=True,
            )
            filtered_files = []
            for gf in graph_files:
                gd_meta = _load_json(gf)
                c_tag = cohort_by_name.get(str(gd_meta.get("parent_name", "")), "pilot_ccd")
                if cohort_filter == "Piloto CompTox (CCD)" and c_tag != "pilot_ccd":
                    continue
                if cohort_filter == "Expansão CTS" and c_tag != "cts_expansion":
                    continue
                filtered_files.append(gf)

            if not filtered_files:
                st.warning("Nenhum grafo corresponde ao filtro selecionado.")
            else:
                selected_name = st.selectbox(
                    f"Selecione o composto ({len(filtered_files)} disponíveis):",
                    options=[p.name for p in filtered_files],
                )
                gdata = _load_json(GRAPHS_DIR / selected_name)
                st.subheader(f"Cascata de Transformação — {gdata.get('parent_name')}")
                n_nodes = len(gdata.get("nodes", []))
                n_edges = len(gdata.get("edges", []))
                st.caption(
                    f"Nós: {n_nodes} | Arestas: {n_edges} | "
                    f"Classificação de risco: `{gdata.get('risk_classification_standard')}` | "
                    f"Limiares (mg/L): {gdata.get('risk_thresholds_mg_L')}"
                )
                if n_edges == 0:
                    st.info(
                        "Este composto permaneceu sem produtos de transformação (1 nó / 0 arestas) "
                        "sob as regras SMARTS/SMIRKS ativas e os dados CTS locais."
                    )

                html_graph = _render_pyvis_graph(gdata)
                st.components.v1.html(html_graph, height=580, scrolling=True)

                nodes_df = pd.DataFrame(gdata.get("nodes", []))
                if not nodes_df.empty:
                    st.markdown("### Atributos Físico-Químicos, Toxicológicos e Incerteza por Nó")
                    st.dataframe(nodes_df, use_container_width=True)

                    if "plc50_pred" in nodes_df.columns and nodes_df["plc50_pred"].notna().any():
                        plot_df = nodes_df.dropna(subset=["plc50_pred"]).copy()
                        fig = px.scatter(
                            plot_df,
                            x="label",
                            y="plc50_pred",
                            error_y="uncertainty_std" if "uncertainty_std" in plot_df.columns else None,
                            color="risk_level",
                            color_discrete_map=RISK_COLORS,
                            title="Predição pLC50 (Daphnia magna) com Incerteza Bayesiana por Nó",
                            labels={"label": "Nó / Metabólito", "plc50_pred": "pLC50 (-log10 mol/L)"},
                        )
                        st.plotly_chart(fig, use_container_width=True)

    with tab_bench:
        bench_path = REPORTS_DIR / "qsar_benchmark_report.json"
        if not bench_path.is_file():
            st.info(
                "Relatório de benchmark não encontrado em `outputs/reports/qsar_benchmark_report.json`. "
                "Execute `python scripts/run_pipeline.py` para gerar métricas reais."
            )
        else:
            bench = _load_json(bench_path)
            rows: List[Dict[str, Any]] = []
            for mname, mdata in bench.get("individual_models", {}).items():
                tm = mdata.get("test_metrics", {})
                uq = mdata.get("test_uq_metrics", {})
                if tm:
                    rows.append(
                        {
                            "Modelo": mname,
                            "RMSE": tm.get("rmse"),
                            "MAE": tm.get("mae"),
                            "R2": tm.get("r2"),
                            "PICP (95%)": uq.get("picp"),
                            "MPIW": uq.get("mpiw"),
                            "N_test": int(tm.get("n_samples", 0)),
                        }
                    )
            comm = bench.get("committee", {})
            if comm.get("test_metrics"):
                tm = comm["test_metrics"]
                uq = comm.get("test_uq_metrics", {})
                rows.append(
                    {
                        "Modelo": "COMITÊ BAYESIANO CALIBRADO",
                        "RMSE": tm.get("rmse"),
                        "MAE": tm.get("mae"),
                        "R2": tm.get("r2"),
                        "PICP (95%)": uq.get("picp"),
                        "MPIW": uq.get("mpiw"),
                        "N_test": int(tm.get("n_samples", 0)),
                    }
                )
            if rows:
                st.markdown("### Desempenho Comparativo Real (Conjunto de Teste *Held-Out*)")
                st.dataframe(pd.DataFrame(rows), use_container_width=True)
            with st.expander("JSON completo do benchmark QSAR"):
                st.json(bench)

        pilots_path = REPO_ROOT / "data" / "processed" / "pilot_compounds.json"
        if pilots_path.is_file():
            pilots = json.loads(pilots_path.read_text(encoding="utf-8"))
            st.markdown("### Coorte Completa — Piloto CompTox (CCD) + Expansão US EPA CTS")
            p_rows = [
                {
                    "Composto": p.get("name"),
                    "Coorte": p.get("cohort", "pilot_ccd"),
                    "CASRN": p.get("casrn"),
                    "DTXSID": p.get("dtxsid"),
                    "ECOTOX Exp. pLC50": p.get("ecotox_experimental_pLC50"),
                    "N ECOTOX": p.get("ecotox_n_records", 0),
                    "TEST 48h pLC50": p.get("test_daphnia_48h_pLC50"),
                    "ECHA EC Number": ", ".join(p.get("echa_ec_numbers") or []) or None,
                    "CTS WS ChemAxon (mg/L)": p.get("cts_water_sol_chemaxon_mg_L"),
                    "CTS LogKow (KLOP)": p.get("cts_kow_chemaxon_klop"),
                    "Rotas CTS (gentrans)": len(p.get("cts_gentrans_routes") or []),
                }
                for p in pilots
            ]
            st.dataframe(pd.DataFrame(p_rows), use_container_width=True)

    with tab_audit:
        audit_path = REPORTS_DIR / "data_audit_report.json"
        if not audit_path.is_file():
            st.info(
                "Relatório de auditoria não encontrado em `outputs/reports/data_audit_report.json`. "
                "Execute `python scripts/run_offline_etl.py`."
            )
        else:
            st.json(_load_json(audit_path))


if __name__ == "__main__":
    main()
