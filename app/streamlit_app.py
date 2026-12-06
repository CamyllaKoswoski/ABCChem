"""Interactive visual dashboard (Streamlit + PyVis + Plotly) for ABCChem 2026.

Reads real pipeline artifacts from `outputs/graphs/*.json`, `outputs/reports/*.json`,
and `data/processed/pilot_compounds.json` with safe optional-dependency fallbacks.
"""

from __future__ import annotations

import json
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import streamlit as st

try:
    import plotly.express as px
    import plotly.graph_objects as go

    PLOTLY_AVAILABLE = True
except ImportError:
    px = None
    go = None
    PLOTLY_AVAILABLE = False

try:
    from pyvis.network import Network

    PYVIS_AVAILABLE = True
except ImportError:
    Network = None
    PYVIS_AVAILABLE = False

REPO_ROOT = Path(__file__).resolve().parents[1]
GRAPHS_DIR = REPO_ROOT / "outputs" / "graphs"
REPORTS_DIR = REPO_ROOT / "outputs" / "reports"
PILOTS_PATH = REPO_ROOT / "data" / "processed" / "pilot_compounds.json"

COHORT_ALL = "Todos"
COHORT_PILOT = "Piloto CompTox"
COHORT_EXPANSION = "Expansão CTS"
COHORT_INCREMENTAL = "Expansão Incremental"
COHORT_OPTIONS = [COHORT_ALL, COHORT_PILOT, COHORT_EXPANSION, COHORT_INCREMENTAL]

RISK_COLORS = {
    "CRITICAL": "#dc2626",
    "HIGH": "#ea580c",
    "MODERATE": "#eab308",
    "LOW": "#16a34a",
    "UNDETERMINED": "#64748b",
}

RISK_RANK = {"LOW": 0, "MODERATE": 1, "HIGH": 2, "CRITICAL": 3, "UNDETERMINED": -1}

PATHWAY_COLORS = {
    "photolysis": "#2563eb",
    "hydrolysis": "#0d9488",
    "oxidation": "#9333ea",
    "envmicro": "#475569",
}


def _load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _cohort_display_label(raw_cohort: Optional[str]) -> str:
    if raw_cohort == "cts_expansion":
        return COHORT_EXPANSION
    if raw_cohort == "incremental_batch":
        return COHORT_INCREMENTAL
    return COHORT_PILOT


def load_cohort_metadata(pilots_path: Path = PILOTS_PATH) -> Dict[str, Dict[str, Any]]:
    """Load cohort metadata keyed by compound name from `pilot_compounds.json`."""
    if not pilots_path.is_file():
        return {}
    entries = json.loads(pilots_path.read_text(encoding="utf-8"))
    return {str(p["name"]): p for p in entries if isinstance(p, dict) and p.get("name")}


def load_graph_catalog(
    graphs_dir: Path = GRAPHS_DIR,
    cohort_metadata: Optional[Dict[str, Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Index all JSON transformation graphs with cohort labels and summary metrics."""
    if not graphs_dir.is_dir():
        return []
    meta = cohort_metadata if cohort_metadata is not None else load_cohort_metadata()
    catalog: List[Dict[str, Any]] = []
    for path in sorted(graphs_dir.glob("*.json")):
        try:
            gdata = _load_json(path)
        except Exception:
            continue
        name = str(gdata.get("parent_name") or path.stem)
        nodes = gdata.get("nodes") or []
        edges = gdata.get("edges") or []
        parent = nodes[0] if nodes else {}
        tps = [n for n in nodes if int(n.get("generation", 0)) > 0 and n.get("plc50_pred") is not None]
        p_meta = meta.get(name, {})
        cohort_label = _cohort_display_label(p_meta.get("cohort"))
        g0_plc50 = parent.get("plc50_pred")
        g0_risk = str(parent.get("risk_level") or "UNDETERMINED")

        if tps:
            peak_tp = max(tps, key=lambda n: float(n["plc50_pred"]))
            peak_plc50 = float(peak_tp["plc50_pred"])
            peak_risk = str(peak_tp.get("risk_level") or "UNDETERMINED")
            delta_plc50 = peak_plc50 - float(g0_plc50) if g0_plc50 is not None else None
            escalated = bool(
                delta_plc50 is not None
                and delta_plc50 > 0
                and RISK_RANK.get(peak_risk, -1) > RISK_RANK.get(g0_risk, -1)
            )
        else:
            peak_plc50 = None
            peak_risk = None
            delta_plc50 = None
            escalated = False

        catalog.append(
            {
                "file": path.name,
                "path": path,
                "name": name,
                "cohort": cohort_label,
                "n_nodes": len(nodes),
                "n_edges": len(edges),
                "n_tps": len(tps),
                "has_transformation_products": len(edges) > 0 and len(tps) > 0,
                "g0_plc50": g0_plc50,
                "g0_lc50": parent.get("lc50_pred"),
                "g0_std": parent.get("uncertainty_std"),
                "g0_risk": g0_risk,
                "peak_tp_plc50": peak_plc50,
                "peak_tp_risk": peak_risk,
                "delta_plc50": delta_plc50,
                "risk_escalated": escalated,
                "risk_counts": dict(Counter(str(n.get("risk_level", "UNDETERMINED")) for n in nodes)),
                "pathway_counts": dict(Counter(str(e.get("pathway_type", "unknown")) for e in edges)),
                "data": gdata,
            }
        )
    return catalog


def filter_catalog_by_cohort(
    catalog: List[Dict[str, Any]],
    selected_cohort: str,
) -> List[Dict[str, Any]]:
    """Filter indexed transformation graphs by `Todos`, `Piloto CompTox`, or `Expansão CTS`."""
    if selected_cohort == COHORT_ALL:
        return list(catalog)
    return [item for item in catalog if item.get("cohort") == selected_cohort]


def render_pyvis_graph_html(graph_data: Dict[str, Any]) -> Optional[str]:
    """Render an interactive directed PyVis HTML network with inline assets; returns None if PyVis is unavailable."""
    if not PYVIS_AVAILABLE or Network is None:
        return None

    net = Network(
        height="540px",
        width="100%",
        directed=True,
        bgcolor="#ffffff",
        font_color="#0f172a",
        cdn_resources="in_line",
    )
    net.barnes_hut(gravity=-3200, central_gravity=0.30, spring_length=155)

    for node in graph_data.get("nodes", []):
        risk = str(node.get("risk_level") or "UNDETERMINED")
        color = RISK_COLORS.get(risk, "#64748b")
        lc50 = node.get("lc50_pred")
        plc50 = node.get("plc50_pred")
        ci_lo = node.get("ci_low")
        ci_hi = node.get("ci_high")
        mw = node.get("mw")
        logp = node.get("logp")
        tpsa = node.get("tpsa")
        p_prob = node.get("pathway_prob")
        tooltip = (
            f"<b>{node.get('label')}</b> ({node.get('id')})<br>"
            f"Generation: G{node.get('generation')}<br>"
            f"SMILES: {node.get('smiles')}<br>"
            f"InChIKey: {node.get('inchikey')}<br>"
            f"MW: {mw:.1f} | LogP: {logp:.2f} | TPSA: {tpsa:.1f}<br>"
            if isinstance(mw, (int, float)) and isinstance(logp, (int, float)) and isinstance(tpsa, (int, float))
            else f"<b>{node.get('label')}</b> ({node.get('id')})<br>SMILES: {node.get('smiles')}<br>"
        )
        tooltip += (
            f"pKa: {node.get('pka')} | WS: {node.get('ws')}<br>"
            f"pLC50: {f'{plc50:.2f}' if isinstance(plc50, (int, float)) else plc50} "
            f"(95% CI: [{f'{ci_lo:.2f}' if isinstance(ci_lo, (int, float)) else ci_lo}, "
            f"{f'{ci_hi:.2f}' if isinstance(ci_hi, (int, float)) else ci_hi}])<br>"
            f"LC50 (mg/L): {f'{lc50:.2f}' if isinstance(lc50, (int, float)) else lc50}<br>"
            f"Pathway P: {f'{p_prob:.2f}' if isinstance(p_prob, (int, float)) else p_prob}<br>"
            f"Risk (GHS/EPA): <b>{risk}</b>"
        )
        is_parent = int(node.get("generation", 0)) == 0
        net.add_node(
            node["id"],
            label=f"{node.get('label')}\n(G{node.get('generation')})",
            title=tooltip,
            color=color,
            shape="diamond" if is_parent else "dot",
            size=30 if is_parent else 20,
        )

    for edge in graph_data.get("edges", []):
        p_mean = edge.get("step_prob_mean")
        ptype = str(edge.get("pathway_type") or "unknown")
        ecol = PATHWAY_COLORS.get(ptype, "#64748b")
        elabel = f"{ptype} ({p_mean:.2f})" if isinstance(p_mean, (int, float)) else ptype
        net.add_edge(
            edge["source"],
            edge["target"],
            label=elabel,
            color=ecol,
            width=2.5,
            title=f"{edge.get('rule_id')}: {edge.get('rule_name')}",
        )

    with tempfile.NamedTemporaryFile(suffix=".html", delete=False, mode="w", encoding="utf-8") as tmp:
        tmp_path = Path(tmp.name)
    try:
        net.save_graph(str(tmp_path))
        return tmp_path.read_text(encoding="utf-8")
    finally:
        tmp_path.unlink(missing_ok=True)


def _render_html_component(html_content: str, height: int = 560) -> None:
    if hasattr(st, "iframe"):
        st.iframe(html_content, height=height)
    else:
        st.components.v1.html(html_content, height=height, scrolling=True)


def _render_dataframe(df: pd.DataFrame) -> None:
    try:
        st.dataframe(df, width="stretch")
    except TypeError:
        st.dataframe(df, use_container_width=True)


def _render_plotly_chart(fig: Any) -> None:
    try:
        st.plotly_chart(fig, width="stretch")
    except TypeError:
        st.plotly_chart(fig, use_container_width=True)


def _render_graph_tab(
    filtered_catalog: List[Dict[str, Any]],
    selected_cohort: str,
) -> None:
    if not filtered_catalog:
        st.info(
            "Nenhum grafo encontrado para a coorte selecionada. "
            "Execute `python scripts/run_pipeline.py` localmente caso `outputs/graphs/` esteja vazio."
        )
        return

    option_labels = []
    by_label: Dict[str, Dict[str, Any]] = {}
    for item in filtered_catalog:
        if item["has_transformation_products"]:
            lbl = f"{item['name']} — {item['cohort']} ({item['n_nodes']} nós · {item['n_edges']} arestas)"
        else:
            lbl = f"{item['name']} — {item['cohort']} (1 nó · 0 arestas — sem TPs)"
        option_labels.append(lbl)
        by_label[lbl] = item

    chosen_label = st.selectbox(
        f"Selecione o composto ({len(filtered_catalog)} disponíveis em '{selected_cohort}'):",
        options=option_labels,
    )
    entry = by_label[chosen_label]
    gdata = entry["data"]

    st.subheader(f"Cascata de Transformação — {entry['name']}")
    st.caption(
        f"Coorte: **{entry['cohort']}** | "
        f"Classificação de risco: `{gdata.get('risk_classification_standard')}` | "
        f"Limiares (mg/L): {gdata.get('risk_thresholds_mg_L')}"
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Nós no Grafo", entry["n_nodes"])
    k2.metric("Arestas Dirigidas", entry["n_edges"])
    k3.metric(
        "Risco Precursor (G0)",
        entry["g0_risk"],
        delta=f"pLC50 {entry['g0_plc50']:.2f}" if entry["g0_plc50"] is not None else None,
        delta_color="off",
    )
    if entry["has_transformation_products"] and entry["delta_plc50"] is not None:
        k4.metric(
            "Risco Máximo (TP)",
            str(entry["peak_tp_risk"]),
            delta=f"{entry['delta_plc50']:+.2f} pLC50",
            delta_color="inverse",
        )
    else:
        k4.metric("Produtos de Transformação", "0 TPs", delta="Apenas precursor", delta_color="off")

    if not entry["has_transformation_products"]:
        st.warning(
            f"**{entry['name']}** não gerou produtos de transformação (`1 nó / 0 arestas / 0 TPs`) "
            "nos dados locais atuais do US EPA CTS e sob as regras SMARTS/SMIRKS ativas. "
            "O painel exibe exclusivamente o composto precursor, sem inventar rotas nem arestas."
        )

    st.caption(
        "Legenda de vias no grafo: "
        "Azul = `photolysis` (CTS) | Verde-água = `hydrolysis` | Roxo = `oxidation` | Cinza = `envmicro` | "
        "Losango = Precursor (G0) · Círculo = Metabólito (G1/G2)"
    )

    html_graph = render_pyvis_graph_html(gdata)
    if html_graph is not None:
        _render_html_component(html_graph, height=560)
    else:
        st.info(
            "Pacote opcional `pyvis` não encontrado neste ambiente. "
            "Exibindo estrutura tabular de nós e arestas em modo fallback."
        )

    nodes_df = pd.DataFrame(gdata.get("nodes", []))
    edges_df = pd.DataFrame(gdata.get("edges", []))

    if not nodes_df.empty and "plc50_pred" in nodes_df.columns and nodes_df["plc50_pred"].notna().any():
        plot_df = nodes_df.dropna(subset=["plc50_pred"]).copy()
        if PLOTLY_AVAILABLE and px is not None:
            fig_tox = px.scatter(
                plot_df,
                x="label",
                y="plc50_pred",
                error_y="uncertainty_std" if "uncertainty_std" in plot_df.columns else None,
                color="risk_level",
                color_discrete_map=RISK_COLORS,
                hover_data=["id", "generation", "lc50_pred", "mw", "logp", "pathway_prob"],
                title=f"Predição pLC50 (Daphnia magna 48 h) com Incerteza Bayesiana — {entry['name']}",
                labels={"label": "Nó / Metabólito", "plc50_pred": "pLC50 (-log10 mol/L)"},
            )
            fig_tox.update_traces(marker={"size": 12, "line": {"width": 1.5, "color": "#0f172a"}})
            _render_plotly_chart(fig_tox)

            if not edges_df.empty and "pathway_type" in edges_df.columns:
                pw_counts = (
                    edges_df.groupby(["pathway_type", "generation"], as_index=False)
                    .size()
                    .rename(columns={"size": "arestas"})
                )
                pw_counts["generation"] = pw_counts["generation"].map(lambda g: f"G{g}")
                fig_pw = px.bar(
                    pw_counts,
                    x="pathway_type",
                    y="arestas",
                    color="generation",
                    barmode="stack",
                    title=f"Distribuição de Arestas por Mecanismo e Geração — {entry['name']}",
                    labels={"pathway_type": "Via de Transformação", "arestas": "Nº de Arestas"},
                )
                _render_plotly_chart(fig_pw)
        else:
            st.info("Pacote opcional `plotly` não encontrado; exibindo gráfico nativo simplificado.")
            st.bar_chart(plot_df.set_index("label")["plc50_pred"])

    if not nodes_df.empty:
        st.markdown("### Atributos Físico-Químicos, Toxicológicos e Incerteza por Nó")
        _render_dataframe(nodes_df)

    if not edges_df.empty:
        st.markdown("### Arestas de Transformação (Regras SMARTS/SMIRKS e Probabilidade Bayesiana)")
        _render_dataframe(edges_df)
    else:
        st.info("Nenhuma aresta de transformação registrada para este composto (0 produtos gerados).")


def _render_cohort_overview_tab(
    filtered_catalog: List[Dict[str, Any]],
    selected_cohort: str,
) -> None:
    if not filtered_catalog:
        st.info("Nenhum composto disponível para a coorte selecionada.")
        return

    n_total = len(filtered_catalog)
    n_transforming = sum(1 for item in filtered_catalog if item["has_transformation_products"])
    n_zero_tp = n_total - n_transforming
    n_escalated = sum(1 for item in filtered_catalog if item["risk_escalated"])
    total_nodes = sum(item["n_nodes"] for item in filtered_catalog)
    total_edges = sum(item["n_edges"] for item in filtered_catalog)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Compostos na Coorte", n_total)
    c2.metric("Compostos com TPs / Sem TPs", f"{n_transforming} / {n_zero_tp}")
    c3.metric("Escaladas de Risco GHS/EPA", n_escalated)
    c4.metric("Nós / Arestas Totais", f"{total_nodes} / {total_edges}")

    if n_zero_tp > 0:
        zero_names = [item["name"] for item in filtered_catalog if not item["has_transformation_products"]]
        st.info(
            f"Composto(s) sem produtos de transformação nesta coorte (1 nó / 0 arestas): **{', '.join(zero_names)}**."
        )

    summary_rows = [
        {
            "Composto": item["name"],
            "Coorte": item["cohort"],
            "Nós": item["n_nodes"],
            "Arestas": item["n_edges"],
            "Status TP": "Com TPs" if item["has_transformation_products"] else "Sem TPs (precursor)",
            "Risco G0": item["g0_risk"],
            "pLC50 G0": round(item["g0_plc50"], 3) if item["g0_plc50"] is not None else None,
            "Risco Máx. TP": item["peak_tp_risk"] or "—",
            "pLC50 Máx. TP": round(item["peak_tp_plc50"], 3) if item["peak_tp_plc50"] is not None else None,
            "ΔpLC50": round(item["delta_plc50"], 3) if item["delta_plc50"] is not None else None,
            "Escalada GHS/EPA": "Sim" if item["risk_escalated"] else "Não",
        }
        for item in filtered_catalog
    ]
    summary_df = pd.DataFrame(summary_rows)

    if PLOTLY_AVAILABLE and px is not None and go is not None:
        risk_rows = []
        for item in sorted(filtered_catalog, key=lambda x: (x["n_nodes"], x["n_edges"]), reverse=False):
            for rlevel in ["CRITICAL", "HIGH", "MODERATE", "LOW", "UNDETERMINED"]:
                cnt = int(item["risk_counts"].get(rlevel, 0))
                if cnt > 0:
                    risk_rows.append(
                        {
                            "Composto": item["name"],
                            "Risco": rlevel,
                            "Nós": cnt,
                            "Coorte": item["cohort"],
                        }
                    )
        if risk_rows:
            risk_df = pd.DataFrame(risk_rows)
            fig_bar = px.bar(
                risk_df,
                y="Composto",
                x="Nós",
                color="Risco",
                orientation="h",
                color_discrete_map=RISK_COLORS,
                category_orders={"Risco": ["CRITICAL", "HIGH", "MODERATE", "LOW", "UNDETERMINED"]},
                title=f"Tamanho das Cascatas e Perfil de Risco GHS/EPA — {selected_cohort}",
                height=max(420, 26 * n_total + 120),
            )
            _render_plotly_chart(fig_bar)

        shift_items = [
            item
            for item in filtered_catalog
            if item["has_transformation_products"] and item["delta_plc50"] is not None
        ]
        if shift_items:
            shift_items.sort(key=lambda x: float(x["delta_plc50"]))
            fig_shift = go.Figure()
            for item in shift_items:
                line_col = "#dc2626" if item["delta_plc50"] > 0.05 else "#16a34a" if item["delta_plc50"] < -0.05 else "#64748b"
                fig_shift.add_trace(
                    go.Scatter(
                        x=[item["g0_plc50"], item["peak_tp_plc50"]],
                        y=[item["name"], item["name"]],
                        mode="lines",
                        line={"color": line_col, "width": 3},
                        showlegend=False,
                        hoverinfo="skip",
                    )
                )
            fig_shift.add_trace(
                go.Scatter(
                    x=[i["g0_plc50"] for i in shift_items],
                    y=[i["name"] for i in shift_items],
                    mode="markers",
                    name="Precursor (G0)",
                    marker={"size": 10, "color": "#ffffff", "line": {"width": 2.5, "color": "#0f172a"}},
                )
            )
            fig_shift.add_trace(
                go.Scatter(
                    x=[i["peak_tp_plc50"] for i in shift_items],
                    y=[i["name"] for i in shift_items],
                    mode="markers",
                    name="Metabólito de Pico (TP)",
                    marker={
                        "size": 11,
                        "color": [RISK_COLORS.get(str(i["peak_tp_risk"]), "#64748b") for i in shift_items],
                        "line": {"width": 1.5, "color": "#0f172a"},
                    },
                )
            )
            fig_shift.update_layout(
                title=f"Deslocamento de Toxicidade Aguda: Precursor (G0) vs. Metabólito de Pico — {selected_cohort}",
                xaxis_title="pLC50 Predito (−log10 mol/L)",
                yaxis_title="",
                height=max(420, 26 * len(shift_items) + 120),
            )
            _render_plotly_chart(fig_shift)

        phys_rows = []
        for item in filtered_catalog:
            for node in item["data"].get("nodes", []):
                if node.get("mw") is not None and node.get("logp") is not None:
                    phys_rows.append(
                        {
                            "Composto": item["name"],
                            "Nó": node.get("label"),
                            "Geração": f"G{node.get('generation')}",
                            "MW (Da)": float(node["mw"]),
                            "LogP": float(node["logp"]),
                            "pLC50": node.get("plc50_pred"),
                            "Risco": node.get("risk_level"),
                        }
                    )
        if phys_rows:
            phys_df = pd.DataFrame(phys_rows)
            fig_phys = px.scatter(
                phys_df,
                x="MW (Da)",
                y="LogP",
                color="Risco",
                symbol="Geração",
                color_discrete_map=RISK_COLORS,
                hover_data=["Composto", "Nó", "pLC50"],
                title=f"Espaço Físico-Químico (LogP vs. Massa Molar) — {len(phys_df)} Moléculas",
            )
            _render_plotly_chart(fig_phys)
    else:
        st.info("Pacote opcional `plotly` não encontrado; exibindo tabela consolidada.")

    st.markdown("### Tabela Consolidada da Coorte")
    _render_dataframe(summary_df)


def _render_benchmark_tab(
    catalog: List[Dict[str, Any]],
    cohort_metadata: Dict[str, Dict[str, Any]],
) -> None:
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
            bench_df = pd.DataFrame(rows)
            st.markdown("### Desempenho Comparativo Real (Conjunto de Teste *Held-Out*)")
            if PLOTLY_AVAILABLE and px is not None:
                melted = bench_df.melt(
                    id_vars=["Modelo"],
                    value_vars=["RMSE", "MAE", "R2", "PICP (95%)"],
                    var_name="Métrica",
                    value_name="Valor",
                )
                fig_bench = px.bar(
                    melted,
                    x="Modelo",
                    y="Valor",
                    color="Métrica",
                    barmode="group",
                    title="Benchmark QSAR e Calibração Bayesiana (Held-Out)",
                )
                _render_plotly_chart(fig_bench)
            _render_dataframe(bench_df)
        with st.expander("JSON completo do benchmark QSAR"):
            st.json(bench)

    if catalog and cohort_metadata and PLOTLY_AVAILABLE and go is not None:
        parity_test = []
        parity_exp = []
        for item in catalog:
            meta = cohort_metadata.get(item["name"], {})
            if item["g0_plc50"] is None:
                continue
            if meta.get("test_daphnia_48h_pLC50") is not None:
                parity_test.append(
                    (item["name"], float(meta["test_daphnia_48h_pLC50"]), float(item["g0_plc50"]), float(item["g0_std"] or 0.0))
                )
            if meta.get("ecotox_experimental_pLC50") is not None:
                parity_exp.append(
                    (item["name"], float(meta["ecotox_experimental_pLC50"]), float(item["g0_plc50"]), float(item["g0_std"] or 0.0))
                )
        if parity_test or parity_exp:
            fig_par = go.Figure()
            fig_par.add_trace(
                go.Scatter(
                    x=[2.0, 9.2],
                    y=[2.0, 9.2],
                    mode="lines",
                    name="Identidade (y = x)",
                    line={"dash": "dash", "color": "#2563eb"},
                )
            )
            if parity_test:
                fig_par.add_trace(
                    go.Scatter(
                        x=[r[1] for r in parity_test],
                        y=[r[2] for r in parity_test],
                        error_y={"type": "data", "array": [r[3] for r in parity_test], "visible": True},
                        text=[r[0] for r in parity_test],
                        mode="markers",
                        name=f"US EPA T.E.S.T. (ext., n={len(parity_test)})",
                        marker={"size": 10, "color": "#ea580c", "line": {"width": 1.2, "color": "#0f172a"}},
                    )
                )
            if parity_exp:
                fig_par.add_trace(
                    go.Scatter(
                        x=[r[1] for r in parity_exp],
                        y=[r[2] for r in parity_exp],
                        text=[r[0] for r in parity_exp],
                        mode="markers",
                        name=f"US EPA ECOTOX Exp. (n={len(parity_exp)})",
                        marker={"size": 10, "symbol": "diamond", "color": "#0d9488", "line": {"width": 1.2, "color": "#0f172a"}},
                    )
                )
            fig_par.update_layout(
                title="Paridade do Comitê Bayesiano (±1σ) vs. US EPA T.E.S.T. e ECOTOX Experimental",
                xaxis_title="Referência 48 h pLC50 (−log10 mol/L)",
                yaxis_title="Comitê Bayesiano pLC50 (−log10 mol/L)",
            )
            _render_plotly_chart(fig_par)

    if cohort_metadata:
        st.markdown("### Coorte Completa — Piloto CompTox + Expansão CTS")
        p_rows = [
            {
                "Composto": p.get("name"),
                "Coorte": _cohort_display_label(p.get("cohort")),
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
            for p in cohort_metadata.values()
        ]
        _render_dataframe(pd.DataFrame(p_rows))


def _render_audit_tab() -> None:
    audit_path = REPORTS_DIR / "data_audit_report.json"
    rules_path = REPORTS_DIR / "loaded_rules_audit.json"
    cts_path = REPORTS_DIR / "cts_photolysis_extraction_report.json"

    if audit_path.is_file():
        audit = _load_json(audit_path)
        summary = audit.get("summary", {})
        zero_cts = audit.get("sources", {}).get("us_epa_cts_gentrans_parents", {}).get("parents_without_cts_products", [])
        a1, a2, a3, a4 = st.columns(4)
        a1.metric("Compostos QSAR (ECOTOX 48 h)", summary.get("aggregated_qsar_compounds", 0))
        a2.metric("Piloto CompTox", summary.get("pilot_ccd_compounds_loaded", 0))
        a3.metric("Expansão CTS", summary.get("cts_expansion_compounds_loaded", 0))
        a4.metric("Sem Produtos no CTS", ", ".join(zero_cts) if zero_cts else "0")

        with st.expander("Relatório completo de auditoria de dados (`data_audit_report.json`)", expanded=False):
            st.json(audit)
    else:
        st.info(
            "Relatório de auditoria não encontrado em `outputs/reports/data_audit_report.json`. "
            "Execute `python scripts/run_offline_etl.py`."
        )

    if rules_path.is_file():
        with st.expander("Auditoria de regras SMARTS/SMIRKS carregadas (`loaded_rules_audit.json`)"):
            st.json(_load_json(rules_path))

    if cts_path.is_file():
        with st.expander("Auditoria de extração RDKit do US EPA CTS (`cts_photolysis_extraction_report.json`)"):
            st.json(_load_json(cts_path))

    inc_path = REPORTS_DIR / "incremental_batch_report.json"
    if inc_path.is_file():
        with st.expander("Auditoria do lote incremental (`incremental_batch_report.json`)"):
            st.json(_load_json(inc_path))

    evo_path = REPORTS_DIR / "model_evolution_log.json"
    if evo_path.is_file():
        with st.expander("Evolução de métricas antes vs. depois (`model_evolution_log.json`)"):
            st.json(_load_json(evo_path))


def main() -> None:
    st.set_page_config(
        page_title="ABCChem 2026 — Environmental Transformation & Ecotoxicity",
        layout="wide",
    )
    st.title("ABCChem 2026 — Risk Inference in Dynamic Chemical Systems")
    st.caption(
        "Painel interativo (Streamlit + PyVis + Plotly, 100% offline). "
        "Exibe exclusivamente artefatos reais gerados pelo pipeline local."
    )

    cohort_metadata = load_cohort_metadata()
    catalog = load_graph_catalog(cohort_metadata=cohort_metadata)

    selected_cohort = st.radio(
        "Filtro por coorte:",
        options=COHORT_OPTIONS,
        horizontal=True,
    )
    filtered_catalog = filter_catalog_by_cohort(catalog, selected_cohort)

    tab_graph, tab_overview, tab_bench, tab_audit = st.tabs(
        [
            "Grafo de Transformação",
            "Visão Geral da Coorte",
            "Benchmark QSAR & Paridade",
            "Auditoria de Dados Locais",
        ]
    )

    with tab_graph:
        _render_graph_tab(filtered_catalog, selected_cohort)

    with tab_overview:
        _render_cohort_overview_tab(filtered_catalog, selected_cohort)

    with tab_bench:
        _render_benchmark_tab(catalog, cohort_metadata)

    with tab_audit:
        _render_audit_tab()


if __name__ == "__main__":
    main()
