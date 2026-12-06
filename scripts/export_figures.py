"""Generate publication-grade 300 DPI PNG figures in `docs/figures/` from local pipeline outputs."""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

from PIL import Image, ImageDraw, ImageFont
from rdkit import Chem
from rdkit.Chem import Draw

REPO_ROOT = Path(__file__).resolve().parents[1]
GRAPHS_DIR = REPO_ROOT / "outputs" / "graphs"
REPORTS_DIR = REPO_ROOT / "outputs" / "reports"
FIGURES_DIR = REPO_ROOT / "docs" / "figures"

FONT_REG_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
]
FONT_BOLD_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
]

RISK_COLORS = {
    "CRITICAL": (220, 38, 38),
    "HIGH": (234, 88, 12),
    "MODERATE": (217, 159, 6),
    "LOW": (22, 163, 74),
    "UNDETERMINED": (100, 116, 139),
}

RISK_BG = {
    "CRITICAL": (254, 226, 226),
    "HIGH": (255, 237, 213),
    "MODERATE": (254, 249, 195),
    "LOW": (220, 252, 231),
    "UNDETERMINED": (241, 245, 249),
}

PATHWAY_COLORS = {
    "photolysis": (37, 99, 235),
    "hydrolysis": (13, 148, 136),
    "oxidation": (147, 51, 234),
    "envmicro": (71, 85, 105),
}

SLATE_900 = (15, 23, 42)
SLATE_700 = (51, 65, 85)
SLATE_500 = (100, 116, 139)
SLATE_200 = (226, 232, 240)
SLATE_100 = (241, 245, 249)
WHITE = (255, 255, 255)


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    candidates = FONT_BOLD_CANDIDATES if bold else FONT_REG_CANDIDATES
    for path in candidates:
        if Path(path).is_file():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def _text_size(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont) -> Tuple[int, int]:
    box = draw.textbbox((0, 0), text, font=font)
    return box[2] - box[0], box[3] - box[1]


def _draw_arrow(
    draw: ImageDraw.ImageDraw,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    color: Tuple[int, int, int],
    width: int = 4,
    head_len: float = 16.0,
) -> None:
    dx, dy = x1 - x0, y1 - y0
    dist = math.hypot(dx, dy)
    if dist < 1e-3:
        return
    ux, uy = dx / dist, dy / dist
    end_x = x1 - ux * head_len * 0.75
    end_y = y1 - uy * head_len * 0.75
    draw.line([(x0, y0), (end_x, end_y)], fill=color, width=width)
    px, py = -uy, ux
    p1 = (x1, y1)
    p2 = (x1 - ux * head_len + px * head_len * 0.45, y1 - uy * head_len + py * head_len * 0.45)
    p3 = (x1 - ux * head_len - px * head_len * 0.45, y1 - uy * head_len - py * head_len * 0.45)
    draw.polygon([p1, p2, p3], fill=color)


def _draw_dashed_line(
    draw: ImageDraw.ImageDraw,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    color: Tuple[int, int, int],
    width: int = 3,
    dash: int = 12,
    gap: int = 8,
) -> None:
    dx, dy = x1 - x0, y1 - y0
    dist = math.hypot(dx, dy)
    if dist < 1:
        return
    ux, uy = dx / dist, dy / dist
    pos = 0.0
    while pos < dist:
        seg_end = min(pos + dash, dist)
        draw.line(
            [(x0 + ux * pos, y0 + uy * pos), (x0 + ux * seg_end, y0 + uy * seg_end)],
            fill=color,
            width=width,
        )
        pos += dash + gap


def _save_supersampled(img: Image.Image, out_path: Path, scale: int = 2) -> None:
    w, h = img.size
    final_img = img.resize((w // scale, h // scale), Image.Resampling.LANCZOS)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    final_img.save(out_path, format="PNG", dpi=(300, 300), optimize=True)


def generate_qsar_benchmark_figure() -> Path:
    bench = json.loads((REPORTS_DIR / "qsar_benchmark_report.json").read_text(encoding="utf-8"))
    indiv = bench["individual_models"]
    comm = bench["committee"]
    n_test = int(comm["test_metrics"]["n_samples"])

    order = [
        ("Bayesian Ridge (meta)", indiv["bayesian_ridge_meta"]),
        ("Gradient Boosting", indiv["gradient_boosting"]),
        ("Random Forest", indiv["random_forest"]),
        ("Calibrated Committee", comm),
        ("DNN (MC Dropout)", indiv["dnn"]),
        ("GNN (MC Dropout)", indiv["gnn"]),
    ]

    W, H = 3200, 1480
    img = Image.new("RGB", (W, H), WHITE)
    draw = ImageDraw.Draw(img)

    f_panel = _load_font(40, bold=True)
    f_sub = _load_font(28, bold=False)
    f_axis = _load_font(26, bold=True)
    f_tick = _load_font(24, bold=False)
    f_val = _load_font(22, bold=True)
    f_leg = _load_font(24, bold=False)

    draw.text((80, 48), "(a) Held-out Regression Performance (pLC50)", fill=SLATE_900, font=f_panel)
    draw.text((80, 102), f"Daphnia magna 48 h (LC50 + EC50, n_test = {n_test})", fill=SLATE_500, font=f_sub)

    p1_x0, p1_y0, p1_x1, p1_y1 = 150, 220, 1520, 1080
    for tick in [0.0, 0.5, 1.0, 1.5, 2.0]:
        y = int(p1_y1 - (tick / 2.0) * (p1_y1 - p1_y0))
        draw.line([(p1_x0, y), (p1_x1, y)], fill=SLATE_200, width=2)
        tw, th = _text_size(draw, f"{tick:.1f}", f_tick)
        draw.text((p1_x0 - tw - 16, y - th // 2), f"{tick:.1f}", fill=SLATE_700, font=f_tick)
    draw.line([(p1_x0, p1_y0), (p1_x0, p1_y1), (p1_x1, p1_y1)], fill=SLATE_700, width=3)

    metric_specs = [
        ("RMSE (pLC50, ↓)", "rmse", (37, 99, 235)),
        ("MAE (pLC50, ↓)", "mae", (14, 165, 233)),
        ("R² (↑)", "r2", (16, 185, 129)),
    ]
    lx = p1_x0 + 185
    for mlabel, _, mcol in metric_specs:
        draw.rounded_rectangle([lx, 158, lx + 30, 188], radius=4, fill=mcol)
        draw.text((lx + 40, 158), mlabel, fill=SLATE_700, font=f_leg)
        tw, _ = _text_size(draw, mlabel, f_leg)
        lx += tw + 80

    group_w = (p1_x1 - p1_x0) / len(order)
    bar_w = int(group_w * 0.22)
    bar_gap = 10

    for idx, (label, data) in enumerate(order):
        cx = p1_x0 + (idx + 0.5) * group_w
        tm = data["test_metrics"]
        start_x = cx - (3 * bar_w + 2 * bar_gap) / 2
        for j, (_, key, col) in enumerate(metric_specs):
            val = float(tm[key])
            bx0 = int(start_x + j * (bar_w + bar_gap))
            bx1 = bx0 + bar_w
            by0 = int(p1_y1 - (max(val, 0.0) / 2.0) * (p1_y1 - p1_y0))
            draw.rounded_rectangle([bx0, by0, bx1, p1_y1], radius=6, fill=col)
            vtxt = f"{val:.2f}"
            vw, vh = _text_size(draw, vtxt, f_val)
            draw.text((bx0 + (bar_w - vw) // 2, by0 - vh - 8), vtxt, fill=SLATE_900, font=f_val)

        parts = label.split(" ", 1)
        y_lbl = p1_y1 + 22
        for line in parts:
            lw, lh = _text_size(draw, line, f_tick)
            draw.text((int(cx - lw / 2), y_lbl), line, fill=SLATE_900, font=f_tick)
            y_lbl += lh + 6

    draw.text((p1_x0 - 110, p1_y0 - 46), "Score / Error", fill=SLATE_700, font=f_axis)

    draw.text((1680, 48), "(b) Bayesian Uncertainty Calibration (95% CI)", fill=SLATE_900, font=f_panel)
    draw.text((1680, 102), "Empirical Coverage (PICP) vs. 0.95 Nominal Target & Interval Width (MPIW)", fill=SLATE_500, font=f_sub)

    p2_x0, p2_y0, p2_x1, p2_y1 = 1770, 220, 3110, 1080
    for tick in [0.0, 0.25, 0.50, 0.75, 1.00]:
        y = int(p2_y1 - tick * (p2_y1 - p2_y0))
        draw.line([(p2_x0, y), (p2_x1, y)], fill=SLATE_200, width=2)
        tw, th = _text_size(draw, f"{tick:.2f}", f_tick)
        draw.text((p2_x0 - tw - 16, y - th // 2), f"{tick:.2f}", fill=SLATE_700, font=f_tick)
    draw.line([(p2_x0, p2_y0), (p2_x0, p2_y1), (p2_x1, p2_y1)], fill=SLATE_700, width=3)

    y_nom = int(p2_y1 - 0.95 * (p2_y1 - p2_y0))
    _draw_dashed_line(draw, p2_x0, y_nom, p2_x1, y_nom, (220, 38, 38), width=4, dash=16, gap=10)
    draw.text((p2_x1 - 310, y_nom - 36), "Nominal 95% target (0.95)", fill=(220, 38, 38), font=f_val)

    draw.rounded_rectangle([p2_x0 + 20, 158, p2_x0 + 50, 188], radius=4, fill=(13, 148, 136))
    draw.text((p2_x0 + 60, 158), "Well-calibrated (PICP >= 0.90)", fill=SLATE_700, font=f_leg)
    draw.rounded_rectangle([p2_x0 + 470, 158, p2_x0 + 500, 188], radius=4, fill=(148, 163, 184))
    draw.text((p2_x0 + 510, 158), "Under-dispersed (PICP < 0.90)", fill=SLATE_700, font=f_leg)

    group_w2 = (p2_x1 - p2_x0) / len(order)
    bw2 = int(group_w2 * 0.48)
    for idx, (label, data) in enumerate(order):
        cx = p2_x0 + (idx + 0.5) * group_w2
        uq = data["test_uq_metrics"]
        picp = float(uq["picp"])
        mpiw = float(uq["mpiw"])
        col = (13, 148, 136) if picp >= 0.90 else (148, 163, 184)
        bx0 = int(cx - bw2 / 2)
        bx1 = bx0 + bw2
        by0 = int(p2_y1 - picp * (p2_y1 - p2_y0))
        draw.rounded_rectangle([bx0, by0, bx1, p2_y1], radius=8, fill=col)

        f_inner = _load_font(20, bold=True)
        t1 = f"{picp:.3f}"
        t2a = "MPIW"
        t2b = f"{mpiw:.2f}"
        w1, h1 = _text_size(draw, t1, f_val)
        w2a, h2a = _text_size(draw, t2a, f_inner)
        w2b, h2b = _text_size(draw, t2b, f_inner)
        y_t1 = min(by0 - h1 - 12, y_nom - h1 - 10) if picp >= 0.90 else by0 - h1 - 10
        draw.text((int(cx - w1 / 2), y_t1), t1, fill=SLATE_900, font=f_val)
        draw.text((int(cx - w2a / 2), by0 + 20), t2a, fill=WHITE, font=f_inner)
        draw.text((int(cx - w2b / 2), by0 + 24 + h2a), t2b, fill=WHITE, font=f_inner)

        parts = label.split(" ", 1)
        y_lbl = p2_y1 + 22
        for line in parts:
            lw, lh = _text_size(draw, line, f_tick)
            draw.text((int(cx - lw / 2), y_lbl), line, fill=SLATE_900, font=f_tick)
            y_lbl += lh + 6

    draw.text((p2_x0 - 80, p2_y0 - 46), "PICP", fill=SLATE_700, font=f_axis)

    draw.rectangle([80, 1260, W - 80, 1410], fill=SLATE_100, outline=SLATE_200, width=2)
    summary_text = (
        f"Dataset: 1,679 unique Daphnia magna 48 h compounds (6,095 ECOTOX records: 3,585 EC50 + 2,510 LC50)  |  "
        f"Best point accuracy: Bayesian Ridge meta-model (RMSE = {indiv['bayesian_ridge_meta']['test_metrics']['rmse']:.3f}, "
        f"R² = {indiv['bayesian_ridge_meta']['test_metrics']['r2']:.3f}, PICP = {indiv['bayesian_ridge_meta']['test_uq_metrics']['picp']:.3f})  |  "
        f"Calibrated Committee scale = {comm['calibration_scale']:.3f}"
    )
    draw.text((115, 1320), summary_text, fill=SLATE_700, font=f_leg)

    out_path = FIGURES_DIR / "qsar_committee_benchmark.png"
    _save_supersampled(img, out_path)
    return out_path


def generate_pilot_risk_overview_figure() -> Path:
    items = []
    for p in sorted(GRAPHS_DIR.glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        nodes = d["nodes"]
        edges = d["edges"]
        rcounts = Counter(n["risk_level"] for n in nodes)
        pcounts = Counter(e["pathway_type"] for e in edges)
        name = d["parent_name"]
        if name == "2,4-Dichlorophenoxyacetic acid":
            name = "2,4-D"
        items.append((name, len(nodes), len(edges), rcounts, pcounts))

    items.sort(key=lambda x: (-x[1], -x[2], x[0]))

    W, H = 2820, 2030
    img = Image.new("RGB", (W, H), WHITE)
    draw = ImageDraw.Draw(img)

    f_title = _load_font(40, bold=True)
    f_sub = _load_font(26, bold=False)
    f_name = _load_font(26, bold=True)
    f_num = _load_font(23, bold=False)
    f_leg = _load_font(24, bold=True)

    draw.text((80, 46), "Pilot Cohort (n = 20): Transformation Cascade Size, GHS/EPA Risk Profile & Active Pathways", fill=SLATE_900, font=f_title)
    draw.text((80, 102), "Deterministic 2-generation cascades (surface water, 631 active SMARTS/SMIRKS rules: 299 ENVMICRO + 184 oxidation + 116 hydrolysis + 32 CTS photolysis)", fill=SLATE_500, font=f_sub)

    risk_order = [
        ("CRITICAL", "CRITICAL (LC50 <= 1 mg/L)"),
        ("HIGH", "HIGH (1–10 mg/L)"),
        ("MODERATE", "MODERATE (10–100 mg/L)"),
        ("LOW", "LOW (> 100 mg/L)"),
    ]
    lx = 80
    for rkey, rlabel in risk_order:
        draw.rounded_rectangle([lx, 166, lx + 32, 198], radius=5, fill=RISK_COLORS[rkey])
        draw.text((lx + 44, 166), rlabel, fill=SLATE_700, font=f_leg)
        tw, _ = _text_size(draw, rlabel, f_leg)
        lx += tw + 85

    x_left = 410
    x_bar_max = 1860
    max_nodes = max(it[1] for it in items)
    y_top = 265
    row_h = 78

    for tick in [0, 10, 20, 30, 40]:
        gx = int(x_left + (tick / max(max_nodes, 40)) * (x_bar_max - x_left))
        draw.line([(gx, y_top - 10), (gx, y_top + len(items) * row_h + 10)], fill=SLATE_200, width=2)
        tw, _ = _text_size(draw, str(tick), f_num)
        draw.text((gx - tw // 2, y_top + len(items) * row_h + 22), str(tick), fill=SLATE_700, font=f_num)

    draw.text((x_left + (x_bar_max - x_left) // 2 - 210, y_top + len(items) * row_h + 58), "Total Nodes in Transformation Graph (G0 + G1 + G2)", fill=SLATE_700, font=f_leg)
    draw.text((x_bar_max + 42, y_top - 42), "Nodes | Edges | Active Pathways (Photo / Hydro / Oxid / EnvMicro)", fill=SLATE_700, font=f_leg)

    for idx, (name, nnodes, nedges, rcounts, pcounts) in enumerate(items):
        y0 = y_top + idx * row_h
        if idx % 2 == 0:
            draw.rectangle([75, y0, W - 75, y0 + row_h - 4], fill=(248, 250, 252))
        nw, nh = _text_size(draw, name, f_name)
        draw.text((x_left - nw - 24, y0 + (row_h - nh) // 2 - 2), name, fill=SLATE_900, font=f_name)

        cur_x = float(x_left)
        bar_y0, bar_y1 = y0 + 16, y0 + row_h - 20
        for rkey, _ in risk_order:
            cnt = rcounts.get(rkey, 0)
            if cnt <= 0:
                continue
            seg_w = (cnt / max(max_nodes, 40)) * (x_bar_max - x_left)
            draw.rectangle([int(cur_x), bar_y0, int(cur_x + seg_w), bar_y1], fill=RISK_COLORS[rkey])
            cur_x += seg_w

        pw_parts = []
        for pkey, short in [("photolysis", "Photo"), ("hydrolysis", "Hydro"), ("oxidation", "Oxid"), ("envmicro", "EnvMicro")]:
            c = pcounts.get(pkey, 0)
            if c > 0:
                pw_parts.append(f"{short}:{c}")
        pw_txt = ", ".join(pw_parts) if pw_parts else "No TP under current rules"
        n_lbl = "node " if nnodes == 1 else "nodes"
        e_lbl = "edge " if nedges == 1 else "edges"
        meta = f"{nnodes:2d} {n_lbl} | {nedges:2d} {e_lbl}  [{pw_txt}]"
        draw.text((x_bar_max + 42, y0 + 24), meta, fill=SLATE_700, font=f_num)

    draw.text((80, H - 62), "Pathways: Photo = Direct Photolysis (US EPA CTS)  |  Hydro = Hydrolysis  |  Oxid = Oxidation  |  EnvMicro = Environmental Microbial (BioTransformer)", fill=SLATE_500, font=f_num)

    out_path = FIGURES_DIR / "pilot_degradation_risk_overview.png"
    _save_supersampled(img, out_path)
    return out_path


def _draw_mol_card(
    img: Image.Image,
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    w: int,
    h: int,
    node: Dict[str, Any],
    subtitle: str,
) -> None:
    risk = node["risk_level"]
    border_col = RISK_COLORS.get(risk, SLATE_500)
    bg_col = RISK_BG.get(risk, SLATE_100)

    draw.rounded_rectangle([x, y, x + w, y + h], radius=18, fill=WHITE, outline=border_col, width=5)
    draw.rounded_rectangle([x + 3, y + 3, x + w - 3, y + 66], radius=14, fill=bg_col)

    f_hdr = _load_font(24, bold=True)
    f_sub = _load_font(20, bold=False)
    f_stat = _load_font(21, bold=True)

    badge = risk
    bw, bh = _text_size(draw, badge, f_sub)
    badge_x0 = x + w - bw - 30
    draw.rounded_rectangle([badge_x0, y + 14, x + w - 12, y + 50], radius=8, fill=border_col)
    draw.text((badge_x0 + 9, y + 20), badge, fill=WHITE, font=f_sub)

    short_lbl = node["label"]
    if short_lbl.startswith("TP_G"):
        short_lbl = short_lbl.split("_", 2)[-1]
    header = f"{node['id']} · G{node['generation']} · {short_lbl}"
    max_hdr_w = (badge_x0 - (x + 16)) - 14
    while _text_size(draw, header, f_hdr)[0] > max_hdr_w and len(header) > 6:
        header = header[:-2] + "…"
    draw.text((x + 16, y + 10), header, fill=SLATE_900, font=f_hdr)
    draw.text((x + 16, y + 40), subtitle, fill=SLATE_700, font=f_sub)

    mol = Chem.MolFromSmiles(node["smiles"])
    if mol is not None:
        m_img = Draw.MolToImage(mol, size=(w - 36, h - 155)).convert("RGB")
        img.paste(m_img, (x + 18, y + 72))

    lc50 = node.get("lc50_pred")
    plc50 = node.get("plc50_pred")
    std = node.get("uncertainty_std")
    prob = node.get("pathway_prob")
    line1 = f"pLC50: {plc50:.2f} ± {std:.2f}  |  LC50: {lc50:.2f} mg/L" if lc50 is not None else "LC50: N/A"
    line2 = f"MW: {node['mw']:.1f}  |  Pathway P: {prob:.2f}"
    draw.line([(x + 14, y + h - 78), (x + w - 14, y + h - 78)], fill=SLATE_200, width=2)
    draw.text((x + 16, y + h - 68), line1, fill=SLATE_900, font=f_stat)
    draw.text((x + 16, y + h - 38), line2, fill=SLATE_500, font=f_sub)


def generate_case_studies_figure() -> Path:
    d_6ppd = json.loads((GRAPHS_DIR / "6PPD.json").read_text(encoding="utf-8"))
    d_diclo = json.loads((GRAPHS_DIR / "Diclofenac.json").read_text(encoding="utf-8"))

    W, H = 3400, 2150
    img = Image.new("RGB", (W, H), WHITE)
    draw = ImageDraw.Draw(img)

    f_panel = _load_font(40, bold=True)
    f_sub = _load_font(26, bold=False)
    f_edge = _load_font(20, bold=True)
    f_leg = _load_font(24, bold=True)

    draw.text((80, 44), "(a) 6PPD — Complete 2-Generation Environmental Cascade (Photolysis + ENVMICRO)", fill=SLATE_900, font=f_panel)
    draw.text((80, 96), "6 nodes, 5 directed edges with RDKit 2D structures, predicted acute toxicity (Daphnia magna 48 h), and Bayesian pathway probability", fill=SLATE_500, font=f_sub)

    lx = 2400
    for pkey, plabel in [("photolysis", "Direct Photolysis (CTS)"), ("envmicro", "ENVMICRO (BioTransformer)")]:
        draw.line([(lx, 70), (lx + 45, 70)], fill=PATHWAY_COLORS[pkey], width=7)
        draw.text((lx + 58, 56), plabel, fill=SLATE_700, font=f_leg)
        lx += 420

    n6 = {n["id"]: n for n in d_6ppd["nodes"]}
    cw, ch = 500, 355
    pos6 = {
        "N000": (100, 370),
        "N001": (980, 165),
        "N002": (980, 560),
        "N003": (980, 955),
        "N005": (1960, 560),
        "N004": (1960, 955),
    }
    sub6 = {
        "N000": "Parent compound",
        "N001": "Carbazole photocyclization",
        "N002": "Microbial cleavage TP",
        "N003": "Microbial cleavage TP",
        "N005": "Amine photohydrolysis TP",
        "N004": "Amine photohydrolysis TP",
    }

    for e in d_6ppd["edges"]:
        s, t = e["source"], e["target"]
        x0, y0 = pos6[s]
        x1, y1 = pos6[t]
        col = PATHWAY_COLORS.get(e["pathway_type"], SLATE_500)
        _draw_arrow(draw, x0 + cw + 6, y0 + ch // 2, x1 - 8, y1 + ch // 2, col, width=6, head_len=20)
        mx = (x0 + cw + x1) // 2
        my = (y0 + y1 + ch) // 2 - 28
        elbl = f"{e['pathway_type']} (p={e['step_prob_mean']:.2f})"
        ew, eh = _text_size(draw, elbl, f_edge)
        draw.rounded_rectangle([mx - ew // 2 - 10, my - 6, mx + ew // 2 + 10, my + eh + 6], radius=6, fill=WHITE, outline=col, width=2)
        draw.text((mx - ew // 2, my), elbl, fill=col, font=f_edge)

    for nid, (px, py) in pos6.items():
        _draw_mol_card(img, draw, px, py, cw, ch, n6[nid], sub6[nid])

    draw.rectangle([2580, 180, 3310, 1295], fill=SLATE_100, outline=SLATE_200, width=3)
    draw.text((2615, 215), "Risk Escalation Summary", fill=SLATE_900, font=_load_font(30, bold=True))
    draw.text((2615, 260), "Diclofenac (16 nodes, 25 edges)", fill=SLATE_700, font=_load_font(25, bold=True))

    nd = {n["id"]: n for n in d_diclo["nodes"]}
    diclo_sel = [
        ("N000", "Parent (G0)"),
        ("N003", "Photodecarb. -> Carbonyl"),
        ("N004", "Photodecarb. -> Alcohol"),
        ("N006", "Carbazole Photocycl."),
        ("N005", "Photodecarboxylation"),
    ]
    sy = 330
    for nid, desc in diclo_sel:
        if nid not in nd:
            continue
        item = nd[nid]
        rcol = RISK_COLORS[item["risk_level"]]
        draw.rounded_rectangle([2615, sy, 3275, sy + 162], radius=12, fill=WHITE, outline=rcol, width=4)
        draw.text((2635, sy + 14), f"{nid} · {desc}", fill=SLATE_900, font=_load_font(23, bold=True))
        draw.text((2635, sy + 52), f"LC50 = {item['lc50_pred']:.2f} mg/L  (pLC50 = {item['plc50_pred']:.2f} ± {item['uncertainty_std']:.2f})", fill=SLATE_700, font=_load_font(21, bold=False))
        draw.text((2635, sy + 88), f"95% CI pLC50: [{item['ci_low']:.2f}, {item['ci_high']:.2f}]  |  P = {item['pathway_prob']:.2f}", fill=SLATE_500, font=_load_font(20, bold=False))
        f_badge = _load_font(20, bold=True)
        bw, _ = _text_size(draw, item["risk_level"], f_badge)
        draw.rounded_rectangle([2635, sy + 120, 2635 + bw + 26, sy + 150], radius=6, fill=rcol)
        draw.text((2648, sy + 123), item["risk_level"], fill=WHITE, font=f_badge)
        sy += 186

    draw.line([(80, 1365), (W - 80, 1365)], fill=SLATE_200, width=3)
    draw.text((80, 1400), "(b) Diclofenac — Emerging Toxicity Escalation Across Direct Photolysis Products", fill=SLATE_900, font=f_panel)
    draw.text((80, 1452), "Precursor predicted as MODERATE (39.52 mg/L) transforms via CTS photolysis into HIGH (1.60–1.91 mg/L) and CRITICAL (0.52 mg/L) metabolites", fill=SLATE_500, font=f_sub)

    diclo_cards = [
        ("N000", "Parent: Diclofenac", 100),
        ("N006", "G0 -> G1 Carbazole Photocycl.", 760),
        ("N004", "G0 -> G1 Photodecarb. (Alcohol)", 1420),
        ("N003", "G0 -> G1 Photodecarb. (Carbonyl)", 2080),
        ("N005", "G0 -> G1 Photodecarboxylation", 2740),
    ]
    cw2, ch2 = 560, 500
    cy2 = 1585
    bus_y = 1530
    parent_cx = 100 + cw2 // 2
    draw.line([(parent_cx, cy2), (parent_cx, bus_y), (2740 + cw2 // 2, bus_y)], fill=PATHWAY_COLORS["photolysis"], width=6)
    for idx, (nid, desc, cx) in enumerate(diclo_cards):
        if nid not in nd:
            continue
        _draw_mol_card(img, draw, cx, cy2, cw2, ch2, nd[nid], desc)
        if idx > 0:
            _draw_arrow(draw, cx + cw2 // 2, bus_y, cx + cw2 // 2, cy2 - 4, PATHWAY_COLORS["photolysis"], width=6, head_len=18)

    out_path = FIGURES_DIR / "transformation_cascade_case_studies.png"
    _save_supersampled(img, out_path)
    return out_path


def generate_escalation_and_concordance_figure() -> Path:
    pilots = json.loads((REPO_ROOT / "data" / "processed" / "pilot_compounds.json").read_text(encoding="utf-8"))
    pilot_map = {p["name"]: p for p in pilots}

    esc_rows = []
    parity_rows = []
    for p in sorted(GRAPHS_DIR.glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        raw_name = d["parent_name"]
        short_name = "2,4-D" if raw_name == "2,4-Dichlorophenoxyacetic acid" else raw_name
        nodes = d["nodes"]
        parent = nodes[0]
        tps = [n for n in nodes if n["generation"] > 0 and n.get("plc50_pred") is not None]
        if tps:
            max_tp = max(tps, key=lambda x: x["plc50_pred"])
            delta = float(max_tp["plc50_pred"]) - float(parent["plc50_pred"])
            esc_rows.append(
                (
                    short_name,
                    float(parent["plc50_pred"]),
                    parent["risk_level"],
                    float(max_tp["plc50_pred"]),
                    max_tp["risk_level"],
                    delta,
                )
            )
        t_val = pilot_map.get(raw_name, {}).get("test_daphnia_48h_pLC50")
        if t_val is not None and parent.get("plc50_pred") is not None:
            parity_rows.append(
                (
                    short_name,
                    float(t_val),
                    float(parent["plc50_pred"]),
                    float(parent["uncertainty_std"]),
                    parent["risk_level"],
                )
            )

    esc_rows.sort(key=lambda x: -x[5])

    W, H = 3360, 1740
    img = Image.new("RGB", (W, H), WHITE)
    draw = ImageDraw.Draw(img)

    f_panel = _load_font(38, bold=True)
    f_sub = _load_font(25, bold=False)
    f_name = _load_font(23, bold=True)
    f_tick = _load_font(22, bold=False)
    f_val = _load_font(21, bold=True)
    f_leg = _load_font(23, bold=True)

    draw.text((80, 44), "(a) Secondary Ecotoxicity Shift: Precursor (G0) vs. Peak Metabolite", fill=SLATE_900, font=f_panel)
    draw.text((80, 94), "18 transforming pilot compounds ordered by ΔpLC50 = max(pLC50_TP) − pLC50_G0 (higher pLC50 = higher acute toxicity)", fill=SLATE_500, font=f_sub)

    draw.ellipse([80, 152, 108, 180], fill=WHITE, outline=SLATE_900, width=5)
    draw.text((120, 152), "Precursor (G0)", fill=SLATE_700, font=f_leg)
    draw.ellipse([365, 152, 393, 180], fill=(220, 38, 38), outline=(220, 38, 38), width=3)
    draw.text((405, 152), "Peak TP (colored by GHS/EPA risk)", fill=SLATE_700, font=f_leg)
    draw.line([(920, 166), (975, 166)], fill=(220, 38, 38), width=6)
    draw.text((988, 152), "Risk Escalation (Δ > 0)", fill=(220, 38, 38), font=f_leg)

    x0, x1 = 360, 1540
    y_top = 225
    row_h = 74
    xmin, xmax = 2.0, 8.5

    def _map_x(val: float) -> int:
        return int(x0 + ((val - xmin) / (xmax - xmin)) * (x1 - x0))

    for tick in [2, 3, 4, 5, 6, 7, 8]:
        gx = _map_x(float(tick))
        draw.line([(gx, y_top - 10), (gx, y_top + len(esc_rows) * row_h + 8)], fill=SLATE_200, width=2)
        tw, _ = _text_size(draw, str(tick), f_tick)
        draw.text((gx - tw // 2, y_top + len(esc_rows) * row_h + 18), str(tick), fill=SLATE_700, font=f_tick)
    draw.text((x0 + (x1 - x0) // 2 - 190, y_top + len(esc_rows) * row_h + 52), "Predicted Acute Toxicity pLC50 (−log10 mol/L)", fill=SLATE_700, font=f_leg)

    for idx, (name, g0, r0, tp, rtp, delta) in enumerate(esc_rows):
        yc = y_top + idx * row_h + row_h // 2
        if idx % 2 == 0:
            draw.rectangle([70, y_top + idx * row_h, 1710, y_top + (idx + 1) * row_h - 4], fill=(248, 250, 252))
        nw, nh = _text_size(draw, name, f_name)
        draw.text((x0 - nw - 20, yc - nh // 2), name, fill=SLATE_900, font=f_name)

        xg0 = _map_x(g0)
        xtp = _map_x(tp)
        line_col = (220, 38, 38) if delta > 0.05 else (22, 163, 74) if delta < -0.05 else SLATE_500
        draw.line([(xg0, yc), (xtp, yc)], fill=line_col, width=7)
        draw.ellipse([xg0 - 11, yc - 11, xg0 + 11, yc + 11], fill=WHITE, outline=RISK_COLORS[r0], width=5)
        draw.ellipse([xtp - 12, yc - 12, xtp + 12, yc + 12], fill=RISK_COLORS[rtp], outline=SLATE_900, width=2)

        d_txt = f"{delta:+.2f}"
        escalated = r0 != rtp and delta > 0
        tag = f"{d_txt} ({r0[:3]}→{rtp[:4]})" if escalated else d_txt
        draw.text((x1 + 18, yc - 12), tag, fill=line_col, font=f_val)

    draw.text((1820, 44), "(b) External Concordance vs. US EPA T.E.S.T. (n = 18)", fill=SLATE_900, font=f_panel)
    draw.text((1820, 94), "Calibrated Bayesian Committee (±1σ) vs. US EPA T.E.S.T. 48 h Daphnia magna pLC50", fill=SLATE_500, font=f_sub)

    px0, py0, px1, py1 = 1930, 225, 3260, 1555
    pmin, pmax = 2.0, 9.0

    def _px(v: float) -> int:
        return int(px0 + ((v - pmin) / (pmax - pmin)) * (px1 - px0))

    def _py(v: float) -> int:
        return int(py1 - ((v - pmin) / (pmax - pmin)) * (py1 - py0))

    band_poly = [
        (_px(2.0), _py(3.0)),
        (_px(8.0), _py(9.0)),
        (_px(9.0), _py(9.0)),
        (_px(9.0), _py(8.0)),
        (_px(3.0), _py(2.0)),
        (_px(2.0), _py(2.0)),
    ]
    draw.polygon(band_poly, fill=(239, 246, 255))

    for tick in [2, 3, 4, 5, 6, 7, 8, 9]:
        gx = _px(float(tick))
        gy = _py(float(tick))
        draw.line([(gx, py0), (gx, py1)], fill=SLATE_200, width=2)
        draw.line([(px0, gy), (px1, gy)], fill=SLATE_200, width=2)
        tw, th = _text_size(draw, str(tick), f_tick)
        draw.text((gx - tw // 2, py1 + 18), str(tick), fill=SLATE_700, font=f_tick)
        draw.text((px0 - tw - 16, gy - th // 2), str(tick), fill=SLATE_700, font=f_tick)

    draw.line([(px0, py0), (px0, py1), (px1, py1)], fill=SLATE_700, width=3)
    _draw_dashed_line(draw, _px(2.0), _py(2.0), _px(9.0), _py(9.0), (37, 99, 235), width=4, dash=14, gap=10)

    diffs = [o - t for _, t, o, _, _ in parity_rows]
    rmse = math.sqrt(sum(d * d for d in diffs) / len(diffs))
    mae = sum(abs(d) for d in diffs) / len(diffs)
    mean_t = sum(r[1] for r in parity_rows) / len(parity_rows)
    mean_o = sum(r[2] for r in parity_rows) / len(parity_rows)
    cov = sum((r[1] - mean_t) * (r[2] - mean_o) for r in parity_rows)
    var_t = sum((r[1] - mean_t) ** 2 for r in parity_rows)
    var_o = sum((r[2] - mean_o) ** 2 for r in parity_rows)
    pearson_r = cov / math.sqrt(var_t * var_o) if var_t > 0 and var_o > 0 else 0.0
    in_95 = sum(1 for _, t, o, s, _ in parity_rows if abs(o - t) <= 1.959964 * s)

    label_offsets = {
        "Chlorpyrifos": (-155, -36),
        "Diazinon": (-110, -40),
        "Malathion": (-120, 18),
        "Triclosan": (16, -12),
        "6PPD": (16, -24),
        "Diclofenac": (16, 8),
        "Ibuprofen": (16, 8),
        "2,4-D": (16, 6),
        "Caffeine": (16, -16),
        "Diuron": (16, -12),
    }

    for name, t_val, o_val, s_val, r_lvl in parity_rows:
        cx = _px(t_val)
        cy = _py(o_val)
        y_lo = min(py1, _py(o_val - s_val))
        y_hi = max(py0, _py(o_val + s_val))
        col = RISK_COLORS[r_lvl]
        draw.line([(cx, y_hi), (cx, y_lo)], fill=SLATE_500, width=3)
        draw.line([(cx - 8, y_hi), (cx + 8, y_hi)], fill=SLATE_500, width=3)
        draw.line([(cx - 8, y_lo), (cx + 8, y_lo)], fill=SLATE_500, width=3)
        draw.ellipse([cx - 12, cy - 12, cx + 12, cy + 12], fill=col, outline=SLATE_900, width=3)
        if name in label_offsets:
            dx, dy = label_offsets[name]
            draw.text((cx + dx, cy + dy), name, fill=SLATE_900, font=_load_font(20, bold=True))

    draw.rounded_rectangle([1965, 255, 2550, 465], radius=12, fill=WHITE, outline=SLATE_200, width=3)
    draw.text((1990, 275), "External Concordance (n = 18)", fill=SLATE_900, font=_load_font(25, bold=True))
    draw.text((1990, 315), f"Pearson r = {pearson_r:.3f}   |   RMSE = {rmse:.3f}", fill=SLATE_700, font=f_leg)
    draw.text((1990, 355), f"MAE = {mae:.3f} log units", fill=SLATE_700, font=f_leg)
    draw.text((1990, 395), f"Within 95% CI: {in_95}/{len(parity_rows)} ({100.0 * in_95 / len(parity_rows):.1f}%)", fill=(13, 148, 136), font=f_leg)
    draw.text((1990, 430), "Shaded band: ±1.0 log unit around y = x", fill=SLATE_500, font=_load_font(20, bold=False))

    draw.text((px0 + (px1 - px0) // 2 - 220, py1 + 52), "US EPA T.E.S.T. 48 h pLC50 (−log10 mol/L)", fill=SLATE_700, font=f_leg)
    draw.text((px0 - 105, py0 - 46), "Committee pLC50", fill=SLATE_700, font=f_leg)

    out_path = FIGURES_DIR / "secondary_toxicity_and_external_concordance.png"
    _save_supersampled(img, out_path)
    return out_path


def main() -> int:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    outputs = [
        generate_qsar_benchmark_figure(),
        generate_pilot_risk_overview_figure(),
        generate_case_studies_figure(),
        generate_escalation_and_concordance_figure(),
    ]
    for p in outputs:
        print(f"Generated {p.relative_to(REPO_ROOT)} ({p.stat().st_size / 1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
