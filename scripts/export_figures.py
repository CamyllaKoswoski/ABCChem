"""Generate publication-grade 300 DPI PNG figures in `docs/figures/` from local pipeline outputs."""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError as exc:
    raise ImportError(
        "Pillow is required to render 300 DPI PNG figures in docs/figures/. "
        "Install project dependencies from requirements.txt or environment.yml."
    ) from exc

try:
    from rdkit import Chem
    from rdkit.Chem import Draw
except ImportError as exc:
    raise ImportError(
        "RDKit is required to render 2D molecular structures in docs/figures/. "
        "Install project dependencies from requirements.txt or environment.yml."
    ) from exc

REPO_ROOT = Path(__file__).resolve().parents[1]
GRAPHS_DIR = REPO_ROOT / "outputs" / "graphs"
REPORTS_DIR = REPO_ROOT / "outputs" / "reports"
DATA_DIR = REPO_ROOT / "data" / "processed"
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

RISK_RANK = {"LOW": 0, "MODERATE": 1, "HIGH": 2, "CRITICAL": 3, "UNDETERMINED": -1}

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


def _short_compound_name(name: str) -> str:
    aliases = {
        "2,4-Dichlorophenoxyacetic acid": "2,4-D",
        "2-Hydroxy-4-methoxybenzophenone": "Oxybenzone",
        "(+)-(S)-Naproxen": "(S)-Naproxen",
    }
    return aliases.get(name, name)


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


def _load_pilot_metadata() -> Dict[str, Dict[str, Any]]:
    pilots_path = DATA_DIR / "pilot_compounds.json"
    if not pilots_path.is_file():
        return {}
    return {p["name"]: p for p in json.loads(pilots_path.read_text(encoding="utf-8")) if p.get("name")}


def _find_target_by_rule(
    graph_data: Dict[str, Any],
    rule_id: str,
    source_id: Optional[str] = None,
) -> Optional[str]:
    for edge in graph_data.get("edges", []):
        if edge.get("rule_id") == rule_id and (source_id is None or edge.get("source") == source_id):
            return str(edge["target"])
    return None


def generate_qsar_benchmark_figure() -> Path:
    bench = json.loads((REPORTS_DIR / "qsar_benchmark_report.json").read_text(encoding="utf-8"))
    audit = json.loads((REPORTS_DIR / "data_audit_report.json").read_text(encoding="utf-8"))
    indiv = bench["individual_models"]
    comm = bench["committee"]
    n_test = int(comm["test_metrics"]["n_samples"])
    n_compounds = int(
        bench.get("dataset_counts", {}).get("input_rows")
        or audit.get("summary", {}).get("aggregated_qsar_compounds", 0)
    )
    ec_merged = audit.get("sources", {}).get("ecotox_merged", {})
    n_unique_rows = int(ec_merged.get("merged_unique_rows", 0))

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
    draw.text(
        (80, 102),
        f"Daphnia magna 48 h (LC50 + EC50, n_total = {n_compounds:,}, n_test = {n_test})",
        fill=SLATE_500,
        font=f_sub,
    )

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
    draw.text(
        (1680, 102),
        "Empirical Coverage (PICP) vs. 0.95 Nominal Target & Interval Width (MPIW)",
        fill=SLATE_500,
        font=f_sub,
    )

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
        w2b, _ = _text_size(draw, t2b, f_inner)
        y_t1 = min(by0 - h1 - 12, y_nom - h1 - 12) if picp >= 0.90 else by0 - h1 - 10
        draw.text((int(cx - w1 / 2), y_t1), t1, fill=SLATE_900, font=f_val)
        draw.text((int(cx - w2a / 2), by0 + 24), t2a, fill=WHITE, font=f_inner)
        draw.text((int(cx - w2b / 2), by0 + 28 + h2a), t2b, fill=WHITE, font=f_inner)

        parts = label.split(" ", 1)
        y_lbl = p2_y1 + 22
        for line in parts:
            lw, lh = _text_size(draw, line, f_tick)
            draw.text((int(cx - lw / 2), y_lbl), line, fill=SLATE_900, font=f_tick)
            y_lbl += lh + 6

    draw.text((p2_x0 - 80, p2_y0 - 46), "PICP", fill=SLATE_700, font=f_axis)

    draw.rectangle([80, 1260, W - 80, 1410], fill=SLATE_100, outline=SLATE_200, width=2)
    best_lbl, best_data = min(order, key=lambda item: float(item[1]["test_metrics"]["rmse"]))
    summary_text = (
        f"Dataset: {n_compounds:,} unique Daphnia magna 48 h compounds ({n_unique_rows:,} deduplicated local ECOTOX records)  |  "
        f"Best point accuracy: {best_lbl} (RMSE = {best_data['test_metrics']['rmse']:.3f}, "
        f"R² = {best_data['test_metrics']['r2']:.3f}, PICP = {best_data['test_uq_metrics']['picp']:.3f})  |  "
        f"Calibrated Committee scale = {comm['calibration_scale']:.3f}"
    )
    draw.text((110, 1320), summary_text, fill=SLATE_700, font=_load_font(22, bold=False))

    out_path = FIGURES_DIR / "qsar_committee_benchmark.png"
    _save_supersampled(img, out_path)
    return out_path


def generate_pilot_risk_overview_figure() -> Path:
    pilot_meta = _load_pilot_metadata()
    rules_audit = json.loads((REPORTS_DIR / "loaded_rules_audit.json").read_text(encoding="utf-8"))
    cts_report_path = REPORTS_DIR / "cts_photolysis_extraction_report.json"
    cts_report = (
        json.loads(cts_report_path.read_text(encoding="utf-8"))
        if cts_report_path.is_file()
        else {}
    )
    n_cts_hydro = int(cts_report.get("validated_cts_hydrolysis_rules", 0))
    n_env = int(rules_audit.get("envmicro", {}).get("rule_count", 0))
    n_ox = int(rules_audit.get("oxidation", {}).get("rule_count", 0))
    n_hy = int(rules_audit.get("hydrolysis", {}).get("rule_count", 0))
    n_ph = int(rules_audit.get("photolysis", {}).get("rule_count", 0))
    n_rules = n_env + n_ox + n_hy + n_ph

    items = []
    for p in sorted(GRAPHS_DIR.glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        nodes = d["nodes"]
        edges = d["edges"]
        rcounts = Counter(n["risk_level"] for n in nodes)
        pcounts = Counter(e["pathway_type"] for e in edges)
        raw_name = d["parent_name"]
        cohort = pilot_meta.get(raw_name, {}).get("cohort", "pilot_ccd")
        short_name = _short_compound_name(raw_name)
        items.append((short_name, cohort, len(nodes), len(edges), rcounts, pcounts))

    items.sort(key=lambda x: (-x[2], -x[3], x[0]))

    n_ccd = sum(1 for it in items if it[1] == "pilot_ccd")
    n_exp = sum(1 for it in items if it[1] == "cts_expansion")
    n_inc = sum(1 for it in items if it[1] == "incremental_batch")
    two_col = len(items) > 34
    per_col = math.ceil(len(items) / 2) if two_col else len(items)
    row_h = 56 if two_col else 72
    y_top = 265
    W = 3680 if two_col else 2960
    H = y_top + per_col * row_h + 215
    img = Image.new("RGB", (W, H), WHITE)
    draw = ImageDraw.Draw(img)

    f_title = _load_font(38, bold=True)
    f_sub = _load_font(24, bold=False)
    f_name = _load_font(21 if two_col else 25, bold=True)
    f_tag = _load_font(15 if two_col else 17, bold=True)
    f_num = _load_font(19 if two_col else 22, bold=False)
    f_leg = _load_font(22, bold=True)

    cohort_desc = (
        f"{n_ccd} CompTox Pilots + {n_exp} CTS Expansion + {n_inc} Incremental Batch"
        if n_inc > 0
        else f"{n_ccd} CompTox Pilots + {n_exp} CTS Expansion"
    )
    draw.text(
        (80, 46),
        f"Expanded Cohort (n = {len(items)}: {cohort_desc}): Cascade Size & Risk Profile",
        fill=SLATE_900,
        font=f_title,
    )
    draw.text(
        (80, 100),
        f"Deterministic 2-generation cascades (surface water, {n_rules} active SMARTS/SMIRKS rules: {n_env} ENVMICRO + {n_ox} oxidation + {n_hy} hydrolysis + {n_ph} CTS photolysis)",
        fill=SLATE_500,
        font=f_sub,
    )

    risk_order = [
        ("CRITICAL", "CRITICAL (LC50 <= 1 mg/L)"),
        ("HIGH", "HIGH (1–10 mg/L)"),
        ("MODERATE", "MODERATE (10–100 mg/L)"),
        ("LOW", "LOW (> 100 mg/L)"),
    ]
    lx = 80
    for rkey, rlabel in risk_order:
        draw.rounded_rectangle([lx, 162, lx + 28, 190], radius=5, fill=RISK_COLORS[rkey])
        draw.text((lx + 38, 162), rlabel, fill=SLATE_700, font=f_leg)
        tw, _ = _text_size(draw, rlabel, f_leg)
        lx += tw + 66

    draw.rounded_rectangle([lx, 162, lx + 56, 190], radius=6, fill=(37, 99, 235))
    draw.text((lx + 9, 166), "EXP", fill=WHITE, font=f_tag)
    draw.text((lx + 66, 162), "CTS Expansion", fill=(37, 99, 235), font=f_leg)
    lx += 270
    if n_inc > 0:
        draw.rounded_rectangle([lx, 162, lx + 56, 190], radius=6, fill=(109, 40, 217))
        draw.text((lx + 11, 166), "INC", fill=WHITE, font=f_tag)
        draw.text((lx + 66, 162), "Incremental Batch", fill=(109, 40, 217), font=f_leg)

    max_nodes = max(it[2] for it in items)
    x_scale_max = max(40, int(math.ceil(max_nodes / 10.0) * 10))
    tick_step = 10 if x_scale_max <= 60 else 20

    col_specs = (
        [(70, 455, 1140, 1790), (1890, 2275, 2960, 3610)]
        if two_col
        else [(75, 470, 1910, W - 75)]
    )

    for col_idx, (c_left, x_left, x_bar_max, c_right) in enumerate(col_specs):
        col_items = items[col_idx * per_col : (col_idx + 1) * per_col]
        if not col_items:
            continue
        col_bottom = y_top + len(col_items) * row_h
        for tick in range(0, x_scale_max + 1, tick_step):
            gx = int(x_left + (tick / x_scale_max) * (x_bar_max - x_left))
            draw.line([(gx, y_top - 10), (gx, col_bottom + 8)], fill=SLATE_200, width=2)
            tw, _ = _text_size(draw, str(tick), f_num)
            draw.text((gx - tw // 2, col_bottom + 18), str(tick), fill=SLATE_700, font=f_num)

        draw.text(
            (x_left + (x_bar_max - x_left) // 2 - 140, col_bottom + 50),
            "Total Graph Nodes (G0 + G1 + G2)",
            fill=SLATE_700,
            font=f_leg,
        )
        draw.text(
            (x_bar_max + 22, y_top - 38),
            "Nodes | Edges | Active Pathways",
            fill=SLATE_700,
            font=f_leg,
        )

        for idx, (name, cohort, nnodes, nedges, rcounts, pcounts) in enumerate(col_items):
            y0 = y_top + idx * row_h
            if idx % 2 == 0:
                draw.rectangle([c_left, y0, c_right, y0 + row_h - 3], fill=(248, 250, 252))

            name_right = x_left - 18
            if cohort == "cts_expansion":
                bw = 48 if two_col else 54
                bx0 = x_left - bw - 12
                draw.rounded_rectangle([bx0, y0 + 15, bx0 + bw, y0 + row_h - 15], radius=6, fill=(37, 99, 235))
                draw.text((bx0 + 7, y0 + (row_h - 18) // 2), "EXP", fill=WHITE, font=f_tag)
                name_right = bx0 - 10
            elif cohort == "incremental_batch":
                bw = 48 if two_col else 54
                bx0 = x_left - bw - 12
                draw.rounded_rectangle([bx0, y0 + 15, bx0 + bw, y0 + row_h - 15], radius=6, fill=(109, 40, 217))
                draw.text((bx0 + 9, y0 + (row_h - 18) // 2), "INC", fill=WHITE, font=f_tag)
                name_right = bx0 - 10

            disp_name = name if len(name) <= 24 else name[:22] + "…"
            nw, nh = _text_size(draw, disp_name, f_name)
            draw.text((name_right - nw, y0 + (row_h - nh) // 2 - 1), disp_name, fill=SLATE_900, font=f_name)

            cur_x = float(x_left)
            bar_y0, bar_y1 = y0 + 12, y0 + row_h - 14
            for rkey, _ in risk_order:
                cnt = rcounts.get(rkey, 0)
                if cnt <= 0:
                    continue
                seg_w = (cnt / x_scale_max) * (x_bar_max - x_left)
                draw.rectangle([int(cur_x), bar_y0, int(cur_x + seg_w), bar_y1], fill=RISK_COLORS[rkey])
                cur_x += seg_w

            pw_parts = []
            for pkey, short in [("photolysis", "Ph"), ("hydrolysis", "Hy"), ("oxidation", "Ox"), ("envmicro", "EM")]:
                c = pcounts.get(pkey, 0)
                if c > 0:
                    pw_parts.append(f"{short}:{c}")
            pw_txt = " ".join(pw_parts) if pw_parts else "0 TPs (precursor only)"
            meta = f"{nnodes:2d}n | {nedges:2d}e [{pw_txt}]"
            draw.text((x_bar_max + 22, y0 + (row_h - 20) // 2), meta, fill=SLATE_700, font=f_num)

    draw.text(
        (80, H - 56),
        f"Pathways: Ph = Direct Photolysis (US EPA CTS, {n_ph} rules)  |  Hy = Hydrolysis ({n_hy} total; {n_cts_hydro} CTS)  |  Ox = Oxidation ({n_ox})  |  EM = ENVMICRO ({n_env})",
        fill=SLATE_500,
        font=f_num,
    )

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

    f_hdr = _load_font(23, bold=True)
    f_sub = _load_font(19, bold=False)
    f_stat = _load_font(20, bold=True)

    badge = risk
    bw, _ = _text_size(draw, badge, f_sub)
    badge_x0 = x + w - bw - 30
    draw.rounded_rectangle([badge_x0, y + 14, x + w - 12, y + 48], radius=8, fill=border_col)
    draw.text((badge_x0 + 9, y + 19), badge, fill=WHITE, font=f_sub)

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
    draw.text(
        (80, 96),
        f"{len(d_6ppd['nodes'])} nodes, {len(d_6ppd['edges'])} directed edges with RDKit 2D structures, predicted acute toxicity (Daphnia magna 48 h), and Bayesian pathway probability",
        fill=SLATE_500,
        font=f_sub,
    )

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
        if s not in pos6 or t not in pos6:
            continue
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
        if nid in n6:
            _draw_mol_card(img, draw, px, py, cw, ch, n6[nid], sub6[nid])

    nd = {n["id"]: n for n in d_diclo["nodes"]}
    id_carb = _find_target_by_rule(d_diclo, "CTS_PHOTO_015", "N000")
    id_alc = _find_target_by_rule(d_diclo, "CTS_PHOTO_007", "N000")
    id_co = _find_target_by_rule(d_diclo, "CTS_PHOTO_008", "N000")
    id_dec = _find_target_by_rule(d_diclo, "CTS_PHOTO_006", "N000")
    peak_g2 = max(
        (n for n in d_diclo["nodes"] if n["generation"] > 0),
        key=lambda x: float(x["plc50_pred"]),
    )

    diclo_sel = [
        ("N000", "Parent (G0)"),
        (id_carb, "G1 Carbazole Photocycl."),
        (id_alc, "G1 Photodecarb. -> Alcohol"),
        (id_co, "G1 Photodecarb. -> Carbonyl"),
        (peak_g2["id"], f"Peak TP (G{peak_g2['generation']})"),
    ]
    diclo_sel = [(nid, desc) for nid, desc in diclo_sel if nid and nid in nd]

    draw.rectangle([2580, 180, 3310, 1295], fill=SLATE_100, outline=SLATE_200, width=3)
    draw.text((2615, 215), "Risk Escalation Summary", fill=SLATE_900, font=_load_font(30, bold=True))
    draw.text(
        (2615, 260),
        f"Diclofenac ({len(d_diclo['nodes'])} nodes, {len(d_diclo['edges'])} edges)",
        fill=SLATE_700,
        font=_load_font(25, bold=True),
    )

    sy = 330
    for nid, desc in diclo_sel:
        item = nd[nid]
        rcol = RISK_COLORS[item["risk_level"]]
        draw.rounded_rectangle([2615, sy, 3275, sy + 162], radius=12, fill=WHITE, outline=rcol, width=4)
        draw.text((2635, sy + 14), f"{nid} · {desc}", fill=SLATE_900, font=_load_font(23, bold=True))
        draw.text(
            (2635, sy + 52),
            f"LC50 = {item['lc50_pred']:.2f} mg/L  (pLC50 = {item['plc50_pred']:.2f} ± {item['uncertainty_std']:.2f})",
            fill=SLATE_700,
            font=_load_font(21, bold=False),
        )
        draw.text(
            (2635, sy + 88),
            f"95% CI pLC50: [{item['ci_low']:.2f}, {item['ci_high']:.2f}]  |  P = {item['pathway_prob']:.2f}",
            fill=SLATE_500,
            font=_load_font(20, bold=False),
        )
        f_badge = _load_font(20, bold=True)
        bw, _ = _text_size(draw, item["risk_level"], f_badge)
        draw.rounded_rectangle([2635, sy + 120, 2635 + bw + 26, sy + 150], radius=6, fill=rcol)
        draw.text((2648, sy + 123), item["risk_level"], fill=WHITE, font=f_badge)
        sy += 186

    g0_d = nd["N000"]
    g1_photo_cards = [
        ("N000", "Parent: Diclofenac", 100),
        (id_carb, "G0 -> G1 Carbazole Photocycl.", 760),
        (id_alc, "G0 -> G1 Photodecarb. (Alcohol)", 1420),
        (id_co, "G0 -> G1 Photodecarb. (Carbonyl)", 2080),
        (id_dec, "G0 -> G1 Photodecarboxylation", 2740),
    ]
    g1_lc50s = [nd[nid]["lc50_pred"] for nid, _, _ in g1_photo_cards[1:] if nid and nid in nd]

    draw.line([(80, 1365), (W - 80, 1365)], fill=SLATE_200, width=3)
    draw.text((80, 1400), "(b) Diclofenac — Emerging Toxicity Escalation Across Direct Photolysis Products", fill=SLATE_900, font=f_panel)
    draw.text(
        (80, 1452),
        f"Precursor predicted as {g0_d['risk_level']} ({g0_d['lc50_pred']:.2f} mg/L) transforms via CTS photolysis into G1 products ({min(g1_lc50s):.2f}–{max(g1_lc50s):.2f} mg/L) and peak {peak_g2['risk_level']} G{peak_g2['generation']} ({peak_g2['lc50_pred']:.2f} mg/L)",
        fill=SLATE_500,
        font=f_sub,
    )

    cw2, ch2 = 560, 500
    cy2 = 1585
    bus_y = 1530
    parent_cx = 100 + cw2 // 2
    draw.line([(parent_cx, cy2), (parent_cx, bus_y), (2740 + cw2 // 2, bus_y)], fill=PATHWAY_COLORS["photolysis"], width=6)
    for idx, (nid, desc, cx) in enumerate(g1_photo_cards):
        if not nid or nid not in nd:
            continue
        _draw_mol_card(img, draw, cx, cy2, cw2, ch2, nd[nid], desc)
        if idx > 0:
            _draw_arrow(draw, cx + cw2 // 2, bus_y, cx + cw2 // 2, cy2 - 4, PATHWAY_COLORS["photolysis"], width=6, head_len=18)

    out_path = FIGURES_DIR / "transformation_cascade_case_studies.png"
    _save_supersampled(img, out_path)
    return out_path


def generate_caffeine_and_expansion_cascades_figure() -> Path:
    d_caf = json.loads((GRAPHS_DIR / "Caffeine.json").read_text(encoding="utf-8"))
    d_ace = json.loads((GRAPHS_DIR / "Acetaminophen.json").read_text(encoding="utf-8"))
    d_nap = json.loads((GRAPHS_DIR / "S_Naproxen.json").read_text(encoding="utf-8"))

    W, H = 3400, 2240
    img = Image.new("RGB", (W, H), WHITE)
    draw = ImageDraw.Draw(img)

    f_panel = _load_font(40, bold=True)
    f_sub = _load_font(25, bold=False)
    f_edge = _load_font(20, bold=True)
    f_leg = _load_font(23, bold=True)

    nc = {n["id"]: n for n in d_caf["nodes"]}
    c_g0 = nc["N000"]
    c_g1 = _find_target_by_rule(d_caf, "CTS_HYDRO_001", "N000")
    c_g2_alc = _find_target_by_rule(d_caf, "CTS_PHOTO_035", c_g1)
    c_g2_dec = _find_target_by_rule(d_caf, "CTS_PHOTO_034", c_g1)
    c_g2_env = [
        e["target"]
        for e in d_caf["edges"]
        if e["source"] == c_g1 and e["pathway_type"] == "envmicro" and e["target"] in nc
    ]
    c_g2_env_main = max(c_g2_env, key=lambda x: nc[x]["mw"]) if c_g2_env else None

    c_hydro_p = next(
        (float(e["step_prob_mean"]) for e in d_caf["edges"] if e.get("rule_id") == "CTS_HYDRO_001" and e.get("source") == "N000"),
        0.0,
    )
    draw.text((80, 44), "(a) Caffeine — Real 2-Generation Cascade (CTS Imide Hydrolysis -> Photodecarboxylation & ENVMICRO)", fill=SLATE_900, font=f_panel)
    draw.text(
        (80, 96),
        f"{len(d_caf['nodes'])} nodes, {len(d_caf['edges'])} directed edges | Hydrolytic ring opening (p = {c_hydro_p:.2f}) unlocks G2 photolysis yielding {nc[c_g2_alc]['risk_level']} risk metabolite ({nc[c_g2_alc]['lc50_pred']:.2f} mg/L)",
        fill=SLATE_500,
        font=f_sub,
    )

    lx = 80
    for pkey, plabel in [
        ("hydrolysis", "CTS Imide Hydrolysis"),
        ("photolysis", "CTS Direct Photolysis"),
        ("envmicro", "ENVMICRO (BioTransformer)"),
    ]:
        draw.line([(lx, 158), (lx + 45, 158)], fill=PATHWAY_COLORS[pkey], width=7)
        draw.text((lx + 58, 144), plabel, fill=SLATE_700, font=f_leg)
        tw, _ = _text_size(draw, plabel, f_leg)
        lx += tw + 115

    cw, ch = 600, 355
    pos_c: Dict[str, Tuple[int, int]] = {"N000": (90, 480)}
    sub_c: Dict[str, str] = {"N000": "Parent: Caffeine (G0)"}
    if c_g1:
        pos_c[c_g1] = (1080, 480)
        sub_c[c_g1] = "G1 Imide Hydrolysis Acid"
    g2_slots = [
        (c_g2_alc, (2180, 190), "G2 Photodecarb. to Alcohol"),
        (c_g2_dec, (2180, 575), "G2 Photodecarboxylation"),
        (c_g2_env_main, (2180, 960), "G2 ENVMICRO Urea Cleavage"),
    ]
    for nid, coords, desc in g2_slots:
        if nid and nid in nc:
            pos_c[nid] = coords
            sub_c[nid] = desc

    for e in d_caf["edges"]:
        s, t = e["source"], e["target"]
        if s not in pos_c or t not in pos_c:
            continue
        x0, y0 = pos_c[s]
        x1, y1 = pos_c[t]
        col = PATHWAY_COLORS.get(e["pathway_type"], SLATE_500)
        _draw_arrow(draw, x0 + cw + 6, y0 + ch // 2, x1 - 8, y1 + ch // 2, col, width=6, head_len=20)
        mx = (x0 + cw + x1) // 2
        my = (y0 + y1 + ch) // 2 - 26
        elbl = f"{e['pathway_type']} (p={e['step_prob_mean']:.2f})"
        ew, eh = _text_size(draw, elbl, f_edge)
        draw.rounded_rectangle([mx - ew // 2 - 10, my - 6, mx + ew // 2 + 10, my + eh + 6], radius=6, fill=WHITE, outline=col, width=2)
        draw.text((mx - ew // 2, my), elbl, fill=col, font=f_edge)

    for nid, (px, py) in pos_c.items():
        _draw_mol_card(img, draw, px, py, cw, ch, nc[nid], sub_c[nid])

    draw.rectangle([2855, 220, 3330, 1270], fill=SLATE_100, outline=SLATE_200, width=3)
    draw.text((2885, 255), "Caffeine vs. BPA", fill=SLATE_900, font=_load_font(29, bold=True))
    draw.text((2885, 300), "Observed CTS Evidence", fill=SLATE_500, font=_load_font(22, bold=False))
    notes = [
        ("Caffeine (58-08-2)", (13, 148, 136), [
            f"G0: {c_g0['risk_level']} ({c_g0['lc50_pred']:.1f} mg/L)",
            "Step 1: Imide Hydrolysis",
            "Step 2: Photodecarboxylation",
            f"Peak G2: {nc[c_g2_alc]['risk_level']} ({nc[c_g2_alc]['lc50_pred']:.2f} mg/L)",
            f"Shift: {nc[c_g2_alc]['plc50_pred'] - c_g0['plc50_pred']:+.2f} pLC50",
        ]),
        ("Bisphenol A (80-05-7)", (100, 116, 139), [
            "CTS gentrans export:",
            "1 row (precursor only)",
            "0 routes / 0 products",
            "Graph kept strictly at",
            "1 node / 0 edges.",
        ]),
    ]
    ny = 365
    for title_n, ncol, lines_n in notes:
        draw.rounded_rectangle([2885, ny, 3300, ny + 390], radius=12, fill=WHITE, outline=ncol, width=4)
        draw.text((2910, ny + 22), title_n, fill=ncol, font=_load_font(24, bold=True))
        ly = ny + 76
        for ln in lines_n:
            draw.text((2910, ly), ln, fill=SLATE_700, font=_load_font(21, bold=False))
            ly += 54
        ny += 435

    draw.line([(80, 1375), (W - 80, 1375)], fill=SLATE_200, width=3)
    draw.text((80, 1410), "(b) Expansion Cohort Highlights — Acetaminophen & (+)-(S)-Naproxen Photolysis Escalation", fill=SLATE_900, font=f_panel)
    draw.text(
        (80, 1462),
        "Newly added CTS expansion pharmaceuticals demonstrating acute risk escalation (MODERATE -> CRITICAL / HIGH) under validated photolysis rules",
        fill=SLATE_500,
        font=f_sub,
    )

    na = {n["id"]: n for n in d_ace["nodes"]}
    ace_tp = max((n for n in d_ace["nodes"] if n["generation"] > 0), key=lambda x: x["plc50_pred"])
    cw_e, ch_e = 540, 480
    cy_e = 1650
    _draw_mol_card(img, draw, 90, cy_e, cw_e, ch_e, na["N000"], "Parent: Acetaminophen")
    _draw_mol_card(img, draw, 790, cy_e, cw_e, ch_e, ace_tp, "G1 N-aryl Amide Photohydrolysis")
    _draw_arrow(draw, 90 + cw_e + 8, cy_e + ch_e // 2, 790 - 8, cy_e + ch_e // 2, PATHWAY_COLORS["photolysis"], width=6, head_len=18)
    ace_photo_p = next(
        (float(e["step_prob_mean"]) for e in d_ace["edges"] if e.get("target") == ace_tp["id"]),
        0.0,
    )
    draw.rounded_rectangle([650, cy_e + ch_e // 2 - 42, 770, cy_e + ch_e // 2 - 6], radius=6, fill=WHITE, outline=PATHWAY_COLORS["photolysis"], width=2)
    draw.text((662, cy_e + ch_e // 2 - 36), f"Photo ({ace_photo_p:.2f})", fill=PATHWAY_COLORS["photolysis"], font=_load_font(17, bold=True))

    draw.line([(1395, 1545), (1395, 2170)], fill=SLATE_200, width=3)

    nn = {n["id"]: n for n in d_nap["nodes"]}
    nap_rearr = _find_target_by_rule(d_nap, "CTS_PHOTO_033", "N000")
    nap_dec = _find_target_by_rule(d_nap, "CTS_PHOTO_006", "N000")
    nap_cards = [
        ("N000", "Parent: (S)-Naproxen", 1460),
        (nap_rearr, "G1 2-Naphthoxy Rearrang.", 2120),
        (nap_dec, "G1 Photodecarboxylation", 2780),
    ]
    bus_y2 = 1585
    p_nap_cx = 1460 + cw_e // 2
    draw.line([(p_nap_cx, cy_e), (p_nap_cx, bus_y2), (2780 + cw_e // 2, bus_y2)], fill=PATHWAY_COLORS["photolysis"], width=6)
    for idx, (nid, desc, cx) in enumerate(nap_cards):
        if not nid or nid not in nn:
            continue
        _draw_mol_card(img, draw, cx, cy_e, cw_e, ch_e, nn[nid], desc)
        if idx > 0:
            _draw_arrow(draw, cx + cw_e // 2, bus_y2, cx + cw_e // 2, cy_e - 4, PATHWAY_COLORS["photolysis"], width=6, head_len=18)

    out_path = FIGURES_DIR / "caffeine_and_expansion_cascades.png"
    _save_supersampled(img, out_path)
    return out_path


def generate_escalation_and_concordance_figure() -> Path:
    pilot_map = _load_pilot_metadata()

    esc_rows = []
    test_rows = []
    exp_rows = []
    zero_tp_names = []
    for p in sorted(GRAPHS_DIR.glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        raw_name = d["parent_name"]
        short_name = _short_compound_name(raw_name)
        info = pilot_map.get(raw_name, {})
        cohort = info.get("cohort", "pilot_ccd")
        nodes = d["nodes"]
        parent = nodes[0]
        tps = [n for n in nodes if n["generation"] > 0 and n.get("plc50_pred") is not None]
        if tps:
            max_tp = max(tps, key=lambda x: x["plc50_pred"])
            delta = float(max_tp["plc50_pred"]) - float(parent["plc50_pred"])
            esc_rows.append(
                (
                    short_name,
                    cohort,
                    float(parent["plc50_pred"]),
                    parent["risk_level"],
                    float(max_tp["plc50_pred"]),
                    max_tp["risk_level"],
                    delta,
                )
            )
        else:
            zero_tp_names.append(short_name)

        t_val = info.get("test_daphnia_48h_pLC50")
        if t_val is not None and parent.get("plc50_pred") is not None:
            test_rows.append(
                (
                    short_name,
                    float(t_val),
                    float(parent["plc50_pred"]),
                    float(parent["uncertainty_std"]),
                    parent["risk_level"],
                )
            )
        e_val = info.get("ecotox_experimental_pLC50")
        if e_val is not None and parent.get("plc50_pred") is not None:
            exp_rows.append(
                (
                    short_name,
                    float(e_val),
                    float(parent["plc50_pred"]),
                    float(parent["uncertainty_std"]),
                    parent["risk_level"],
                )
            )

    esc_rows.sort(key=lambda x: -x[6])
    total_transforming = len(esc_rows)
    n_escal = sum(
        1 for _, _, _, r0, _, rtp, dlt in esc_rows if RISK_RANK.get(rtp, -1) > RISK_RANK.get(r0, -1) and dlt > 0
    )
    display_rows = esc_rows[:28] if len(esc_rows) > 30 else esc_rows

    row_h = 62
    y_top = 225
    W = 3420
    H = max(1960, y_top + len(display_rows) * row_h + 150)
    img = Image.new("RGB", (W, H), WHITE)
    draw = ImageDraw.Draw(img)

    f_panel = _load_font(38, bold=True)
    f_sub = _load_font(24, bold=False)
    f_name = _load_font(22, bold=True)
    f_tick = _load_font(21, bold=False)
    f_val = _load_font(20, bold=True)
    f_leg = _load_font(22, bold=True)

    title_a = (
        f"(a) Top {len(display_rows)} of {total_transforming} Transforming Compounds by ΔpLC50"
        if len(display_rows) < total_transforming
        else f"(a) Secondary Ecotoxicity Shift across {total_transforming} Transforming Compounds"
    )
    draw.text((80, 44), title_a, fill=SLATE_900, font=f_panel)
    zero_note = f" | {len(zero_tp_names)} compounds with 0 TPs" if zero_tp_names else ""
    draw.text(
        (80, 94),
        f"{n_escal} GHS/EPA risk escalations ordered by ΔpLC50 = max(pLC50_TP) − pLC50_G0{zero_note}",
        fill=SLATE_500,
        font=f_sub,
    )

    draw.ellipse([80, 152, 106, 178], fill=WHITE, outline=SLATE_900, width=4)
    draw.text((118, 152), "Precursor (G0)", fill=SLATE_700, font=f_leg)
    draw.ellipse([330, 152, 356, 178], fill=(220, 38, 38), outline=(220, 38, 38), width=3)
    draw.text((368, 152), "Peak TP", fill=SLATE_700, font=f_leg)
    draw.line([(500, 165), (545, 165)], fill=(220, 38, 38), width=6)
    draw.text((557, 152), "Escalation (Δ > 0)", fill=(220, 38, 38), font=f_leg)
    draw.text((825, 152), "* = CTS Exp.", fill=(37, 99, 235), font=f_leg)
    draw.text((1020, 152), "† = Incremental", fill=(109, 40, 217), font=f_leg)

    x0, x1 = 365, 1485
    xmin, xmax = 2.5, 8.5

    def _map_x(val: float) -> int:
        vc = min(max(val, xmin), xmax)
        return int(x0 + ((vc - xmin) / (xmax - xmin)) * (x1 - x0))

    for tick in [3, 4, 5, 6, 7, 8]:
        gx = _map_x(float(tick))
        draw.line([(gx, y_top - 10), (gx, y_top + len(display_rows) * row_h + 8)], fill=SLATE_200, width=2)
        tw, _ = _text_size(draw, str(tick), f_tick)
        draw.text((gx - tw // 2, y_top + len(display_rows) * row_h + 18), str(tick), fill=SLATE_700, font=f_tick)
    draw.text(
        (x0 + (x1 - x0) // 2 - 190, y_top + len(display_rows) * row_h + 52),
        "Predicted Acute Toxicity pLC50 (−log10 mol/L)",
        fill=SLATE_700,
        font=f_leg,
    )

    for idx, (name, cohort, g0, r0, tp, rtp, delta) in enumerate(display_rows):
        yc = y_top + idx * row_h + row_h // 2
        if idx % 2 == 0:
            draw.rectangle([70, y_top + idx * row_h, 1745, y_top + (idx + 1) * row_h - 3], fill=(248, 250, 252))
        suffix = " *" if cohort == "cts_expansion" else (" †" if cohort == "incremental_batch" else "")
        short_lbl = name if len(name) <= 22 else name[:20] + "…"
        lbl = f"{short_lbl}{suffix}"
        lcol = (30, 64, 175) if cohort == "cts_expansion" else ((109, 40, 217) if cohort == "incremental_batch" else SLATE_900)
        nw, nh = _text_size(draw, lbl, f_name)
        draw.text((x0 - nw - 18, yc - nh // 2), lbl, fill=lcol, font=f_name)

        xg0 = _map_x(g0)
        xtp = _map_x(tp)
        line_col = (220, 38, 38) if delta > 0.05 else (22, 163, 74) if delta < -0.05 else SLATE_500
        draw.line([(xg0, yc), (xtp, yc)], fill=line_col, width=6)
        draw.ellipse([xg0 - 10, yc - 10, xg0 + 10, yc + 10], fill=WHITE, outline=RISK_COLORS[r0], width=4)
        draw.ellipse([xtp - 11, yc - 11, xtp + 11, yc + 11], fill=RISK_COLORS[rtp], outline=SLATE_900, width=2)

        d_txt = f"{delta:+.2f}"
        escalated = RISK_RANK.get(rtp, -1) > RISK_RANK.get(r0, -1) and delta > 0
        tag = f"{d_txt} ({r0[:3]}→{rtp[:4]})" if escalated else d_txt
        draw.text((x1 + 16, yc - 11), tag, fill=line_col, font=f_val)

    def _stats(rows: List[Tuple[str, float, float, float, str]]) -> Tuple[float, float, float, int]:
        if not rows:
            return 0.0, 0.0, 0.0, 0
        diffs = [o - t for _, t, o, _, _ in rows]
        rmse = math.sqrt(sum(d * d for d in diffs) / len(diffs))
        mae = sum(abs(d) for d in diffs) / len(diffs)
        mt = sum(r[1] for r in rows) / len(rows)
        mo = sum(r[2] for r in rows) / len(rows)
        cov = sum((r[1] - mt) * (r[2] - mo) for r in rows)
        vt = sum((r[1] - mt) ** 2 for r in rows)
        vo = sum((r[2] - mo) ** 2 for r in rows)
        r_val = cov / math.sqrt(vt * vo) if vt > 0 and vo > 0 else 0.0
        in95 = sum(1 for _, t, o, s, _ in rows if abs(o - t) <= 1.959964 * s)
        return r_val, rmse, mae, in95

    r_t, rmse_t, mae_t, in95_t = _stats(test_rows)
    r_e, rmse_e, mae_e, in95_e = _stats(exp_rows)

    draw.text((1850, 44), "(b) External & Experimental Parity (48 h Daphnia magna)", fill=SLATE_900, font=f_panel)
    draw.text(
        (1850, 94),
        f"Committee (±1σ) vs. US EPA T.E.S.T. (n = {len(test_rows)}) & ECOTOX Exp. (n = {len(exp_rows)})",
        fill=SLATE_500,
        font=f_sub,
    )

    px0, py0, px1, py1 = 1960, 225, 3320, 1740
    pmin, pmax = 2.0, 9.2

    def _px(v: float) -> int:
        return int(px0 + ((v - pmin) / (pmax - pmin)) * (px1 - px0))

    def _py(v: float) -> int:
        return int(py1 - ((v - pmin) / (pmax - pmin)) * (py1 - py0))

    band_poly = [
        (_px(2.0), _py(3.0)),
        (_px(8.2), _py(9.2)),
        (_px(9.2), _py(9.2)),
        (_px(9.2), _py(8.2)),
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
    _draw_dashed_line(draw, _px(2.0), _py(2.0), _px(9.2), _py(9.2), (37, 99, 235), width=4, dash=14, gap=10)

    for _, e_val, o_val, s_val, _ in exp_rows:
        cx, cy = _px(e_val), _py(o_val)
        draw.polygon([(cx, cy - 11), (cx + 11, cy), (cx, cy + 11), (cx - 11, cy)], fill=(13, 148, 136), outline=SLATE_900)

    label_offsets = {
        "Chlorpyrifos": (18, 14),
        "Diazinon": (-32, -44),
        "Malathion": (-126, -12),
        "Triclosan": (16, -12),
        "6PPD": (16, -24),
        "Diclofenac": (16, 8),
        "2,4-D": (16, 6),
        "Caffeine": (16, -16),
    }

    for name, t_val, o_val, s_val, r_lvl in test_rows:
        cx = _px(t_val)
        cy = _py(o_val)
        y_lo = min(py1, _py(o_val - s_val))
        y_hi = max(py0, _py(o_val + s_val))
        col = RISK_COLORS[r_lvl]
        draw.line([(cx, y_hi), (cx, y_lo)], fill=SLATE_500, width=3)
        draw.line([(cx - 7, y_hi), (cx + 7, y_hi)], fill=SLATE_500, width=3)
        draw.line([(cx - 7, y_lo), (cx + 7, y_lo)], fill=SLATE_500, width=3)
        draw.ellipse([cx - 11, cy - 11, cx + 11, cy + 11], fill=col, outline=SLATE_900, width=3)
        if name in label_offsets:
            dx, dy = label_offsets[name]
            draw.text((cx + dx, cy + dy), name, fill=SLATE_900, font=_load_font(19, bold=True))

    draw.rounded_rectangle([1990, 250, 2720, 565], radius=12, fill=WHITE, outline=SLATE_200, width=3)
    draw.text((2015, 270), "Parity Summary", fill=SLATE_900, font=_load_font(25, bold=True))
    draw.ellipse([2015, 316, 2037, 338], fill=(234, 88, 12), outline=SLATE_900, width=2)
    draw.text(
        (2050, 314),
        f"US EPA T.E.S.T. (ext., n={len(test_rows)}): r={r_t:.3f}, RMSE={rmse_t:.3f}",
        fill=SLATE_700,
        font=_load_font(20, bold=True),
    )
    draw.text(
        (2050, 346),
        f"MAE={mae_t:.3f} | Within 95% CI: {in95_t}/{len(test_rows)} ({100.0 * in95_t / len(test_rows):.1f}%)",
        fill=SLATE_500,
        font=_load_font(19, bold=False),
    )
    draw.polygon([(2026, 392), (2037, 403), (2026, 414), (2015, 403)], fill=(13, 148, 136), outline=SLATE_900)
    draw.text(
        (2050, 392),
        f"ECOTOX Exp. (n={len(exp_rows)}): r={r_e:.3f}, RMSE={rmse_e:.3f}",
        fill=(13, 148, 136),
        font=_load_font(20, bold=True),
    )
    draw.text(
        (2050, 424),
        f"MAE={mae_e:.3f} | Within 95% CI: {in95_e}/{len(exp_rows)} ({100.0 * in95_e / len(exp_rows):.1f}%)",
        fill=SLATE_500,
        font=_load_font(19, bold=False),
    )
    draw.text((2015, 476), "Shaded band: ±1.0 log unit around y = x", fill=SLATE_500, font=_load_font(19, bold=False))
    draw.text(
        (2015, 510),
        "Note: ECOTOX cohort compounds overlap train/test;",
        fill=SLATE_500,
        font=_load_font(18, bold=False),
    )
    draw.text(
        (2015, 534),
        "T.E.S.T. serves as independent external benchmark.",
        fill=SLATE_500,
        font=_load_font(18, bold=False),
    )

    draw.text((px0 + (px1 - px0) // 2 - 230, py1 + 52), "Reference 48 h pLC50 (−log10 mol/L)", fill=SLATE_700, font=f_leg)
    draw.text((px0 - 115, py0 - 46), "Committee pLC50", fill=SLATE_700, font=f_leg)

    out_path = FIGURES_DIR / "secondary_toxicity_and_external_concordance.png"
    _save_supersampled(img, out_path)
    return out_path


def generate_pathway_and_property_analysis_figure() -> Path:
    all_nodes: List[Dict[str, Any]] = []
    pw_gen_counts: Dict[str, Counter] = defaultdict(Counter)
    pw_risk_counts: Dict[str, Counter] = defaultdict(Counter)
    graph_files = sorted(GRAPHS_DIR.glob("*.json"))
    n_transforming = 0

    for p in graph_files:
        d = json.loads(p.read_text(encoding="utf-8"))
        nodes_by_id = {n["id"]: n for n in d["nodes"]}
        if len(d["edges"]) > 0:
            n_transforming += 1
        for n in d["nodes"]:
            all_nodes.append(n)
        for e in d["edges"]:
            pw = e["pathway_type"]
            gen = int(e.get("generation", 1))
            pw_gen_counts[pw][gen] += 1
            tgt = nodes_by_id.get(e["target"])
            if tgt:
                pw_risk_counts[pw][tgt["risk_level"]] += 1

    total_nodes = len(all_nodes)
    total_edges = sum(sum(c.values()) for c in pw_gen_counts.values())
    n_cascades = len(graph_files)
    photo_edges = sum(pw_gen_counts["photolysis"].values())
    photo_pct = (100.0 * photo_edges / total_edges) if total_edges > 0 else 0.0

    W, H = 3360, 1560
    img = Image.new("RGB", (W, H), WHITE)
    draw = ImageDraw.Draw(img)

    f_panel = _load_font(38, bold=True)
    f_sub = _load_font(25, bold=False)
    f_axis = _load_font(25, bold=True)
    f_tick = _load_font(23, bold=False)
    f_val = _load_font(22, bold=True)
    f_leg = _load_font(22, bold=True)

    draw.text((80, 46), f"(a) Transformation Pathways by Target Risk Class ({total_edges} Edges)", fill=SLATE_900, font=f_panel)
    draw.text(
        (80, 98),
        f"Distribution of directed reaction edges across {n_cascades} cascades by mechanism, generation (G1/G2), and product GHS/EPA risk",
        fill=SLATE_500,
        font=f_sub,
    )

    p1_x0, p1_y0, p1_x1, p1_y1 = 360, 260, 1500, 1140
    pathways = [
        ("envmicro", "ENVMICRO"),
        ("photolysis", "Direct Photolysis"),
        ("oxidation", "Oxidation"),
        ("hydrolysis", "Hydrolysis"),
    ]
    max_pw = max((sum(pw_gen_counts[k].values()) for k, _ in pathways), default=100)
    tick_step = 50 if max_pw <= 400 else (100 if max_pw <= 900 else 200)
    x_scale_max = max(tick_step * 4, ((max_pw // tick_step) + 1) * tick_step)

    risk_order = ["CRITICAL", "HIGH", "MODERATE", "LOW"]
    lx = 80
    for rk in risk_order:
        draw.rounded_rectangle([lx, 168, lx + 28, 196], radius=4, fill=RISK_COLORS[rk])
        draw.text((lx + 38, 168), rk, fill=SLATE_700, font=f_leg)
        tw, _ = _text_size(draw, rk, f_leg)
        lx += tw + 74

    for tick in range(0, x_scale_max + 1, tick_step):
        gx = int(p1_x0 + (tick / x_scale_max) * (p1_x1 - p1_x0))
        draw.line([(gx, p1_y0 - 10), (gx, p1_y1)], fill=SLATE_200, width=2)
        tw, _ = _text_size(draw, str(tick), f_tick)
        draw.text((gx - tw // 2, p1_y1 + 18), str(tick), fill=SLATE_700, font=f_tick)
    draw.line([(p1_x0, p1_y0), (p1_x0, p1_y1), (p1_x1, p1_y1)], fill=SLATE_700, width=3)

    slot_h = (p1_y1 - p1_y0) / len(pathways)
    for idx, (pkey, plbl) in enumerate(pathways):
        yc = int(p1_y0 + (idx + 0.5) * slot_h)
        bh = int(slot_h * 0.48)
        y0 = yc - bh // 2
        y1 = yc + bh // 2
        lw, lh = _text_size(draw, plbl, f_axis)
        draw.text((p1_x0 - lw - 24, yc - lh // 2), plbl, fill=SLATE_900, font=f_axis)

        cur_x = float(p1_x0)
        tot_p = sum(pw_gen_counts[pkey].values())
        for rk in risk_order:
            cnt = pw_risk_counts[pkey].get(rk, 0)
            if cnt <= 0:
                continue
            sw = (cnt / x_scale_max) * (p1_x1 - p1_x0)
            draw.rectangle([int(cur_x), y0, int(cur_x + sw), y1], fill=RISK_COLORS[rk])
            cur_x += sw

        g1_c = pw_gen_counts[pkey].get(1, 0)
        g2_c = pw_gen_counts[pkey].get(2, 0)
        draw.text((int(cur_x) + 18, yc - 26), f"{tot_p} edges", fill=SLATE_900, font=f_val)
        draw.text((int(cur_x) + 18, yc + 4), f"(G1:{g1_c}, G2:{g2_c})", fill=SLATE_500, font=_load_font(20, bold=False))

    draw.text((p1_x0 + (p1_x1 - p1_x0) // 2 - 140, p1_y1 + 60), "Directed Transformation Edges", fill=SLATE_700, font=f_axis)

    draw.rectangle([80, 1275, 1660, 1470], fill=SLATE_100, outline=SLATE_200, width=2)
    n_parents = sum(1 for n in all_nodes if n["generation"] == 0)
    n_g1 = sum(1 for n in all_nodes if n["generation"] == 1)
    n_g2 = sum(1 for n in all_nodes if n["generation"] == 2)
    r_tot = Counter(n["risk_level"] for n in all_nodes)
    draw.text((115, 1300), f"Total Chemical Space: {total_nodes} unique nodes ({n_parents} G0 parents, {n_g1} G1 TPs, {n_g2} G2 TPs)", fill=SLATE_900, font=f_leg)
    draw.text(
        (115, 1348),
        f"Risk Breakdown (all nodes): CRITICAL = {r_tot['CRITICAL']}  |  HIGH = {r_tot['HIGH']}  |  MODERATE = {r_tot['MODERATE']}  |  LOW = {r_tot['LOW']}",
        fill=SLATE_700,
        font=_load_font(22, bold=False),
    )
    draw.text(
        (115, 1396),
        f"Direct Photolysis accounts for {photo_pct:.1f}% of all edges ({photo_edges}/{total_edges}) across {n_transforming} transforming compounds.",
        fill=SLATE_500,
        font=_load_font(21, bold=False),
    )

    draw.text((1780, 46), f"(b) Physicochemical Space: LogP vs. MW ({total_nodes} Molecules)", fill=SLATE_900, font=f_panel)
    draw.text(
        (1780, 98),
        f"Diamonds = G0 parents (n = {n_parents})  |  Circles = G1/G2 transformation products (n = {n_g1 + n_g2}) colored by GHS/EPA risk",
        fill=SLATE_500,
        font=f_sub,
    )

    px0, py0, px1, py1 = 1910, 225, 3260, 1345
    max_mw_obs = max((float(n["mw"]) for n in all_nodes if n.get("mw") is not None), default=500.0)
    mw_min = 0.0
    mw_max = max(500.0, float(math.ceil(max_mw_obs / 100.0) * 100))
    lp_min, lp_max = -3.0, 8.5

    def _mx(mw: float) -> int:
        v = min(max(mw, mw_min), mw_max)
        return int(px0 + ((v - mw_min) / (mw_max - mw_min)) * (px1 - px0))

    def _ly(lp: float) -> int:
        v = min(max(lp, lp_min), lp_max)
        return int(py1 - ((v - lp_min) / (lp_max - lp_min)) * (py1 - py0))

    mw_step = 100 if mw_max <= 600 else 200
    for mw_t in range(0, int(mw_max) + 1, mw_step):
        gx = _mx(float(mw_t))
        draw.line([(gx, py0), (gx, py1)], fill=SLATE_200, width=2)
        tw, _ = _text_size(draw, str(mw_t), f_tick)
        draw.text((gx - tw // 2, py1 + 18), str(mw_t), fill=SLATE_700, font=f_tick)

    for lp_t in [-2, 0, 2, 4, 6, 8]:
        gy = _ly(float(lp_t))
        draw.line([(px0, gy), (px1, gy)], fill=SLATE_200, width=2)
        tw, th = _text_size(draw, str(lp_t), f_tick)
        draw.text((px0 - tw - 16, gy - th // 2), str(lp_t), fill=SLATE_700, font=f_tick)

    draw.line([(px0, py0), (px0, py1), (px1, py1)], fill=SLATE_700, width=3)
    _draw_dashed_line(draw, px0, _ly(0.0), px1, _ly(0.0), SLATE_500, width=2, dash=10, gap=8)

    for n in all_nodes:
        if n["generation"] == 0:
            continue
        mw = n.get("mw")
        lp = n.get("logp")
        if mw is None or lp is None:
            continue
        cx, cy = _mx(float(mw)), _ly(float(lp))
        col = RISK_COLORS.get(n["risk_level"], SLATE_500)
        draw.ellipse([cx - 8, cy - 8, cx + 8, cy + 8], fill=col, outline=WHITE, width=2)

    for n in all_nodes:
        if n["generation"] != 0:
            continue
        mw = n.get("mw")
        lp = n.get("logp")
        if mw is None or lp is None:
            continue
        cx, cy = _mx(float(mw)), _ly(float(lp))
        col = RISK_COLORS.get(n["risk_level"], SLATE_500)
        draw.polygon([(cx, cy - 14), (cx + 14, cy), (cx, cy + 14), (cx - 14, cy)], fill=col, outline=SLATE_900)

    g0_lps = [float(n["logp"]) for n in all_nodes if n["generation"] == 0 and n.get("logp") is not None]
    tp_lps = [float(n["logp"]) for n in all_nodes if n["generation"] > 0 and n.get("logp") is not None]
    g0_mws = [float(n["mw"]) for n in all_nodes if n["generation"] == 0 and n.get("mw") is not None]
    tp_mws = [float(n["mw"]) for n in all_nodes if n["generation"] > 0 and n.get("mw") is not None]

    draw.rounded_rectangle([1940, 250, 2560, 415], radius=12, fill=WHITE, outline=SLATE_200, width=3)
    draw.text((1965, 270), "Generation Property Means", fill=SLATE_900, font=_load_font(23, bold=True))
    draw.text(
        (1965, 314),
        f"G0 Parents (n={len(g0_mws)}): MW = {sum(g0_mws)/len(g0_mws):.1f} Da, LogP = {sum(g0_lps)/len(g0_lps):.2f}",
        fill=SLATE_700,
        font=_load_font(20, bold=False),
    )
    draw.text(
        (1965, 354),
        f"G1/G2 TPs (n={len(tp_mws)}): MW = {sum(tp_mws)/len(tp_mws):.1f} Da, LogP = {sum(tp_lps)/len(tp_lps):.2f}",
        fill=SLATE_700,
        font=_load_font(20, bold=False),
    )

    draw.text((px0 + (px1 - px0) // 2 - 140, py1 + 60), "Molecular Weight (Da)", fill=SLATE_700, font=f_axis)
    draw.text((px0 - 80, py0 - 46), "LogP", fill=SLATE_700, font=f_axis)

    out_path = FIGURES_DIR / "pathway_and_property_analysis.png"
    _save_supersampled(img, out_path)
    return out_path


def main() -> int:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    outputs = [
        generate_qsar_benchmark_figure(),
        generate_pilot_risk_overview_figure(),
        generate_case_studies_figure(),
        generate_caffeine_and_expansion_cascades_figure(),
        generate_escalation_and_concordance_figure(),
        generate_pathway_and_property_analysis_figure(),
    ]
    for p in outputs:
        print(f"Generated {p.relative_to(REPO_ROOT)} ({p.stat().st_size / 1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
