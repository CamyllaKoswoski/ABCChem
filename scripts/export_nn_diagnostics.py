"""Generate 300 DPI diagnostic PNG figures for neural network training convergence and AD-aware predictability."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError as exc:
    raise ImportError(
        "Pillow is required to generate 300 DPI diagnostic figures. "
        "Install project dependencies from requirements.txt or environment.yml."
    ) from exc

REPO_ROOT = Path(__file__).resolve().parents[1]
REPORT_PATH = REPO_ROOT / "outputs" / "reports" / "nn_training_predictability_report.json"
FIGURES_DIR = REPO_ROOT / "docs" / "figures"

FONT_REG_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
]
FONT_BOLD_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
]

SLATE_900 = (15, 23, 42)
SLATE_700 = (51, 65, 85)
SLATE_500 = (100, 116, 139)
SLATE_200 = (226, 232, 240)
SLATE_100 = (241, 245, 249)
WHITE = (255, 255, 255)
BLUE = (37, 99, 235)
ORANGE = (234, 88, 12)
TEAL = (13, 148, 136)
AMBER = (217, 159, 6)
CRIMSON = (220, 38, 38)
PURPLE = (147, 51, 234)
EMERALD = (16, 185, 129)

AD_COLORS = {
    "IN_DOMAIN": TEAL,
    "BORDERLINE": AMBER,
    "OUT_OF_DOMAIN": CRIMSON,
}


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    for path in (FONT_BOLD_CANDIDATES if bold else FONT_REG_CANDIDATES):
        if Path(path).is_file():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def _text_size(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont) -> Tuple[int, int]:
    box = draw.textbbox((0, 0), text, font=font)
    return box[2] - box[0], box[3] - box[1]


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
        seg = min(pos + dash, dist)
        draw.line([(x0 + ux * pos, y0 + uy * pos), (x0 + ux * seg, y0 + uy * seg)], fill=color, width=width)
        pos += dash + gap


def _save_supersampled(img: Image.Image, out_path: Path, scale: int = 2) -> None:
    w, h = img.size
    final_img = img.resize((w // scale, h // scale), Image.Resampling.LANCZOS)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    final_img.save(out_path, format="PNG", dpi=(300, 300), optimize=True)


def _draw_learning_curve_panel(
    draw: ImageDraw.ImageDraw,
    box: Tuple[int, int, int, int],
    title: str,
    subtitle: str,
    history: List[Dict[str, Any]],
    best_epoch: int,
    test_metrics: Dict[str, Any],
) -> None:
    x0, y0, x1, y1 = box
    f_title = _load_font(34, bold=True)
    f_sub = _load_font(23, bold=False)
    f_tick = _load_font(21, bold=False)
    f_leg = _load_font(22, bold=True)

    draw.text((x0 - 60, y0 - 145), title, fill=SLATE_900, font=f_title)
    draw.text((x0 - 60, y0 - 102), subtitle, fill=SLATE_500, font=f_sub)

    draw.line([(x0, y0 - 46), (x0 + 42, y0 - 46)], fill=BLUE, width=6)
    draw.text((x0 + 52, y0 - 58), "Train RMSE", fill=SLATE_700, font=f_leg)
    draw.line([(x0 + 235, y0 - 46), (x0 + 277, y0 - 46)], fill=ORANGE, width=6)
    draw.text((x0 + 287, y0 - 58), "Validation RMSE", fill=SLATE_700, font=f_leg)
    _draw_dashed_line(draw, x0 + 530, y0 - 46, x0 + 572, y0 - 46, TEAL, width=4, dash=8, gap=6)
    draw.text((x0 + 582, y0 - 58), f"Best Epoch ({best_epoch})", fill=TEAL, font=f_leg)

    if not history:
        draw.text((x0 + 80, (y0 + y1) // 2), "No training history available.", fill=SLATE_500, font=f_sub)
        return

    max_ep = max(int(h["epoch"]) for h in history)
    all_vals = [float(h["train_rmse"]) for h in history] + [
        float(h["val_rmse"]) for h in history if "val_rmse" in h
    ]
    ymax = max(2.0, math.ceil(max(all_vals) * 2.0) / 2.0)
    ymin = 0.0

    def _mx(ep: float) -> int:
        return int(x0 + ((ep - 1.0) / max(max_ep - 1.0, 1.0)) * (x1 - x0))

    def _my(val: float) -> int:
        v = min(max(val, ymin), ymax)
        return int(y1 - ((v - ymin) / (ymax - ymin)) * (y1 - y0))

    step_y = 0.5
    yt = 0.0
    while yt <= ymax + 1e-6:
        gy = _my(yt)
        draw.line([(x0, gy), (x1, gy)], fill=SLATE_200, width=2)
        tw, th = _text_size(draw, f"{yt:.1f}", f_tick)
        draw.text((x0 - tw - 14, gy - th // 2), f"{yt:.1f}", fill=SLATE_700, font=f_tick)
        yt += step_y

    ep_ticks = sorted({1, max_ep // 4, max_ep // 2, (3 * max_ep) // 4, max_ep})
    for ep in ep_ticks:
        gx = _mx(float(ep))
        draw.line([(gx, y0), (gx, y1)], fill=SLATE_200, width=2)
        tw, _ = _text_size(draw, str(ep), f_tick)
        draw.text((gx - tw // 2, y1 + 14), str(ep), fill=SLATE_700, font=f_tick)

    draw.line([(x0, y0), (x0, y1), (x1, y1)], fill=SLATE_700, width=3)

    train_pts = [(_mx(float(h["epoch"])), _my(float(h["train_rmse"]))) for h in history]
    if len(train_pts) >= 2:
        draw.line(train_pts, fill=BLUE, width=5)

    val_pts = [(_mx(float(h["epoch"])), _my(float(h["val_rmse"]))) for h in history if "val_rmse" in h]
    if len(val_pts) >= 2:
        draw.line(val_pts, fill=ORANGE, width=5)

    if best_epoch:
        bx = _mx(float(best_epoch))
        _draw_dashed_line(draw, bx, y0, bx, y1, TEAL, width=4, dash=12, gap=8)
        best_row = next((h for h in history if int(h["epoch"]) == int(best_epoch)), None)
        if best_row and "val_rmse" in best_row:
            by = _my(float(best_row["val_rmse"]))
            draw.ellipse([bx - 10, by - 10, bx + 10, by + 10], fill=TEAL, outline=WHITE, width=3)

    draw.rounded_rectangle([x1 - 455, y0 + 18, x1 - 18, y0 + 138], radius=10, fill=WHITE, outline=SLATE_200, width=3)
    draw.text((x1 - 435, y0 + 32), "Held-Out Test Metrics", fill=SLATE_900, font=_load_font(22, bold=True))
    draw.text(
        (x1 - 435, y0 + 66),
        f"RMSE = {test_metrics['rmse']:.3f}  |  MAE = {test_metrics['mae']:.3f}",
        fill=SLATE_700,
        font=_load_font(21, bold=False),
    )
    draw.text(
        (x1 - 435, y0 + 98),
        f"R² = {test_metrics['r2']:.3f}  |  Best Epoch = {best_epoch}",
        fill=TEAL,
        font=_load_font(21, bold=True),
    )

    draw.text((x0 + (x1 - x0) // 2 - 40, y1 + 48), "Epoch", fill=SLATE_700, font=f_leg)
    draw.text((x0 - 70, y0 - 34), "RMSE", fill=SLATE_700, font=f_leg)


def generate_convergence_figure(report: Dict[str, Any]) -> Path:
    W, H = 3360, 1980
    img = Image.new("RGB", (W, H), WHITE)
    draw = ImageDraw.Draw(img)

    histories = report.get("training_histories", {})
    indiv = report.get("benchmark", {}).get("individual_models", {})
    comm = report.get("benchmark", {}).get("committee", {})
    ds = report.get("benchmark", {}).get("dataset_counts", {})

    _draw_learning_curve_panel(
        draw,
        (160, 210, 1580, 920),
        "(a) DNN (PyTorch + LayerNorm/SiLU) Training Convergence",
        f"Morgan FP + RDKit descriptors (n_train={ds.get('train_size')}, n_val={ds.get('val_size')}, zero InChIKey overlap)",
        histories.get("dnn", []),
        int(indiv.get("dnn", {}).get("best_epoch") or 1),
        indiv.get("dnn", {}).get("test_metrics", {"rmse": 0, "mae": 0, "r2": 0}),
    )

    _draw_learning_curve_panel(
        draw,
        (1840, 210, 3260, 920),
        "(b) GNN (PyTorch Geometric GINEConv) Training Convergence",
        "19-dim atom + 6-dim bond + 10-dim global physicochemical readout, AdamW + ReduceLROnPlateau",
        histories.get("gnn", []),
        int(indiv.get("gnn", {}).get("best_epoch") or 1),
        indiv.get("gnn", {}).get("test_metrics", {"rmse": 0, "mae": 0, "r2": 0}),
    )

    draw.line([(80, 1020), (W - 80, 1020)], fill=SLATE_200, width=3)
    f_panel = _load_font(36, bold=True)
    f_sub = _load_font(24, bold=False)
    f_tick = _load_font(22, bold=False)
    f_val = _load_font(21, bold=True)
    f_leg = _load_font(23, bold=True)

    n_test = int(ds.get("test_size", 0))
    draw.text(
        (100, 1055),
        f"(c) Held-Out Model Comparison on Leak-Free InChIKey Split (n_test = {n_test})",
        fill=SLATE_900,
        font=f_panel,
    )
    draw.text(
        (100, 1105),
        "RMSE, MAE, R² and 95% Bayesian Credible Interval Coverage (PICP) across GNN, DNN, RF, GBM, Bayesian Ridge & Calibrated Committee",
        fill=SLATE_500,
        font=f_sub,
    )

    order = [
        ("Bayesian Ridge", indiv.get("bayesian_ridge_meta")),
        ("Gradient Boosting", indiv.get("gradient_boosting")),
        ("Random Forest", indiv.get("random_forest")),
        ("Calibrated Comm.", comm),
        ("GNN (GINEConv)", indiv.get("gnn")),
        ("DNN (PyTorch)", indiv.get("dnn")),
    ]
    order = [(lbl, d) for lbl, d in order if d and d.get("test_metrics")]

    bx0, by0, bx1, by1 = 160, 1235, 3260, 1785
    metric_specs = [
        ("RMSE (↓)", "rmse", BLUE),
        ("MAE (↓)", "mae", (14, 165, 233)),
        ("R² (↑)", "r2", EMERALD),
        ("PICP 95% (→0.95)", "picp", TEAL),
    ]
    lx = 160
    for mlbl, _, mcol in metric_specs:
        draw.rounded_rectangle([lx, 1165, lx + 28, 1193], radius=4, fill=mcol)
        draw.text((lx + 38, 1165), mlbl, fill=SLATE_700, font=f_leg)
        tw, _ = _text_size(draw, mlbl, f_leg)
        lx += tw + 95

    ymax_c = 1.6
    for tick in [0.0, 0.4, 0.8, 1.2, 1.6]:
        gy = int(by1 - (tick / ymax_c) * (by1 - by0))
        draw.line([(bx0, gy), (bx1, gy)], fill=SLATE_200, width=2)
        tw, th = _text_size(draw, f"{tick:.1f}", f_tick)
        draw.text((bx0 - tw - 14, gy - th // 2), f"{tick:.1f}", fill=SLATE_700, font=f_tick)
    draw.line([(bx0, by0), (bx0, by1), (bx1, by1)], fill=SLATE_700, width=3)

    gw = (bx1 - bx0) / len(order)
    bw = int(gw * 0.16)
    gap = 12
    for i, (lbl, mdata) in enumerate(order):
        cx = bx0 + (i + 0.5) * gw
        sx0 = cx - (4 * bw + 3 * gap) / 2
        tm = mdata["test_metrics"]
        uq = mdata["test_uq_metrics"]
        vals = [float(tm["rmse"]), float(tm["mae"]), float(tm["r2"]), float(uq["picp"])]
        for j, ((_, _, col), val) in enumerate(zip(metric_specs, vals)):
            x_l = int(sx0 + j * (bw + gap))
            y_t = int(by1 - (min(max(val, 0.0), ymax_c) / ymax_c) * (by1 - by0))
            draw.rounded_rectangle([x_l, y_t, x_l + bw, by1], radius=6, fill=col)
            vt = f"{val:.2f}"
            vw, vh = _text_size(draw, vt, f_val)
            draw.text((x_l + (bw - vw) // 2, y_t - vh - 6), vt, fill=SLATE_900, font=f_val)
        lw, _ = _text_size(draw, lbl, f_leg)
        draw.text((int(cx - lw / 2), by1 + 20), lbl, fill=SLATE_900, font=f_leg)

    draw.text(
        (100, H - 55),
        f"Environment: PyTorch {report['environment']['packages'].get('torch')} | PyTorch Geometric {report['environment']['packages'].get('torch_geometric')} | Device: {report['environment'].get('torch_device')} | Seed: {report.get('seed')}",
        fill=SLATE_500,
        font=f_tick,
    )

    out_path = FIGURES_DIR / "nn_training_convergence.png"
    _save_supersampled(img, out_path)
    return out_path


def generate_predictability_and_ad_figure(report: Dict[str, Any]) -> Path:
    test_preds = report.get("held_out_test_predictions", [])
    comm = report.get("benchmark", {}).get("committee", {})
    by_ad = comm.get("test_metrics_by_ad", {})
    cohort_ad = report.get("cohort_ad_node_totals", {})

    W, H = 3360, 1620
    img = Image.new("RGB", (W, H), WHITE)
    draw = ImageDraw.Draw(img)

    f_panel = _load_font(38, bold=True)
    f_sub = _load_font(24, bold=False)
    f_tick = _load_font(22, bold=False)
    f_val = _load_font(21, bold=True)
    f_leg = _load_font(23, bold=True)

    draw.text(
        (80, 44),
        f"(a) Held-Out Predictability: Predicted vs. Observed pLC50 (n = {len(test_preds)})",
        fill=SLATE_900,
        font=f_panel,
    )
    draw.text(
        (80, 96),
        "Calibrated Bayesian Committee (±1σ) colored by Tanimoto Applicability Domain (AD); shaded band = ±1.0 log unit",
        fill=SLATE_500,
        font=f_sub,
    )

    px0, py0, px1, py1 = 185, 220, 1620, 1440
    pmin, pmax = 0.0, 10.5

    def _px(v: float) -> int:
        vc = min(max(v, pmin), pmax)
        return int(px0 + ((vc - pmin) / (pmax - pmin)) * (px1 - px0))

    def _py(v: float) -> int:
        vc = min(max(v, pmin), pmax)
        return int(py1 - ((vc - pmin) / (pmax - pmin)) * (py1 - py0))

    band = [
        (_px(0.0), _py(1.0)),
        (_px(9.5), _py(10.5)),
        (_px(10.5), _py(10.5)),
        (_px(10.5), _py(9.5)),
        (_px(1.0), _py(0.0)),
        (_px(0.0), _py(0.0)),
    ]
    draw.polygon(band, fill=(239, 246, 255))

    for tick in [0, 2, 4, 6, 8, 10]:
        gx, gy = _px(float(tick)), _py(float(tick))
        draw.line([(gx, py0), (gx, py1)], fill=SLATE_200, width=2)
        draw.line([(px0, gy), (px1, gy)], fill=SLATE_200, width=2)
        tw, th = _text_size(draw, str(tick), f_tick)
        draw.text((gx - tw // 2, py1 + 16), str(tick), fill=SLATE_700, font=f_tick)
        draw.text((px0 - tw - 14, gy - th // 2), str(tick), fill=SLATE_700, font=f_tick)

    draw.line([(px0, py0), (px0, py1), (px1, py1)], fill=SLATE_700, width=3)
    _draw_dashed_line(draw, _px(0.0), _py(0.0), _px(10.5), _py(10.5), BLUE, width=4, dash=14, gap=10)

    for rec in test_preds:
        cx = _px(float(rec["y_true"]))
        cy = _py(float(rec["y_pred"]))
        ylo = min(py1, _py(float(rec["y_pred"]) - float(rec["y_std"])))
        yhi = max(py0, _py(float(rec["y_pred"]) + float(rec["y_std"])))
        col = AD_COLORS.get(rec["ad_status"], SLATE_500)
        draw.line([(cx, yhi), (cx, ylo)], fill=(203, 213, 225), width=2)
        draw.ellipse([cx - 7, cy - 7, cx + 7, cy + 7], fill=col, outline=WHITE, width=2)

    lx = 335
    for ad_k, ad_lbl in [
        ("IN_DOMAIN", "IN_DOMAIN (T >= 0.40)"),
        ("BORDERLINE", "BORDERLINE (0.25–0.40)"),
        ("OUT_OF_DOMAIN", "OUT_OF_DOMAIN (T < 0.25)"),
    ]:
        draw.ellipse([lx, 158, lx + 22, 180], fill=AD_COLORS[ad_k], outline=SLATE_900, width=2)
        draw.text((lx + 30, 156), ad_lbl, fill=SLATE_700, font=f_leg)
        tw, _ = _text_size(draw, ad_lbl, f_leg)
        lx += tw + 56

    tm = comm.get("test_metrics", {})
    uq = comm.get("test_uq_metrics", {})
    draw.rounded_rectangle([215, 245, 795, 445], radius=12, fill=WHITE, outline=SLATE_200, width=3)
    draw.text((240, 265), "Calibrated Committee (Held-Out)", fill=SLATE_900, font=_load_font(24, bold=True))
    draw.text((240, 308), f"RMSE = {tm.get('rmse', 0):.3f}   |   MAE = {tm.get('mae', 0):.3f}", fill=SLATE_700, font=f_leg)
    draw.text((240, 348), f"R² = {tm.get('r2', 0):.3f}   |   PICP (95%) = {uq.get('picp', 0):.3f}", fill=TEAL, font=f_leg)
    draw.text((240, 388), f"MPIW = {uq.get('mpiw', 0):.3f}   |   Scale = {comm.get('calibration_scale', 1):.3f}", fill=SLATE_500, font=f_tick)

    draw.text((px0 + (px1 - px0) // 2 - 220, py1 + 56), "Observed ECOTOX 48 h pLC50 (−log10 mol/L)", fill=SLATE_700, font=f_leg)
    draw.text((px0 - 115, py0 - 44), "Predicted pLC50", fill=SLATE_700, font=f_leg)

    n_cohort = len(report.get("cohort_predictability", []))
    draw.text((1780, 44), "(b) Error & Uncertainty Stratified by Applicability Domain", fill=SLATE_900, font=f_panel)
    draw.text(
        (1780, 96),
        f"Held-out RMSE, MAE & 95% PICP per AD tier + AD coverage of {n_cohort}-compound cohort (parents & TPs)",
        fill=SLATE_500,
        font=f_sub,
    )

    sx0, sy0, sx1, sy1 = 1880, 240, 3250, 940
    ad_order = [("IN_DOMAIN", "In Domain"), ("BORDERLINE", "Borderline"), ("OUT_OF_DOMAIN", "Out of Domain")]
    ad_order = [(k, lbl) for k, lbl in ad_order if k in by_ad]

    m_specs = [
        ("RMSE (↓)", BLUE),
        ("MAE (↓)", (14, 165, 233)),
        ("PICP 95% (→0.95)", TEAL),
    ]
    lx2 = 1880
    for ml, mc in m_specs:
        draw.rounded_rectangle([lx2, 162, lx2 + 28, 190], radius=4, fill=mc)
        draw.text((lx2 + 38, 162), ml, fill=SLATE_700, font=f_leg)
        tw, _ = _text_size(draw, ml, f_leg)
        lx2 += tw + 84

    ymax_ad = 2.0
    for tick in [0.0, 0.5, 1.0, 1.5, 2.0]:
        gy = int(sy1 - (tick / ymax_ad) * (sy1 - sy0))
        draw.line([(sx0, gy), (sx1, gy)], fill=SLATE_200, width=2)
        tw, th = _text_size(draw, f"{tick:.1f}", f_tick)
        draw.text((sx0 - tw - 14, gy - th // 2), f"{tick:.1f}", fill=SLATE_700, font=f_tick)
    draw.line([(sx0, sy0), (sx0, sy1), (sx1, sy1)], fill=SLATE_700, width=3)

    gw2 = (sx1 - sx0) / max(len(ad_order), 1)
    bw2 = int(gw2 * 0.22)
    gap2 = 14
    for idx, (ak, albl) in enumerate(ad_order):
        cx = sx0 + (idx + 0.5) * gw2
        st = by_ad[ak]
        vals = [float(st["regression"]["rmse"]), float(st["regression"]["mae"]), float(st["uq"]["picp"])]
        x_start = cx - (3 * bw2 + 2 * gap2) / 2
        for j, (v, (_, col)) in enumerate(zip(vals, m_specs)):
            xl = int(x_start + j * (bw2 + gap2))
            yt = int(sy1 - (min(max(v, 0.0), ymax_ad) / ymax_ad) * (sy1 - sy0))
            draw.rounded_rectangle([xl, yt, xl + bw2, sy1], radius=6, fill=col)
            vt = f"{v:.2f}"
            vw, vh = _text_size(draw, vt, f_val)
            draw.text((xl + (bw2 - vw) // 2, yt - vh - 6), vt, fill=SLATE_900, font=f_val)
        tag = f"{albl} (n={st['count']})"
        lw, _ = _text_size(draw, tag, f_leg)
        draw.text((int(cx - lw / 2), sy1 + 18), tag, fill=AD_COLORS[ak], font=f_leg)

    draw.rounded_rectangle([1780, 1065, 3260, 1440], radius=14, fill=SLATE_100, outline=SLATE_200, width=3)
    draw.text((1820, 1095), f"Applicability Domain Across {n_cohort}-Compound Cohort (All Parents + Transformation Products)", fill=SLATE_900, font=_load_font(27, bold=True))
    tot_coh = sum(int(v) for v in cohort_ad.values()) or 1
    bar_x0, bar_x1 = 1820, 3220
    bar_y0, bar_y1 = 1165, 1245
    cur_x = float(bar_x0)
    for ak in ("IN_DOMAIN", "BORDERLINE", "OUT_OF_DOMAIN"):
        cnt = int(cohort_ad.get(ak, 0))
        if cnt <= 0:
            continue
        seg_w = (cnt / tot_coh) * (bar_x1 - bar_x0)
        draw.rectangle([int(cur_x), bar_y0, int(cur_x + seg_w), bar_y1], fill=AD_COLORS[ak])
        pct = 100.0 * cnt / tot_coh
        lbl = f"{ak} ({pct:.1f}%)"
        tw, th = _text_size(draw, lbl, f_val)
        if seg_w > tw + 12:
            draw.text((int(cur_x + (seg_w - tw) / 2), bar_y0 + (bar_y1 - bar_y0 - th) // 2), lbl, fill=WHITE, font=f_val)
        cur_x += seg_w

    in_c = int(cohort_ad.get("IN_DOMAIN", 0))
    bd_c = int(cohort_ad.get("BORDERLINE", 0))
    oo_c = int(cohort_ad.get("OUT_OF_DOMAIN", 0))
    draw.text(
        (1820, 1280),
        f"Cohort chemical space: {tot_coh} nodes  |  IN_DOMAIN = {in_c}  |  BORDERLINE = {bd_c}  |  OUT_OF_DOMAIN = {oo_c}",
        fill=SLATE_700,
        font=_load_font(21, bold=True),
    )
    draw.text(
        (1820, 1326),
        "Out-of-domain metabolites & zero-TP precursors (e.g., Bisphenol A: 1 node / 0 edges) are flagged transparently in inference outputs.",
        fill=SLATE_500,
        font=f_tick,
    )
    draw.text(
        (1820, 1370),
        "AD criteria: RDKit Morgan (r=2, 2048-bit) max Tanimoto similarity to training set + MW/LogP [p1, p99] training bounds.",
        fill=SLATE_500,
        font=f_tick,
    )

    out_path = FIGURES_DIR / "nn_predictability_and_ad.png"
    _save_supersampled(img, out_path)
    return out_path


def main() -> int:
    if not REPORT_PATH.is_file():
        raise FileNotFoundError(
            f"Missing training report: {REPORT_PATH}. Run `python scripts/train_nn_predictability.py` first."
        )
    report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    out1 = generate_convergence_figure(report)
    out2 = generate_predictability_and_ad_figure(report)
    print(f"Generated {out1.relative_to(REPO_ROOT)} ({out1.stat().st_size / 1024:.1f} KB)")
    print(f"Generated {out2.relative_to(REPO_ROOT)} ({out2.stat().st_size / 1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
