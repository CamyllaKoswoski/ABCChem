"""Regression and uncertainty calibration metrics (RMSE, MAE, R², PICP, MPIW, NLL)."""

from __future__ import annotations

import math
from typing import Dict, Sequence


def _z_for_ci(credible_interval: float) -> float:
    lookup = {0.90: 1.6448536, 0.95: 1.959964, 0.99: 2.575829}
    if credible_interval in lookup:
        return lookup[credible_interval]
    try:
        from scipy.stats import norm

        return float(norm.ppf(0.5 + credible_interval / 2.0))
    except ImportError:
        return 1.959964


def compute_regression_metrics(
    y_true: Sequence[float],
    y_pred: Sequence[float],
) -> Dict[str, float]:
    """Compute exact RMSE, MAE, and R² on real held-out observations."""
    if not y_true or len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must be non-empty and have identical length.")
    n = len(y_true)
    errors = [float(yt) - float(yp) for yt, yp in zip(y_true, y_pred)]
    mse = sum(e * e for e in errors) / n
    rmse = math.sqrt(mse)
    mae = sum(abs(e) for e in errors) / n
    y_bar = sum(float(yt) for yt in y_true) / n
    ss_tot = sum((float(yt) - y_bar) ** 2 for yt in y_true)
    ss_res = sum(e * e for e in errors)
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0.0 else float("nan")
    return {"rmse": rmse, "mae": mae, "r2": r2, "n_samples": float(n)}


def compute_uq_metrics(
    y_true: Sequence[float],
    y_mean: Sequence[float],
    y_std: Sequence[float],
    credible_interval: float = 0.95,
) -> Dict[str, float]:
    """Compute Prediction Interval Coverage Probability (PICP), MPIW, and Gaussian NLL."""
    if not y_true or len(y_true) != len(y_mean) or len(y_true) != len(y_std):
        raise ValueError("Inputs must be non-empty and have identical length.")
    n = len(y_true)
    z = _z_for_ci(credible_interval)
    covered = 0
    widths = []
    nll_terms = []
    for yt, ym, ys in zip(y_true, y_mean, y_std):
        s = max(float(ys), 1e-6)
        lo = float(ym) - z * s
        hi = float(ym) + z * s
        if lo <= float(yt) <= hi:
            covered += 1
        widths.append(hi - lo)
        nll_terms.append(0.5 * math.log(2.0 * math.pi * s * s) + ((float(yt) - float(ym)) ** 2) / (2.0 * s * s))
    return {
        "credible_interval": credible_interval,
        "picp": covered / n,
        "mpiw": sum(widths) / n,
        "gaussian_nll": sum(nll_terms) / n,
    }
