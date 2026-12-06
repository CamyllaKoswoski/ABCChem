"""Bayesian uncertainty quantification for QSAR acute toxicity (pLC50 / LC50) predictions."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple


def _z_for_ci(credible_interval: float) -> float:
    """Return two-sided normal z-score for standard credible interval levels."""
    lookup = {0.90: 1.6448536, 0.95: 1.959964, 0.99: 2.575829}
    if credible_interval in lookup:
        return lookup[credible_interval]
    try:
        from scipy.stats import norm

        return float(norm.ppf(0.5 + credible_interval / 2.0))
    except ImportError:
        return 1.959964


def plc50_to_mg_l(plc50: float, molecular_weight: Optional[float]) -> Optional[float]:
    """Convert `pLC50 = -log10(mol/L)` to `mg/L` given a valid molecular weight (`g/mol`)."""
    if molecular_weight is None or molecular_weight <= 0.0:
        return None
    mol_per_l = 10.0 ** (-plc50)
    return mol_per_l * molecular_weight * 1e3


@dataclass(frozen=True)
class PredictionWithUQ:
    """Predictive mean, uncertainty standard deviation, and credible interval."""

    plc50_pred: float
    uncertainty_std: float
    ci_low: float
    ci_high: float
    lc50_pred_mg_L: Optional[float]
    lc50_ci_low_mg_L: Optional[float]
    lc50_ci_high_mg_L: Optional[float]
    epistemic_std: float
    aleatoric_std: float


class BayesianRidgeUQ:
    """Wrapper around scikit-learn `BayesianRidge` returning analytical predictive std."""

    def __init__(self, credible_interval: float = 0.95) -> None:
        self.credible_interval = credible_interval
        self._model = None

    def fit(self, X, y) -> "BayesianRidgeUQ":
        from sklearn.linear_model import BayesianRidge

        self._model = BayesianRidge(compute_score=True)
        self._model.fit(X, y)
        return self

    def predict_mean_std(self, X) -> Tuple[List[float], List[float]]:
        if self._model is None:
            raise RuntimeError("BayesianRidgeUQ must be fitted before prediction.")
        mean, std = self._model.predict(X, return_std=True)
        return [float(m) for m in mean], [float(max(s, 1e-6)) for s in std]


class EnsembleUncertaintyCalibrator:
    """Combines committee model predictions using law of total variance.

    Given per-model predictive means `mu_m` and within-model uncertainties `sigma_m`
    (e.g., MC Dropout std for GNN/DNN, tree std for RF, residual/Bayesian std for GBM),
    computes:
      - `mean = sum_m w_m * mu_m`
      - `var_epistemic = sum_m w_m * (mu_m - mean)^2`
      - `var_aleatoric = sum_m w_m * sigma_m^2`
      - `total_std = sqrt(var_epistemic + var_aleatoric) * calibration_scale`
    """

    def __init__(
        self,
        credible_interval: float = 0.95,
        calibration_scale: float = 1.0,
    ) -> None:
        self.credible_interval = credible_interval
        self.calibration_scale = calibration_scale

    def fit_calibration_scale(
        self,
        y_true: Sequence[float],
        y_mean: Sequence[float],
        y_std: Sequence[float],
    ) -> float:
        """Calibrate predictive std via empirical NLL / RMS z-score on validation data."""
        if not y_true or len(y_true) != len(y_mean) or len(y_true) != len(y_std):
            raise ValueError("Validation sequences must be non-empty and equal length.")
        z2 = [
            ((yt - ym) / max(ys, 1e-6)) ** 2
            for yt, ym, ys in zip(y_true, y_mean, y_std)
        ]
        self.calibration_scale = max(math.sqrt(sum(z2) / len(z2)), 1e-3)
        return self.calibration_scale

    def combine_single(
        self,
        model_predictions: Dict[str, Tuple[float, float]],
        weights: Optional[Dict[str, float]] = None,
        molecular_weight: Optional[float] = None,
    ) -> PredictionWithUQ:
        """Combine `{model_name: (mean_pLC50, std_pLC50)}` into a calibrated prediction."""
        if not model_predictions:
            raise ValueError("model_predictions cannot be empty.")

        names = sorted(model_predictions.keys())
        if weights:
            raw_w = [max(float(weights.get(n, 0.0)), 0.0) for n in names]
        else:
            raw_w = [1.0 / (max(model_predictions[n][1], 1e-3) ** 2) for n in names]
        w_sum = sum(raw_w) or float(len(names))
        norm_w = [w / w_sum for w in raw_w]

        mean_plc50 = sum(w * model_predictions[n][0] for w, n in zip(norm_w, names))
        epistemic_var = sum(
            w * ((model_predictions[n][0] - mean_plc50) ** 2)
            for w, n in zip(norm_w, names)
        )
        aleatoric_var = sum(
            w * (max(model_predictions[n][1], 1e-6) ** 2)
            for w, n in zip(norm_w, names)
        )
        epistemic_std = math.sqrt(epistemic_var)
        aleatoric_std = math.sqrt(aleatoric_var)
        total_std = math.sqrt(epistemic_var + aleatoric_var) * self.calibration_scale

        z = _z_for_ci(self.credible_interval)
        ci_low = mean_plc50 - z * total_std
        ci_high = mean_plc50 + z * total_std

        lc50_mg = plc50_to_mg_l(mean_plc50, molecular_weight)
        lc50_low_mg = plc50_to_mg_l(ci_high, molecular_weight)
        lc50_high_mg = plc50_to_mg_l(ci_low, molecular_weight)

        return PredictionWithUQ(
            plc50_pred=mean_plc50,
            uncertainty_std=total_std,
            ci_low=ci_low,
            ci_high=ci_high,
            lc50_pred_mg_L=lc50_mg,
            lc50_ci_low_mg_L=lc50_low_mg,
            lc50_ci_high_mg_L=lc50_high_mg,
            epistemic_std=epistemic_std,
            aleatoric_std=aleatoric_std,
        )
