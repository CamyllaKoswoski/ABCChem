"""Random Forest and Gradient Boosting Machines QSAR models with predictive uncertainty."""

from __future__ import annotations

from typing import List, Optional, Tuple


class RandomForestQSAR:
    """Random Forest regressor returning mean and inter-tree predictive standard deviation."""

    def __init__(
        self,
        n_estimators: int = 200,
        max_depth: Optional[int] = None,
        seed: int = 42,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.seed = seed
        self._model = None

    def fit(self, X, y) -> "RandomForestQSAR":
        from sklearn.ensemble import RandomForestRegressor

        self._model = RandomForestRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            random_state=self.seed,
            n_jobs=-1,
        )
        self._model.fit(X, y)
        return self

    def predict_mean_std(self, X) -> Tuple[List[float], List[float]]:
        import numpy as np

        if self._model is None:
            raise RuntimeError("RandomForestQSAR must be fitted before prediction.")
        X_arr = np.asarray(X, dtype=float)
        tree_preds = np.vstack([est.predict(X_arr) for est in self._model.estimators_])
        means = tree_preds.mean(axis=0).tolist()
        stds = np.maximum(tree_preds.std(axis=0, ddof=1), 1e-4).tolist()
        return means, stds


class GradientBoostingQSAR:
    """Gradient Boosting regressor (LightGBM when available, else sklearn HistGradientBoosting)
    with bootstrap ensemble uncertainty estimation.
    """

    def __init__(
        self,
        n_estimators: int = 200,
        learning_rate: float = 0.05,
        n_bootstrap: int = 5,
        seed: int = 42,
    ) -> None:
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.n_bootstrap = n_bootstrap
        self.seed = seed
        self._models: List[object] = []
        self.backend_used: str = "unfitted"

    def _make_estimator(self, rs: int):
        try:
            from lightgbm import LGBMRegressor

            self.backend_used = "lightgbm"
            return LGBMRegressor(
                n_estimators=self.n_estimators,
                learning_rate=self.learning_rate,
                random_state=rs,
                verbose=-1,
            )
        except ImportError:
            from sklearn.ensemble import HistGradientBoostingRegressor

            self.backend_used = "sklearn_hist_gradient_boosting"
            return HistGradientBoostingRegressor(
                max_iter=self.n_estimators,
                learning_rate=self.learning_rate,
                random_state=rs,
            )

    def fit(self, X, y) -> "GradientBoostingQSAR":
        import numpy as np

        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y, dtype=float)
        rng = np.random.default_rng(self.seed)
        n = len(y_arr)
        self._models = []

        for idx in range(max(self.n_bootstrap, 2)):
            boot_idx = rng.integers(0, n, size=n)
            est = self._make_estimator(self.seed + idx)
            est.fit(X_arr[boot_idx], y_arr[boot_idx])
            self._models.append(est)
        return self

    def predict_mean_std(self, X) -> Tuple[List[float], List[float]]:
        import numpy as np

        if not self._models:
            raise RuntimeError("GradientBoostingQSAR must be fitted before prediction.")
        X_arr = np.asarray(X, dtype=float)
        preds = np.vstack([m.predict(X_arr) for m in self._models])
        means = preds.mean(axis=0).tolist()
        stds = np.maximum(preds.std(axis=0, ddof=1), 1e-4).tolist()
        return means, stds
