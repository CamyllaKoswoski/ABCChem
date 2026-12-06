"""Modular QSAR committee combining GNN, DNN, RF, GBM, Bayesian UQ, and Applicability Domain."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

from ..evaluation.metrics import compute_regression_metrics, compute_uq_metrics
from .applicability_domain import ApplicabilityDomainResult, TanimotoApplicabilityDomain
from .bayesian.prediction_uncertainty import (
    BayesianRidgeUQ,
    EnsembleUncertaintyCalibrator,
    PredictionWithUQ,
)
from .dnn.model import MolecularDNNRegressor
from .ensembles.model import GradientBoostingQSAR, RandomForestQSAR
from .featurizer import smiles_to_feature_vector, smiles_to_pyg_graph
from .gnn.model import MolecularGNNRegressor


def _inchikey_for_grouping(smiles: str) -> str:
    try:
        from rdkit import Chem
        from rdkit.Chem.inchi import MolToInchiKey

        mol = Chem.MolFromSmiles(smiles)
        if mol is not None:
            ik = MolToInchiKey(mol)
            if ik:
                return ik
    except Exception:
        pass
    return smiles


class QSARCommittee:
    """Trains, benchmarks, and combines GNN, DNN, RF, GBM + Bayesian UQ + Applicability Domain.

    All reported benchmark metrics are strictly computed on leak-free held-out real data splits.
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        self.config = config
        self.seed = int(config.get("project", {}).get("random_seed", 42))
        qsar_cfg = config.get("qsar_modeling", {})
        model_cfgs = qsar_cfg.get("models", {})
        bay_cfg = config.get("bayesian_inference", {}).get("lc50_uncertainty", {})

        self.mc_passes = int(bay_cfg.get("mc_dropout_passes", 30))
        self.credible_interval = float(bay_cfg.get("credible_interval", 0.95))
        self.use_bayesian_ridge = bool(bay_cfg.get("use_bayesian_ridge_meta", True))

        self.models: Dict[str, Any] = {}
        self.model_cfgs = model_cfgs
        self.bayesian_meta: Optional[BayesianRidgeUQ] = None
        self.calibrator = EnsembleUncertaintyCalibrator(credible_interval=self.credible_interval)
        self.applicability_domain = TanimotoApplicabilityDomain()
        self.training_histories: Dict[str, List[Dict[str, Any]]] = {}
        self.test_predictions: List[Dict[str, Any]] = []
        self.benchmark_report: Dict[str, Any] = {}

    def fit_and_benchmark(
        self,
        smiles_list: List[str],
        y_plc50: List[float],
        test_size: float = 0.2,
        val_size: float = 0.1,
        verbose: bool = False,
        log_every: int = 10,
    ) -> Dict[str, Any]:
        """Featurize SMILES, split leak-free by InChIKey into train/val/test, train, and benchmark."""
        import numpy as np
        from sklearn.model_selection import GroupShuffleSplit

        valid_smiles: List[str] = []
        valid_groups: List[str] = []
        X_rows: List[List[float]] = []
        y_vals: List[float] = []
        dropped_smiles = 0

        for smi, target in zip(smiles_list, y_plc50):
            vec = smiles_to_feature_vector(smi)
            if vec is None:
                dropped_smiles += 1
                continue
            valid_smiles.append(smi)
            valid_groups.append(_inchikey_for_grouping(smi))
            X_rows.append(vec)
            y_vals.append(float(target))

        if len(valid_smiles) < 20:
            raise ValueError(
                f"Insufficient valid compounds ({len(valid_smiles)}) to train & benchmark QSAR models."
            )

        X_all = np.asarray(X_rows, dtype=float)
        y_all = np.asarray(y_vals, dtype=float)
        groups_arr = np.asarray(valid_groups)

        gss_test = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=self.seed)
        idx_trainval, idx_test = next(gss_test.split(X_all, y_all, groups=groups_arr))

        rel_val = val_size / max(1.0 - test_size, 1e-6)
        gss_val = GroupShuffleSplit(n_splits=1, test_size=rel_val, random_state=self.seed)
        sub_train, sub_val = next(
            gss_val.split(X_all[idx_trainval], y_all[idx_trainval], groups=groups_arr[idx_trainval])
        )
        idx_train = idx_trainval[sub_train]
        idx_val = idx_trainval[sub_val]

        train_ik = set(groups_arr[idx_train].tolist())
        val_ik = set(groups_arr[idx_val].tolist())
        test_ik = set(groups_arr[idx_test].tolist())

        self.applicability_domain.fit([valid_smiles[i] for i in idx_train])
        self.training_histories = {}

        report: Dict[str, Any] = {
            "dataset_counts": {
                "input_rows": len(smiles_list),
                "dropped_invalid_smiles": dropped_smiles,
                "train_size": int(len(idx_train)),
                "val_size": int(len(idx_val)),
                "test_size": int(len(idx_test)),
                "train_val_inchikey_overlap": len(train_ik & val_ik),
                "train_test_inchikey_overlap": len(train_ik & test_ik),
                "val_test_inchikey_overlap": len(val_ik & test_ik),
            },
            "applicability_domain_config": self.applicability_domain.summary_metadata(),
            "individual_models": {},
            "committee": {},
        }

        val_preds: Dict[str, Tuple[List[float], List[float]]] = {}
        test_preds: Dict[str, Tuple[List[float], List[float]]] = {}

        if self.model_cfgs.get("random_forest", {}).get("enabled", True):
            rf_cfg = self.model_cfgs.get("random_forest", {})
            if verbose:
                print(f"[RF]  Training RandomForestQSAR (n_estimators={int(rf_cfg.get('n_estimators', 200))})...")
            rf = RandomForestQSAR(
                n_estimators=int(rf_cfg.get("n_estimators", 200)),
                max_depth=rf_cfg.get("max_depth"),
                seed=self.seed,
            ).fit(X_all[idx_train], y_all[idx_train])
            self.models["random_forest"] = rf
            val_preds["random_forest"] = rf.predict_mean_std(X_all[idx_val])
            test_preds["random_forest"] = rf.predict_mean_std(X_all[idx_test])

        if self.model_cfgs.get("gradient_boosting", {}).get("enabled", True):
            gb_cfg = self.model_cfgs.get("gradient_boosting", {})
            if verbose:
                print(f"[GBM] Training GradientBoostingQSAR (n_estimators={int(gb_cfg.get('n_estimators', 200))})...")
            gbm = GradientBoostingQSAR(
                n_estimators=int(gb_cfg.get("n_estimators", 200)),
                learning_rate=float(gb_cfg.get("learning_rate", 0.05)),
                seed=self.seed,
            ).fit(X_all[idx_train], y_all[idx_train])
            self.models["gradient_boosting"] = gbm
            val_preds["gradient_boosting"] = gbm.predict_mean_std(X_all[idx_val])
            test_preds["gradient_boosting"] = gbm.predict_mean_std(X_all[idx_test])

        if self.model_cfgs.get("dnn", {}).get("enabled", True):
            try:
                dnn_cfg = self.model_cfgs.get("dnn", {})
                dnn = MolecularDNNRegressor(
                    hidden_dims=dnn_cfg.get("hidden_dims", [128, 64]),
                    dropout=float(dnn_cfg.get("dropout", 0.25)),
                    epochs=int(dnn_cfg.get("epochs", 80)),
                    lr=float(dnn_cfg.get("learning_rate", 1e-3)),
                    weight_decay=float(dnn_cfg.get("weight_decay", 1e-3)),
                    seed=self.seed,
                ).fit(
                    X_all[idx_train],
                    y_all[idx_train],
                    X_val=X_all[idx_val],
                    y_val=y_all[idx_val],
                    verbose=verbose,
                    log_every=log_every,
                )
                self.models["dnn"] = dnn
                self.training_histories["dnn"] = list(dnn.training_history)
                val_preds["dnn"] = dnn.predict_mean_std(X_all[idx_val], mc_passes=self.mc_passes)
                test_preds["dnn"] = dnn.predict_mean_std(X_all[idx_test], mc_passes=self.mc_passes)
            except ImportError as exc:
                report["individual_models"]["dnn"] = {"status": f"skipped_missing_dependency:{exc}"}

        if self.model_cfgs.get("gnn", {}).get("enabled", True):
            try:
                gnn_cfg = self.model_cfgs.get("gnn", {})
                train_graphs = [
                    smiles_to_pyg_graph(valid_smiles[i], target=y_all[i]) for i in idx_train
                ]
                val_graphs = [
                    smiles_to_pyg_graph(valid_smiles[i], target=y_all[i]) for i in idx_val
                ]
                test_graphs = [smiles_to_pyg_graph(valid_smiles[i]) for i in idx_test]
                gnn = MolecularGNNRegressor(
                    hidden_dim=int(gnn_cfg.get("hidden_dim", 96)),
                    num_layers=int(gnn_cfg.get("num_layers", 3)),
                    dropout=float(gnn_cfg.get("dropout", 0.2)),
                    epochs=int(gnn_cfg.get("epochs", 80)),
                    lr=float(gnn_cfg.get("learning_rate", 1e-3)),
                    weight_decay=float(gnn_cfg.get("weight_decay", 1e-4)),
                    seed=self.seed,
                ).fit(
                    [g for g in train_graphs if g is not None],
                    val_graphs=[g for g in val_graphs if g is not None],
                    verbose=verbose,
                    log_every=log_every,
                )
                self.models["gnn"] = gnn
                self.training_histories["gnn"] = list(gnn.training_history)
                val_preds["gnn"] = gnn.predict_mean_std(val_graphs, mc_passes=self.mc_passes)
                test_preds["gnn"] = gnn.predict_mean_std(test_graphs, mc_passes=self.mc_passes)
            except ImportError as exc:
                report["individual_models"]["gnn"] = {"status": f"skipped_missing_dependency:{exc}"}

        y_val_list = y_all[idx_val].tolist()
        y_test_list = y_all[idx_test].tolist()
        for name, (t_mean, t_std) in test_preds.items():
            entry: Dict[str, Any] = {
                "status": "trained",
                "test_metrics": compute_regression_metrics(y_test_list, t_mean),
                "test_uq_metrics": compute_uq_metrics(
                    y_test_list, t_mean, t_std, credible_interval=self.credible_interval
                ),
            }
            if name in self.models and hasattr(self.models[name], "best_epoch"):
                entry["best_epoch"] = self.models[name].best_epoch
                entry["best_val_rmse"] = self.models[name].best_val_rmse
                entry["epochs_configured"] = self.models[name].epochs
            report["individual_models"][name] = entry

        active_names = sorted(val_preds.keys())
        if self.use_bayesian_ridge and len(active_names) >= 2:
            X_meta_val = np.column_stack([val_preds[n][0] for n in active_names])
            X_meta_test = np.column_stack([test_preds[n][0] for n in active_names])
            self.bayesian_meta = BayesianRidgeUQ(credible_interval=self.credible_interval).fit(
                X_meta_val, y_val_list
            )
            br_val_mean, br_val_std = self.bayesian_meta.predict_mean_std(X_meta_val)
            br_test_mean, br_test_std = self.bayesian_meta.predict_mean_std(X_meta_test)
            report["individual_models"]["bayesian_ridge_meta"] = {
                "status": "trained",
                "test_metrics": compute_regression_metrics(y_test_list, br_test_mean),
                "test_uq_metrics": compute_uq_metrics(
                    y_test_list, br_test_mean, br_test_std, credible_interval=self.credible_interval
                ),
            }
            val_preds["bayesian_ridge_meta"] = (br_val_mean, br_val_std)
            test_preds["bayesian_ridge_meta"] = (br_test_mean, br_test_std)

        val_comb = [
            self.calibrator.combine_single(
                {n: (val_preds[n][0][i], val_preds[n][1][i]) for n in val_preds}
            )
            for i in range(len(y_val_list))
        ]
        cal_scale = self.calibrator.fit_calibration_scale(
            y_val_list,
            [c.plc50_pred for c in val_comb],
            [c.uncertainty_std for c in val_comb],
        )

        test_comb = [
            self.calibrator.combine_single(
                {n: (test_preds[n][0][i], test_preds[n][1][i]) for n in test_preds}
            )
            for i in range(len(y_test_list))
        ]

        test_records: List[Dict[str, Any]] = []
        ad_buckets: Dict[str, List[int]] = defaultdict(list)
        for pos, orig_idx in enumerate(idx_test):
            smi = valid_smiles[orig_idx]
            ad_res = self.applicability_domain.assess(smi)
            c_pred = test_comb[pos]
            ad_buckets[ad_res.ad_status].append(pos)
            test_records.append(
                {
                    "smiles": smi,
                    "inchikey": valid_groups[orig_idx],
                    "y_true": round(float(y_test_list[pos]), 4),
                    "y_pred": round(float(c_pred.plc50_pred), 4),
                    "y_std": round(float(c_pred.uncertainty_std), 4),
                    "ci_low": round(float(c_pred.ci_low), 4),
                    "ci_high": round(float(c_pred.ci_high), 4),
                    "abs_error": round(abs(float(y_test_list[pos]) - float(c_pred.plc50_pred)), 4),
                    "in_95_ci": bool(c_pred.ci_low <= y_test_list[pos] <= c_pred.ci_high),
                    "ad_status": ad_res.ad_status,
                    "max_tanimoto": ad_res.max_tanimoto,
                }
            )
        self.test_predictions = test_records

        ad_stratified: Dict[str, Any] = {}
        for status in ("IN_DOMAIN", "BORDERLINE", "OUT_OF_DOMAIN"):
            idxs = ad_buckets.get(status, [])
            if not idxs:
                continue
            yt = [y_test_list[i] for i in idxs]
            yp = [test_comb[i].plc50_pred for i in idxs]
            ys = [test_comb[i].uncertainty_std for i in idxs]
            ad_stratified[status] = {
                "count": len(idxs),
                "regression": compute_regression_metrics(yt, yp),
                "uq": compute_uq_metrics(yt, yp, ys, credible_interval=self.credible_interval),
            }

        report["committee"] = {
            "active_models": sorted(test_preds.keys()),
            "calibration_scale": cal_scale,
            "test_metrics": compute_regression_metrics(
                y_test_list, [c.plc50_pred for c in test_comb]
            ),
            "test_uq_metrics": compute_uq_metrics(
                y_test_list,
                [c.plc50_pred for c in test_comb],
                [c.uncertainty_std for c in test_comb],
                credible_interval=self.credible_interval,
            ),
            "test_metrics_by_ad": ad_stratified,
        }
        self.benchmark_report = report
        return report

    def predict_with_details(
        self,
        smiles: str,
        molecular_weight: Optional[float] = None,
    ) -> Optional[Dict[str, Any]]:
        """Return calibrated committee UQ, per-model predictions, and Applicability Domain check."""
        if not self.models:
            return None
        ad_res: ApplicabilityDomainResult = self.applicability_domain.assess(smiles)
        vec = smiles_to_feature_vector(smiles)
        if vec is None:
            return {
                "smiles": smiles,
                "committee": None,
                "individual_predictions": {},
                "applicability_domain": ad_res.to_dict(),
            }
        X_one = [vec]
        preds: Dict[str, Tuple[float, float]] = {}

        for name in ("random_forest", "gradient_boosting", "dnn"):
            if name in self.models:
                if name == "dnn":
                    m, s = self.models[name].predict_mean_std(X_one, mc_passes=self.mc_passes)
                else:
                    m, s = self.models[name].predict_mean_std(X_one)
                preds[name] = (m[0], s[0])

        if "gnn" in self.models:
            g = smiles_to_pyg_graph(smiles)
            if g is not None:
                m, s = self.models["gnn"].predict_mean_std([g], mc_passes=self.mc_passes)
                preds["gnn"] = (m[0], s[0])

        if self.bayesian_meta is not None:
            base_names = sorted(preds.keys())
            if len(base_names) >= 2:
                bm, bs = self.bayesian_meta.predict_mean_std(
                    [[preds[n][0] for n in base_names]]
                )
                preds["bayesian_ridge_meta"] = (bm[0], bs[0])

        if not preds:
            return None
        combined = self.calibrator.combine_single(preds, molecular_weight=molecular_weight)
        return {
            "smiles": smiles,
            "committee": combined,
            "individual_predictions": {
                k: {"plc50_mean": round(float(v[0]), 4), "std": round(float(v[1]), 4)}
                for k, v in sorted(preds.items())
            },
            "applicability_domain": ad_res.to_dict(),
        }

    def predict_molecule(
        self,
        smiles: str,
        molecular_weight: Optional[float] = None,
    ) -> Optional[PredictionWithUQ]:
        """Predict `pLC50`, `LC50 (mg/L)`, and Bayesian uncertainty for a single SMILES."""
        details = self.predict_with_details(smiles, molecular_weight=molecular_weight)
        if details is None:
            return None
        return details.get("committee")
