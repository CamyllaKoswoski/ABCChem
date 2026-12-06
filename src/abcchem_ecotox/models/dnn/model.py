"""PyTorch Deep Neural Network (MLP) with LayerNorm, visible training logs, and MC Dropout UQ."""

from __future__ import annotations

import copy
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple


class MolecularDNNRegressor:
    """Nonlinear MLP regressor over physicochemical/Morgan features with MC Dropout UQ."""

    def __init__(
        self,
        hidden_dims: Sequence[int] = (128, 64),
        dropout: float = 0.25,
        epochs: int = 80,
        lr: float = 1e-3,
        weight_decay: float = 1e-3,
        seed: int = 42,
    ) -> None:
        self.hidden_dims = list(hidden_dims)
        self.dropout = dropout
        self.epochs = epochs
        self.lr = lr
        self.weight_decay = weight_decay
        self.seed = seed
        self._net = None
        self._scaler = None
        self._device = "cpu"
        self._y_mean = 0.0
        self._y_std = 1.0
        self.training_history: List[Dict[str, Any]] = []
        self.best_epoch: Optional[int] = None
        self.best_val_rmse: Optional[float] = None

    def fit(
        self,
        X,
        y,
        X_val=None,
        y_val=None,
        batch_size: int = 32,
        verbose: bool = False,
        log_every: int = 10,
    ) -> "MolecularDNNRegressor":
        import numpy as np
        import torch
        import torch.nn as nn
        from sklearn.preprocessing import StandardScaler
        from torch.utils.data import DataLoader, TensorDataset

        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)

        self._scaler = StandardScaler()
        X_scaled = self._scaler.fit_transform(np.asarray(X, dtype=np.float32))
        y_arr = np.asarray(y, dtype=np.float32)

        self._y_mean = float(np.mean(y_arr))
        self._y_std = float(np.std(y_arr))
        if self._y_std < 1e-6:
            self._y_std = 1.0
        y_norm = ((y_arr - self._y_mean) / self._y_std).astype(np.float32)

        layers: List[nn.Module] = []
        in_dim = X_scaled.shape[1]
        for h in self.hidden_dims:
            layers.extend([nn.Linear(in_dim, h), nn.LayerNorm(h), nn.SiLU(), nn.Dropout(self.dropout)])
            in_dim = h
        layers.append(nn.Linear(in_dim, 1))

        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        self._net = nn.Sequential(*layers).to(self._device)
        opt = torch.optim.AdamW(self._net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, mode="min", factor=0.5, patience=8, min_lr=1e-5
        )
        loss_fn = nn.MSELoss()

        ds = TensorDataset(torch.from_numpy(X_scaled), torch.from_numpy(y_norm), torch.from_numpy(y_arr))
        gen = torch.Generator().manual_seed(self.seed)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=True, generator=gen)

        has_val = X_val is not None and y_val is not None and len(y_val) > 0
        if has_val:
            xv_scaled = self._scaler.transform(np.asarray(X_val, dtype=np.float32))
            xv_t = torch.from_numpy(xv_scaled).to(self._device)
            yv_arr = np.asarray(y_val, dtype=float)
        else:
            xv_t = None
            yv_arr = None

        self.training_history = []
        best_state = None
        best_metric = float("inf")
        self.best_epoch = None
        self.best_val_rmse = None

        for epoch in range(1, self.epochs + 1):
            self._net.train()
            train_sq_err = 0.0
            n_seen = 0
            for bx, by_norm, by_raw in loader:
                bx = bx.to(self._device)
                by_norm = by_norm.to(self._device)
                by_raw = by_raw.to(self._device)
                opt.zero_grad()
                pred_norm = self._net(bx).squeeze(-1)
                loss = loss_fn(pred_norm, by_norm)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self._net.parameters(), max_norm=2.0)
                opt.step()

                pred_raw = pred_norm.detach() * self._y_std + self._y_mean
                train_sq_err += float(torch.sum((pred_raw - by_raw) ** 2).item())
                n_seen += int(by_raw.numel())

            train_mse = train_sq_err / max(n_seen, 1)
            train_rmse = math.sqrt(train_mse)
            cur_lr = float(opt.param_groups[0]["lr"])

            entry: Dict[str, Any] = {
                "epoch": epoch,
                "train_mse": round(train_mse, 5),
                "train_rmse": round(train_rmse, 5),
                "lr": round(cur_lr, 6),
            }

            if has_val and xv_t is not None and yv_arr is not None:
                self._net.eval()
                with torch.no_grad():
                    vp_norm = self._net(xv_t).squeeze(-1).cpu().numpy()
                vp_raw = vp_norm * self._y_std + self._y_mean
                val_mse = float(np.mean((yv_arr - vp_raw) ** 2))
                val_rmse = math.sqrt(val_mse)
                val_mae = float(np.mean(np.abs(yv_arr - vp_raw)))
                ss_tot = float(np.sum((yv_arr - np.mean(yv_arr)) ** 2))
                val_r2 = 1.0 - float(np.sum((yv_arr - vp_raw) ** 2)) / ss_tot if ss_tot > 0 else 0.0
                scheduler.step(val_mse)
                entry.update(
                    {
                        "val_mse": round(val_mse, 5),
                        "val_rmse": round(val_rmse, 5),
                        "val_mae": round(val_mae, 5),
                        "val_r2": round(val_r2, 5),
                    }
                )
                if val_mse < best_metric:
                    best_metric = val_mse
                    best_state = copy.deepcopy(self._net.state_dict())
                    self.best_epoch = epoch
                    self.best_val_rmse = round(val_rmse, 5)
            else:
                scheduler.step(train_mse)
                if train_mse < best_metric:
                    best_metric = train_mse
                    best_state = copy.deepcopy(self._net.state_dict())
                    self.best_epoch = epoch

            self.training_history.append(entry)
            if verbose and (epoch == 1 or epoch == self.epochs or epoch % max(log_every, 1) == 0):
                if has_val:
                    print(
                        f"[DNN] Epoch {epoch:03d}/{self.epochs:03d} | "
                        f"train_rmse={train_rmse:.4f} | val_rmse={entry['val_rmse']:.4f} | "
                        f"val_r2={entry['val_r2']:.4f} | lr={cur_lr:.5f}"
                    )
                else:
                    print(
                        f"[DNN] Epoch {epoch:03d}/{self.epochs:03d} | "
                        f"train_rmse={train_rmse:.4f} | lr={cur_lr:.5f}"
                    )

        if best_state is not None:
            self._net.load_state_dict(best_state)
        return self

    def predict_mean_std(self, X, mc_passes: int = 30) -> Tuple[List[float], List[float]]:
        import numpy as np
        import torch

        if self._net is None or self._scaler is None:
            raise RuntimeError("MolecularDNNRegressor must be fitted before prediction.")
        X_scaled = self._scaler.transform(np.asarray(X, dtype=np.float32))
        xt = torch.from_numpy(X_scaled).to(self._device)

        self._net.train()
        passes = []
        with torch.no_grad():
            for _ in range(max(mc_passes, 2)):
                out_norm = self._net(xt).squeeze(-1).cpu().numpy()
                passes.append((out_norm * self._y_std + self._y_mean).tolist())
        arr = np.asarray(passes, dtype=float)
        means = arr.mean(axis=0).tolist()
        stds = np.maximum(arr.std(axis=0, ddof=1), 1e-4).tolist()
        return means, stds
