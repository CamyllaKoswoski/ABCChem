"""PyTorch Geometric edge-aware GNN (GINEConv) with visible training logs and MC Dropout UQ."""

from __future__ import annotations

import copy
import math
from typing import Any, Dict, List, Optional, Tuple


class MolecularGNNRegressor:
    """Edge-aware Graph Isomorphism Network returning topological embeddings and MC Dropout UQ."""

    def __init__(
        self,
        in_channels: int = 19,
        edge_dim: int = 6,
        global_dim: int = 10,
        hidden_dim: int = 96,
        num_layers: int = 3,
        dropout: float = 0.2,
        epochs: int = 80,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        seed: int = 42,
    ) -> None:
        self.in_channels = in_channels
        self.edge_dim = edge_dim
        self.global_dim = global_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dropout = dropout
        self.epochs = epochs
        self.lr = lr
        self.weight_decay = weight_decay
        self.seed = seed
        self._net = None
        self._device = "cpu"
        self._y_mean = 0.0
        self._y_std = 1.0
        self.training_history: List[Dict[str, Any]] = []
        self.best_epoch: Optional[int] = None
        self.best_val_rmse: Optional[float] = None

    def _build_net(self, in_dim: int, edge_dim: int, global_dim: int):
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        from torch_geometric.nn import GINEConv, global_max_pool, global_mean_pool

        class _GINENet(nn.Module):
            def __init__(
                self,
                atom_dim: int,
                e_dim: int,
                u_dim: int,
                hid: int,
                layers: int,
                drop: float,
            ):
                super().__init__()
                self.node_in = nn.Sequential(
                    nn.Linear(atom_dim, hid),
                    nn.LayerNorm(hid),
                    nn.SiLU(),
                )
                self.convs = nn.ModuleList()
                self.norms = nn.ModuleList()
                for _ in range(layers):
                    mlp = nn.Sequential(
                        nn.Linear(hid, hid),
                        nn.LayerNorm(hid),
                        nn.SiLU(),
                        nn.Linear(hid, hid),
                    )
                    self.convs.append(GINEConv(mlp, edge_dim=e_dim))
                    self.norms.append(nn.LayerNorm(hid))
                self.drop = nn.Dropout(drop)
                self.u_dim = u_dim
                head_in = hid * 2 + u_dim
                self.head = nn.Sequential(
                    nn.Linear(head_in, hid),
                    nn.LayerNorm(hid),
                    nn.SiLU(),
                    nn.Dropout(drop),
                    nn.Linear(hid, hid // 2),
                    nn.SiLU(),
                    nn.Dropout(drop),
                    nn.Linear(hid // 2, 1),
                )

            def encode(self, x, edge_index, edge_attr, batch, u=None):
                h = self.node_in(x)
                for conv, norm in zip(self.convs, self.norms):
                    h_next = conv(h, edge_index, edge_attr)
                    h_next = F.silu(norm(h_next))
                    h_next = self.drop(h_next)
                    h = h + h_next
                pooled = torch.cat([global_mean_pool(h, batch), global_max_pool(h, batch)], dim=-1)
                if self.u_dim > 0 and u is not None:
                    u_mat = u.view(pooled.size(0), -1)
                    return torch.cat([pooled, u_mat], dim=-1)
                return pooled

            def forward(self, x, edge_index, edge_attr, batch, u=None):
                emb = self.encode(x, edge_index, edge_attr, batch, u=u)
                return self.head(emb).squeeze(-1)

        return _GINENet(in_dim, edge_dim, global_dim, self.hidden_dim, self.num_layers, self.dropout)

    def _eval_graphs(self, loader) -> Tuple[float, float, float, float]:
        import numpy as np
        import torch

        self._net.eval()
        preds_all: List[float] = []
        trues_all: List[float] = []
        with torch.no_grad():
            for batch in loader:
                batch = batch.to(self._device)
                u_val = getattr(batch, "u", None)
                out_norm = self._net(batch.x, batch.edge_index, batch.edge_attr, batch.batch, u=u_val)
                preds_all.extend((out_norm.cpu().numpy() * self._y_std + self._y_mean).tolist())
                trues_all.extend(batch.y.view(-1).cpu().numpy().tolist())
        y_t = np.asarray(trues_all, dtype=float)
        y_p = np.asarray(preds_all, dtype=float)
        mse = float(np.mean((y_t - y_p) ** 2))
        rmse = math.sqrt(mse)
        mae = float(np.mean(np.abs(y_t - y_p)))
        ss_tot = float(np.sum((y_t - np.mean(y_t)) ** 2))
        r2 = 1.0 - float(np.sum((y_t - y_p) ** 2)) / ss_tot if ss_tot > 0 else 0.0
        return mse, rmse, mae, r2

    def fit(
        self,
        graphs: List[object],
        val_graphs: Optional[List[object]] = None,
        batch_size: int = 32,
        verbose: bool = False,
        log_every: int = 10,
    ) -> "MolecularGNNRegressor":
        import numpy as np
        import torch
        import torch.nn.functional as F
        from torch_geometric.loader import DataLoader

        if not graphs:
            raise ValueError("Cannot fit MolecularGNNRegressor on an empty graph list.")

        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)

        y_train_vals = np.asarray([float(g.y.view(-1)[0].item()) for g in graphs], dtype=float)
        self._y_mean = float(np.mean(y_train_vals))
        self._y_std = float(np.std(y_train_vals))
        if self._y_std < 1e-6:
            self._y_std = 1.0

        sample = graphs[0]
        in_dim = int(sample.x.shape[1])
        e_dim = int(sample.edge_attr.shape[1]) if getattr(sample, "edge_attr", None) is not None else self.edge_dim
        u_attr = getattr(sample, "u", None)
        u_dim = int(u_attr.shape[-1]) if u_attr is not None else 0

        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        self._net = self._build_net(in_dim, e_dim, u_dim).to(self._device)
        opt = torch.optim.AdamW(self._net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, mode="min", factor=0.5, patience=8, min_lr=1e-5
        )
        gen = torch.Generator().manual_seed(self.seed)
        train_loader = DataLoader(graphs, batch_size=batch_size, shuffle=True, generator=gen)
        has_val = bool(val_graphs) and all(getattr(g, "y", None) is not None for g in (val_graphs or []))
        val_loader = DataLoader(val_graphs, batch_size=64, shuffle=False) if has_val else None

        self.training_history = []
        best_state = None
        best_metric = float("inf")
        self.best_epoch = None
        self.best_val_rmse = None

        for epoch in range(1, self.epochs + 1):
            self._net.train()
            train_sq_err = 0.0
            n_seen = 0
            for batch in train_loader:
                batch = batch.to(self._device)
                opt.zero_grad()
                u_val = getattr(batch, "u", None)
                pred_norm = self._net(batch.x, batch.edge_index, batch.edge_attr, batch.batch, u=u_val)
                target_raw = batch.y.view(-1)
                target_norm = (target_raw - self._y_mean) / self._y_std
                loss = F.mse_loss(pred_norm, target_norm)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self._net.parameters(), max_norm=2.0)
                opt.step()

                pred_raw = pred_norm.detach() * self._y_std + self._y_mean
                train_sq_err += float(torch.sum((pred_raw - target_raw) ** 2).item())
                n_seen += int(target_raw.numel())

            train_mse = train_sq_err / max(n_seen, 1)
            train_rmse = math.sqrt(train_mse)
            cur_lr = float(opt.param_groups[0]["lr"])

            entry: Dict[str, Any] = {
                "epoch": epoch,
                "train_mse": round(train_mse, 5),
                "train_rmse": round(train_rmse, 5),
                "lr": round(cur_lr, 6),
            }

            if val_loader is not None:
                val_mse, val_rmse, val_mae, val_r2 = self._eval_graphs(val_loader)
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
                if val_loader is not None:
                    print(
                        f"[GNN] Epoch {epoch:03d}/{self.epochs:03d} | "
                        f"train_rmse={train_rmse:.4f} | val_rmse={entry['val_rmse']:.4f} | "
                        f"val_r2={entry['val_r2']:.4f} | lr={cur_lr:.5f}"
                    )
                else:
                    print(
                        f"[GNN] Epoch {epoch:03d}/{self.epochs:03d} | "
                        f"train_rmse={train_rmse:.4f} | lr={cur_lr:.5f}"
                    )

        if best_state is not None:
            self._net.load_state_dict(best_state)
        return self

    def extract_embeddings(self, graphs: List[object]) -> List[List[float]]:
        """Extract learned topological molecular embeddings for downstream fusion/analysis."""
        import torch
        from torch_geometric.loader import DataLoader

        if self._net is None:
            raise RuntimeError("MolecularGNNRegressor must be fitted before extracting embeddings.")
        self._net.eval()
        loader = DataLoader(graphs, batch_size=64, shuffle=False)
        embs: List[List[float]] = []
        with torch.no_grad():
            for batch in loader:
                batch = batch.to(self._device)
                u_val = getattr(batch, "u", None)
                z = self._net.encode(batch.x, batch.edge_index, batch.edge_attr, batch.batch, u=u_val)
                embs.extend(z.cpu().tolist())
        return embs

    def predict_mean_std(
        self,
        graphs: List[object],
        mc_passes: int = 30,
    ) -> Tuple[List[float], List[float]]:
        """Predict `(mean_pLC50, mc_dropout_std)` via stochastic MC Dropout forward passes."""
        import numpy as np
        import torch
        from torch_geometric.loader import DataLoader

        if self._net is None:
            raise RuntimeError("MolecularGNNRegressor must be fitted before prediction.")
        loader = DataLoader(graphs, batch_size=64, shuffle=False)

        self._net.train()
        all_passes = []
        with torch.no_grad():
            for _ in range(max(mc_passes, 2)):
                preds = []
                for batch in loader:
                    batch = batch.to(self._device)
                    u_val = getattr(batch, "u", None)
                    out_norm = self._net(batch.x, batch.edge_index, batch.edge_attr, batch.batch, u=u_val)
                    out_raw = out_norm.cpu().numpy() * self._y_std + self._y_mean
                    preds.extend(out_raw.tolist())
                all_passes.append(preds)
        arr = np.asarray(all_passes, dtype=float)
        means = arr.mean(axis=0).tolist()
        stds = np.maximum(arr.std(axis=0, ddof=1), 1e-4).tolist()
        return means, stds
