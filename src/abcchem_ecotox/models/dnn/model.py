"""PyTorch Deep Neural Network (MLP) with LayerNorm and MC Dropout uncertainty."""

from __future__ import annotations

from typing import List, Sequence, Tuple


class MolecularDNNRegressor:
    """Nonlinear MLP regressor over physicochemical/Morgan features with MC Dropout UQ."""

    def __init__(
        self,
        hidden_dims: Sequence[int] = (128, 64),
        dropout: float = 0.2,
        epochs: int = 50,
        lr: float = 1e-3,
        seed: int = 42,
    ) -> None:
        self.hidden_dims = list(hidden_dims)
        self.dropout = dropout
        self.epochs = epochs
        self.lr = lr
        self.seed = seed
        self._net = None
        self._scaler = None
        self._device = "cpu"

    def fit(self, X, y, batch_size: int = 32) -> "MolecularDNNRegressor":
        import numpy as np
        import torch
        import torch.nn as nn
        from sklearn.preprocessing import StandardScaler
        from torch.utils.data import DataLoader, TensorDataset

        torch.manual_seed(self.seed)
        self._scaler = StandardScaler()
        X_scaled = self._scaler.fit_transform(np.asarray(X, dtype=np.float32))
        y_arr = np.asarray(y, dtype=np.float32)

        layers: List[nn.Module] = []
        in_dim = X_scaled.shape[1]
        for h in self.hidden_dims:
            layers.extend([nn.Linear(in_dim, h), nn.LayerNorm(h), nn.ReLU(), nn.Dropout(self.dropout)])
            in_dim = h
        layers.append(nn.Linear(in_dim, 1))

        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        self._net = nn.Sequential(*layers).to(self._device)
        opt = torch.optim.Adam(self._net.parameters(), lr=self.lr)
        loss_fn = nn.MSELoss()

        ds = TensorDataset(torch.from_numpy(X_scaled), torch.from_numpy(y_arr))
        loader = DataLoader(ds, batch_size=batch_size, shuffle=True)

        self._net.train()
        for _ in range(self.epochs):
            for bx, by in loader:
                bx, by = bx.to(self._device), by.to(self._device)
                opt.zero_grad()
                pred = self._net(bx).squeeze(-1)
                loss = loss_fn(pred, by)
                loss.backward()
                opt.step()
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
                passes.append(self._net(xt).squeeze(-1).cpu().numpy().tolist())
        arr = np.asarray(passes, dtype=float)
        means = arr.mean(axis=0).tolist()
        stds = np.maximum(arr.std(axis=0, ddof=1), 1e-4).tolist()
        return means, stds
