"""PyTorch Geometric GNN for topological molecular embeddings and MC Dropout UQ."""

from __future__ import annotations

from typing import List, Tuple


class MolecularGNNRegressor:
    """Graph Convolutional Network returning topological embeddings + MC Dropout uncertainty."""

    def __init__(
        self,
        in_channels: int = 7,
        hidden_dim: int = 64,
        num_layers: int = 3,
        dropout: float = 0.2,
        epochs: int = 50,
        lr: float = 1e-3,
        seed: int = 42,
    ) -> None:
        self.in_channels = in_channels
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dropout = dropout
        self.epochs = epochs
        self.lr = lr
        self.seed = seed
        self._net = None
        self._device = "cpu"

    def _build_net(self):
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        from torch_geometric.nn import GCNConv, global_mean_pool, global_max_pool

        class _GCNNet(nn.Module):
            def __init__(self, in_dim: int, hid: int, layers: int, drop: float):
                super().__init__()
                self.convs = nn.ModuleList()
                self.convs.append(GCNConv(in_dim, hid))
                for _ in range(layers - 1):
                    self.convs.append(GCNConv(hid, hid))
                self.drop = nn.Dropout(drop)
                self.head = nn.Sequential(
                    nn.Linear(hid * 2, hid),
                    nn.ReLU(),
                    nn.Dropout(drop),
                    nn.Linear(hid, 1),
                )

            def encode(self, x, edge_index, batch):
                h = x
                for conv in self.convs:
                    h = F.relu(conv(h, edge_index))
                    h = self.drop(h)
                return torch.cat([global_mean_pool(h, batch), global_max_pool(h, batch)], dim=-1)

            def forward(self, x, edge_index, batch):
                emb = self.encode(x, edge_index, batch)
                return self.head(emb).squeeze(-1)

        return _GCNNet(self.in_channels, self.hidden_dim, self.num_layers, self.dropout)

    def fit(self, graphs: List[object], batch_size: int = 32) -> "MolecularGNNRegressor":
        import torch
        import torch.nn.functional as F
        from torch_geometric.loader import DataLoader

        torch.manual_seed(self.seed)
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        self._net = self._build_net().to(self._device)
        opt = torch.optim.Adam(self._net.parameters(), lr=self.lr)
        loader = DataLoader(graphs, batch_size=batch_size, shuffle=True)

        self._net.train()
        for _ in range(self.epochs):
            for batch in loader:
                batch = batch.to(self._device)
                opt.zero_grad()
                pred = self._net(batch.x, batch.edge_index, batch.batch)
                loss = F.mse_loss(pred, batch.y.view(-1))
                loss.backward()
                opt.step()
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
                z = self._net.encode(batch.x, batch.edge_index, batch.batch)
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
                    out = self._net(batch.x, batch.edge_index, batch.batch)
                    preds.extend(out.cpu().numpy().tolist())
                all_passes.append(preds)
        arr = np.asarray(all_passes, dtype=float)
        means = arr.mean(axis=0).tolist()
        stds = np.maximum(arr.std(axis=0, ddof=1), 1e-4).tolist()
        return means, stds
