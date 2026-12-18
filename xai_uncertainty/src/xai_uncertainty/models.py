"""Gradient boosting (as in fairness_ab.ab) and a PyTorch MLP with dropout for UCI Adult."""
from __future__ import annotations

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from torch import nn


def train_gbm(X: np.ndarray, y: np.ndarray, seed: int = 0) -> HistGradientBoostingClassifier:
    """The model used as arm B in fairness_ab's offline A/B test (default hyper-parameters)."""
    return HistGradientBoostingClassifier(random_state=seed).fit(X, y)


class MLP(nn.Module):
    """in -> 128 -> 64 -> 1 logit, ReLU, dropout after each hidden layer (also used for MC dropout)."""

    def __init__(self, n_in: int, hidden: tuple[int, ...] = (128, 64), dropout: float = 0.2):
        super().__init__()
        layers: list[nn.Module] = []
        prev = n_in
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def train_mlp(X: np.ndarray, y: np.ndarray, X_es: np.ndarray, y_es: np.ndarray, seed: int = 0,
              dropout: float = 0.2, lr: float = 1e-3, weight_decay: float = 1e-5, batch_size: int = 256,
              max_epochs: int = 60, patience: int = 6) -> MLP:
    """Adam + BCE; early stopping on the early-stopping split's log loss, best weights restored."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = MLP(X.shape[1], dropout=dropout)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.BCEWithLogitsLoss()
    Xt, yt = torch.from_numpy(X), torch.from_numpy(y.astype(np.float32))
    Xe, ye = torch.from_numpy(X_es), torch.from_numpy(y_es.astype(np.float32))
    g = torch.Generator().manual_seed(seed)
    best, best_state, bad = float("inf"), None, 0
    for _ in range(max_epochs):
        model.train()
        perm = torch.randperm(len(Xt), generator=g)
        for i in range(0, len(Xt), batch_size):
            b = perm[i:i + batch_size]
            opt.zero_grad()
            loss_fn(model(Xt[b]), yt[b]).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            val = loss_fn(model(Xe), ye).item()
        if val < best - 1e-5:
            best, best_state, bad = val, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model.eval()


@torch.no_grad()
def mlp_proba(model: MLP, X: np.ndarray) -> np.ndarray:
    """P(y=1) with dropout off."""
    model.eval()
    return torch.sigmoid(model(torch.from_numpy(np.asarray(X, dtype=np.float32)))).numpy()


@torch.no_grad()
def mlp_logit(model: MLP, X: np.ndarray) -> np.ndarray:
    model.eval()
    return model(torch.from_numpy(np.asarray(X, dtype=np.float32))).numpy()
