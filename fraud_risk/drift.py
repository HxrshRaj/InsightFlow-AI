"""Population stability index (PSI) between a reference window and later windows."""
from __future__ import annotations

import numpy as np


def psi(reference, current, n_bins: int = 10, eps: float = 1e-4) -> float:
    """Bins are quantiles of the reference window; empty bins are floored at eps."""
    ref, cur = np.asarray(reference, dtype=float), np.asarray(current, dtype=float)
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, n_bins + 1)[1:-1]))
    def share(x):
        return np.clip(np.bincount(np.searchsorted(edges, x, side="right"), minlength=len(edges) + 1) / len(x), eps, None)
    r, c = share(ref), share(cur)
    return float(((c - r) * np.log(c / r)).sum())


def level(value: float) -> str:
    """The usual industry rule of thumb, not a statistical test."""
    return "stable" if value < 0.10 else "watch" if value < 0.25 else "alert"


def monitor(reference: dict, windows: dict) -> list[dict]:
    """reference: {feature: values}; windows: {window name: {feature: values}}."""
    out = []
    for name, feats in windows.items():
        vals = {f: psi(reference[f], v) for f, v in feats.items()}
        worst = max(vals, key=vals.get)
        out.append({"window": name, "psi": vals, "worst_feature": worst, "level": level(vals[worst])})
    return out
