"""Calibration metrics, deep ensembles, MC dropout and split-conformal prediction for binary classifiers.

Conventions: `p` is P(y=1), shape [n]; `y` is 0/1, shape [n].
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

EPS = 1e-12


def confidence(p: np.ndarray) -> np.ndarray:
    """Probability of the predicted class."""
    return np.maximum(p, 1 - p)


def entropy(p: np.ndarray) -> np.ndarray:
    """Binary predictive entropy in nats (max ln 2 at p = 0.5). Computed in float64: in float32, 1 - 1e-12
    rounds to 1.0, so clipping would not keep log(1 - p) finite."""
    p = np.clip(np.asarray(p, dtype=np.float64), EPS, 1 - EPS)
    return -(p * np.log(p) + (1 - p) * np.log(1 - p))


def reliability(p: np.ndarray, y: np.ndarray, n_bins: int = 15) -> dict[str, list[float]]:
    """Equal-width bins over predicted-class confidence in [0.5, 1]: per-bin confidence, accuracy and count."""
    conf, correct = confidence(p), ((p >= 0.5).astype(int) == y)
    edges = np.linspace(0.5, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1], right=True), 0, n_bins - 1)
    out: dict[str, list[float]] = {"bin_lower": edges[:-1].tolist(), "confidence": [], "accuracy": [], "count": []}
    for b in range(n_bins):
        m = idx == b
        out["count"].append(int(m.sum()))
        out["confidence"].append(float(conf[m].mean()) if m.any() else float("nan"))
        out["accuracy"].append(float(correct[m].mean()) if m.any() else float("nan"))
    return out


def ece(p: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    """Expected calibration error (top-label, equal-width bins): sum_b (n_b / n) |acc_b - conf_b|."""
    r = reliability(p, y, n_bins)
    n = len(p)
    return float(sum(c / n * abs(a - f) for a, f, c in zip(r["accuracy"], r["confidence"], r["count"]) if c))


def classification_metrics(p: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """Accuracy, AUROC, negative log-likelihood, Brier score and ECE."""
    p = np.asarray(p, dtype=np.float64)
    pc = np.clip(p, EPS, 1 - EPS)
    return {"accuracy": float(((p >= 0.5).astype(int) == y).mean()),
            "auroc": float(roc_auc_score(y, p)),
            "nll": float(-np.mean(y * np.log(pc) + (1 - y) * np.log(1 - pc))),
            "brier": float(np.mean((p - y) ** 2)),
            "ece": ece(p, y)}


def error_detection(uncertainty: np.ndarray, p: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """Is uncertainty higher on misclassified rows? Mean uncertainty for wrong vs right rows, and the AUROC of the
    uncertainty score for separating errors from correct predictions (0.5 = no signal)."""
    wrong = (p >= 0.5).astype(int) != y
    return {"mean_unc_wrong": float(uncertainty[wrong].mean()), "mean_unc_right": float(uncertainty[~wrong].mean()),
            "error_auroc": float(roc_auc_score(wrong, uncertainty)) if 0 < wrong.sum() < len(y) else float("nan"),
            "error_rate": float(wrong.mean())}


def ensemble(probs: list[np.ndarray]) -> dict[str, np.ndarray]:
    """Deep-ensemble summary: mean probability, total predictive entropy, and the mutual information (epistemic
    part = total entropy - mean member entropy)."""
    P = np.stack(probs).astype(np.float64)
    mean = P.mean(0)
    total = entropy(mean)
    return {"p": mean, "entropy": total, "mutual_info": total - entropy(P).mean(0), "std": P.std(0)}


@torch.no_grad()
def mc_dropout(model: torch.nn.Module, X: np.ndarray, T: int = 50, seed: int = 0) -> dict[str, np.ndarray]:
    """T stochastic forward passes with dropout kept on (Gal & Ghahramani 2016). Same summary as `ensemble`."""
    torch.manual_seed(seed)
    model.train()                       # enables dropout; the MLP has no batch-norm, so nothing else changes
    x = torch.from_numpy(np.asarray(X, dtype=np.float32))
    probs = [torch.sigmoid(model(x)).numpy() for _ in range(T)]
    model.eval()
    return ensemble(probs)


def conformal_threshold(p_cal: np.ndarray, y_cal: np.ndarray, alpha: float = 0.1) -> float:
    """Split conformal (score = 1 - p_true): the ceil((n+1)(1-alpha))/n empirical quantile of calibration scores."""
    scores = 1 - np.where(y_cal == 1, p_cal, 1 - p_cal)
    n = len(scores)
    level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    return float(np.quantile(scores, level, method="higher"))


def conformal_sets(p: np.ndarray, qhat: float) -> np.ndarray:
    """Boolean prediction sets, shape [n, 2]: class k is included when its score 1 - p_k <= qhat
    (class 0: 1 - (1 - p) = p; class 1: 1 - p)."""
    return np.stack([p <= qhat, (1 - p) <= qhat], axis=1)


def conformal_report(p_cal: np.ndarray, y_cal: np.ndarray, p_test: np.ndarray, y_test: np.ndarray,
                     alpha: float = 0.1, groups: np.ndarray | None = None) -> dict[str, float]:
    """Empirical coverage and set sizes on the test rows; optionally coverage per group (e.g. female / male)."""
    q = conformal_threshold(p_cal, y_cal, alpha)
    sets = conformal_sets(p_test, q)
    covered = sets[np.arange(len(y_test)), y_test]
    size = sets.sum(1)
    wrong = (p_test >= 0.5).astype(int) != y_test
    out = {"alpha": alpha, "qhat": q, "coverage": float(covered.mean()), "mean_set_size": float(size.mean()),
           "frac_singleton": float((size == 1).mean()), "frac_both": float((size == 2).mean()),
           "frac_empty": float((size == 0).mean()),
           "frac_both_when_wrong": float((size[wrong] == 2).mean()) if wrong.any() else float("nan"),
           "frac_both_when_right": float((size[~wrong] == 2).mean()) if (~wrong).any() else float("nan")}
    if groups is not None:
        for g in np.unique(groups):
            out[f"coverage_group{int(g)}"] = float(covered[groups == g].mean())
    return out


def predict_fn_from_model(model: torch.nn.Module) -> Callable[[np.ndarray], np.ndarray]:
    @torch.no_grad()
    def f(X: np.ndarray) -> np.ndarray:
        model.eval()
        return torch.sigmoid(model(torch.from_numpy(np.asarray(X, dtype=np.float32)))).numpy()
    return f
