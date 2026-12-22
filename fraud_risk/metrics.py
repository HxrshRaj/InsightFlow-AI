"""Metrics a payments team would look at. NumPy only, except average precision (scikit-learn)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def recall_at_fpr(y, score, max_fpr: float) -> dict:
    """Best recall whose false-positive rate is <= max_fpr. Ties in the score are never split."""
    y, score = np.asarray(y), np.asarray(score, dtype=float)
    order = np.argsort(-score, kind="stable")
    ys, ss = y[order], score[order]
    last = np.r_[ss[1:] != ss[:-1], True]  # only cut between distinct scores
    tp, fp = np.cumsum(ys)[last], np.cumsum(1 - ys)[last]
    fpr = fp / max((y == 0).sum(), 1)
    ok = np.flatnonzero(fpr <= max_fpr)
    if len(ok) == 0:
        return {"recall": 0.0, "fpr": 0.0, "threshold": float("inf")}
    i = ok[-1]
    return {"recall": float(tp[i] / max(y.sum(), 1)), "fpr": float(fpr[i]), "threshold": float(ss[last][i])}


def rates(y, pred) -> dict:
    y, pred = np.asarray(y), np.asarray(pred)
    tp, fp = int(((pred == 1) & (y == 1)).sum()), int(((pred == 1) & (y == 0)).sum())
    fn, tn = int(((pred == 0) & (y == 1)).sum()), int(((pred == 0) & (y == 0)).sum())
    prec, rec = tp / (tp + fp) if tp + fp else 0.0, tp / (tp + fn) if tp + fn else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": prec, "recall": rec,
            "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0, "fpr": fp / (fp + tn) if fp + tn else 0.0}


def ranking(y, score) -> dict:
    return {"pr_auc": float(average_precision_score(y, score)), "roc_auc": float(roc_auc_score(y, score)),
            "recall_at_fpr_0.1%": recall_at_fpr(y, score, 0.001)["recall"],
            "recall_at_fpr_0.5%": recall_at_fpr(y, score, 0.005)["recall"]}


def reliability_bins(y, p, n_bins: int = 10, strategy: str = "width") -> list[dict]:
    """strategy='mass' uses equal-count bins, which matters when almost every score is near zero."""
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    if strategy == "mass":
        idx = np.empty(len(p), dtype=int)
        idx[np.argsort(p, kind="stable")] = np.arange(len(p)) * n_bins // len(p)
    else:
        idx = np.clip((p * n_bins).astype(int), 0, n_bins - 1)
    out = []
    for b in range(n_bins):
        m = idx == b
        if m.any():
            out.append({"n": int(m.sum()), "mean_pred": float(p[m].mean()), "observed": float(y[m].mean())})
    return out


def ece(y, p, n_bins: int = 10, strategy: str = "width") -> float:
    """Expected calibration error of P(y=1)."""
    bins = reliability_bins(y, p, n_bins, strategy)
    return float(sum(b["n"] * abs(b["mean_pred"] - b["observed"]) for b in bins) / len(np.asarray(y)))


def mean_std(values) -> dict:
    a = np.asarray(values, dtype=float)
    return {"mean": float(a.mean()), "std": float(a.std(ddof=1)) if len(a) > 1 else 0.0, "n": len(a)}


def bootstrap_ci(fn, y, score, n_boot: int = 500, seed: int = 0) -> list[float]:
    """Percentile 95% interval, resampling positives and negatives separately."""
    rng = np.random.default_rng(seed)
    y, score = np.asarray(y), np.asarray(score)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    vals = []
    for _ in range(n_boot):
        i = np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]
        vals.append(fn(y[i], score[i]))
    return [float(v) for v in np.percentile(vals, [2.5, 97.5])]
