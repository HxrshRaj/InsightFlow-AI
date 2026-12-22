"""Baselines and the class-imbalance strategies being compared."""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

GBM_PARAMS = dict(num_leaves=15, learning_rate=0.05, min_child_samples=50, feature_fraction=0.8, bagging_fraction=0.8,
                  bagging_freq=1, lambda_l2=1.0, verbosity=-1, num_threads=4)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))


def undersample(y, ratio: int, seed: int) -> np.ndarray:
    """Row indices: every positive plus `ratio` random negatives per positive. Training data only."""
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    return np.sort(np.r_[pos, rng.choice(neg, min(len(neg), ratio * len(pos)), replace=False)])


def undersample_correction(p, kept_fraction: float):
    """Undo the prior shift caused by keeping only `kept_fraction` of negatives (Dal Pozzolo et al. 2015)."""
    p = np.asarray(p, dtype=float)
    return kept_fraction * p / (kept_fraction * p - p + 1)


def focal_loss(z, y, gamma: float = 2.0, alpha: float = 0.25):
    p = sigmoid(z)
    pt = np.clip(np.where(y == 1, p, 1 - p), 1e-12, 1 - 1e-12)
    return -np.where(y == 1, alpha, 1 - alpha) * (1 - pt) ** gamma * np.log(pt)


def focal_grad_hess(z, y, gamma: float = 2.0, alpha: float = 0.25):
    """Derivatives of focal loss (Lin et al. 2017) with respect to the raw score. gamma=0 gives weighted log loss."""
    p = sigmoid(z)
    pt = np.clip(np.where(y == 1, p, 1 - p), 1e-12, 1 - 1e-12)
    a, s, q, lg = np.where(y == 1, alpha, 1 - alpha), np.where(y == 1, 1.0, -1.0), 1 - pt, np.log(pt)
    grad = a * s * (gamma * q ** gamma * pt * lg - q ** (gamma + 1))
    dh = gamma * (-gamma * q ** (gamma - 1) * pt * lg + q ** gamma * (lg + 1)) + (gamma + 1) * q ** gamma
    return grad, a * dh * pt * q


def fit_logreg(X, y, strategy: str, seed: int, ratio: int = 20):
    idx = undersample(y, ratio, seed) if strategy == "undersample" else np.arange(len(y))
    m = make_pipeline(StandardScaler(), LogisticRegression(
        C=1.0, max_iter=2000, class_weight="balanced" if strategy == "class_weight" else None))
    m.fit(X[idx], y[idx])
    return lambda Z: m.predict_proba(Z)[:, 1]


def fit_gbm(X, y, strategy: str, seed: int, rounds: int = 300, ratio: int = 20, return_booster: bool = False):
    """LightGBM with a fixed number of rounds, so validation data stays unused until calibration and thresholding."""
    import lightgbm as lgb
    params, idx, init = dict(GBM_PARAMS, seed=seed, objective="binary"), np.arange(len(y)), 0.0
    if strategy == "class_weight":
        params["scale_pos_weight"] = float((y == 0).sum() / (y == 1).sum())
    elif strategy == "undersample":
        idx = undersample(y, ratio, seed)
    elif strategy == "focal":
        prior = y.mean()
        init = float(np.log(prior / (1 - prior)))

        def obj(z, ds):
            g, h = focal_grad_hess(z, ds.get_label())
            return g, np.maximum(h, 1e-9)
        # Focal hessians are tiny or negative (clipped above) for easy rows. The leaf-hessian floor and the shared L2 term
        # keep Newton steps bounded; with 1e-6 and 1e-3 instead, raw scores blew up to about +-2 million on validation.
        params.update(objective=obj, min_sum_hessian_in_leaf=1e-3)
    ds = lgb.Dataset(X[idx], label=y[idx], init_score=np.full(len(idx), init) if init else None)
    b = lgb.train(params, ds, num_boost_round=rounds)

    def predict(Z):
        return sigmoid(b.predict(Z, raw_score=True) + init) if strategy == "focal" else b.predict(Z)
    return (predict, b) if return_booster else predict


class Platt:
    """Logistic recalibration of a score's log-odds, fitted on validation data. Monotone, so ranking is unchanged."""

    def fit(self, p, y):
        self.m = LogisticRegression(C=1e6, max_iter=1000).fit(self._z(p), y)
        return self

    def __call__(self, p):
        return self.m.predict_proba(self._z(p))[:, 1]

    @staticmethod
    def _z(p):
        p = np.clip(np.asarray(p, dtype=float), 1e-7, 1 - 1e-7)
        return np.log(p / (1 - p)).reshape(-1, 1)
