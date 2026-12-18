"""Feature attributions (Tree SHAP, Kernel SHAP, LIME, Integrated Gradients), their agreement, and a link to the
fairness audit (do sex proxies and race drive predictions?).

All attributions are reported per *original* feature (13 of them). One-hot attributions are summed over each
feature's columns; for SHAP and IG this keeps their additivity / completeness property.
"""
from __future__ import annotations

from itertools import combinations
from typing import Callable

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score


def aggregate(attr_x: np.ndarray, groups: dict[str, list[int]]) -> np.ndarray:
    """Sum one-hot column attributions into original features. Returns [n, len(groups)] in `groups` order."""
    return np.stack([attr_x[:, idx].sum(1) for idx in groups.values()], axis=1)


def tree_shap(model, X: np.ndarray) -> tuple[np.ndarray, float]:
    """Exact Tree SHAP (log-odds output) for a fitted sklearn gradient-boosting model. Returns (values, base)."""
    import shap
    ex = shap.TreeExplainer(model)
    vals = np.asarray(ex.shap_values(X))
    if vals.ndim == 3:                                   # some versions return one array per class
        vals = vals[..., 1] if vals.shape[-1] == 2 else vals[1]
    base = np.asarray(ex.expected_value).reshape(-1)[-1]
    return vals, float(base)


def kernel_shap(f: Callable[[np.ndarray], np.ndarray], background: np.ndarray, X: np.ndarray,
                nsamples: int = 300, seed: int = 0) -> tuple[np.ndarray, float]:
    """Model-agnostic Kernel SHAP of a scalar function `f` (e.g. the MLP's logit evaluated on label-encoded rows)."""
    import shap
    np.random.seed(seed)
    ex = shap.KernelExplainer(f, background)
    vals = np.asarray(ex.shap_values(X, nsamples=nsamples, silent=True))
    return vals, float(np.asarray(ex.expected_value).reshape(-1)[0])


def lime_attributions(predict_proba: Callable[[np.ndarray], np.ndarray], Z_train: np.ndarray, Z: np.ndarray,
                      feature_names: list[str], categorical: list[int], num_samples: int = 1000,
                      seed: int = 0) -> np.ndarray:
    """LIME weights for class 1, one row per explained instance, [n, n_features]. `predict_proba` returns [n, 2]."""
    from lime.lime_tabular import LimeTabularExplainer
    ex = LimeTabularExplainer(Z_train, feature_names=feature_names, categorical_features=categorical,
                              class_names=["<=50K", ">50K"], discretize_continuous=True, random_state=seed,
                              mode="classification")
    out = np.zeros((len(Z), len(feature_names)))
    for i, z in enumerate(Z):
        exp = ex.explain_instance(z, predict_proba, num_features=len(feature_names), num_samples=num_samples,
                                  labels=(1,))
        for j, w in exp.as_map()[1]:
            out[i, j] = w
    return out


def integrated_gradients(model, X: np.ndarray, baseline: np.ndarray, n_steps: int = 64) -> tuple[np.ndarray, float]:
    """Captum Integrated Gradients of the MLP's logit. Returns (attributions [n, d], max |convergence delta|)."""
    import torch
    from captum.attr import IntegratedGradients
    model.eval()
    x = torch.from_numpy(np.asarray(X, dtype=np.float32))
    b = torch.from_numpy(np.asarray(baseline, dtype=np.float32)).expand_as(x)
    attr, delta = IntegratedGradients(model).attribute(x, baselines=b, n_steps=n_steps,
                                                       return_convergence_delta=True)
    return attr.detach().numpy(), float(delta.abs().max())


def global_importance(attr: np.ndarray) -> np.ndarray:
    """Mean absolute attribution per feature."""
    return np.abs(attr).mean(0)


def topk(importance: np.ndarray, k: int) -> set[int]:
    return set(np.argsort(-importance)[:k].tolist())


def agreement(importances: dict[str, np.ndarray], k: int = 3) -> dict[str, dict[str, float]]:
    """Pairwise Spearman rank correlation of global importances and top-k overlap (|A ∩ B| / k)."""
    out = {}
    for a, b in combinations(importances, 2):
        rho = spearmanr(importances[a], importances[b]).statistic
        out[f"{a} vs {b}"] = {"spearman": float(rho),
                              f"top{k}_overlap": len(topk(importances[a], k) & topk(importances[b], k)) / k}
    return out


def instance_topk_jaccard(a: np.ndarray, b: np.ndarray, k: int = 3) -> float:
    """Mean per-row Jaccard similarity of the top-k features by |attribution| (same rows explained by both)."""
    sims = []
    for ra, rb in zip(a, b):
        A, B = topk(np.abs(ra), k), topk(np.abs(rb), k)
        sims.append(len(A & B) / len(A | B))
    return float(np.mean(sims))


def proxy_strength(train_values: np.ndarray, train_group: np.ndarray, test_values: np.ndarray,
                   test_group: np.ndarray, categorical: bool) -> float:
    """How well one feature alone predicts the sensitive group: AUROC in [0.5, 1] (0.5 = carries no information).
    Categoricals are target-encoded with the group rate per category, fitted on the training rows."""
    if categorical:
        rates = {v: train_group[train_values == v].mean() for v in np.unique(train_values)}
        score = np.array([rates.get(v, train_group.mean()) for v in test_values])
    else:
        score = test_values
    auc = roc_auc_score(test_group, score)
    return float(max(auc, 1 - auc))


def group_gap_decomposition(shap_vals: np.ndarray, group: np.ndarray,
                            feature_names: list[str]) -> dict[str, float]:
    """Exact split of the difference in mean model output (log-odds) between group 1 and group 0 into per-feature
    contributions: mean_shap[g=1] - mean_shap[g=0]. Sums to the gap in mean margin because SHAP is additive."""
    d = shap_vals[group == 1].mean(0) - shap_vals[group == 0].mean(0)
    return {f: float(v) for f, v in zip(feature_names, d)}
