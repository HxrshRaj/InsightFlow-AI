"""Credit scorecard (WoE + logistic regression) on German Credit, with group fairness checks.

Run:  python -m fraud_risk.credit           (writes results/credit.json)
Reuses fairness_ab.metrics and fairness_ab.mitigation. Positive class for fairness = "good customer is approved".
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from fairness_ab.metrics import disparities, group_rates
from fairness_ab.mitigation import apply_thresholds, equal_opportunity_thresholds

from . import metrics
from .data import GERMAN_CAT, GERMAN_NUM, RESULTS, load_german

SEEDS = list(range(20))
COST_BAD_APPROVED, COST_GOOD_REJECTED = 5, 1  # the cost matrix published with the dataset


class Scorecard:
    """Weight-of-evidence bins, then logistic regression, scaled to points (PDO 20, 600 points at 30:1 odds)."""

    def __init__(self, n_bins: int = 4, smooth: float = 0.5, C: float = 0.5):
        self.n_bins, self.smooth, self.C = n_bins, smooth, C

    def _bin(self, df):
        out = {c: df[c].astype(str).to_numpy() for c in GERMAN_CAT}
        for c in GERMAN_NUM:
            out[c] = np.searchsorted(self.edges[c], df[c].to_numpy(), side="right").astype(str)
        return pd.DataFrame(out)

    def fit(self, df, bad):
        bad = np.asarray(bad)
        self.edges = {c: np.unique(np.quantile(df[c], np.linspace(0, 1, self.n_bins + 1)[1:-1])) for c in GERMAN_NUM}
        B, self.woe, self.iv = self._bin(df), {}, {}
        G, D = (bad == 0).sum(), (bad == 1).sum()
        for c in B:
            t = pd.DataFrame({"b": B[c], "y": bad}).groupby("b")["y"].agg(["sum", "count"])
            d = (t["sum"] + self.smooth) / (D + self.smooth * len(t))
            g = (t["count"] - t["sum"] + self.smooth) / (G + self.smooth * len(t))
            self.woe[c] = np.log(g / d).to_dict()
            self.iv[c] = float(((g - d) * np.log(g / d)).sum())
        self.lr = LogisticRegression(C=self.C, max_iter=1000).fit(self._woe(df), 1 - bad)
        return self

    def _woe(self, df):
        B = self._bin(df)
        return np.column_stack([B[c].map(self.woe[c]).fillna(0.0).to_numpy(dtype=float) for c in B])

    def p_good(self, df):
        return self.lr.predict_proba(self._woe(df))[:, 1]

    def points(self, df, pdo: float = 20.0, base: float = 600.0, odds: float = 30.0):
        f = pdo / np.log(2)
        return base - f * np.log(odds) + f * self.lr.decision_function(self._woe(df))


def gbm_p_good(tr, te, seed):
    import lightgbm as lgb
    cols = GERMAN_NUM + GERMAN_CAT
    A, B = tr[cols].copy(), te[cols].copy()
    for c in GERMAN_CAT:
        A[c] = A[c].astype("category")
        B[c] = pd.Categorical(B[c], categories=A[c].cat.categories)
    m = lgb.LGBMClassifier(n_estimators=150, num_leaves=7, learning_rate=0.05, min_child_samples=20, subsample=0.8,
                           subsample_freq=1, colsample_bytree=0.8, random_state=seed, verbosity=-1, n_jobs=4)
    return m.fit(A, 1 - tr["bad"]).predict_proba(B)[:, 1]


def cost(good, approve):
    return float((COST_BAD_APPROVED * ((good == 0) & (approve == 1)) + COST_GOOD_REJECTED * ((good == 1) & (approve == 0))).mean())


def main():
    t0, df, runs = time.time(), load_german(), []
    for s in SEEDS:
        rest, te = train_test_split(df, test_size=0.3, random_state=s, stratify=df["bad"])
        tr, va = train_test_split(rest, test_size=0.3, random_state=s, stratify=rest["bad"])
        sc = Scorecard().fit(tr, tr["bad"])
        p_va, p_te, g_te = sc.p_good(va), sc.p_good(te), gbm_p_good(tr, te, s)
        yv, yt = 1 - va["bad"].to_numpy(), 1 - te["bad"].to_numpy()
        thr = COST_BAD_APPROVED / (COST_BAD_APPROVED + COST_GOOD_REJECTED)  # Bayes threshold for the 5:1 matrix
        ap = (p_te >= thr).astype(int)
        r = {"auc": roc_auc_score(yt, p_te), "gbm_auc": roc_auc_score(yt, g_te), "ks": float(np.max(np.abs(
                np.array([(p_te[yt == 1] <= q).mean() - (p_te[yt == 0] <= q).mean() for q in np.unique(p_te)])))),
             "ece": metrics.ece(yt, p_te, 5, "mass"), "cost": cost(yt, ap), "gbm_cost": cost(yt, (g_te >= thr).astype(int)),
             "cost_approve_all": cost(yt, np.ones_like(ap)), "cost_reject_all": cost(yt, np.zeros_like(ap)),
             "approval_rate": float(ap.mean())}
        for attr in ("young", "female_as_coded"):
            g, gv = te[attr].to_numpy(), va[attr].to_numpy()
            d, gr = disparities(yt, ap, g), group_rates(yt, ap, g)
            r |= {f"{attr}_eo_diff": d["equal_opportunity_diff"], f"{attr}_dp_diff": d["demographic_parity_diff"],
                  f"{attr}_base_rate_diff": yt[g == 1].mean() - yt[g == 0].mean(), f"{attr}_n_group1": gr[1]["n"]}
            for k in (0, 1):
                m = g == k
                r[f"{attr}_g{k}_ece"] = metrics.ece(yt[m], p_te[m], 5, "mass")
                r[f"{attr}_g{k}_pred_minus_obs"] = float(p_te[m].mean() - yt[m].mean())
                r[f"{attr}_g{k}_tpr"] = gr[k]["tpr"]
            th = equal_opportunity_thresholds(p_va, yv, gv, thr)
            fair = apply_thresholds(p_te, g, th)
            r |= {f"{attr}_eo_diff_mitigated": disparities(yt, fair, g)["equal_opportunity_diff"],
                  f"{attr}_cost_mitigated": cost(yt, fair)}
        runs.append(r)
    out = {"dataset": "Statlog German Credit (1,000 rows)", "seeds": SEEDS, "approve_threshold_p_good": thr,
           "metrics": {k: metrics.mean_std([r[k] for r in runs]) for k in runs[0]},
           "abs_eo_diff": {a: {w: metrics.mean_std([abs(r[f"{a}_eo_diff{x}"]) for r in runs]) for w, x in
                               (("before", ""), ("after", "_mitigated"))} for a in ("young", "female_as_coded")}}
    full = Scorecard().fit(df, df["bad"])
    pts = full.points(df)
    out["full_data_scorecard"] = {"information_value": dict(sorted(((k, round(v, 3)) for k, v in full.iv.items()), key=lambda x: -x[1])),
        "points_quantiles": [round(float(q), 1) for q in np.quantile(pts, [0, .25, .5, .75, 1])]}
    out["runtime_s"] = round(time.time() - t0, 1)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "credit.json").write_text(json.dumps(out, indent=1))
    for k, v in out["metrics"].items():
        print(f"{k:38s} {v['mean']:.3f} ± {v['std']:.3f}")
    print(out["abs_eo_diff"], out["full_data_scorecard"], out["runtime_s"])


if __name__ == "__main__":
    main()
