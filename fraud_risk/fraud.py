"""Card fraud on the ULB dataset: imbalance strategies, cost-based threshold, calibration, reason codes, drift.

Run:  python -m fraud_risk.fraud            (writes results/fraud.json and two figures)
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from . import drift, metrics, models, threshold
from .data import FIGURES, RESULTS, ULB_FEATURES, load_ulb, time_split

SEEDS = [0, 1, 2, 3, 4]
VARIANTS = [("logreg", s) for s in ("none", "class_weight", "undersample")] + \
           [("gbm", s) for s in ("none", "class_weight", "undersample", "focal")]


def reason_codes(booster, X, names, top: int = 3):
    """Exact TreeSHAP contributions (log-odds) from LightGBM; returns the top positive drivers per row."""
    phi = booster.predict(X, pred_contrib=True)
    contrib, base = phi[:, :-1], phi[:, -1]
    err = float(np.abs(phi.sum(1) - booster.predict(X, raw_score=True)).max())
    rows = []
    for i in range(len(X)):
        order = np.argsort(-contrib[i])[:top]
        rows.append([{"feature": names[j], "value": round(float(X[i, j]), 3), "shap": round(float(contrib[i, j]), 3)}
                     for j in order if contrib[i, j] > 0])
    return rows, contrib, base, err


def evaluate(y_va, p_va, amt_va, y_te, p_te, amt_te, costs) -> dict:
    cal = models.Platt().fit(p_va, y_va)
    c_va, c_te = cal(p_va), cal(p_te)
    t = threshold.best_threshold(y_va, c_va, amt_va, costs)["threshold"]
    pred = (c_te >= t).astype(int)
    nothing = threshold.total_cost(y_te, np.zeros_like(y_te), amt_te, costs)
    rule = threshold.expected_cost_rule(c_te, amt_te, costs)
    return {**metrics.ranking(y_te, p_te),
            "val_pr_auc": metrics.ranking(y_va, p_va)["pr_auc"],
            "threshold": t, "test_cost": threshold.total_cost(y_te, pred, amt_te, costs),
            "test_cost_at_0.5_uncalibrated": threshold.total_cost(y_te, (p_te >= 0.5).astype(int), amt_te, costs),
            "test_cost_amount_aware_rule": threshold.total_cost(y_te, rule, amt_te, costs),
            "test_cost_block_nothing": nothing,
            **{f"at_threshold_{k}": v for k, v in metrics.rates(y_te, pred).items()},
            "ece_raw": metrics.ece(y_te, p_te), "ece_platt": metrics.ece(y_te, c_te),
            "ece_mass_raw": metrics.ece(y_te, p_te, strategy="mass"),
            "ece_mass_platt": metrics.ece(y_te, c_te, strategy="mass"),
            "brier_raw": float(np.mean((p_te - y_te) ** 2)), "brier_platt": float(np.mean((c_te - y_te) ** 2))}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=len(SEEDS))
    a = ap.parse_args(argv)
    t0, costs = time.time(), threshold.Costs()
    df = load_ulb()
    tr, va, te = time_split(df)
    X = {k: d[ULB_FEATURES].to_numpy() for k, d in (("tr", tr), ("va", va), ("te", te))}
    y = {k: d["Class"].to_numpy() for k, d in (("tr", tr), ("va", va), ("te", te))}
    amt = {k: d["Amount"].to_numpy() for k, d in (("tr", tr), ("va", va), ("te", te))}
    out = {"dataset": "ULB credit card fraud, exact duplicates dropped", "costs": vars(costs), "seeds": SEEDS[:a.seeds],
           "splits": {k: {"n": len(d), "frauds": int(d["Class"].sum()), "hours": [round(d["Time"].min() / 3600, 1),
                          round(d["Time"].max() / 3600, 1)]} for k, d in (("train", tr), ("val", va), ("test", te))},
           "variants": {}}
    keep = {}
    for kind, strat in VARIANTS:
        runs = []
        for s in SEEDS[:a.seeds]:
            if kind == "logreg":
                if strat != "undersample" and s > 0:
                    continue  # deterministic: one run
                f = models.fit_logreg(X["tr"], y["tr"], strat, s)
            else:
                f, b = models.fit_gbm(X["tr"], y["tr"], strat, s, return_booster=True)
            p_va, p_te = f(X["va"]), f(X["te"])
            runs.append(evaluate(y["va"], p_va, amt["va"], y["te"], p_te, amt["te"], costs))
            if s == 0:
                keep[f"{kind}_{strat}"] = (p_va, p_te, b if kind == "gbm" else None)
        name = f"{kind}_{strat}"
        out["variants"][name] = {k: metrics.mean_std([r[k] for r in runs]) for k in runs[0]}
        ci = metrics.bootstrap_ci(lambda yy, ss: metrics.ranking(yy, ss)["pr_auc"], y["te"], keep[name][1], 200)
        out["variants"][name]["pr_auc_bootstrap95_seed0"] = ci
        v = out["variants"][name]
        print(f"{name:20s} PR-AUC {v['pr_auc']['mean']:.3f}±{v['pr_auc']['std']:.3f} CI{np.round(ci, 3)} "
              f"R@0.1% {v['recall_at_fpr_0.1%']['mean']:.3f} cost {v['test_cost']['mean']:.0f} [{time.time() - t0:.0f}s]", flush=True)

    # Model choice uses validation PR-AUC only; everything below describes that GBM (seed 0).
    best = max((n for n in keep if n.startswith("gbm")), key=lambda n: out["variants"][n]["val_pr_auc"]["mean"])
    p_va, p_te, booster = keep[best]
    cal = models.Platt().fit(p_va, y["va"])
    c_va, c_te = cal(p_va), cal(p_te)
    out["selected_on_validation"] = best
    sens = {}
    for fixed in (1.0, 5.0, 20.0, 50.0):
        c = threshold.Costs(block_fixed=fixed)
        t = threshold.best_threshold(y["va"], c_va, amt["va"], c)["threshold"]
        pred = (c_te >= t).astype(int)
        sens[str(fixed)] = {"threshold": t, "test_cost": threshold.total_cost(y["te"], pred, amt["te"], c),
                            "block_nothing": threshold.total_cost(y["te"], 0 * pred, amt["te"], c),
                            "oracle_cost_on_test": threshold.best_threshold(y["te"], c_te, amt["te"], c)["cost"],
                            **{k: metrics.rates(y["te"], pred)[k] for k in ("recall", "precision", "fp")}}
    out["cost_sensitivity_block_fixed"] = sens

    t = threshold.best_threshold(y["va"], c_va, amt["va"], costs)["threshold"]
    flagged = np.flatnonzero(c_te >= t)
    codes, contrib, _, err = reason_codes(booster, X["te"][flagged], ULB_FEATURES)
    out["reason_codes"] = {"n_flagged": len(flagged), "max_additivity_error": err,
        "mean_abs_shap_top5": [[ULB_FEATURES[j], round(float(np.abs(contrib[:, j]).mean()), 3)]
                               for j in np.argsort(-np.abs(contrib).mean(0))[:5]],
        "examples": [{"test_row": int(i), "amount": float(amt["te"][i]), "is_fraud": int(y["te"][i]),
                      "p": round(float(c_te[i]), 4), "reasons": r} for i, r in list(zip(flagged, codes))[:10]]}
    rel = {k: metrics.reliability_bins(y["te"], p, 10) for k, p in (("raw", p_te), ("platt", c_te))}
    out["reliability_equal_width"] = rel

    # Drift: 4-hour windows after the training period, against the training period.
    p_tr = booster.predict(X["tr"], raw_score=True)
    ref = {f: X["tr"][:, j] for j, f in enumerate(ULB_FEATURES)} | {"model_score": p_tr}
    later = np.r_[va["Time"].to_numpy(), te["Time"].to_numpy()] / 3600
    Xl = np.r_[X["va"], X["te"]]
    sl, wins = booster.predict(Xl, raw_score=True), {}
    for h in range(int(later.min() // 4 * 4), int(later.max()) + 1, 4):
        m = (later >= h) & (later < h + 4)
        if m.sum() >= 500:
            wins[f"{h}-{h + 4}h"] = {f: Xl[m, j] for j, f in enumerate(ULB_FEATURES)} | {"model_score": sl[m]}
    mon = drift.monitor(ref, wins)
    out["drift"] = [{"window": w["window"], "level": w["level"], "worst_feature": w["worst_feature"],
                     "worst_psi": round(w["psi"][w["worst_feature"]], 3), "score_psi": round(w["psi"]["model_score"], 3),
                     "n_features_over_0.25": sum(v >= 0.25 for v in w["psi"].values())} for w in mon]
    out["runtime_s"] = round(time.time() - t0, 1)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "fraud.json").write_text(json.dumps(out, indent=1))

    from .plots import AQUA, BLUE, MUTED, ORANGE, axes, save
    fig, ax = axes()
    ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls="--", label="perfect calibration")
    for (k, bins), col, mk in zip(rel.items(), (ORANGE, BLUE), ("s", "o")):
        ax.plot([b["mean_pred"] for b in bins], [b["observed"] for b in bins], color=col, lw=2, marker=mk, ms=8,
                label={"raw": "raw model score", "platt": "after Platt scaling"}[k])
    ax.set(xlabel="predicted fraud probability", ylabel="observed fraud rate",
           title=f"Reliability on the test period ({best})")
    ax.legend(frameon=False, fontsize=9)
    save(fig, FIGURES / "fraud_reliability.png")
    from sklearn.metrics import precision_recall_curve
    fig, ax = axes()
    for n, col, lab in ((best, BLUE, best), ("logreg_none", ORANGE, "logreg_none"), ("gbm_class_weight", AQUA, "gbm_class_weight")):
        pr, rc, _ = precision_recall_curve(y["te"], keep[n][1])
        ax.plot(rc, pr, color=col, lw=2, label=lab)
    ax.set(xlabel="recall", ylabel="precision", title="Precision-recall on the test period (seed 0)", ylim=(0, 1.02))
    ax.legend(frameon=False, fontsize=9)
    save(fig, FIGURES / "fraud_pr_curve.png")
    print("selected", best, json.dumps(sens, indent=0)[:900], out["drift"], f"{out['runtime_s']}s")


if __name__ == "__main__":
    main()
