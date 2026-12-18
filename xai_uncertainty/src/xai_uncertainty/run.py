"""Run the experiments and write xai_uncertainty/results/*.json and xai_uncertainty/figures/*.png.

python -m xai_uncertainty.run --part xai           # attributions on split 0
python -m xai_uncertainty.run --part uncertainty   # ensembles, MC dropout, conformal on splits 0,1,2
python -m xai_uncertainty.run --part tabpfn        # TabPFN vs GBM vs MLP on the same splits
add --smoke for a fast check on a few hundred rows (writes *.smoke.json, no figures)
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from xai_uncertainty import data as D
from xai_uncertainty import explain as E
from xai_uncertainty import models as M
from xai_uncertainty import uncertainty as U

MODULE_DIR = Path(__file__).resolve().parents[2]      # xai_uncertainty/
RESULTS, FIGURES = MODULE_DIR / "results", MODULE_DIR / "figures"
CAT_IDX = list(range(len(D.NUM), len(D.FEATURES)))


def _shrink(s: D.Splits, n: int, seed: int) -> D.Splits:
    rng = np.random.default_rng(seed)
    frames = {k: v.iloc[rng.permutation(len(v))[:n]].reset_index(drop=True) for k, v in s.frames.items()}
    return D.Splits(D.Encoder.fit(frames["fit"]), frames)


def _save(name: str, obj: dict, smoke: bool) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / (f"{name}.smoke.json" if smoke else f"{name}.json")).write_text(json.dumps(obj, indent=1))


def _env() -> dict:
    from importlib import metadata
    libs = {}
    for lib in ("numpy", "scikit-learn", "torch", "shap", "lime", "captum", "tabpfn"):
        try:
            libs[lib] = metadata.version(lib)
        except metadata.PackageNotFoundError:
            pass
    return {"libraries": libs, "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S")}


def train_pair(s: D.Splits, seed: int, smoke: bool):
    gbm = M.train_gbm(s.X("fit"), s.y("fit"), seed)
    mlp = M.train_mlp(s.X("fit"), s.y("fit"), s.X("es"), s.y("es"), seed=seed, max_epochs=2 if smoke else 60)
    return gbm, mlp


# ------------------------------------------------------------------------------------------------------- XAI
def run_xai(df, smoke: bool, n_explain: int = 200, seed: int = 0) -> dict:
    s = D.make_splits(df, seed)
    if smoke:
        s, n_explain = _shrink(s, 400, seed), 5
    gbm, mlp = train_pair(s, seed, smoke)
    enc, groups, names = s.enc, s.enc.groups(), D.FEATURES
    Xte, Zte, yte, fte = s.X("test"), s.Z("test"), s.y("test"), s.female("test")
    rng = np.random.default_rng(seed)
    rows = rng.choice(len(Xte), n_explain, replace=False)
    bg = s.Z("fit")[rng.choice(len(s.frames["fit"]), 10 if smoke else 50, replace=False)]

    def gbm_margin_z(Z):
        return gbm.decision_function(enc.z_to_x(Z))

    def mlp_logit_z(Z):
        return M.mlp_logit(mlp, enc.z_to_x(Z))

    def gbm_proba_z(Z):
        return gbm.predict_proba(enc.z_to_x(Z))

    def mlp_proba_z(Z):
        p = M.mlp_proba(mlp, enc.z_to_x(Z))
        return np.stack([1 - p, p], 1)

    t = {}
    t0 = time.perf_counter()
    tree_all, tree_base = E.tree_shap(gbm, Xte)
    tree_all = E.aggregate(tree_all, groups)
    additivity = float(np.abs(tree_all.sum(1) + tree_base - gbm.decision_function(Xte)).max())
    t["tree_shap"] = time.perf_counter() - t0
    nsamp = 50 if smoke else 500
    attrs = {"GBM TreeSHAP": tree_all[rows]}
    t0 = time.perf_counter()
    attrs["GBM KernelSHAP"], _ = E.kernel_shap(gbm_margin_z, bg, Zte[rows], nsamples=nsamp, seed=seed)
    t["gbm_kernel_shap"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    attrs["GBM LIME"] = E.lime_attributions(gbm_proba_z, s.Z("fit"), Zte[rows], names, CAT_IDX,
                                            num_samples=200 if smoke else 1000, seed=seed)
    t["gbm_lime"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    attrs["MLP KernelSHAP"], _ = E.kernel_shap(mlp_logit_z, bg, Zte[rows], nsamples=nsamp, seed=seed)
    t["mlp_kernel_shap"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    attrs["MLP LIME"] = E.lime_attributions(mlp_proba_z, s.Z("fit"), Zte[rows], names, CAT_IDX,
                                            num_samples=200 if smoke else 1000, seed=seed)
    t["mlp_lime"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    ig, ig_delta = E.integrated_gradients(mlp, Xte[rows], s.X("fit").mean(0))
    attrs["MLP IntegratedGradients"] = E.aggregate(ig, groups)
    t["mlp_ig"] = time.perf_counter() - t0

    imp = {k: E.global_importance(v) for k, v in attrs.items()}
    ranking = {k: [names[i] for i in np.argsort(-v)] for k, v in imp.items()}
    agree3, agree5 = E.agreement(imp, k=3), E.agreement(imp, k=5)
    pairs = list(agree3)
    agree = {p: {**agree3[p], "top5_overlap": agree5[p]["top5_overlap"]} for p in pairs}
    keys = list(attrs)
    inst = {f"{a} vs {b}": E.instance_topk_jaccard(attrs[a], attrs[b], 3)
            for i, a in enumerate(keys) for b in keys[i + 1:]}

    # fairness link -----------------------------------------------------------------------------------------
    Zfit, ffit = s.Z("fit"), s.female("fit")
    proxy = {f: E.proxy_strength(Zfit[:, j], ffit, Zte[:, j], fte, categorical=j in CAT_IDX)
             for j, f in enumerate(names)}
    share = {k: {f: float(v[j] / v.sum()) for j, f in enumerate(names) if f in D.SENSITIVE + D.SEX_PROXIES}
             for k, v in imp.items()}
    gap = E.group_gap_decomposition(tree_all, fte, names)
    margin = gbm.decision_function(Xte)
    gap_total = float(margin[fte == 1].mean() - margin[fte == 0].mean())

    def race_counterfactual(proba_z):
        Z = Zte.copy()
        white = enc.categories["race"].index("White")
        p0 = proba_z(Z)[:, 1]
        Z[:, len(D.NUM) + D.CAT.index("race")] = white
        p1 = proba_z(Z)[:, 1]
        nonwhite = Zte[:, len(D.NUM) + D.CAT.index("race")] != white
        return {"mean_abs_dp_nonwhite_rows": float(np.abs(p1 - p0)[nonwhite].mean()),
                "frac_decisions_flipped_nonwhite_rows": float(((p1 >= .5) != (p0 >= .5))[nonwhite].mean()),
                "n_nonwhite": int(nonwhite.sum())}

    out = {"split_seed": seed, "n_test": int(len(yte)), "n_explained": int(n_explain), "env": _env(),
           "test_accuracy": {"GBM": float((gbm.predict(Xte) == yte).mean()),
                             "MLP": float(((M.mlp_proba(mlp, Xte) >= .5) == yte).mean())},
           "tree_shap_additivity_max_abs_error": additivity, "ig_max_convergence_delta": ig_delta,
           "kernel_shap": {"background_rows": int(len(bg)), "nsamples": nsamp}, "seconds": t,
           "features": names, "global_importance": {k: v.tolist() for k, v in imp.items()}, "ranking": ranking,
           "agreement": agree, "instance_top3_jaccard": inst,
           "fairness_link": {"proxy_auroc_for_sex": proxy, "importance_share": share,
                             "female_minus_male_mean_margin_gbm": gap_total,
                             "gap_by_feature_treeshap_full_test": gap,
                             "race_counterfactual_set_white": {"GBM": race_counterfactual(gbm_proba_z),
                                                               "MLP": race_counterfactual(mlp_proba_z)}}}
    _save("xai", out, smoke)
    if not smoke:
        _plot_xai(out)
    return out


def _plot_xai(out: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIGURES.mkdir(parents=True, exist_ok=True)
    names, imp = out["features"], out["global_importance"]
    norm = {k: np.array(v) / np.sum(v) for k, v in imp.items()}
    order = np.argsort(-norm["GBM TreeSHAP"])
    fig, ax = plt.subplots(figsize=(10, 4))
    w = 0.8 / len(norm)
    for i, (k, v) in enumerate(norm.items()):
        ax.bar(np.arange(len(names)) + (i - len(norm) / 2 + 0.5) * w, v[order], w, label=k)
    ax.set_xticks(range(len(names)), [names[i] for i in order], rotation=40, ha="right")
    ax.set_ylabel("share of mean |attribution|"); ax.legend(fontsize=7, ncol=2)
    ax.set_title(f"Global feature importance by method ({out['n_explained']} test rows)")
    fig.tight_layout(); fig.savefig(FIGURES / "importance_by_method.png", dpi=130); plt.close(fig)

    keys = list(imp)
    mat = np.eye(len(keys))
    for i, a in enumerate(keys):
        for j, b in enumerate(keys):
            if i < j:
                mat[i, j] = mat[j, i] = out["agreement"][f"{a} vs {b}"]["spearman"]
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(mat, cmap="viridis", vmin=-1, vmax=1)
    ax.set_xticks(range(len(keys)), keys, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(keys)), keys, fontsize=8)
    for i in range(len(keys)):
        for j in range(len(keys)):
            ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", color="w", fontsize=8)
    ax.set_title("Spearman correlation of global importance"); fig.colorbar(im)
    fig.tight_layout(); fig.savefig(FIGURES / "method_agreement.png", dpi=130); plt.close(fig)

    gap = out["fairness_link"]["gap_by_feature_treeshap_full_test"]
    items = sorted(gap.items(), key=lambda kv: kv[1])
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.barh([k for k, _ in items], [v for _, v in items], color=["C3" if v < 0 else "C0" for _, v in items])
    ax.set_xlabel("female − male mean SHAP (log-odds)")
    ax.set_title(f"GBM: where the {out['fairness_link']['female_minus_male_mean_margin_gbm']:.2f} log-odds "
                 "gap comes from", fontsize=10)
    fig.tight_layout(); fig.savefig(FIGURES / "sex_gap_decomposition.png", dpi=130); plt.close(fig)


# ------------------------------------------------------------------------------------------------ uncertainty
def run_uncertainty(df, smoke: bool, seeds=(0, 1, 2), n_members: int = 5, T: int = 50) -> dict:
    if smoke:
        seeds, n_members, T = (0,), 2, 5
    per_seed, curves = [], {}
    for seed in seeds:
        s = D.make_splits(df, seed)
        if smoke:
            s = _shrink(s, 400, seed)
        Xte, yte, fte = s.X("test"), s.y("test"), s.female("test")
        gbm = M.train_gbm(s.X("fit"), s.y("fit"), seed)
        members = [M.train_mlp(s.X("fit"), s.y("fit"), s.X("es"), s.y("es"), seed=100 * seed + m,
                               max_epochs=2 if smoke else 60) for m in range(n_members)]
        p = {"GBM": gbm.predict_proba(Xte)[:, 1], "MLP": M.mlp_proba(members[0], Xte)}
        cal = {"GBM": gbm.predict_proba(s.X("cal"))[:, 1], "MLP": M.mlp_proba(members[0], s.X("cal"))}
        ens = U.ensemble([M.mlp_proba(m, Xte) for m in members])
        ens_cal = U.ensemble([M.mlp_proba(m, s.X("cal")) for m in members])
        mc = U.mc_dropout(members[0], Xte, T=T, seed=seed)
        mc_cal = U.mc_dropout(members[0], s.X("cal"), T=T, seed=seed)
        p["Deep ensemble (5)"], cal["Deep ensemble (5)"] = ens["p"], ens_cal["p"]
        p["MC dropout (T=50)"], cal["MC dropout (T=50)"] = mc["p"], mc_cal["p"]
        res = {"seed": seed, "n_test": int(len(yte)), "methods": {}}
        for name in p:
            m = U.classification_metrics(p[name], yte)
            m["error_detection_entropy"] = U.error_detection(U.entropy(p[name]), p[name], yte)
            m["conformal_90"] = U.conformal_report(cal[name], s.y("cal"), p[name], yte, alpha=0.1, groups=fte)
            res["methods"][name] = m
        res["methods"]["Deep ensemble (5)"]["error_detection_mutual_info"] = \
            U.error_detection(ens["mutual_info"], ens["p"], yte)
        res["methods"]["MC dropout (T=50)"]["error_detection_mutual_info"] = \
            U.error_detection(mc["mutual_info"], mc["p"], yte)
        per_seed.append(res)
        if seed == seeds[0]:
            curves = {name: U.reliability(p[name], yte) for name in p}
        print(f"seed {seed}:", {k: round(v["ece"], 4) for k, v in res["methods"].items()}, flush=True)

    summary = {}
    for name in per_seed[0]["methods"]:
        flat = {}
        for r in per_seed:
            for k, v in _flatten(r["methods"][name]).items():
                flat.setdefault(k, []).append(v)
        summary[name] = {k: {"mean": float(np.mean(v)), "std": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0}
                         for k, v in flat.items()}
    out = {"seeds": list(seeds), "n_members": n_members, "mc_samples": T, "env": _env(), "summary": summary,
           "per_seed": per_seed, "reliability_seed0": curves}
    _save("uncertainty", out, smoke)
    if not smoke:
        _plot_reliability(curves, "reliability_diagram.png", "Reliability diagram (split 0, test set)")
    return out


def _flatten(d: dict, prefix: str = "") -> dict[str, float]:
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(_flatten(v, f"{prefix}{k}."))
        elif isinstance(v, (int, float)):
            out[f"{prefix}{k}"] = float(v)
    return out


def _plot_reliability(curves: dict, fname: str, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5, 4.6))
    ax.plot([0.5, 1], [0.5, 1], "k--", lw=1, label="perfect calibration")
    for name, c in curves.items():
        conf, acc, cnt = (np.array(c[k], dtype=float) for k in ("confidence", "accuracy", "count"))
        ok = cnt >= 20
        ax.plot(conf[ok], acc[ok], marker="o", ms=3, label=name)
    ax.set_xlabel("confidence (predicted class)"); ax.set_ylabel("accuracy"); ax.set_title(title, fontsize=10)
    ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(FIGURES / fname, dpi=130); plt.close(fig)


# ---------------------------------------------------------------------------------------------------- TabPFN
def run_tabpfn(df, smoke: bool, seeds=(0,), n_context: int = 3000, n_test: int = 4000) -> dict:
    """TabPFN uses at most `n_context` training rows on CPU and is scored on a fixed random `n_test`-row subsample of
    the test split (CPU inference cost). Every model is scored on the same test rows. GBM and the MLP are trained
    both on TabPFN's context rows (fair comparison) and on the full fit split (what they would normally get)."""
    from xai_uncertainty.tabpfn_baseline import tabpfn_proba
    if smoke:
        seeds, n_context, n_test = (0,), 200, 400
    per_seed = []
    curves = {}
    for seed in seeds:
        s = D.make_splits(df, seed)
        if smoke:
            s = _shrink(s, 400, seed)
        rng = np.random.default_rng(seed)
        sub = rng.choice(len(s.frames["fit"]), min(n_context, len(s.frames["fit"])), replace=False)
        Xf, Zf, yf = s.X("fit"), s.Z("fit"), s.y("fit")
        te = rng.choice(len(s.frames["test"]), min(n_test, len(s.frames["test"])), replace=False)
        Xte, Zte, yte = s.X("test")[te], s.Z("test")[te], s.y("test")[te]
        t0 = time.perf_counter()
        p_pfn = tabpfn_proba(Zf[sub], yf[sub], Zte, CAT_IDX, seed=seed)
        t_pfn = time.perf_counter() - t0
        p = {f"TabPFN ({len(sub)} rows)": p_pfn,
             f"GBM ({len(sub)} rows)": M.train_gbm(Xf[sub], yf[sub], seed).predict_proba(Xte)[:, 1],
             f"MLP ({len(sub)} rows)": M.mlp_proba(M.train_mlp(Xf[sub], yf[sub], s.X("es"), s.y("es"), seed=seed,
                                                               max_epochs=2 if smoke else 100), Xte),
             f"GBM (full, {len(yf)} rows)": M.train_gbm(Xf, yf, seed).predict_proba(Xte)[:, 1],
             f"MLP (full, {len(yf)} rows)": M.mlp_proba(M.train_mlp(Xf, yf, s.X("es"), s.y("es"), seed=seed,
                                                                    max_epochs=2 if smoke else 60), Xte)}
        per_seed.append({"seed": seed, "tabpfn_seconds": t_pfn, "n_test": int(len(yte)),
                         "methods": {k: U.classification_metrics(v, yte) for k, v in p.items()}})
        if seed == seeds[0]:
            curves = {k: U.reliability(v, yte) for k, v in p.items()}
        print(f"seed {seed}:", {k: round(v["accuracy"], 4) for k, v in per_seed[-1]["methods"].items()}, flush=True)
    summary = {}
    for i, name in enumerate(per_seed[0]["methods"]):
        vals = [list(r["methods"].values())[i] for r in per_seed]   # same model order in every seed
        summary[name] = {k: {"mean": float(np.mean([v[k] for v in vals])),
                             "std": float(np.std([v[k] for v in vals], ddof=1)) if len(vals) > 1 else 0.0}
                         for k in vals[0]}
    out = {"seeds": list(seeds), "n_context": n_context, "n_test": n_test, "env": _env(), "summary": summary, "per_seed": per_seed,
           "reliability_seed0": curves}
    _save("tabpfn", out, smoke)
    if not smoke:
        _plot_reliability(curves, "tabpfn_reliability.png", "TabPFN vs GBM vs MLP calibration (split 0)")
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", choices=["xai", "uncertainty", "tabpfn", "all"], default="all")
    ap.add_argument("--data", default="fairness_ab/adult.csv")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args(argv)
    df = D.load(args.data)
    for part, fn in (("xai", run_xai), ("uncertainty", run_uncertainty), ("tabpfn", run_tabpfn)):
        if args.part in (part, "all"):
            t0 = time.perf_counter()
            fn(df, args.smoke)
            print(f"[{part}] done in {time.perf_counter() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
