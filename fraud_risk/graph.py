"""Illicit-transaction detection on the Elliptic Bitcoin graph: does the graph help?

Run:  python -m fraud_risk.graph            (writes results/graph.json)
Train = time steps 1-29, validation = 30-34, test = 35-49 (the split of Weber et al. 2019, with validation cut from
its training part). Edges never join different time steps, so message passing cannot leak across the split.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

from . import drift, metrics
from .data import FIGURES, N_LOCAL, RESULTS, load_elliptic
from .models import GBM_PARAMS

SEEDS = [0, 1, 2]


class Net(torch.nn.Module):
    """kind: mlp (ignores edges), gcn or sage. Same depth and width for all three."""

    def __init__(self, kind: str, d: int, h: int = 64, drop: float = 0.3):
        super().__init__()
        from torch_geometric.nn import GCNConv, SAGEConv
        mk = {"mlp": lambda a, b: torch.nn.Linear(a, b), "gcn": GCNConv, "sage": SAGEConv}[kind]
        self.kind, self.drop = kind, drop
        self.a, self.b, self.out = mk(d, h), mk(h, h), torch.nn.Linear(h, 1)

    def forward(self, x, ei):
        for layer in (self.a, self.b):
            x = layer(x) if self.kind == "mlp" else layer(x, ei)
            x = F.dropout(F.relu(x), self.drop, self.training)
        return self.out(x).squeeze(-1)


def shuffle_edges(edges, step, seed):
    """Control: keep every node's in-degree and time step, but point its edges at random same-step nodes."""
    rng, src = np.random.default_rng(seed), edges[0].copy()
    for s in np.unique(step):
        m = step[edges[0]] == s
        src[m] = rng.permutation(src[m])
    return np.stack([src, edges[1]])


def best_f1_threshold(y, p):
    order = np.argsort(-p)
    tp, k = np.cumsum(y[order]), np.arange(1, len(y) + 1)
    return float(p[order][np.argmax(2 * tp / (k + y.sum()))])


def report(d, p, te, va):
    y, s = d["y"], d["step"]
    t = best_f1_threshold(y[va], p[va])
    r = metrics.rates(y[te], (p[te] >= t).astype(int))
    pre, post = te[s[te] < 43], te[s[te] >= 43]
    out = {"f1": r["f1"], "precision": r["precision"], "recall": r["recall"], "pr_auc": metrics.ranking(y[te], p[te])["pr_auc"],
           "f1_at_0.5": metrics.rates(y[te], (p[te] >= 0.5).astype(int))["f1"],
           "f1_steps_35_42": metrics.rates(y[pre], (p[pre] >= t).astype(int))["f1"],
           "f1_steps_43_49": metrics.rates(y[post], (p[post] >= t).astype(int))["f1"]}
    out["f1_by_step"] = {int(k): round(metrics.rates(y[te[s[te] == k]], (p[te[s[te] == k]] >= t).astype(int))["f1"], 3)
                         for k in np.unique(s[te])}
    return out


def run_gbm(d, cols, tr, seed, return_booster=False):
    import lightgbm as lgb
    b = lgb.train(dict(GBM_PARAMS, objective="binary", seed=seed, num_leaves=31, min_child_samples=20),
                  lgb.Dataset(d["x"][tr][:, cols], label=d["y"][tr]), 400)
    p = b.predict(d["x"][:, cols])
    return (p, b) if return_booster else p


def run_net(d, x, cols, kind, edges, tr, va, seed, epochs):
    torch.manual_seed(seed)
    X = torch.from_numpy(x[:, cols])
    ei = torch.from_numpy(np.concatenate([edges, edges[::-1]], axis=1).copy())  # use both directions
    y, trt = torch.from_numpy(d["y"]).float(), torch.from_numpy(tr)
    pw = torch.tensor(float((d["y"][tr] == 0).sum() / (d["y"][tr] == 1).sum())) ** 0.5
    net = Net(kind, len(cols))
    opt = torch.optim.Adam(net.parameters(), lr=0.01, weight_decay=5e-4)
    best, state = -1.0, None
    for ep in range(epochs):
        net.train()
        opt.zero_grad()
        F.binary_cross_entropy_with_logits(net(X, ei)[trt], y[trt], pos_weight=pw).backward()
        opt.step()
        if ep % 5 == 4:
            net.eval()
            with torch.no_grad():
                p = torch.sigmoid(net(X, ei)).numpy().astype(float)
            ap = metrics.ranking(d["y"][va], p[va])["pr_auc"]
            if ap > best:
                best, state = ap, p
    return state


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--seeds", type=int, default=len(SEEDS))
    ap.add_argument("--threads", type=int, default=6)
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)
    t0, d = time.time(), load_elliptic()
    y, s = d["y"], d["step"]
    tr, va, te = (np.flatnonzero((y >= 0) & (s >= lo) & (s <= hi)) for lo, hi in ((1, 29), (30, 34), (35, 49)))
    loc, allf = np.arange(N_LOCAL), np.arange(d["x"].shape[1])
    ref = d["x"][s <= 29]
    x = np.clip((d["x"] - ref.mean(0)) / (ref.std(0) + 1e-6), -10, 10).astype(np.float32)
    out = {"dataset": "Elliptic Bitcoin", "nodes": len(y), "edges": int(d["edges"].shape[1]), "seeds": SEEDS[:a.seeds],
           "epochs": a.epochs, "labelled": {k: [len(i), int(y[i].sum())] for k, i in (("train", tr), ("val", va), ("test", te))},
           "variants": {}}
    jobs = {"gbm_local": lambda sd: run_gbm(d, loc, tr, sd), "gbm_local+agg": lambda sd: run_gbm(d, allf, tr, sd)}
    for cols, tag in ((loc, "local"), (allf, "local+agg")):
        for kind in ("mlp", "gcn", "sage"):
            jobs[f"{kind}_{tag}"] = lambda sd, k=kind, c=cols: run_net(d, x, c, k, d["edges"], tr, va, sd, a.epochs)
    jobs["sage_local_shuffled_edges"] = lambda sd: run_net(d, x, loc, "sage", shuffle_edges(d["edges"], s, sd), tr, va, sd, a.epochs)
    curves = {}
    for name, job in jobs.items():
        rs = [report(d, job(sd), te, va) for sd in SEEDS[:a.seeds]]
        by = [r.pop("f1_by_step") for r in rs]
        curves[name] = {k: float(np.mean([b[k] for b in by])) for k in by[0]}
        v = out["variants"][name] = {k: metrics.mean_std([r[k] for r in rs]) for k in rs[0]}
        v["f1_by_step"] = {k: round(c, 3) for k, c in curves[name].items()}
        print(f"{name:28s} F1 {v['f1']['mean']:.3f}±{v['f1']['std']:.3f} PR-AUC {v['pr_auc']['mean']:.3f} "
              f"pre43 {v['f1_steps_35_42']['mean']:.3f} post43 {v['f1_steps_43_49']['mean']:.3f} [{time.time() - t0:.0f}s]", flush=True)

    # PSI by time step for the GBM score and its ten most used features: does drift announce the step-43 collapse?
    p, b = run_gbm(d, loc, tr, 0, True)
    top = np.argsort(-b.feature_importance("gain"))[:10]
    z = np.log(np.clip(p, 1e-9, 1 - 1e-9) / (1 - np.clip(p, 1e-9, 1 - 1e-9)))
    def feats(m):
        return {f"local_{j}": d["x"][m, j] for j in top} | {"model_score": z[m]}
    mon = drift.monitor(feats(s <= 29), {str(k): feats(s == k) for k in range(30, 50)})
    out["drift"] = [{"step": int(w["window"]), "score_psi": round(w["psi"]["model_score"], 3), "worst_feature": w["worst_feature"],
                     "worst_psi": round(w["psi"][w["worst_feature"]], 3), "level": w["level"],
                     "f1": curves["gbm_local"].get(int(w["window"]))} for w in mon]
    out["runtime_s"] = round(time.time() - t0, 1)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "graph.json").write_text(json.dumps(out, indent=1))

    from .plots import BLUE, MUTED, ORANGE, axes, save
    fig, ax = axes(size=(7.2, 4))
    for n, col, mk in (("gbm_local+agg", BLUE, "o"), ("sage_local+agg", ORANGE, "s")):
        ax.plot(list(curves[n]), list(curves[n].values()), color=col, lw=2, marker=mk, ms=6, label=n)
    ax.axvline(43, color=MUTED, lw=1, ls="--")
    ax.text(43.1, 0.97, "dark market closes", color=MUTED, fontsize=9, va="top")
    ax.set(xlabel="time step", ylabel="illicit-class F1", ylim=(0, 1), title="Test F1 by time step (mean over seeds)")
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    save(fig, FIGURES / "elliptic_f1_by_step.png")
    print(out["drift"], out["runtime_s"])


if __name__ == "__main__":
    main()
