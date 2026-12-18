"""Unit tests on synthetic data (no download needed). The Adult-specific test is skipped when the CSV is absent."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from xai_uncertainty import data as D
from xai_uncertainty import explain as E
from xai_uncertainty import models as M
from xai_uncertainty import uncertainty as U

ADULT = Path(__file__).resolve().parents[2] / "fairness_ab" / "adult.csv"


def fake_adult(n: int = 600, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({c: rng.normal(size=n) for c in D.NUM})
    for c in D.CAT:
        df[c] = rng.choice(["a", "b", "c"], n)
    df["relationship"] = rng.choice(["Husband", "Wife", "Own-child"], n)
    df["race"] = rng.choice(["White", "Black", "Other"], n)
    df["female"] = (df["relationship"] == "Wife").astype(int)
    df["y"] = ((df["age"] + (df["relationship"] == "Husband") + rng.normal(0, .5, n)) > 0.8).astype(int)
    return df


# ------------------------------------------------------------------------------------------------ data
def test_encoder_roundtrip_z_to_x_matches_one_hot():
    df = fake_adult()
    enc = D.Encoder.fit(df.iloc[:400])
    test = df.iloc[400:]
    np.testing.assert_allclose(enc.z_to_x(enc.z(test)), enc.x(test), atol=1e-6)
    groups = enc.groups()
    assert list(groups) == D.FEATURES
    assert sorted(i for g in groups.values() for i in g) == list(range(len(enc.columns)))


def test_splits_are_disjoint_and_cover_everything():
    df = fake_adult(1000).reset_index().rename(columns={"index": "rid"})
    s = D.make_splits(df, seed=3)
    ids = [set(f["rid"]) for f in s.frames.values()]
    assert sum(len(i) for i in ids) == 1000 and len(set.union(*ids)) == 1000
    assert len(s.frames["test"]) == 300


@pytest.mark.skipif(not ADULT.exists(), reason="run fairness_ab/download.sh first")
def test_split_identical_to_fairness_ab():
    from fairness_ab import data as FD
    df = D.load(str(ADULT))
    a_train, a_test = D.split(df, 0)
    b_train, b_test = FD.split(FD.load(str(ADULT)), 0)
    assert a_test["fnlwgt"].tolist() == b_test["fnlwgt"].tolist() and len(a_train) == len(b_train)


# ------------------------------------------------------------------------------------------------ uncertainty
def test_ece_zero_for_perfectly_calibrated_bins_and_positive_otherwise():
    p = np.array([0.8] * 10)
    y = np.array([1] * 8 + [0] * 2)
    assert U.ece(p, y) == pytest.approx(0.0, abs=1e-12)
    assert U.ece(np.array([0.99] * 10), y) == pytest.approx(0.19, abs=1e-9)


def test_entropy_max_at_half_and_finite_for_saturated_float32():
    assert U.entropy(np.array([0.5]))[0] == pytest.approx(np.log(2))
    assert U.entropy(np.array([1.0]))[0] == pytest.approx(0.0, abs=1e-9)
    p32 = np.array([0.0, 1.0, 0.3], dtype=np.float32)    # saturated sigmoid outputs happen in practice
    assert np.isfinite(U.entropy(p32)).all()
    assert np.isfinite(U.classification_metrics(p32, np.array([0, 1, 0]))["nll"])


def test_conformal_coverage_on_synthetic_calibrated_scores():
    rng = np.random.default_rng(0)
    p = rng.uniform(size=40000)
    y = (rng.uniform(size=40000) < p).astype(int)        # p is calibrated by construction
    rep = U.conformal_report(p[:20000], y[:20000], p[20000:], y[20000:], alpha=0.1)
    assert abs(rep["coverage"] - 0.9) < 0.01
    assert rep["frac_singleton"] + rep["frac_both"] + rep["frac_empty"] == pytest.approx(1.0)


def test_conformal_sets_logic():
    sets = U.conformal_sets(np.array([0.95, 0.5, 0.05]), qhat=0.3)
    assert sets.tolist() == [[False, True], [False, False], [True, False]]


def test_ensemble_mutual_info_zero_when_members_agree():
    p = np.array([0.2, 0.7])
    out = U.ensemble([p, p, p])
    np.testing.assert_allclose(out["mutual_info"], 0.0, atol=1e-12)
    out2 = U.ensemble([np.array([0.1]), np.array([0.9])])
    assert out2["mutual_info"][0] > 0.3


def test_error_detection_auroc():
    p = np.array([0.9, 0.9, 0.6, 0.4])
    y = np.array([1, 1, 0, 1])                            # last two are wrong
    r = U.error_detection(U.entropy(p), p, y)
    assert r["error_auroc"] == pytest.approx(1.0) and r["mean_unc_wrong"] > r["mean_unc_right"]


def test_mc_dropout_varies_and_restores_eval_mode():
    m = M.MLP(5, dropout=0.5)
    out = U.mc_dropout(m, np.random.default_rng(0).normal(size=(20, 5)), T=20)
    assert out["std"].mean() > 0 and not m.training


# ------------------------------------------------------------------------------------------------ models
def test_mlp_learns_separable_problem():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(800, 4)).astype(np.float32)
    y = (X[:, 0] > 0).astype(int)
    m = M.train_mlp(X[:600], y[:600], X[600:], y[600:], max_epochs=30)
    assert ((M.mlp_proba(m, X[600:]) >= 0.5) == y[600:]).mean() > 0.9


# ------------------------------------------------------------------------------------------------ explain
def test_aggregate_sums_groups():
    a = np.array([[1.0, 2.0, 3.0]])
    np.testing.assert_allclose(E.aggregate(a, {"f": [0], "g": [1, 2]}), [[1.0, 5.0]])


def test_agreement_identical_and_reversed():
    v = np.array([4.0, 3.0, 2.0, 1.0])
    out = E.agreement({"a": v, "b": v, "c": v[::-1]}, k=2)
    assert out["a vs b"]["spearman"] == pytest.approx(1.0) and out["a vs b"]["top2_overlap"] == 1.0
    assert out["a vs c"]["spearman"] == pytest.approx(-1.0) and out["a vs c"]["top2_overlap"] == 0.0
    assert E.instance_topk_jaccard(np.array([[3., 2, 1]]), np.array([[3., 2, 1]]), 2) == 1.0


def test_tree_shap_is_additive():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 4))
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    gbm = M.train_gbm(X, y)
    vals, base = E.tree_shap(gbm, X[:20])
    np.testing.assert_allclose(vals.sum(1) + base, gbm.decision_function(X[:20]), atol=1e-5)
    assert np.abs(vals[:, :2]).mean() > np.abs(vals[:, 2:]).mean()


def test_integrated_gradients_completeness_on_linear_model():
    torch.manual_seed(0)
    lin = torch.nn.Linear(3, 1)
    model = torch.nn.Sequential(lin, torch.nn.Flatten(0))
    X = np.random.default_rng(0).normal(size=(5, 3)).astype(np.float32)
    attr, delta = E.integrated_gradients(model, X, np.zeros(3))
    expected = X * lin.weight.detach().numpy()[0]          # exact for a linear model
    np.testing.assert_allclose(attr, expected, atol=1e-4)
    assert delta < 1e-4


def test_kernel_shap_recovers_linear_function():
    w = np.array([2.0, -1.0, 0.0])
    bg = np.zeros((1, 3))
    X = np.array([[1.0, 1.0, 1.0]])
    vals, _ = E.kernel_shap(lambda Z: Z @ w, bg, X, nsamples=100)
    np.testing.assert_allclose(vals[0], w, atol=1e-3)


def test_lime_ranks_informative_feature_first():
    rng = np.random.default_rng(0)
    Z = np.column_stack([rng.normal(size=500), rng.normal(size=500), rng.integers(0, 3, 500)])

    def proba(z):
        p = 1 / (1 + np.exp(-4 * z[:, 0]))
        return np.stack([1 - p, p], 1)
    w = E.lime_attributions(proba, Z, Z[:3], ["a", "b", "c"], [2], num_samples=500)
    assert (np.abs(w).argmax(1) == 0).all()


def test_proxy_strength_and_gap_decomposition():
    g = np.array([0, 0, 1, 1] * 50)
    perfect = g.astype(float)
    assert E.proxy_strength(perfect, g, perfect, g, categorical=True) == pytest.approx(1.0)
    noise = np.random.default_rng(0).normal(size=200)
    assert E.proxy_strength(noise, g, noise, g, categorical=False) < 0.65
    shap_vals = np.column_stack([g * 1.0, np.ones(200)])
    assert E.group_gap_decomposition(shap_vals, g, ["a", "b"]) == {"a": 1.0, "b": 0.0}


def test_smoke_pipeline_runs_on_fake_data(tmp_path, monkeypatch):
    from xai_uncertainty import run as R
    monkeypatch.setattr(R, "RESULTS", tmp_path)
    df = fake_adult(2000)
    out = R.run_uncertainty(df, smoke=True)
    assert "Deep ensemble (5)" in out["summary"]
    xai = R.run_xai(df, smoke=True)
    assert set(xai["global_importance"]) >= {"GBM TreeSHAP", "MLP IntegratedGradients"}
    assert xai["tree_shap_additivity_max_abs_error"] < 1e-4


def test_tabpfn_is_pinned_to_ungated_v2_checkpoint():
    pytest.importorskip("tabpfn")
    from xai_uncertainty.tabpfn_baseline import make_tabpfn
    clf = make_tabpfn([2, 3], seed=0)                    # constructing does not download weights
    path = str(getattr(clf, "model_path", ""))
    assert Path(path).name.startswith("tabpfn-v2-classifier")
