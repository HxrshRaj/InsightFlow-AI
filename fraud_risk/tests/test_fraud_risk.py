import numpy as np
import pandas as pd
import pytest

from fraud_risk import data, drift, metrics, models, threshold
from fraud_risk.threshold import Costs


# ---------------------------------------------------------------- metrics
def test_recall_at_fpr_hand_computed():
    y = np.array([1, 0, 1, 0, 0, 0, 1])
    s = np.array([.9, .8, .7, .6, .5, .4, .3])
    assert metrics.recall_at_fpr(y, s, 0.0)["recall"] == pytest.approx(1 / 3)
    r = metrics.recall_at_fpr(y, s, 0.25)
    assert r["recall"] == pytest.approx(2 / 3) and r["fpr"] == 0.25 and r["threshold"] == .7


def test_recall_at_fpr_never_splits_ties():
    y, s = np.array([1, 0, 1, 0]), np.array([.5, .5, .5, .5])
    assert metrics.recall_at_fpr(y, s, 0.4)["recall"] == 0.0
    assert metrics.recall_at_fpr(y, s, 1.0)["recall"] == 1.0


def test_recall_at_fpr_threshold_reproduces_the_rates():
    rng = np.random.default_rng(0)
    y = (rng.random(5000) < 0.05).astype(int)
    s = rng.normal(y, 1.0)
    r = metrics.recall_at_fpr(y, s, 0.01)
    got = metrics.rates(y, (s >= r["threshold"]).astype(int))
    assert got["recall"] == pytest.approx(r["recall"]) and got["fpr"] <= 0.01


def test_rates_counts_and_empty_prediction():
    r = metrics.rates([1, 1, 0, 0], [1, 0, 1, 0])
    assert (r["tp"], r["fp"], r["fn"], r["tn"]) == (1, 1, 1, 1) and r["f1"] == 0.5
    assert metrics.rates([1, 0], [0, 0])["f1"] == 0.0


@pytest.mark.parametrize("strategy", ["width", "mass"])
def test_ece_small_when_calibrated_large_when_not(strategy):
    rng = np.random.default_rng(1)
    p = rng.random(50000)
    y = (rng.random(50000) < p).astype(int)
    assert metrics.ece(y, p, strategy=strategy) < 0.01
    assert metrics.ece(y, np.sqrt(p), strategy=strategy) > 0.1


def test_ece_constant_prediction_is_the_gap():
    assert metrics.ece([1, 0, 0, 0], [.75] * 4) == pytest.approx(0.5)


def test_equal_mass_bins_have_equal_counts():
    bins = metrics.reliability_bins(np.zeros(1000), np.r_[np.zeros(990), np.ones(10)], 10, "mass")
    assert [b["n"] for b in bins] == [100] * 10


# ---------------------------------------------------------------- thresholds
def test_best_threshold_matches_brute_force():
    rng = np.random.default_rng(2)
    y = (rng.random(300) < 0.1).astype(int)
    s, amt = np.round(rng.normal(y, 1.0), 1), rng.exponential(80, 300)  # rounding creates ties
    c = Costs()
    best = threshold.best_threshold(y, s, amt, c)
    brute = min(threshold.total_cost(y, (s >= t).astype(int), amt, c) for t in [np.inf, *np.unique(s)])
    assert best["cost"] == pytest.approx(brute)
    assert threshold.total_cost(y, (s >= best["threshold"]).astype(int), amt, c) == pytest.approx(brute)


def test_best_threshold_blocks_nothing_when_blocking_is_ruinous():
    y, s = np.array([0, 1, 0, 0]), np.array([.9, .8, .7, .1])
    assert threshold.best_threshold(y, s, np.ones(4), Costs(block_fixed=1e6))["threshold"] == np.inf


def test_higher_block_cost_never_lowers_the_threshold():
    rng = np.random.default_rng(3)
    y = (rng.random(4000) < 0.05).astype(int)
    s, amt = rng.normal(2 * y, 1.0), rng.exponential(80, 4000)
    ts = [threshold.best_threshold(y, s, amt, Costs(block_fixed=f, block_rate=0))["threshold"] for f in (1, 5, 20, 100)]
    assert ts == sorted(ts)


def test_expected_cost_rule_is_amount_aware():
    c = Costs(chargeback_fee=0, block_fixed=5, block_rate=0)
    assert threshold.expected_cost_rule([.1, .1], [10, 1000], c).tolist() == [0, 1]


# ---------------------------------------------------------------- models
@pytest.mark.parametrize("y", [0, 1])
def test_focal_derivatives_match_finite_differences(y):
    z, yy, e = np.linspace(-4, 4, 17), np.full(17, y), 1e-4
    g, h = models.focal_grad_hess(z, yy)
    f = models.focal_loss
    np.testing.assert_allclose(g, (f(z + e, yy) - f(z - e, yy)) / (2 * e), atol=1e-6)
    np.testing.assert_allclose(h, (f(z + e, yy) - 2 * f(z, yy) + f(z - e, yy)) / e**2, atol=1e-5)


def test_focal_with_gamma_zero_is_log_loss():
    z, y = np.array([-1.0, 2.0]), np.array([0, 1])
    g, _ = models.focal_grad_hess(z, y, gamma=0.0, alpha=0.5)
    np.testing.assert_allclose(g, 0.5 * (models.sigmoid(z) - y))


def test_focal_gbm_is_numerically_stable_on_rare_positives():
    rng = np.random.default_rng(10)
    y = (rng.random(20000) < 0.005).astype(int)
    X = rng.normal(size=(20000, 4)) + 2.5 * y[:, None]
    predict, booster = models.fit_gbm(X, y, "focal", 0, rounds=100, return_booster=True)
    assert np.abs(booster.predict(X, raw_score=True)).max() < 50
    assert metrics.ranking(y, predict(X))["pr_auc"] > 0.6


def test_undersample_keeps_all_positives_and_the_ratio():
    y = np.r_[np.ones(10), np.zeros(1000)].astype(int)
    i = models.undersample(y, 5, 0)
    assert y[i].sum() == 10 and len(i) == 60 and len(set(i)) == 60


def test_undersample_correction_recovers_the_prior():
    # balanced sample made by keeping 1% of negatives: p=0.5 there means odds of 0.01 in the population
    assert models.undersample_correction(0.5, 0.01) == pytest.approx(0.01 / 1.01)


def test_platt_fixes_an_overconfident_score_and_keeps_order():
    rng = np.random.default_rng(4)
    z = rng.normal(0, 1.5, 20000)
    y = (rng.random(20000) < models.sigmoid(z)).astype(int)
    raw = models.sigmoid(3 * z)
    p = models.Platt().fit(raw, y)(raw)
    assert metrics.ece(y, p) < 0.02 < metrics.ece(y, raw)
    assert (np.diff(p[np.argsort(raw)]) >= -1e-12).all()


# ---------------------------------------------------------------- split and drift
def test_time_split_has_no_overlap_even_with_tied_timestamps():
    df = pd.DataFrame({"Time": np.sort(np.random.default_rng(5).integers(0, 50, 1000))})
    a, b, c = data.time_split(df)
    assert a["Time"].max() < b["Time"].min() and b["Time"].max() < c["Time"].min()
    assert len(a) + len(b) + len(c) == 1000


def test_time_split_rejects_unsorted_data():
    with pytest.raises(ValueError):
        data.time_split(pd.DataFrame({"Time": [3, 1, 2, 5, 4]}))


def test_psi_zero_small_and_large():
    rng = np.random.default_rng(6)
    x = rng.normal(size=20000)
    assert drift.psi(x, x) == pytest.approx(0, abs=1e-9)
    assert drift.level(drift.psi(x, rng.normal(size=20000))) == "stable"
    assert drift.level(drift.psi(x, rng.normal(1.0, 1, 20000))) == "alert"


def test_psi_matches_two_bin_formula():
    ref, cur = np.r_[np.zeros(50), np.ones(50)], np.r_[np.zeros(20), np.ones(80)]
    assert drift.psi(ref, cur, n_bins=2) == pytest.approx(0.3 * np.log(.8 / .5) - 0.3 * np.log(.2 / .5))


def test_monitor_names_the_shifted_feature():
    rng = np.random.default_rng(7)
    ref = {"a": rng.normal(size=5000), "b": rng.normal(size=5000)}
    r = drift.monitor(ref, {"w1": {"a": rng.normal(size=5000), "b": rng.normal(2, 1, 5000)}})[0]
    assert r["worst_feature"] == "b" and r["level"] == "alert"


# ---------------------------------------------------------------- scorecard and graph
@pytest.mark.skipif(not (data.DATA / "german.data").exists(), reason="run fraud_risk/download.sh german")
def test_scorecard_beats_chance_and_points_follow_probability():
    from sklearn.metrics import roc_auc_score

    from fraud_risk.credit import Scorecard
    df = data.load_german()
    assert len(df) == 1000 and df["bad"].sum() == 300
    m = Scorecard().fit(df[:700], df["bad"][:700])
    p, pts = m.p_good(df[700:]), m.points(df[700:])
    assert roc_auc_score(1 - df["bad"][700:], p) > 0.7
    assert np.corrcoef(np.argsort(np.argsort(p)), np.argsort(np.argsort(pts)))[0, 1] > 0.999


def test_protected_attributes_are_not_scorecard_inputs():
    assert not set(data.GERMAN_PROTECTED) & set(data.GERMAN_NUM + data.GERMAN_CAT)


def test_shuffled_edges_keep_degree_and_time_step():
    pytest.importorskip("torch_geometric")
    from fraud_risk.graph import shuffle_edges
    step = np.repeat([1, 2], 50)
    rng = np.random.default_rng(8)
    e = np.concatenate([rng.integers(0, 50, (2, 80)), rng.integers(50, 100, (2, 80))], axis=1)
    s = shuffle_edges(e, step, 0)
    assert (step[s[0]] == step[s[1]]).all() and (s[0] != e[0]).any()
    np.testing.assert_array_equal(np.bincount(s[0], minlength=100), np.bincount(e[0], minlength=100))
    np.testing.assert_array_equal(s[1], e[1])


def test_f1_threshold_is_optimal():
    pytest.importorskip("torch_geometric")
    from fraud_risk.graph import best_f1_threshold
    rng = np.random.default_rng(9)
    y = (rng.random(400) < 0.2).astype(int)
    p = rng.random(400) * 0.5 + 0.4 * y
    t = best_f1_threshold(y, p)
    f = metrics.rates(y, (p >= t).astype(int))["f1"]
    assert f == pytest.approx(max(metrics.rates(y, (p >= q).astype(int))["f1"] for q in p))
