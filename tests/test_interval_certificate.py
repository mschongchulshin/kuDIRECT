"""Tests of the interval certificates of divergence and onset."""
import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

import kudirect
from kudirect import core, layers


def test_two_sign_window_p_at_the_zero_boundary():
    draws = 50_000
    se = np.array([1e-5, 1.0])
    estimates = np.random.default_rng(2901).standard_normal((draws, 2)) * se
    covariance = np.broadcast_to(np.diag(se**2), (draws, 2, 2))
    p = core._ratio_window_p(estimates, covariance, np.full(draws, np.inf), 0.5)[:, 0, 1]
    level = 0.05
    mc_se = np.sqrt(level * (1 - level) / draws)
    assert np.mean(p <= level) <= level + 3 * mc_se
    a, b = 0.5 * estimates[:, 1], estimates[:, 0]
    z = (np.abs(a) - np.abs(b)) / np.hypot(0.5 * se[1], se[0])
    np.testing.assert_allclose(p, np.minimum(1, 2 * norm.sf(z)), rtol=1e-12)


def _design(shape, G=400, n=6, seed=3, sd=1.0):
    rng = np.random.default_rng(seed)
    days = np.arange(1, len(shape) + 1)
    cols, X = [], []
    for group in ("control", "case"):
        for j, t in enumerate(days):
            for r in range(n):
                mu = np.zeros(G)
                if group == "case":
                    mu[:G // 2] = shape[j]
                X.append(mu + sd * rng.standard_normal(G))
                cols.append((f"{group}_{t}_{r}", group, t))
    X = pd.DataFrame(np.column_stack(X), index=[f"f{i}" for i in range(G)], columns=[c[0] for c in cols])
    meta = pd.DataFrame(cols, columns=["sample", "group", "time"]).set_index("sample")
    return X, meta


def _analyse(X, meta, **kw):
    return kudirect.test_intervention(X, meta, group_col="group", control="control", intervention="case",
                                      time_col="time", warn_first_time_point=False, n_boot=20, **kw)


def test_point_certificate_returns_the_call_without_the_interval_ends():
    X, meta = _design([0, 0, 0, 4, 4, 4, 4], n=30)
    r = _analyse(X, meta, timing_certificate="point")
    assert "divergence_time_lo" not in r.columns
    assert r.divergence_time_call.astype(str).str.startswith("began in (3, 4]").sum() > 0


def test_a_step_is_certified_in_its_interval_and_the_ends_are_returned():
    X, meta = _design([0, 0, 0, 4, 4, 4, 4], n=20)
    r = _analyse(X, meta, pool_variance="all")
    resp = r.iloc[:200]
    ok = resp.divergence_time_call == "began in (3, 4]"
    assert ok.mean() > 0.8
    assert (resp.loc[ok, "divergence_time_lo"] == 3).all() and (resp.loc[ok, "divergence_time_hi"] == 4).all()
    assert (r.iloc[200:].divergence_time_call.isin(["not tested", "not significant"])).mean() > 0.97
    # the q of a certified feature is below the fdr and never below the screen q
    assert (r.loc[r.divergence_time_call.str.startswith(("began", "at or")), "divergence_time_q"] < 0.05).all()
    assert (r.divergence_time_q.dropna() >= r.loc[r.divergence_time_q.notna(), "divergence_screen_q"] - 1e-12).all()


def test_width_one_never_returns_a_wider_interval_and_width_none_can():
    X, meta = _design([0, 0, 0.9, 1.8, 1.8, 1.8, 1.8], n=6)
    r1, ra = _analyse(X, meta), _analyse(X, meta, timing_width=None)
    w1 = r1.divergence_time_hi - r1.divergence_time_lo
    assert (w1.dropna() == 1).all() or np.isinf(w1.dropna()).any() is False
    made1 = r1.divergence_time_call.str.startswith(("began", "at or")).sum()
    madea = ra.divergence_time_call.str.startswith(("began", "at or")).sum()
    assert madea >= made1


def test_upper_end_p_is_monotone_and_lower_end_p_is_a_running_maximum():
    rng = np.random.default_rng(0)
    G, K = 300, 7
    E = rng.standard_normal((G, K))
    E[:, 3:] += 5
    SE = np.ones((G, K))
    DF = np.full((G, K), 40.0)
    Pm = 2 * core._t_sf(np.abs(E / SE), DF)
    scr = core._simes(Pm)
    up, low = core._interval_certificate(E, SE, DF, Pm, scr, np.ones(G), (2.0, 0.5, None))
    assert (np.diff(up, axis=1) <= 1e-15).all()          # a later upper end is never harder to certify
    assert (np.diff(low, axis=1) >= -1e-15).all()        # a later lower end is never easier to certify
    assert (low[:, 0] == 0).all() and (up >= scr[:, None] - 1e-15).all()


def test_ratio_test_keeps_its_level_at_the_boundary():
    # value 1 exactly at half of a plateau: H0 |g_1| >= 0.5 max |g| is true at its boundary
    rng = np.random.default_rng(1)
    G, K = 20000, 7
    mu = np.array([3.0, 6, 6, 6, 6, 6, 6])
    E = mu + rng.standard_normal((G, K))
    V = np.zeros((G, K, K))
    V[:, np.arange(K), np.arange(K)] = 1.0
    p = core._ratio_flat_p(E, V, np.full(G, np.inf), 0.5)[:, 0]
    assert (p <= 0.05).mean() <= 0.055 and (p <= 0.01).mean() <= 0.012


def test_p_rule_directional_is_never_larger_than_double_and_keeps_the_lag():
    rng = np.random.default_rng(2)
    n = 60
    res = pd.DataFrame({"divergence_change_point": np.r_[rng.choice([2., 3, 4], n), rng.choice([4., 5, 6], n)],
                        "divergence_screen_q": 0.001, "max_abs_difference": rng.uniform(1, 3, 2 * n),
                        "residual_sd": 1.0},
                       index=[f"a:{i}" for i in range(n)] + [f"b:{i}" for i in range(n)])
    res.attrs.update(fdr=0.05, time_points=np.arange(1, 8.))
    d = kudirect.test_lag_between_layers(res, reference_layer="a", p_rule="double", resampling="features").iloc[0]
    e = kudirect.test_lag_between_layers(res, reference_layer="a", resampling="features").iloc[0]
    assert e.lag_p <= d.lag_p + 1e-12 and e.lag == d.lag
    with pytest.raises(ValueError):
        kudirect.test_lag_between_layers(res, reference_layer="a", p_rule="x")
