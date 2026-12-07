"""the anchored variance of the single-time-point tests of the divergence test (time_variance, kudirect.timevariance).

The divergence screen keeps the variance pooled over the time points; the difference at one time point (time points with a difference,
pre-existing difference) is tested against the variance of that time point, moderated towards the feature's variance
at the other time points, with one prior df nu and one scale c (the scaled F fit of limma's fitFDist on the log
ratios). time_variance="pooled" uses the pooled variance."""
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import special, stats

from kudirect import core, timevariance
from kudirect import test_intervention as intervention
from kudirect.ebayes import _trigamma_inverse, bh, fit_prior, moderated_t

KW = dict(time_col="day", warn_first_time_point=False, timing=None, persistence_margin=None, retain_samples=False)


def design(G=400, K=5, n=3, mult=None, seed=0, effect=None, n_intervention=None):
    """features x samples, groups C and A, n (n_intervention for A) replicates per time point; mult (G x K or K)
    multiplies the SD of a time point; effect: rows -> difference added to A at every time point"""
    rng = np.random.default_rng(seed)
    n_intervention = n if n_intervention is None else n_intervention
    rows = [(g, d) for d in range(1, K + 1) for g, m in (("C", n), ("A", n_intervention)) for _ in range(m)]
    meta = pd.DataFrame(rows, columns=["group", "day"])
    meta.index = [f"s{i}" for i in range(len(meta))]
    sd = np.exp(0.3 * rng.standard_normal(G))[:, None]
    m = np.ones((G, K)) if mult is None else np.broadcast_to(np.asarray(mult, float), (G, K))
    x = sd * m[:, meta.day.to_numpy() - 1] * rng.standard_normal((G, len(meta)))
    if effect is not None:
        for rows_, v in effect.items():
            x[np.ix_(np.asarray(rows_), np.flatnonzero((meta.group == "A").to_numpy()))] += v
    return pd.DataFrame(x, columns=meta.index, index=[f"f{i}" for i in range(G)]), meta


def replicate(x, meta):
    """numpy replicate of the anchored tests for a balanced design without missing values: returns P (features x
    time points), nu, c"""
    days = sorted(meta.day.unique())
    K = len(days)
    difference, s2 = [], []
    for d in days:
        a = x.loc[:, (meta.day == d) & (meta.group == "A")].to_numpy()
        c = x.loc[:, (meta.day == d) & (meta.group == "C")].to_numpy()
        difference.append(a.mean(1) - c.mean(1))
        s2.append((((a - a.mean(1, keepdims=True)) ** 2).sum(1) + ((c - c.mean(1, keepdims=True)) ** 2).sum(1))
                  / (a.shape[1] + c.shape[1] - 2))
        n_a, n_c = a.shape[1], c.shape[1]
    difference, s2 = np.column_stack(difference), np.column_stack(s2)
    d = float(n_a + n_c - 2)
    D = d * (K - 1)
    G = len(x)
    oth = (s2.sum(1, keepdims=True) - s2) / (K - 1)
    dfo = np.zeros(K)
    for k in range(K):
        pr = fit_prior(oth[:, k], D)
        oth[:, k] = moderated_t(np.zeros(G), np.ones(G), oth[:, k], np.full(G, D), *pr)[3]
        dfo[k] = D + pr[1]
    e = np.log(s2 / oth) - (special.digamma(d / 2) - np.log(d / 2))
    v = float(e.var(ddof=1)) - special.polygamma(1, d / 2)
    nu = min(2.0 * float(_trigamma_inverse(v)) if v > 0 else np.inf, float(np.min(dfo)))
    c = float(np.exp(e.mean() + special.digamma(nu / 2) - np.log(nu / 2)))
    post = (nu * c * oth + d * s2) / (nu + d)
    t = difference / np.sqrt(post * (1 / n_a + 1 / n_c))
    return 2 * stats.t.sf(np.abs(t), nu + d), nu, c


def test_default_is_anchored_and_equals_the_replicate():
    x, meta = design(mult=np.exp(np.random.default_rng(5).uniform(np.log(0.5), np.log(2), (400, 5))), seed=1,
                     effect={range(40): 2.0})
    r = intervention(x, meta, "group", "C", "A", **KW)
    assert r.attrs["time_variance"] == "anchored"
    A = r.attrs["anchored_variance"]
    P, nu, c = replicate(x, meta)
    assert np.isclose(A["nu"], nu, rtol=1e-10) and np.isclose(A["scale"], c, rtol=1e-12)
    np.testing.assert_allclose(A["p"], P, rtol=1e-9, atol=1e-300)
    # the calls read the anchored P values, the screen the pooled F
    pooled = intervention(x, meta, "group", "C", "A", time_variance="pooled", **KW)
    np.testing.assert_array_equal(r.divergence_screen_q, pooled.divergence_screen_q)
    np.testing.assert_array_equal(r.attrs["screened"], pooled.attrs["screened"])
    lvl = r.attrs["confirm_level"]["difference"]
    H = core._holm(P, lvl) & r.attrs["screened"][:, None]
    np.testing.assert_array_equal(r.attrs["confirmed_time_points"], H)
    np.testing.assert_array_equal((r.pre_existing_call == "pre-existing").to_numpy(),
                                  np.nan_to_num(bh(P[:, 0]), nan=1) < 0.05)
    # difference_stats keeps the pooled contrasts of the screen
    np.testing.assert_array_equal(r.attrs["difference_stats"]["p"], pooled.attrs["difference_stats"]["p"])
    np.testing.assert_array_equal(r.attrs["difference_stats"]["se"], pooled.attrs["difference_stats"]["se"])
    assert pooled.attrs["time_variance"] == "pooled" and pooled.attrs["anchored_variance"] is None


def test_pooled_confirmed_time_points_read_the_pooled_p():
    x, meta = design(seed=2, effect={range(30): 1.5})
    r = intervention(x, meta, "group", "C", "A", time_variance="pooled", **KW)
    lvl = r.attrs["confirm_level"]["difference"]
    H = core._holm(r.attrs["difference_stats"]["p"], lvl) & r.attrs["screened"][:, None]
    np.testing.assert_array_equal(r.attrs["confirmed_time_points"], H)


def test_equal_variance_limit():
    """with one variance per feature at every time point nu is large and c near one, and the anchored P values
    approach the pooled ones as the replicates grow"""
    for n in (3, 30):
        x, meta = design(G=1500, K=5, n=n, seed=3, effect={range(100): 0.8 if n == 3 else 0.3})
        r = intervention(x, meta, "group", "C", "A", **KW)
        A = r.attrs["anchored_variance"]
        assert A["nu"] > 0.8 * A["nu_max"]          # the anchor is trusted up to about its own df
        assert abs(A["scale"] - 1) < 0.05
        t_a, t_p = np.abs(A["t"]), np.abs(r.attrs["difference_stats"]["t"])
        assert np.corrcoef(t_a.ravel(), t_p.ravel())[0, 1] > 0.97
        if n == 30:
            rel = np.abs(t_a / t_p - 1)
            assert np.median(rel) < 0.03 and np.quantile(rel, 0.99) < 0.15


def test_shrinkage_is_monotonic():
    """the posterior lies between the variance of the time point and the scaled anchor; the more the variances change
    over time, the smaller nu and the less weight the anchor gets"""
    nus = []
    for spread in (0.0, 0.25, 0.5, 1.0):
        rng = np.random.default_rng(11)
        mult = np.exp(spread * rng.standard_normal((800, 5)))
        x, meta = design(G=800, K=5, n=3, mult=mult, seed=4)
        A = intervention(x, meta, "group", "C", "A", **KW).attrs["anchored_variance"]
        lo = np.minimum(A["s2"], A["scale"] * A["anchor"])
        hi = np.maximum(A["s2"], A["scale"] * A["anchor"])
        assert np.all(A["s2_post"] >= lo * (1 - 1e-12)) and np.all(A["s2_post"] <= hi * (1 + 1e-12))
        np.testing.assert_allclose(A["df_total"], A["nu_used"] + A["df_resid"])
        nus.append(A["nu"])
    assert all(a > b for a, b in zip(nus, nus[1:])), nus


def test_anchored_variance_formula():
    """the formulas of timevariance.anchored on a small hand-made input"""
    rng = np.random.default_rng(8)
    P, K = 200, 4
    DF = np.full((P, K), 4.0)
    SS = rng.chisquare(4, (P, K)) * np.exp(0.4 * rng.standard_normal((P, 1)))
    SSo, DFo = SS.sum(1, keepdims=True) - SS, DF.sum(1, keepdims=True) - DF
    f = timevariance.anchored(SS, DF, SSo, DFo)
    s2 = SS / DF
    e = np.log(s2 / f["anchor"]) - special.digamma(2.0) + np.log(2.0)
    v = e.var(ddof=1) - special.polygamma(1, 2.0)
    nu = min(2 * float(_trigamma_inverse(v)), f["nu_max"]) if v > 0 else f["nu_max"]
    assert np.isclose(f["nu"], nu)
    if np.isfinite(nu):
        c = np.exp(e.mean() + special.digamma(nu / 2) - np.log(nu / 2))
        assert np.isclose(f["scale"], c)
        np.testing.assert_allclose(f["s2_post"], (nu * c * f["anchor"] + DF * s2) / (nu + DF))
    for k in range(K):
        s0, d0 = fit_prior(SSo[:, k] / DFo[:, k], DFo[:, k])
        np.testing.assert_allclose(f["anchor"][:, k], (d0 * s0 + DFo[:, k] * SSo[:, k] / DFo[:, k]) / (d0 + DFo[:, k]))


def test_missing_values():
    """d_k counts the observed values; a difference without a value in one group is not tested; the others match the
    formulas on the observed values"""
    x, meta = design(G=300, K=5, n=4, seed=5, effect={range(30): 2.0})
    rng = np.random.default_rng(6)
    xm = x.copy()
    hole = rng.random(xm.shape) < 0.08
    xm[hole] = np.nan
    a_day3 = ((meta.group == "A") & (meta.day == 3)).to_numpy()
    xm.iloc[7, np.flatnonzero(a_day3)] = np.nan                     # feature 7: no value of A at day 3
    r = intervention(xm, meta, "group", "C", "A", **KW)
    A = r.attrs["anchored_variance"]
    for k, d in enumerate(range(1, 6)):
        nobs = sum((~np.isnan(xm.to_numpy()[:, ((meta.group == g) & (meta.day == d)).to_numpy()])).sum(1)
                   for g in ("C", "A"))
        ncell = sum((~np.isnan(xm.to_numpy()[:, ((meta.group == g) & (meta.day == d)).to_numpy()])).any(1)
                    for g in ("C", "A"))
        np.testing.assert_array_equal(A["df_resid"][:, k], nobs - ncell)
    assert np.isnan(A["p"][7, 2]) and not r.attrs["confirmed_time_points"][7, 2]
    fin = np.isfinite(A["p"])
    assert fin.sum() == fin.size - 1
    # the time-point P values against a direct computation for the complete features
    full = ~np.isnan(xm.to_numpy()).any(1)
    S = timevariance.time_point_ss(xm.to_numpy(), (meta.group + "@" + meta.day.astype(str)).to_numpy(),
                                   meta.day.to_numpy(), list(range(1, 6)))
    f = timevariance.anchored(*S)
    np.testing.assert_allclose(f["s2_post"][full], A["s2_post"][full])
    assert 0 < A["nu"] < np.inf
    # the calls stay in place for the features with an effect
    pooled = intervention(xm, meta, "group", "C", "A", time_variance="pooled", **KW)
    diverged, diverged_pooled = ((t.divergence_call == "divergence").iloc[:30] for t in (r, pooled))
    assert diverged.mean() > 0.5 and diverged.sum() >= diverged_pooled.sum() - 5


def test_unequal_groups():
    x, meta = design(G=400, K=4, n=3, n_intervention=5, seed=7, effect={range(40): 2.0})
    r = intervention(x, meta, "group", "C", "A", **KW)
    A = r.attrs["anchored_variance"]
    assert np.all(A["df_resid"] == 3 + 5 - 2)
    P, nu, c = replicate(x, meta)
    np.testing.assert_allclose(A["p"], P, rtol=1e-9)
    np.testing.assert_allclose(A["se"], np.sqrt(A["s2_post"] * (1 / 3 + 1 / 5)))


def test_batch_col():
    """with batch_col the residual df of a time point are those left after its batch coefficients, and a batch shift
    added to the data leaves the anchored tests unchanged"""
    x, meta = design(G=300, K=4, n=4, seed=9, effect={range(30): 2.0})
    meta = meta.copy()
    meta["batch"] = np.where(np.arange(len(meta)) % 4 < 2, "b1", "b2")      # two replicates of each cell per batch
    r = intervention(x, meta, "group", "C", "A", batch_col="batch", **KW)
    A = r.attrs["anchored_variance"]
    assert r.attrs["time_variance"] == "anchored"
    np.testing.assert_array_equal(A["df_resid"], 8 - 2 - 1)                  # 8 values, 2 cells, 1 batch coefficient
    xs = x.copy()
    shift = np.random.default_rng(10).normal(0, 3, len(x))[:, None]
    xs.loc[:, (meta.batch == "b2").to_numpy()] += shift
    rs = intervention(xs, meta, "group", "C", "A", batch_col="batch", **KW)
    As = rs.attrs["anchored_variance"]
    np.testing.assert_allclose(As["s2_post"], A["s2_post"], rtol=1e-8)
    np.testing.assert_allclose(As["p"], A["p"], rtol=1e-6)
    assert np.isclose(As["nu"], A["nu"]) and np.isclose(As["scale"], A["scale"])
    # without the batch the shift inflates the variances of the time points
    r0 = intervention(xs, meta, "group", "C", "A", **KW).attrs["anchored_variance"]
    assert np.median(r0["s2"]) > 2 * np.median(A["s2"])
    # the residual sums of squares with a batch confounded with a time point's cells: the rank drops, nothing raises
    cells = (meta.group + "@" + meta.day.astype(str)).to_numpy()
    bconf = np.where(meta.day.to_numpy() == 1, "x", meta.batch.to_numpy())
    SS, DF, SSo, DFo = timevariance.time_point_ss(x.to_numpy(), cells, meta.day.to_numpy(), [1, 2, 3, 4], bconf)
    assert np.all(DF[:, 0] == 6) and np.all(DF[:, 1:] == 5)


def test_subject_col():
    """with subject_col the difference at a time point keeps the variance between the subjects at that time point alone"""
    rng = np.random.default_rng(12)
    G, K, S = 200, 4, 4
    rows = [(g, d, f"{g}{s}") for g in ("C", "A") for s in range(S) for d in range(1, K + 1)]
    meta = pd.DataFrame(rows, columns=["group", "day", "subject"])
    meta.index = [f"s{i}" for i in range(len(meta))]
    subj = rng.standard_normal((G, 2 * S))
    sidx = np.array([("C", "A").index(g) * S + int(s[1:]) for g, s in zip(meta.group, meta.subject)])
    x = pd.DataFrame(subj[:, sidx] + 0.7 * rng.standard_normal((G, len(meta))), columns=meta.index)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = intervention(x, meta, "group", "C", "A", subject_col="subject", **KW)
        rp = intervention(x, meta, "group", "C", "A", subject_col="subject", time_variance="pooled", **KW)
    assert r.attrs["time_variance"] is None and r.attrs["anchored_variance"] is None
    pd.testing.assert_frame_equal(r, rp)
    with pytest.raises(ValueError, match="subject_col"):
        intervention(x, meta, "group", "C", "A", subject_col="subject", time_variance="anchored", **KW)
    # subjects not sampled more than once: the analysis runs without them and the anchored variance applies
    meta1 = meta.copy()
    meta1["subject"] = [f"u{i}" for i in range(len(meta1))]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r1 = intervention(x, meta1, "group", "C", "A", subject_col="subject", **KW)
    assert r1.attrs["time_variance"] == "anchored"


def test_other_variance_models_and_bad_values():
    x, meta = design(G=200, K=4, seed=13)
    for mode in ("weighted", "per_time_point"):
        r = intervention(x, meta, "group", "C", "A", pool_variance=mode, **KW)
        assert r.attrs["time_variance"] is None and r.attrs["anchored_variance"] is None
        pd.testing.assert_frame_equal(r, intervention(x, meta, "group", "C", "A", pool_variance=mode,
                                                      time_variance="pooled", **KW))
        with pytest.raises(ValueError, match="pool_variance='all'"):
            intervention(x, meta, "group", "C", "A", pool_variance=mode, time_variance="anchored", **KW)
    with pytest.raises(ValueError, match="time_variance"):
        intervention(x, meta, "group", "C", "A", time_variance="per_time_point", **KW)


def test_time_varying_null_pre_existing():
    """an exact null with variances that change over time for each feature: the pooled
    variance gives pre-existing calls to features with a large variance at the first time point, the anchored one does
    not exceed the level"""
    hits = {"anchored": 0, "pooled": 0}
    for seed in range(20):
        rng = np.random.default_rng(100 + seed)
        mult = np.exp(rng.uniform(np.log(0.5), np.log(2.0), (500, 5)))
        x, meta = design(G=500, K=5, n=3, mult=mult, seed=200 + seed)
        for tv in hits:
            r = intervention(x, meta, "group", "C", "A", time_variance=tv, **KW)
            hits[tv] += int((r.pre_existing_call == "pre-existing").any())
    assert hits["anchored"] <= 3 and hits["pooled"] >= hits["anchored"]
