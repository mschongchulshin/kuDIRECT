"""pool_variance="per_time_point": the prior degrees of freedom of a time point are limited by those of the variances pooled
over the time points (timevariance.fit, ebayes.fit_prior(df_prior_max=...)).

Without the limit the moment estimate of the prior df, which takes the features as independent, is often far too large
or infinite when features are correlated and a time point has four residual df; the features with a large variance
then give false calls under an exact null. The simulations here are small copies of that setting (synthetic data, one
factor shared by the features). The limit removes the part of the miscalibration that comes from the prior df; with
strongly correlated features "per_time_point" stays above the level (see the docstring of timevariance.fit)."""
import numpy as np
import pytest
from scipy import special

from kudirect import core, timevariance
from kudirect.ebayes import bh, fit_prior, moderated_t

G, K, NREP = 300, 4, 3
DAYS = list(range(1, K + 1))
CELLS = np.array([f"{g}@{d}" for d in DAYS for g in ("C", "A") for _ in range(NREP)])
SAMPLE_DAYS = np.array([d for d in DAYS for _ in range(2 * NREP)])


def _data(rng, rho):
    """Exact null. Feature g has SD s_g (log s_g^2 ~ N(0, 0.36)); the features share one factor with weight
    sqrt(rho) (rho = 0: independent features)."""
    s = np.exp(0.3 * rng.standard_normal(G))
    f = rng.standard_normal(len(CELLS))
    return s[:, None] * (np.sqrt(rho) * f[None, :] + np.sqrt(1 - rho) * rng.standard_normal((G, len(CELLS))))


def _difference_p(x, prior_of_day):
    """P of the difference at each time point from the variance of that time point and the given prior rule"""
    m, n, _, _, col = core._cell_stats(x, CELLS)
    P = []
    for d in DAYS:
        use = SAMPLE_DAYS == d
        _, _, v, df, _ = core._cell_stats(x[:, use], CELLS[use])
        a, b = col[f"A@{d}"], col[f"C@{d}"]
        P.append(moderated_t(m[:, a] - m[:, b], np.sqrt(1 / n[:, a] + 1 / n[:, b]), v, df, *prior_of_day(v, df))[1])
    return np.column_stack(P)


def _package_p(x):
    _, _, cov, dfs, _ = timevariance.fit(x, CELLS, SAMPLE_DAYS, DAYS, "per_time_point")
    m, _, _, _, col = core._cell_stats(x, CELLS)
    P = [timevariance.contrast(m[:, col[f"A@{d}"]] - m[:, col[f"C@{d}"]], cov, dfs, col[f"A@{d}"], col[f"C@{d}"])[0]
         for d in DAYS]
    prior_df = dfs[0, [col[f"A@{d}"] for d in DAYS]] - (2 * NREP - 2)
    return np.column_stack(P), prior_df


def _screened(P):
    return bool((bh(core._simes(P)) < 0.05).any())


def test_fit_prior_limit():
    rng = np.random.default_rng(3)
    s2 = np.exp(0.6 * rng.standard_normal(500)) * rng.chisquare(4, 500) / 4
    s0, d0 = fit_prior(s2, 4)
    assert fit_prior(s2, 4, df_prior_max=None) == (s0, d0)
    assert fit_prior(s2, 4, df_prior_max=d0 + 1) == (s0, d0) == fit_prior(s2, 4, df_prior_max=np.inf)
    s0_lim, d0_lim = fit_prior(s2, 4, df_prior_max=d0 / 2)
    assert d0_lim == d0 / 2
    # the location that belongs to the limited df: the same mean of the corrected log variances
    e = np.log(s2) - special.digamma(2.0) + np.log(2.0)
    assert np.isclose(np.log(s0_lim), e.mean() + special.digamma(d0_lim / 2) - np.log(d0_lim / 2))
    assert np.isclose(np.log(s0), e.mean() + special.digamma(d0 / 2) - np.log(d0 / 2))
    # an infinite estimate (variances with no spread beyond sampling) is limited too
    flat = rng.chisquare(40, 500) / 40 * (1 + 0 * s2)
    flat = np.exp(np.log(flat) * 0.2)                       # less spread than the sampling variance of 40 df
    assert fit_prior(flat, 40)[1] == np.inf and fit_prior(flat, 40, df_prior_max=7.0)[1] == 7.0


def test_the_prior_df_of_a_day_is_at_most_that_of_the_pooled_variances():
    rng = np.random.default_rng(5)
    for rho in (0.0, 0.5):
        for _ in range(20):
            x = _data(rng, rho)
            _, _, s2_all, df_all, _ = core._cell_stats(x, CELLS)
            limit = fit_prior(s2_all, df_all)[1]
            P, prior_df = _package_p(x)
            assert (prior_df <= limit * (1 + 1e-12)).all()
            # the fit is the separate moderation of each day under that limit
            assert np.allclose(P, _difference_p(x, lambda v, df: fit_prior(v, df, df_prior_max=limit)), rtol=1e-12, atol=0)


def test_per_time_point_under_an_exact_null_with_correlated_features():
    """300 data sets, features sharing one factor with weight sqrt(0.7). Without the limit a
    feature is screened in about a third of the data sets and the prior df of a time point is infinite in a fifth of
    the fits or more; with the limit the share of data sets falls below half of that. The limit does not restore the
    level at this correlation (the location of the prior of a time point is still estimated from correlated features):
    the test records the improvement, not calibration."""
    rng = np.random.default_rng(20261123)
    unlimited = limited = 0
    d0_unlimited = []
    for _ in range(300):
        x = _data(rng, 0.7)
        unlimited += _screened(_difference_p(x, fit_prior))
        limited += _screened(_package_p(x)[0])
        d0_unlimited.append(fit_prior(core._cell_stats(x[:, SAMPLE_DAYS == 1], CELLS[SAMPLE_DAYS == 1])[2], 4)[1])
    assert unlimited / 300 > 0.25
    assert limited / 300 < 0.17 and limited < 0.5 * unlimited
    assert np.mean(np.isinf(d0_unlimited)) > 0.20


def test_per_time_point_with_independent_features_stays_at_the_level():
    """Independent features: the estimate of a day is stable, the limit rarely binds by much and the share of data
    sets with a screened feature stays at or below the level."""
    rng = np.random.default_rng(7)
    unlimited = limited = 0
    for _ in range(200):
        x = _data(rng, 0.0)
        unlimited += _screened(_difference_p(x, fit_prior))
        limited += _screened(_package_p(x)[0])
    assert unlimited / 200 < 0.08 and limited / 200 < 0.08
