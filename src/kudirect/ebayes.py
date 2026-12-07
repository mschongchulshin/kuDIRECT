# -*- coding: utf-8 -*-
"""Empirical Bayes moderation of the residual variance, as in limma (Smyth 2004).

The residual variance of each feature is shrunk towards a prior fitted across all features (`fit_prior`), and every
contrast is tested by the moderated t statistic on the residual plus the prior degrees of freedom (`moderated_t`).
With few replicates the variance of a single feature is estimated poorly; the moderation stabilises the standard
errors of every test of the package (Methods of the paper, Notation and common model). `bh` is the
Benjamini-Hochberg procedure.
"""
import numpy as np
from scipy import special, stats

# A residual variance not above this fraction of the median positive variance is treated as zero in the prior fit

ZERO_VAR_REL = 1e-12


def _trigamma_inverse(x):
    """Solve trigamma(y) = x for y. Newton iteration as in limma::trigammaInverse."""
    x = np.asarray(x, dtype=float)
    y = 0.5 + 1.0 / x
    for _ in range(50):
        tri = special.polygamma(1, y)
        dif = tri * (1.0 - tri / x) / special.polygamma(2, y)
        y = y + dif
        if np.max(np.abs(dif / y)) < 1e-8:
            break
    return y


def fit_prior(s2, df, df_prior_max=None):
    """Estimate (s0^2, df_prior) from per-feature residual variances s2 on df d.o.f.

    Smyth's method of moments on log(s2).

    df_prior_max : an upper limit of df_prior (default None, no limit); s0^2 is then the location that belongs to the
    limited df_prior. The moment estimate of df_prior takes the features as independent. With correlated features and
    few residual df it is often far too large or infinite, and every feature is then given almost the same variance
    (pool_variance="per_time_point", see timevariance.fit, which passes the limit).

    Features whose residual variance is zero, or numerically zero (not above ZERO_VAR_REL times the median of the
    positive variances), are left out of the fit. Numerically zero variances (for example 1e-34 for a feature that is
    constant within groups after standardisation) would otherwise dominate the moments of log(s2) and collapse the
    prior.
    """
    s2 = np.asarray(s2, dtype=float)
    pos = np.isfinite(s2) & (s2 > 0)
    floor = ZERO_VAR_REL * float(np.median(s2[pos])) if pos.any() else 0.0
    ok = pos & (s2 > floor) & (np.asarray(df) > 0)
    z = np.log(s2[ok])
    d = np.asarray(df)[ok] if np.ndim(df) else np.full(ok.sum(), df, dtype=float)

    e = z - special.digamma(d / 2.0) + np.log(d / 2.0)
    ebar = e.mean()
    # method-of-moments for the prior d.o.f.
    evar = np.mean((e - ebar) ** 2) * len(e) / max(len(e) - 1, 1) - np.mean(special.polygamma(1, d / 2.0))
    if evar > 0:
        df_prior = 2.0 * _trigamma_inverse(evar)
    else:
        df_prior = np.inf
    if df_prior_max is not None and df_prior > df_prior_max:
        df_prior = float(df_prior_max)
    if np.isfinite(df_prior):
        s0_2 = float(np.exp(ebar + special.digamma(df_prior / 2.0) - np.log(df_prior / 2.0)))
    else:
        s0_2 = float(np.exp(ebar))
    return s0_2, float(df_prior)


def moderated_t(effect, se_unit, s2, df, s0_2=None, df_prior=None):
    """Moderated t for a contrast.

    effect   : estimated contrast value per feature
    se_unit  : sqrt(c' (X'X)^-1 c) -- the design-only part of the standard error
    s2       : per-feature residual variance, df degrees of freedom
    Returns  : (t, p_twosided, df_total, s2_post, se)
    """
    if s0_2 is None or df_prior is None:
        s0_2, df_prior = fit_prior(s2, df)
    df = np.asarray(df, dtype=float)
    if np.isfinite(df_prior):
        s2_post = (df_prior * s0_2 + df * s2) / (df_prior + df)
        df_total = df + df_prior
    else:
        s2_post = np.full_like(np.asarray(s2, dtype=float), s0_2)
        df_total = np.full_like(df, np.inf)
    se = np.sqrt(s2_post) * se_unit
    with np.errstate(divide="ignore", invalid="ignore"):
        t = effect / se
    p = 2.0 * stats.t.sf(np.abs(t), df_total)
    return t, p, df_total, s2_post, se


def bh(p):
    """Benjamini-Hochberg adjusted p-values, NaN-safe."""
    p = np.asarray(p, dtype=float)
    out = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    q = p[ok]
    n = q.size
    if n == 0:
        return out
    order = np.argsort(q)
    ranked = q[order]
    adj = ranked * n / (np.arange(n) + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    adj = np.minimum(adj, 1.0)
    res = np.empty(n)
    res[order] = adj
    out[ok] = res
    return out
