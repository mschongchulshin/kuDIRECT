"""Profile test: did the second intervention change the SHAPE of the difference, or only its size?

H0, per feature: the difference at the second intervention is a scaled copy of the difference at the second control,
difference_2(t) = c * difference_1(t) for one c (any value, zero included), at every time point.
Under H0 the 2 x T matrix of standardised differences has rank one in expectation; the statistic is its
smallest squared singular value, lambda_min of Z Z^T.

Sources of the test and the adaptations made here:
  - The statistic is the proportionality test of genetic colocalisation (Plagnol et al. 2009;
    coloc, Wallace 2013). Katiyar & Zhao (arXiv 2103.05574) prove that the chi2(T-1) reference is
    valid in finite samples: lambda_min is stochastically dominated by chi2(T-1). It is also very
    conservative when the difference is weak, because the nuisance c is then poorly identified.
  - The same statistic is the subvector Anderson-Rubin test with one nuisance parameter.
    Guggenberger, Kleibergen & Mavroeidis (2019, Quant Econ) give a conditional reference given
    the largest eigenvalue, f(x | k1) ∝ f_chi2(T-1)(x) * sqrt(k1 - x) on [0, k1], which restores
    the size when identification is weak (read via Hoekstra & Windmeijer 2026, arXiv 2601.17843).
  - Adaptations: (i) the variance is estimated (limma's posterior variance on d df), so the conditional
    p-value is averaged over V ~ chi2_d / d; (ii) the GKM density is an approximation and the
    resulting p-value is too small at moderate signal, so p is multiplied by
    an inflation factor calibrated by simulation for the actual (T, d) -- see `_inflation`;
    (iii) the test is run on the differences of a design that crosses time, the two groups and the two levels of a
    second intervention.
"""
from functools import lru_cache

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy import special, stats

from .ebayes import bh

_GL_X, _GL_W = leggauss(48)
_GL_S, _GL_W = (_GL_X + 1.0) / 2.0, _GL_W / 2.0
_N_V = 16                                   # quadrature nodes over the variance ratio V


def _chi2_pdf(u, q):
    u = np.maximum(u, 1e-300)
    return np.exp((q / 2.0 - 1.0) * np.log(u) - u / 2.0 - (q / 2.0) * np.log(2.0)
                  - special.gammaln(q / 2.0))


def _p_gkm(x, k1, q):
    """P(lambda_min >= x | lambda_max = k1) under the GKM conditional density, chi2(q) kernel."""
    x = np.asarray(x, float); k1 = np.maximum(np.asarray(k1, float), x)
    ud = k1[..., None] * _GL_S
    den = (_GL_W * _chi2_pdf(ud, q) * np.sqrt(np.clip(k1[..., None] - ud, 0, None))).sum(-1) * k1
    wid = k1 - x
    un = x[..., None] + wid[..., None] * _GL_S
    num = (_GL_W * _chi2_pdf(un, q) * np.sqrt(np.clip(k1[..., None] - un, 0, None))).sum(-1) * wid
    with np.errstate(invalid="ignore", divide="ignore"):
        p = num / den
    # where the kernel underflows, fall back to the unconditional chi2(q) tail, which bounds it
    p = np.where(np.isfinite(p) & (den > 0), p, stats.chi2.sf(x, q))
    return np.clip(p, 0.0, 1.0)


def _p_conditional(xh, kh, q, d):
    """Conditional p-value with an estimated variance: average over V ~ chi2_d / d.

    xh, kh: smallest and largest eigenvalue of Z Z^T, Z standardised by the ESTIMATED sd.
    d: total degrees of freedom of that estimate, per feature (inf = known variance)."""
    xh = np.asarray(xh, float); kh = np.asarray(kh, float); d = np.asarray(d, float)
    out = np.full(xh.shape, np.nan)
    fin = np.isfinite(d)
    if (~fin).any():
        out[~fin] = _p_gkm(xh[~fin], kh[~fin], q)
    if fin.any():
        pr = (np.arange(_N_V) + 0.5) / _N_V
        v = stats.chi2.ppf(pr[None, :], d[fin][:, None]) / d[fin][:, None]      # features x nodes
        out[fin] = _p_gkm(xh[fin][:, None] * v, kh[fin][:, None] * v, q).mean(axis=1)
    return out


@lru_cache(maxsize=64)
def _inflation(T, d_round, seed=20261009, n=40000):
    """Factor by which the conditional p-value is multiplied so that its rejection rate stays at or
    below nominal at alpha in {0.05, 0.01, 0.002}, over signal strengths where the GKM
    approximation is worst (moderate identification). Simulated once per (T, df), deterministic."""
    q = T - 1
    d = np.inf if d_round <= 0 else float(d_round)
    rng = np.random.default_rng(seed)
    a = np.array([1.0, 0.6]); a /= np.linalg.norm(a)
    b = np.sin(np.linspace(0.3, 2.8, T)); b /= np.linalg.norm(b)
    worst = 1.0
    for s in (3.0, 4.0, 5.0, 6.0, 8.0):
        G = s * np.outer(a, b) + rng.standard_normal((n, 2, T))
        ev = np.linalg.eigvalsh(G @ G.transpose(0, 2, 1))
        if np.isfinite(d):
            ev = ev / (rng.chisquare(d, n) / d)[:, None]
        p = np.ones(n)
        pf = stats.chi2.sf(ev[:, 0], q) if not np.isfinite(d) else stats.f.sf(ev[:, 0] / q, q, d)
        m = pf < 0.5
        p[m] = _p_conditional(ev[m, 0], ev[m, 1], q, np.full(m.sum(), d))
        for al in (0.05, 0.01, 0.002):
            worst = max(worst, float(np.mean(p < al)) / al)
    return worst


def profile_test(difference, difference_seu, s2_post, day_w, df_total, fdr=0.05, inflate=True):
    """Per-feature test of H0: difference_2(t) = c * difference_1(t) for one c, all t.

    difference      : 2 x F x T differences (the second control, the second intervention)
    difference_seu  : 2 x F x T unit standard errors, sqrt(1/n_intervention + 1/n_control) per level and time point
    s2_post  : F x T posterior residual variance used for that time point
    day_w    : length-T weights of the time points (1 unless pool_variance="weighted")
    df_total : F x T total degrees of freedom of the posterior variance
    BH includes every feature; missing P contributes P=1, with reported q NaN.
    Returns a dict of arrays: stat (lambda_min), lam_max, scale_ratio (standardised c), p, q,
    changed (q < fdr), and the inflation factor used.
    """
    difference = np.asarray(difference, float)
    T = difference.shape[2]
    if T < 3:
        raise ValueError("the profile test needs at least 3 time points")
    sd = difference_seu * np.sqrt(np.asarray(s2_post, float)[None] / np.asarray(day_w, float)[None, None])
    with np.errstate(invalid="ignore", divide="ignore"):
        Z = difference / sd
    ok = np.isfinite(Z).all(axis=(0, 2))
    a = np.nansum(Z[0] ** 2, 1); b = np.nansum(Z[1] ** 2, 1); c = np.nansum(Z[0] * Z[1], 1)
    disc = np.sqrt((a - b) ** 2 + 4.0 * c * c)
    lmin = 0.5 * (a + b - disc); lmax = 0.5 * (a + b + disc)
    # leading eigenvector (v_1, v_2) of [[a, c], [c, b]]: Z_2 ≈ (v_2 / v_1) Z_1 (1 the second control, 2 the second
    # intervention)
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = np.where(np.abs(c) > 0, (lmax - a) / c, np.where(b > a, np.inf, 0.0))
    d = np.nanmin(np.asarray(df_total, float), axis=1)
    p = np.full(lmin.shape, np.nan)
    p[ok] = _p_conditional(np.maximum(lmin[ok], 0.0), lmax[ok], T - 1, d[ok])
    k = 1.0
    if inflate and ok.any():
        dm = np.nanmedian(d[ok])
        k = _inflation(T, int(round(dm)) if np.isfinite(dm) else 0)
        p = np.minimum(1.0, p * k)
    q = bh(np.where(np.isfinite(p), p, 1.0))
    q = np.where(np.isfinite(p), q, np.nan)
    lmin[~ok] = np.nan; lmax[~ok] = np.nan; ratio = np.where(ok, ratio, np.nan)
    return dict(stat=lmin, lam_max=lmax, scale_ratio=ratio, p=p, q=q,
                changed=np.where(np.isfinite(q), q < fdr, False), inflation=k)


def size_test(difference, difference_seu, s2_post, day_w, df_total, fdr=0.05, cov=None, cross=None):
    """Per-feature test of H0: the difference has the same overall size at both levels of the second intervention,
    whatever its shape. Size is the root mean square of the difference over the time points,
    R_g = sqrt(mean_t mu_g(t)^2), estimated without the noise term: sum_t (difference_g(t)^2 - var_g(t)).

    Test: Wald test of log(R_2^2 / R_1^2) = 0 (R_1 at the second control, R_2 at the second intervention), with the
    delta-method variance of each sum,
    Var(sum_t difference^2) = sum_t (4 mu^2 var + 2 var^2), estimated without bias and floored at the
    pure-noise value, the two levels being independent
    samples; the reference is t on the smallest total df of the posterior variance. A sum whose
    noise-corrected value is not positive has no measurable size; such features get p = 1.

    Unlike scale_ratio of the profile test, which is defined only when the shapes agree, this size
    is defined for any shape, so size and shape are two separate questions.
    BH includes every feature; missing P contributes P=1, with reported q NaN.
    Returns a dict: size_ratio (R_2 / R_1), stat (t), p, q, changed (q < fdr).

    cov (subject_col): 2 x F x T x T covariance Sigma of the differences of each level over the time points (the time
    points share the subjects). The noise term is then trace(Sigma) and the variance of the sum of squares
    4 mu' Sigma mu + 2 trace(Sigma^2), estimated without bias by 4 g' Sigma g - 2 trace(Sigma^2) and floored at
    2 trace(Sigma^2). With a diagonal Sigma this is the test above.
    cross: F x T x T covariance Sigma_12 of the differences of the second control (rows) with the differences of the
    second intervention (columns), for designs in which subjects are sampled at both levels. The two sums of squares
    then covary by 4 mu_1' Sigma_12 mu_2 + 2 trace(Sigma_12 Sigma_21), estimated without bias by
    4 g_1' Sigma_12 g_2 - 2 trace(Sigma_12 Sigma_21), and the variance of the log ratio loses twice this covariance over
    the product of the two sizes; it is floored at its value without any difference.
    """
    difference = np.asarray(difference, float)
    var = (np.asarray(difference_seu, float) ** 2 * np.asarray(s2_post, float)[None]
           / np.asarray(day_w, float)[None, None])
    with np.errstate(invalid="ignore"):
        ok = np.isfinite(difference).all(axis=(0, 2)) & np.isfinite(var).all(axis=(0, 2))
        raw = np.nansum(difference ** 2, axis=2)                    # 2 x F
        noise = np.nansum(var, axis=2)
        n2 = raw - noise                                     # unbiased for sum_t mu^2
        # unbiased for sum_t (4 mu^2 var + 2 var^2): 4 (difference^2 - var) var + 2 var^2, summed before any clipping
        v = np.nansum(4.0 * difference ** 2 * var - 2.0 * var ** 2, axis=2)
        v = np.maximum(v, np.nansum(2.0 * var ** 2, axis=2))   # never below the pure-noise variance
        if cov is not None:
            Sg = np.asarray(cov, float)
            ok = ok & np.isfinite(Sg).all(axis=(0, 2, 3))
            Sg = np.where(np.isfinite(Sg), Sg, 0.0)
            g0 = np.where(np.isfinite(difference), difference, 0.0)
            tr2 = np.einsum("gfij,gfji->gf", Sg, Sg)
            n2 = raw - np.einsum("gfii->gf", Sg)
            v = np.maximum(4.0 * np.einsum("gfi,gfij,gfj->gf", g0, Sg, g0) - 2.0 * tr2, 2.0 * tr2)
        pos = ok & (n2 > 0).all(axis=0)
        stat = np.full(difference.shape[1], np.nan)
        lr = np.log(n2[1, pos]) - np.log(n2[0, pos])
        var_lr = v[1, pos] / n2[1, pos] ** 2 + v[0, pos] / n2[0, pos] ** 2
        if cross is not None and cov is not None:
            S12 = np.asarray(cross, float)
            ok12 = np.isfinite(S12).all(axis=(1, 2))
            S12 = np.where(np.isfinite(S12), S12, 0.0)
            t12 = np.einsum("fij,fij->f", S12, S12)                              # trace(Sigma_12 Sigma_21)
            c12 = 4.0 * np.einsum("fi,fij,fj->f", g0[0], S12, g0[1]) - 2.0 * t12
            floor = (2.0 * tr2[1, pos] / n2[1, pos] ** 2 + 2.0 * tr2[0, pos] / n2[0, pos] ** 2
                     - 4.0 * t12[pos] / (n2[1, pos] * n2[0, pos]))
            var_lr = np.where(ok12[pos], np.maximum(var_lr - 2.0 * c12[pos] / (n2[1, pos] * n2[0, pos]),
                                                    np.maximum(floor, 0.0)), var_lr)
            var_lr = np.maximum(var_lr, 1e-300)
        se = np.sqrt(var_lr)
        stat[pos] = lr / se
    d = np.nanmin(np.asarray(df_total, float), axis=1)
    p = np.ones(difference.shape[1])
    p[pos] = 2.0 * stats.t.sf(np.abs(stat[pos]), np.where(np.isfinite(d[pos]), d[pos], 1e6))
    p[~ok] = np.nan
    q = bh(np.where(np.isfinite(p), p, 1.0))
    q = np.where(np.isfinite(p), q, np.nan)
    ratio = np.full(difference.shape[1], np.nan)
    ratio[pos] = np.sqrt(n2[1, pos] / n2[0, pos])
    se_lr = np.full(difference.shape[1], np.nan)
    se_lr[pos] = se
    return dict(size_ratio=ratio, stat=stat, p=p, q=q, changed=np.where(np.isfinite(q), q < fdr, False),
                se_log=se_lr, df=d, positive=pos)
