"""Residual variance models for independent cells with time-specific noise.

The anchored variance of the single-time-point tests (`time_variance`; `time_point_ss`, `anchored`,
`anchored_differences`). The divergence screen keeps the residual variance pooled over the time points. The
difference at time point t_k alone (the time points with a difference and the pre-existing difference) is tested
against a variance of t_k:

  s2_gk     the residual variance of feature g at t_k, on d_gk degrees of freedom (the observed values of t_k less one
            per cell, and less the batch coefficients that t_k needs with batch_col);
  a_gk      the anchor: the residual variance of g pooled over the other time points (D_gk degrees of freedom),
            moderated across features by the limma prior of the moderated variance fitted to the anchors of t_k
            (d0_k + D_gk degrees of freedom);
  nu, c     one prior degrees of freedom and one scale for all features and time points: the scaled F fit of limma's
            fitFDist, by the method of moments on log(s2_gk / a_gk), with nu at most the degrees of freedom of the
            anchor;
  s2~_gk    = (nu c a_gk + d_gk s2_gk) / (nu + d_gk), and the moderated t of the difference on nu + d_gk degrees of
            freedom.

When the variance does not change over time the log ratios scatter only by their sampling error, nu becomes large (up to
its limit) and c tends to one, so the test tends to the moderated t on the pooled variance. When the variance changes
over time for some features, nu is small and the variance of t_k carries the weight of its own d_gk degrees of freedom.
"""
import numpy as np
from scipy import special, stats

from .ebayes import ZERO_VAR_REL, _trigamma_inverse, fit_prior, moderated_t

TIME_VARIANCE = ("anchored", "pooled")


def resolve_time_variance(time_variance, pool_variance, subject_col=None):
    """The variance of the single-time-point tests of the divergence test.

    None (default) selects "anchored" with pool_variance="all"; with pool_variance "weighted" or "per_time_point" the
    single-time-point tests keep the variance of that model and None is returned. "pooled" is the variance pooled over
    the time points. An explicit "anchored" with another pool_variance, or with subject_col,
    raises a ValueError: with subject_col the difference at a time point is tested against the variance between the
    subjects at that time point alone, and the same subjects at the other time points do not give an independent
    anchor."""
    if time_variance is not None and time_variance not in TIME_VARIANCE:
        raise ValueError(f"time_variance must be one of {TIME_VARIANCE} or None")
    if pool_variance != "all":
        if time_variance == "anchored":
            raise ValueError("time_variance='anchored' is available with pool_variance='all' only")
        return None
    if time_variance == "anchored" and subject_col is not None:
        raise ValueError("time_variance='anchored' is not available with subject_col: the difference at a time point "
                         "is tested against the variance between the subjects at that time point alone, and the same "
                         "subjects at the other time points do not give an independent anchor")
    return "anchored" if time_variance is None else time_variance


def _resid_ss(X, cells, batch):
    """Residual sum of squares and residual df per feature of the fit of one mean per cell plus one effect per batch
    (rank-deficient designs allowed: a batch that is constant within the cells only reduces the rank). One fit per
    pattern of missing samples, as batch.cell_fit."""
    P = X.shape[0]
    keys = sorted(set(cells))
    ci = np.array([keys.index(c) for c in cells])
    levels = sorted(set(batch))
    bi = np.array([levels.index(b) for b in batch])
    SS, DF = np.zeros(P), np.zeros(P)
    obs = ~np.isnan(X)
    pats, inv = np.unique(obs, axis=0, return_inverse=True)
    inv = np.asarray(inv).ravel()
    for pi, pat in enumerate(pats):
        rows = np.where(inv == pi)[0]
        S = np.where(pat)[0]
        if S.size == 0:
            continue
        D = np.hstack([(ci[S][:, None] == np.arange(len(keys))[None, :]),
                       (bi[S][:, None] == np.arange(len(levels))[None, :])]).astype(float)
        D = D[:, D.any(axis=0)]
        u, sv, _ = np.linalg.svd(D, full_matrices=False)
        r = int(np.sum(sv > sv[0] * max(D.shape) * np.finfo(float).eps))
        Q = u[:, :r]
        Y = X[np.ix_(rows, S)].T
        R = Y - Q @ (Q.T @ Y)
        SS[rows] = np.sum(R * R, axis=0)
        DF[rows] = S.size - r
    return SS, DF


def time_point_ss(X, cells, sample_times, times, batch=None):
    """Residual sums of squares and residual df of each time point alone, SS and DF (features x time points), and of
    the other time points together, SSo and DFo. Without a batch the residuals are the deviations from the cell means
    (the cells of a time point are those of that time point, so SSo = sum of SS over the other time points). With a
    batch each set of samples is fitted with one mean per cell and one effect per batch present in it; the residual df
    are its observed values less the rank of that design."""
    from .core import _cell_stats
    P, K = X.shape[0], len(times)
    SS, DF, SSo, DFo = (np.zeros((P, K)) for _ in range(4))
    for k, t in enumerate(times):
        use = sample_times == t
        if batch is None:
            _, _, v, d, _ = _cell_stats(X[:, use], cells[use])
            SS[:, k], DF[:, k] = np.where(d > 0, v * d, 0.0), d
        else:
            SS[:, k], DF[:, k] = _resid_ss(X[:, use], cells[use], batch[use])
            SSo[:, k], DFo[:, k] = _resid_ss(X[:, ~use], cells[~use], batch[~use])
    if batch is None:
        SSo, DFo = SS.sum(1, keepdims=True) - SS, DF.sum(1, keepdims=True) - DF
    return SS, DF, SSo, DFo


def anchored(SS, DF, SSo, DFo):
    """The anchored variance of each feature and time point (see the module docstring). SS, DF: residual sum of squares
    and df of each time point alone; SSo, DFo: those of the other time points (features x time points).

    Returns a dict: s2 (s2_gk), df_resid (d_gk), anchor (a_gk, moderated), anchor_df (d0_k + D_gk), nu (one value),
    scale (c), nu_max (the limit of nu: the smallest anchor df over the time points), nu_used (nu limited by the
    anchor df of the cell, features x time points), s2_post (s2~_gk), df_total (nu_used + d_gk), n_ratios (the log
    ratios of the fit of nu and c).

    nu and c: e_gk = log(s2_gk / a_gk) - digamma(d_gk / 2) + log(d_gk / 2) over the cells with a positive variance and
    a positive anchor; nu = 2 trigamma^-1(var(e) - mean(trigamma(d_gk / 2))) (infinite when that is not positive),
    limited by nu_max; c = exp(mean(e) + digamma(nu / 2) - log(nu / 2)). A cell without residual df (d_gk = 0) gets the
    scaled anchor on nu_used df; fewer than two log ratios give nu = 0 (the variance of the time point alone)."""
    P, K = SS.shape
    with np.errstate(invalid="ignore", divide="ignore"):
        s2 = np.where(DF > 0, SS / np.where(DF > 0, DF, 1), np.nan)
        oth = np.where(DFo > 0, SSo / np.where(DFo > 0, DFo, 1), np.nan)
    anchor, adf = np.full((P, K), np.nan), np.full((P, K), np.nan)
    for k in range(K):
        if not np.any(np.isfinite(oth[:, k]) & (oth[:, k] > 0)):
            continue
        s0, d0 = fit_prior(oth[:, k], DFo[:, k])
        post = moderated_t(np.zeros(P), np.ones(P), oth[:, k], DFo[:, k], s0, d0)[3]
        has = DFo[:, k] > 0
        anchor[:, k] = np.where(has, post, s0)
        adf[:, k] = DFo[:, k] + d0 if np.isfinite(d0) else np.inf
    pos = np.isfinite(s2) & (s2 > 0)
    floor = ZERO_VAR_REL * float(np.median(s2[pos])) if pos.any() else 0.0
    ok = pos & (s2 > floor) & (DF > 0) & np.isfinite(anchor) & (anchor > 0)
    d = DF[ok]
    e = np.log(s2[ok] / anchor[ok]) - (special.digamma(d / 2) - np.log(d / 2))
    nu_max = float(np.min(np.nanmax(np.where(np.isfinite(anchor), adf, np.nan), axis=0))) if np.isfinite(anchor).any() \
        else 0.0
    if e.size >= 2:
        v = float(e.var(ddof=1)) - float(np.mean(special.polygamma(1, d / 2)))
        nu = min(2.0 * float(_trigamma_inverse(v)) if v > 0 else np.inf, nu_max)
        c = float(np.exp(e.mean() + (special.digamma(nu / 2) - np.log(nu / 2) if np.isfinite(nu) else 0.0))) \
            if nu > 0 else 1.0
    else:
        nu, c = 0.0, 1.0
    nu_used = np.where(np.isfinite(anchor), np.minimum(nu, adf), 0.0)
    ds2 = np.where(DF > 0, DF * np.where(np.isfinite(s2), s2, 0.0), 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        post = np.where(np.isinf(nu_used), c * anchor,
                        (nu_used * c * np.where(np.isfinite(anchor), anchor, 0.0) + ds2) / (nu_used + DF))
    post = np.where((nu_used + DF) > 0, post, np.nan)
    return dict(s2=s2, df_resid=DF, anchor=anchor, anchor_df=adf, nu=float(nu), scale=float(c), nu_max=nu_max,
                nu_used=nu_used, s2_post=post, df_total=nu_used + DF, n_ratios=int(e.size))


def anchored_differences(X, cells, sample_times, times, E, se_unit, batch=None):
    """The single-time-point tests of the differences E (features x time points) against the anchored variance: the
    dict of `anchored` with the arrays se (sqrt(s2_post) * se_unit), t, p (two-sided; the normal limit on infinite df)
    and time_points added. se_unit: the design part of the standard error of each difference
    (sqrt(1/n_intervention + 1/n_control), or c'Uc with a batch)."""
    fit = anchored(*time_point_ss(X, cells, sample_times, times, batch))
    with np.errstate(invalid="ignore", divide="ignore"):
        se = np.sqrt(fit["s2_post"]) * se_unit
        t = E / se
    df = fit["df_total"]
    p = np.where(np.isinf(df), 2 * stats.norm.sf(np.abs(t)),
                 2 * stats.t.sf(np.abs(t), np.where(np.isfinite(df) & (df > 0), df, 1.0)))
    p = np.where(~np.isnan(t) & (df > 0), p, np.nan)
    fit.update(se=se, t=t, p=p, time_points=list(times))
    return fit


def resolve(mode, batch_col=None, subject_col=None):
    """Choose the variance model (default "all") and validate covariate support."""
    if mode is None:
        return "all"
    if mode not in ("all", "weighted", "per_time_point"):
        raise ValueError("pool_variance must be 'all', 'weighted' or 'per_time_point'")
    if mode != "all" and (batch_col is not None or subject_col is not None):
        raise ValueError("batch_col and subject_col are available with pool_variance='all' only")
    return mode


def fit(X, cells, sample_times, times, mode, weights=None):
    """Fit cell means and their diagonal covariance, retaining a scalar SD for margins.

    Weighted pooling assumes a common multiplier of each time point across features. The fits of
    pool_variance="per_time_point" moderate the variance of each time point separately; contrasts use the smallest
    component degrees of freedom, a conservative alternative to Satterthwaite's approximation.
    The margins of "per_time_point" use the RMS posterior residual SD over the time points; weighted
    margins use the posterior SD of the weighted residuals.

    Prior of "per_time_point". The prior of a time point is fitted to the variances of that time point, and its
    degrees of freedom are limited by the prior degrees of freedom of the variances pooled over the time points (the
    prior of pool_variance="all"). The moment estimate of the prior df takes the features
    as independent. A time point has few residual df (four with three replicates per group), and with correlated
    features the estimate of a time point is often several times too large or infinite. Every feature of the time
    point then receives almost the same variance, and the features with a large variance give false calls under an
    exact null. The pooled variances carry the residual df of all time points and their estimate is stable under the
    same correlation. The limit is one-sided: an estimate of a time point below the pooled one is kept (variances that
    differ between time points make the variances of one time point more heterogeneous across features than their
    average, not less). The limit removes that part only. The location of the prior of a time point is still estimated
    from the features of that time point, so with strongly correlated features and few replicates "per_time_point"
    stays above its level, where "all" holds it (tests/test_per_time_point_prior.py).
    """
    from .core import _cell_stats
    from .second_order import _time_point_weights_reml

    M, N, s2_all, df_all, col = _cell_stats(X, cells)
    P = len(X)
    limit = fit_prior(s2_all, df_all)[1] if mode == "per_time_point" else None
    SS, DF, posts, dfs = [], [], [], []
    for t in times:
        use = sample_times == t
        _, _, v, d, _ = _cell_stats(X[:, use], cells[use])
        SS.append(np.where(d > 0, v * d, 0.0))
        DF.append(d)
        if mode == "per_time_point":
            _, _, dt, post, _ = moderated_t(np.zeros(P), np.ones(P), v, d, *fit_prior(v, d, df_prior_max=limit))
            posts.append(post)
            dfs.append(dt)
    SS, DF = np.column_stack(SS), np.column_stack(DF)
    if mode == "weighted":
        if weights is None:
            weights, _ = _time_point_weights_reml(SS, DF, np.array([(sample_times == d).sum() for d in times]))
        df = DF.sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            v = (SS @ weights) / df
        prior = fit_prior(v, df)
        _, _, dt, scale, _ = moderated_t(np.zeros(P), np.ones(P), v, df, *prior)
        post = scale[:, None] / weights[None, :]
        dfs = np.broadcast_to(dt[:, None], post.shape)
        var = (v, df, prior)
    else:
        post = np.column_stack(posts)
        dfs = np.column_stack(dfs)
        scale = np.mean(post, axis=1)
        # Shared consumers receive the already moderated scale; contrast df live in cell_df.
        var = (scale, np.ones(P), (1.0, 0.0))
    cov = np.zeros((P, len(col), len(col)))
    cell_df = np.empty_like(M)
    for key, j in col.items():
        k = next(k for k, d in enumerate(times) if key.endswith("@" + str(d)))
        # An unobserved mean has no draw component. Its estimate and df mark
        # dependent contrasts as missing without contaminating other time points.
        cov[:, j, j] = np.divide(post[:, k], N[:, j], out=np.zeros(P), where=N[:, j] > 0)
        cell_df[:, j] = np.where(N[:, j] > 0, dfs[:, k], np.nan)
    return var, scale, cov, cell_df, weights


def contrast(effect, covariance, dfs, ja, jb):
    """Test a contrast of two independent cell means."""
    se = np.sqrt(covariance[:, ja, ja] + covariance[:, jb, jb])
    df = np.minimum(dfs[:, ja], dfs[:, jb])
    se = np.where(np.isfinite(effect) & ~np.isnan(df), se, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        p = 2 * stats.t.sf(np.abs(effect / se), df)
    return p, se, df
