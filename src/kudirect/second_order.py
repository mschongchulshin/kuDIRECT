# -*- coding: utf-8 -*-
"""Test whether a second intervention changes the difference between two groups.

The interaction is the changed difference: the difference, between the second intervention and the second control,
of the difference between the intervention and the control, (intervention - control at the second intervention) -
(intervention - control at the second control). An additive shift shared by the two groups within a level of the
second intervention cancels.
Fits default to pool_variance="all", which assumes a common residual variance over time.
pool_variance="weighted" is an option: one REML multiplier per time point shared across features,
weighted residual variance pooled over cells, and one empirical Bayes prior;
the contrasts of a time point use its weight. pool_variance="per_time_point" moderates each time point
separately. Batch and subject fits use pool_variance="all".
The optional descriptive null floor must use the same variance model as the
fitted analysis; it does not replace the error-controlled call columns.
"""

import numpy as np
from scipy import stats
import pandas as pd

from . import callcols as _callcols
from .ebayes import fit_prior, moderated_t
from . import batch as _batch
from . import subject as _subject
from .core import (FDR, TIMING_CI, CHANGE_POINT_PENALTY, _peak_of, _first_time_points, _stagewise, _change_point,
                   feature_keys, feature_rngs, _stack_draws, _check_fdr, _check_columns, _check_samples, _check_time,
                   _check_distinct, _check_n_boot, _nanmean_rows)
from .profile import profile_test, size_test
from .peaktime import peak_time_test, aligned_size_p, aligned_size_q

POOL_VARIANCE = ("all", "per_time_point", "weighted")
NULLS = ("additive", "label_swap")
WEIGHTS_PRIOR_N = 10.0      # limma::arrayWeights defaults
WEIGHTS_MAXITER = 50
WEIGHTS_TOL = 1e-5


def _cells(V, md, t, group_col, second_col, groups, second_levels, override=None):
    sel = md["__t"] == t
    out = {}
    for level in second_levels:
        for group in groups:
            idx = (override or {}).get((t, level, group))
            if idx is None:
                idx = md.index[sel & (md[second_col] == level) & (md[group_col] == group)]
            if len(idx) < 2:
                return None
            out[(level, group)] = V[idx].to_numpy(float)
    return out


def _time_point_design(n_arr):
    """limma's variance design for `var.group = time point`: contr.sum over the K time points, each column
    centred over ARRAYS (n_arr[k] arrays at time point k), so the weights' geometric mean over arrays
    is 1. Returns K x (K-1); log w = -Z @ gamma."""
    n = np.asarray(n_arr, dtype=float)
    K = len(n)
    Z = np.vstack([np.eye(K - 1), -np.ones((1, K - 1))])
    return Z - (n @ Z) / n.sum()


def _time_point_weights_reml(SS, DF, n_arr, prior_n=WEIGHTS_PRIOR_N, maxiter=WEIGHTS_MAXITER,
                      tol=WEIGHTS_TOL):
    """One residual-variance weight per time point, shared by all features.

    This is limma's `.arrayWeightsREML` (arrayWeights(..., var.group = time point, method = "reml")),
    written for a cell-means design whose weights are constant within a cell. There the hat
    values are 1/n_cell whatever the weights, so the residuals, the leverages and the Fisher
    information do not change between iterations and everything reduces to the residual sums of
    squares of each time point:
        SS[g, k]  within-cell residual sum of squares of feature g at time point k (unweighted)
        DF[g, k]  its residual df, sum over the cells of the time point of (n_obs - 1)+
        n_arr[k]  arrays at time point k (the prior term, as limma, counts arrays, not observations)
    Fisher scoring on gamma (log w = -Z gamma) with limma's prior.n pull towards equal weights,
    its convergence criterion, tolerance and iteration limit. limma's REML drops every feature
    with a missing value; here a feature enters with its own df, which is what limma's
    gene-by-gene estimator does, so on complete data the two REML estimators are the same
    computation and with missing values this one keeps the rows limma would drop. Features with
    fewer than 2 residual df or a residual variance below 1e-15 are skipped, as in limma.

    Returns (w, record): w has one entry per time point; record has the method, prior_n, the number of
    features used, the iterations and the stopping reason.
    """
    SS = np.asarray(SS, dtype=float)
    DF = np.asarray(DF, dtype=float)
    n_arr = np.asarray(n_arr, dtype=float)
    K = SS.shape[1]
    w = np.ones(K)
    rec = dict(method="reml", prior_n=float(prior_n), n_features=0, iterations=0,
               status="not run")
    if K < 2:
        rec["status"] = "fewer than two time points; weights left at 1"
        return w, rec
    dfg = DF.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        s2u = SS.sum(axis=1) / dfg
    ok = (dfg >= 2) & np.isfinite(s2u) & (s2u >= 1e-15)
    G = int(ok.sum())
    rec["n_features"] = G
    if G < 2:
        rec["status"] = "fewer than two usable features; weights left at 1"
        return w, rec
    S, D = SS[ok], DF[ok]
    a = D.sum(axis=1)
    dsum = D.sum(axis=0)
    Z = _time_point_design(n_arr)
    B = D @ Z
    info2 = ((Z.T * dsum) @ Z - (B / a[:, None]).T @ B
             + prior_n * (Z.T * n_arr) @ Z)
    gam = np.zeros(K - 1)
    last = np.inf
    status = "iteration limit reached"
    for it in range(1, maxiter + 1):
        s2 = (S @ w) / a
        z = w * (S / s2[:, None]).sum(axis=0) - dsum + prior_n * n_arr * (w - 1.0)
        dl = Z.T @ z
        step = np.linalg.solve(info2, dl)
        conv = float(dl @ step) / (K - 1) / (G + prior_n)
        rec["iterations"] = it
        if not np.isfinite(conv) or conv >= last:
            status = "stopped: convergence tolerance not achievable"
            break
        last = conv
        gam = gam + step
        w = np.exp(-(Z @ gam))
        if conv < tol:
            status = "converged"
            break
    rec["status"] = status
    return w, rec


def _given_weights(time_point_weights, times):
    """User-supplied weights of the time points (time_point_weights), aligned to `times`: a mapping keyed by time
    point, or a sequence in the order of the usable time points. Must be finite and positive."""
    if hasattr(time_point_weights, "keys"):
        missing = [t for t in times if t not in time_point_weights]
        if missing:
            raise ValueError(f"time_point_weights has no weight for time point(s) {missing}")
        w = np.array([float(time_point_weights[t]) for t in times])
    else:
        w = np.asarray(time_point_weights, dtype=float).ravel()
        if len(w) != len(times):
            raise ValueError(f"time_point_weights has {len(w)} values for {len(times)} usable time points")
    if not np.all(np.isfinite(w) & (w > 0)):
        raise ValueError("time_point_weights must be finite and positive")
    return w


def _interaction_batch(V, md, times, group_col, second_col, groups, second_levels, batch, details=False):
    """The interaction at each time point with a batch term (pool_variance="all"): limma's ~ 0 + cell + batch over
    the level x group x time point cells of `times`. The effect at a time point is the double difference of the cell
    coefficients, its unit variance the quadratic form of the fitted covariance of the cells, so the batch shared
    between cells and time points is accounted for. One residual variance and df (n - rank) go into one prior. The
    info also holds the covariance over the time points of the interaction (`eff_cov`), of the differences of each
    level of the second intervention (`difference_cov`, 2 x features x time points x time points) and between the
    differences of the two levels (`difference_cross`), which the size test, the peak-time draws and the change point
    draws use: the cell means share the estimated batch coefficients, so they covary over the time points and the
    levels unless the batches are balanced over the cells. `batch` is a Series of batch labels indexed like md.
    Returns (E, P) or (E, P, info) as `_interaction`."""
    second_intervention, second_control = second_levels[1], second_levels[0]
    intervention, control = groups[1], groups[0]
    ids, cells = [], []
    for t in times:
        for level in second_levels:
            for group in groups:
                ix = md.index[(md["__t"] == t) & (md[second_col] == level) & (md[group_col] == group)]
                if len(ix) < 2:
                    return (None, None, None) if details else (None, None)
                ids += list(ix)
                cells += [f"{t}|{level}|{group}"] * len(ix)
    bl = _batch.batch_labels(batch.to_frame("b"), "b", ids)
    X = V[ids].to_numpy(float)
    cells = np.array(cells)
    M, N, s2, df, col, U = _batch.cell_fit(X, cells, bl, "batch_col")
    prior = fit_prior(s2, df)
    E, P, SE, DFT, S2P, DIFFERENCE, GSEU = [], [], [], [], [], [], []
    for t in times:
        c = {(level, group): col[f"{t}|{level}|{group}"] for level in second_levels for group in groups}
        eff = ((M[:, c[(second_intervention, intervention)]] - M[:, c[(second_intervention, control)]])
               - (M[:, c[(second_control, intervention)]] - M[:, c[(second_control, control)]]))
        js = [c[(second_intervention, intervention)], c[(second_intervention, control)],
              c[(second_control, intervention)], c[(second_control, control)]]
        wv = np.array([1.0, -1.0, -1.0, 1.0])
        seu = np.sqrt(np.einsum("a,pab,b->p", wv, U[:, js][:, :, js], wv))
        _, pv, dft, s2p, se = moderated_t(eff, seu, s2, df, *prior)
        E.append(eff); P.append(pv); SE.append(se); DFT.append(dft); S2P.append(s2p)
        DIFFERENCE.append(np.stack([M[:, c[(level, intervention)]] - M[:, c[(level, control)]]
                                    for level in (second_control, second_intervention)]))
        GSEU.append(np.stack([np.sqrt(_batch.unit_var(U, c[(level, intervention)], c[(level, control)]))
                              for level in (second_control, second_intervention)]))
    E, P = np.column_stack(E), np.column_stack(P)
    if details:
        # the covariance of the interactions and of the differences over the time points and the two levels, from the
        # fitted covariance of the cell means (the posterior variance times the unit covariance), as with subject_col
        T, J = len(times), len(col)
        CI = np.zeros((T, J)); CG = np.zeros((2, T, J))
        for k, t in enumerate(times):
            c = {(level, group): col[f"{t}|{level}|{group}"] for level in second_levels for group in groups}
            CI[k, [c[(second_intervention, intervention)], c[(second_intervention, control)],
                   c[(second_control, intervention)], c[(second_control, control)]]] = [1.0, -1.0, -1.0, 1.0]
            for g, level in enumerate((second_control, second_intervention)):
                CG[g, k, [c[(level, intervention)], c[(level, control)]]] = [1.0, -1.0]
        s2p = np.broadcast_to(S2P[0], (V.shape[0],))             # one posterior variance per feature
        VI = np.einsum("ka,pab,lb->pkl", CI, U, CI, optimize=True)
        VG = np.stack([np.einsum("ka,pab,lb->pkl", CG[g], U, CG[g], optimize=True) for g in (0, 1)])
        VG12 = np.einsum("ka,pab,lb->pkl", CG[0], U, CG[1], optimize=True)
        cross = VG12 * s2p[:, None, None]
        scale = np.nanmax(np.abs(VG * s2p[None, :, None, None])) if np.isfinite(VG).any() else 0.0
        if not (np.nanmax(np.abs(np.where(np.isfinite(cross), cross, 0.0))) > 1e-12 * max(scale, 1e-300)):
            cross = None                                 # batches balanced over the cells: the levels are independent
        info = dict(s2=s2, df_resid=df, prior=prior, se=np.column_stack(SE), df_total=np.column_stack(DFT),
                    pool_variance="all", difference=np.stack(DIFFERENCE, axis=-1), difference_seu=np.stack(GSEU, axis=-1),
                    s2_post=np.column_stack([np.broadcast_to(x, (V.shape[0],)) for x in S2P]),
                    day_w=np.ones(len(times)),
                    difference_cov=VG * s2p[None, :, None, None], difference_cross=cross,
                    eff_cov=VI * s2p[:, None, None], cov_from="batch")
        return E, P, info
    return E, P


def _interaction_subject(V, md, times, group_col, second_col, groups, second_levels, subject, model="strata",
                         details=False):
    """The interaction at each time point with a subject term (pool_variance="all"): the mixed model of
    kudirect.subject over the level x group x time point cells of `times`. The effect at a time point is the double
    difference of the fitted cell means; its standard error and degrees of freedom (subject.contrast_df) come from the
    fitted covariance of the cells. The info also holds the covariance over the time points of the interaction
    (`eff_cov`) and of the differences of each level of the second intervention (`difference_cov`, 2 x features x
    time points x time points), which the size test, the peak-time draws and the change point draws use. `subject` is
    a Series of subject labels indexed like md. Returns (E, P) or (E, P, info) as `_interaction`; (None, None[, None])
    if a cell has fewer than two samples; the string "independent" in place of the info if the subject variance cannot
    be separated (the caller then runs without the subject)."""
    second_intervention, second_control = second_levels[1], second_levels[0]
    intervention, control = groups[1], groups[0]
    ids, cells = [], []
    for t in times:
        for level in second_levels:
            for group in groups:
                ix = md.index[(md["__t"] == t) & (md[second_col] == level) & (md[group_col] == group)]
                if len(ix) < 2:
                    return (None, None, None) if details else (None, None)
                ids += list(ix)
                cells += [f"{t}|{level}|{group}"] * len(ix)
    sl = _subject.subject_labels(subject.to_frame("s"), "s", ids)
    cells = np.array(cells)
    if not _subject.usable(cells, sl):
        return (None, None, "independent") if details else (None, None)
    X = V[ids].to_numpy(float)
    sf = _subject.fit(X, cells, sl, model)
    M, s2, U, Ub, col = sf.M, sf.s2, sf.U, sf.Ub, sf.col
    Pn, T = X.shape[0], len(times)
    J = len(col)
    # contrasts: the interaction at each time point, the difference at each level and time point
    CI = np.zeros((T, J)); CG = np.zeros((2, T, J))
    for k, t in enumerate(times):
        c = {(level, group): col[f"{t}|{level}|{group}"] for level in second_levels for group in groups}
        CI[k, [c[(second_intervention, intervention)], c[(second_intervention, control)],
               c[(second_control, intervention)], c[(second_control, control)]]] = [1.0, -1.0, -1.0, 1.0]
        for g, level in enumerate((second_control, second_intervention)):
            CG[g, k, [c[(level, intervention)], c[(level, control)]]] = [1.0, -1.0]
    E = M @ CI.T
    VI = np.einsum("ka,pab,lb->pkl", CI, U, CI, optimize=True)                # unit covariance over the time points
    VIb = np.einsum("ka,pab,lb->pkl", CI, Ub, CI, optimize=True)
    uv, uvb = np.einsum("pkk->pk", VI), np.einsum("pkk->pk", VIb)
    DIFFERENCE = np.stack([M @ CG[g].T for g in (0, 1)])                                     # 2 x P x T
    VG = np.stack([np.einsum("ka,pab,lb->pkl", CG[g], U, CG[g], optimize=True) for g in (0, 1)])
    VGb = np.stack([np.einsum("ka,pab,lb->pkl", CG[g], Ub, CG[g], optimize=True) for g in (0, 1)])
    guv, guvb = np.einsum("gpkk->gpk", VG), np.einsum("gpkk->gpk", VGb)
    # covariance of the differences at the second control with those at the second intervention (zero unless
    # subjects are sampled at both levels)
    VG12 = np.einsum("ka,pab,lb->pkl", CG[0], U, CG[1], optimize=True)
    SE, DFT, P = sf.contrast_stats(E, uv, uvb)
    dfg = np.stack([sf.sat_df(guv[g], guvb[g]) for g in (0, 1)])
    # the tests of the differences read the smallest df of a time point
    dft_min = np.fmin(DFT, np.fmin(dfg[0], dfg[1]))
    s2p = s2
    if model == "robust":       # the interaction at a time point against the variance between its subjects
        for k, t in enumerate(times):
            sel = np.array([c.split("|")[0] == str(t) for c in cells])
            Xt = X[:, sel]
            ct = cells[sel]
            if _subject.usable(ct, sl[sel]):       # subjects in several cells of this time point: its own strata fit
                ft = _subject.fit(Xt, ct, sl[sel], "strata")
                cv = np.zeros(len(ft.col))
                for (lev, grp), w_ in (((second_intervention, intervention), 1.0),
                                       ((second_intervention, control), -1.0),
                                       ((second_control, intervention), -1.0),
                                       ((second_control, control), 1.0)):
                    cv[ft.col[f"{t}|{lev}|{grp}"]] = w_
                SE[:, k], DFT[:, k], P[:, k] = ft.contrast_stats(
                    ft.M @ cv, np.einsum("a,pab,b->p", cv, ft.U, cv), np.einsum("a,pab,b->p", cv, ft.Ub, cv))
                continue
            ss = np.zeros(Pn); dd = np.zeros(Pn); un = np.zeros(Pn); raw = np.zeros(Pn)
            sign = {f"{t}|{second_intervention}|{intervention}": 1.0, f"{t}|{second_intervention}|{control}": -1.0,
                    f"{t}|{second_control}|{intervention}": -1.0, f"{t}|{second_control}|{control}": 1.0}
            for c in np.unique(ct):
                v = Xt[:, ct == c]
                nn = np.sum(~np.isnan(v), axis=1)
                with np.errstate(all="ignore"):
                    mc = _nanmean_rows(v, keepdims=True)       # a cell with no value is NaN
                    r = v - mc
                raw += sign[c] * mc[:, 0]      # the interaction of the plain means of this time point (the statistic)
                ss += np.nansum(r * r, axis=1); dd += np.maximum(nn - 1, 0)
                with np.errstate(divide="ignore"):
                    un += 1.0 / nn
            with np.errstate(invalid="ignore", divide="ignore"):
                s2t = np.where(dd > 0, ss / dd, np.nan)
            _, P[:, k], DFT[:, k], _, SE[:, k] = moderated_t(raw, np.sqrt(un), s2t, dd, *_subject._safe_prior(s2t, dd))
    if details:
        cross = VG12 * s2p[:, None, None]
        scale = np.nanmax(np.abs(VG * s2p[None, :, None, None])) if np.isfinite(VG).any() else 0.0
        if not (np.nanmax(np.abs(np.where(np.isfinite(cross), cross, 0.0))) > 1e-12 * max(scale, 1e-300)):
            cross = None                                 # no subject at both levels: the levels are independent
        info = dict(s2=s2, df_resid=sf.df, prior=sf.prior, se=SE, df_total=dft_min, df_interaction=DFT,
                    difference_cross=cross, pool_variance="all", difference=DIFFERENCE, difference_seu=np.sqrt(guv),
                    s2_post=np.repeat(s2p[:, None], T, axis=1), day_w=np.ones(T),
                    difference_cov=VG * s2p[None, :, None, None], eff_cov=VI * s2p[:, None, None],
                    subject_fit=dict(sf.info))
        return E, P, info
    return E, P


def _interaction(V, md, days, group_col, second_col, groups, second_levels, override=None,
                 pool_variance="all", details=False, time_point_weights=None,
                 weights_prior_n=WEIGHTS_PRIOR_N, batch=None):
    """The interaction (the changed difference) at each time point of `days` and its p-value. Returns (E, P), each
    features x time points.

    pool_variance="all"     one residual variance pooled over every level x group x time point cell in
                            `days`, one empirical Bayes prior (limma on ~ 0 + level:group:time point).
    pool_variance="per_time_point": a variance and a prior per time point from its four cells.
    pool_variance="weighted" as "all", after weighting the residuals of time point k by its weight w_k
                            (limma's arrayWeights with var.group = time point; see the module
                            docstring). `time_point_weights` supplies the weights (mapping time point -> w or
                            a sequence aligned to `days`); None estimates them by REML with
                            `weights_prior_n` (limma's prior.n). Both are ignored by the other
                            two rules.

    With details=True a third value is returned: a dict with the moderated standard error `se`,
    total df `df_total`, residual variance `s2`, residual df `df_resid` (features x time points for
    per_time_point, features for all and weighted) and the prior(s); for weighted also `time_point_weights`
    (dict time point -> weight) and `time_point_weights_fit` (how they were obtained).
    """
    if pool_variance not in POOL_VARIANCE:
        raise ValueError(f"pool_variance must be one of {POOL_VARIANCE}")
    if batch is not None:
        if pool_variance != "all" or override is not None:
            raise ValueError("batch_col is available with pool_variance='all' only")
        return _interaction_batch(V, md, days, group_col, second_col, groups, second_levels, batch, details)
    second_intervention, second_control = second_levels[1], second_levels[0]
    intervention, control = groups[1], groups[0]
    EFF, SSd, DFd, SEU, NARR = [], [], [], [], []
    DIFFERENCE, GSEU = [], []           # the differences at each level of the second intervention, for the profile test
    for t in days:
        cells = _cells(V, md, t, group_col, second_col, groups, second_levels, override)
        if cells is None:
            return (None, None, None) if details else (None, None)
        NARR.append(sum(v.shape[1] for v in cells.values()))
        means = {k: _nanmean_rows(v) for k, v in cells.items()}      # a cell with no value is NaN
        ns = {k: np.sum(~np.isnan(v), axis=1) for k, v in cells.items()}
        SS = np.zeros(V.shape[0]); df = np.zeros(V.shape[0])
        for k, v in cells.items():
            r = v - means[k][:, None]
            SS += np.nansum(r * r, axis=1)
            df += np.maximum(ns[k] - 1, 0)
        eff = ((means[(second_intervention, intervention)] - means[(second_intervention, control)])
               - (means[(second_control, intervention)] - means[(second_control, control)]))
        with np.errstate(divide="ignore", invalid="ignore"):
            seu = np.sqrt(sum(1.0 / ns[k] for k in cells))
        EFF.append(eff); SSd.append(SS); DFd.append(df); SEU.append(seu)
        with np.errstate(divide="ignore", invalid="ignore"):
            DIFFERENCE.append(np.stack([means[(level, intervention)] - means[(level, control)]
                                        for level in (second_control, second_intervention)]))
            GSEU.append(np.stack([np.sqrt(1.0 / ns[(level, intervention)] + 1.0 / ns[(level, control)])
                                  for level in (second_control, second_intervention)]))

    E, P, SE, DFT, S2P, WD = [], [], [], [], [], []
    if pool_variance == "per_time_point":
        S2, priors = [], []
        for eff, SS, df, seu in zip(EFF, SSd, DFd, SEU):
            with np.errstate(invalid="ignore", divide="ignore"):
                s2 = SS / df
            s2[df <= 0] = np.nan
            prior = fit_prior(s2, df)
            _, p, dft, s2p, se = moderated_t(eff, seu, s2, df, *prior)
            E.append(eff); P.append(p); SE.append(se); DFT.append(dft)
            S2P.append(s2p); WD.append(1.0)
            S2.append(s2); priors.append(prior)
        info = dict(s2=np.column_stack(S2), df_resid=np.column_stack(DFd), prior=priors)
    elif pool_variance == "weighted":
        SSm, DFm = np.column_stack(SSd), np.column_stack(DFd)
        if time_point_weights is None:
            w, wrec = _time_point_weights_reml(SSm, DFm, NARR, prior_n=weights_prior_n)
        else:
            w = _given_weights(time_point_weights, days)
            wrec = dict(method="given", prior_n=float("nan"), n_features=0, iterations=0,
                        status="supplied by the caller")
        SS = SSm @ w; df = DFm.sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            s2 = SS / df
        s2[df <= 0] = np.nan
        prior = fit_prior(s2, df)
        for k, (eff, seu) in enumerate(zip(EFF, SEU)):
            _, p, dft, s2p, se = moderated_t(eff, seu / np.sqrt(w[k]), s2, df, *prior)
            E.append(eff); P.append(p); SE.append(se); DFT.append(dft)
            S2P.append(s2p); WD.append(float(w[k]))
        info = dict(s2=s2, df_resid=df, prior=prior,
                    time_point_weights={(d.item() if isinstance(d, np.generic) else d): float(x)
                                 for d, x in zip(days, w)},
                    time_point_weights_fit=wrec)
    else:
        SS = np.sum(SSd, axis=0); df = np.sum(DFd, axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            s2 = SS / df
        s2[df <= 0] = np.nan
        prior = fit_prior(s2, df)
        for eff, seu in zip(EFF, SEU):
            _, p, dft, s2p, se = moderated_t(eff, seu, s2, df, *prior)
            E.append(eff); P.append(p); SE.append(se); DFT.append(dft)
            S2P.append(s2p); WD.append(1.0)
        info = dict(s2=s2, df_resid=df, prior=prior)
    E, P = np.column_stack(E), np.column_stack(P)
    if details:
        info.update(se=np.column_stack(SE), df_total=np.column_stack(DFT),
                    pool_variance=pool_variance,
                    # profile test inputs: differences (2 x features x time points: second control, second
                    # intervention), their unit standard errors, the posterior variance per feature and time point,
                    # the weight of each time point
                    difference=np.stack(DIFFERENCE, axis=-1), difference_seu=np.stack(GSEU, axis=-1),
                    s2_post=np.column_stack([np.broadcast_to(x, (V.shape[0],)) for x in S2P]),
                    day_w=np.asarray(WD, float))
        return E, P, info
    return E, P


def _call(E, P, times, fdr, peak_nan=True, confirm="stagewise"):
    """The screen and the confirmed time points of the changed difference: `difference_changed` (the feature passes the
    screen and has a confirmed time point), `screened`, `confirmed` (features x time points) and the descriptive
    columns of the largest value."""
    _, screened, H, _ = _stagewise(P, fdr, confirm)
    first = np.full(P.shape[0], np.nan)
    for k, t in enumerate(times):
        h = H[:, k] & np.isnan(first)
        first[h] = t
    changed = screened & np.isfinite(first)
    max_abs_changed_difference_time, direction, _, _ = _peak_of(E, times, peak_nan)
    return dict(difference_changed=changed, screened=screened, first_changed_difference_time=first,
                max_abs_changed_difference_time=max_abs_changed_difference_time, changed_difference_direction=direction,
                confirmed=np.asarray(H, bool))


def _usable_days(meta, group_col, second_col, groups, second_levels, min_reps=2):
    return [t for t in sorted(meta["__t"].unique())
            if all(len(meta.index[(meta["__t"] == t) & (meta[second_col] == level)
                                  & (meta[group_col] == group)]) >= min_reps
                   for level in second_levels for group in groups)]


def _test_second_intervention(matrix, meta, group_col, second_col, control, intervention,
                              second_control, second_intervention, time_col="day",
          label_col=None, fdr=FDR, n_perm=0, seed=0, pool_variance=None,
          null="additive", peak_nan=True, warn_first_time_point=True, time_point_weights=None,
          weights_prior_n=WEIGHTS_PRIOR_N, confirm="stagewise", profile=True,
          timing="change_point", n_boot=200, ci=0.90, change_point_penalty=None, batch_col=None,
          subject_col=None, _subject_model="robust", min_reps=2, n_needed=False):
    """Test whether a second intervention changes the difference between two groups.

    matrix : DataFrame with features by samples.
    meta : DataFrame indexed by sample ID.
    group_col and second_col identify the design columns.
    control and intervention are the groups compared within each level of the second intervention.
    second_control and second_intervention are those two levels.
    n_perm : Number of null draws for the descriptive null floor in attrs["floor"].
        Zero skips the floor. The calls are computed independently of this floor.
    pool_variance : None ("all") | "all" | "per_time_point" | "weighted" (limma's arrayWeights with
               var.group = the time point). See the module docstring.
    null     : "additive" (default) | "label_swap". Which null `n_perm` draws from;
               see `null_floor` for exactly what each one destroys.
    batch_col : None (default) | name of a column of `meta` holding the batch of each sample. The changed difference
               at each time point is then read from the model with one coefficient per level x group x time point
               cell plus treatment-coded batch dummies (limma: ~ 0 + cell + batch), pool_variance="all" only: the
               effects are double differences of the cell coefficients, their standard errors come from the moderated
               variance times the fitted covariance of the cells, and the residual df is n - rank. A batch that cannot
               be separated from the cells raises a ValueError. The size test, the draws of the peak-time test and the
               draws of the change point interval use the fitted covariance of the differences over the time points
               and between the two levels of the second intervention. These cell means share
               the fitted batch coefficients. The profile diagnostic treats time points
               and levels as independent. n_perm > 0 is unavailable with batch_col.
    subject_col : None (default) | name of a column of `meta` holding the subject of each sample, for designs in
               which the same subject is sampled at several time points. The changed difference at each time point,
               its standard error and its degrees of freedom come from the mixed model of kudirect.subject
               (the changed difference at a time point is tested against the variance between the subjects at that
               time point alone; a SubjectWarning if one of the four groups has fewer than six subjects),
               pool_variance="all" and n_perm=0 only, not together with batch_col. The size test and the draws of the
               peak-time test and of the change point interval use the fitted covariance of the differences over the
               time points, and, when subjects are sampled at both levels of the second intervention, the covariance
               between the differences of the two levels. The profile test (not a
               value of the paper) treats the time points and the levels as independent; with subject_col its columns
               profile_stat, scale_ratio, profile_p, profile_q are NaN and profile_changed is False.
    min_reps : 2 (default) | whole number >= 2. A time point is used when each of the four level x group cells has at
               least min_reps samples (the rule of test_intervention).
    n_needed : False (default), True, "up" or "down". Appends the replicates needed for the unresolved calls of the
               four values (kudirect._replicates.add_second_intervention): `difference_changed_screen_n_needed` (the
               screen alone), `difference_changed_n_needed` (screen and a confirmed time point),
               `changed_difference_time_n_needed@t`,
               `size_changed_n_needed` and `peak_time_n_needed` (profile=True), each with `_n_needed_normal` and
               `_n_needed_reason`. The rule of test_intervention: the observed effects, residual variances, moderated
               degrees of freedom and draw shapes held fixed, the standard errors shrinking by sqrt(n_obs / n).
    peak_nan : a row with no finite changed difference at any time point gets NaN max_abs_changed_difference_time and
               changed_difference_direction (False reports the first time point with zero direction).
    warn_first_time_point  : warn when the first usable time point (>= min_reps replicates in all four cells) is not
               the first sampled time point. Always recorded in `.attrs["first_time_point"]`.
    time_point_weights : pool_variance="weighted" only. None (default) estimates one weight per time point by
               REML; a mapping time point -> weight (or a sequence in the order of the usable time points)
               uses those weights as given, e.g. to reproduce a limma fit. The null draws of
               `n_perm` re-estimate the weights in every draw when they are estimated here, and
               reuse the given ones otherwise.
    weights_prior_n : pool_variance="weighted" only: limma's prior.n, the pull of the REML weights of the time
               points towards 1 (default 10, limma's default).
    Descriptive outputs: changed_difference_change_point and its nominal
    intervals, peak/size/scale estimates.

    confirm  : "stagewise" (default) | "full". step-down level for the time points inside a
               screened feature: alpha_II = R * fdr / G, or fdr itself. See test_intervention. The floor
               draws use the same level as the analysis.
    profile  : True (default) adds the profile test -- H0: the difference at the second intervention is a scaled copy
               of the difference at the second control, d_2(t) = c * d_1(t), at every time point
               (see `kudirect.profile`). Columns `profile_p`, `profile_q`, `profile_changed`
               (q < fdr: the difference at the second intervention is not a scaled copy of the difference at the second
               control), `profile_stat` and
               `scale_ratio` (c on the standardised scale). These diagnostics describe shape: a change of
               width or of the start alone also rejects the scaled copy, so the profile test is not a timing test.
               The peak-time test (`kudirect.peaktime`) tests whether the time of the peak of the difference moved:
               columns `second_control_peak_time`, `second_intervention_peak_time` (vertex of the parabola through the
               sampled peak and its neighbours), `peak_shift` (second_intervention_peak_time -
               second_control_peak_time), `peak_time_margin` (one sampling interval), `peak_later_p`,
               `peak_earlier_p`, `peak_time_p` (2 min of the two, a conservative correction of the bootstrap),
               `peak_time_q` (stagewise over the features that pass the interaction screen, the screen of the changed
               difference in `difference_changed_screen_p` / `_q`: P G / R, with R the
               features with the call "difference changed": screen q below fdr and at least one step-down-confirmed
               time point), `peak_time_call` ("peak later" or "peak earlier": the peak of the difference at the second
               intervention against the second control; "not significant"; "not
               tested") and `peak_time_reason` (the failed precondition, the interaction screen included, or the single
               direction tested at an edge; empty when both directions were tested). `size_aligned_p` /
               `size_aligned_q`: the size test on the time points that overlap once the sampled peaks are aligned, for
               the features whose peak moved, read at the stagewise level of the peak-time test (q = P G / R).
               `.attrs["peak_time_draws"]`: the draws of the peak-time test (B, B_fine for redraws, B_screened for
               redraws of a screened feature, chosen so that the smallest q lies below fdr / 10).
               The size test (`size_ratio`, `size_changed_p`, `size_changed_q`, `size_changed_call`) compares the root
               mean square of the difference over the time points between the two levels, for any shape.
               Each test keeps its own error control (peak time stagewise, size BH over all
               features, aligned size stagewise as the peak time).
    timing   : "change_point" (default) | None -- the time point at which the changed difference starts, as a
               zero-then-free change point on the standardised changed difference of each time point (penalty
               CHANGE_POINT_PENALTY = 3.84, as in test_intervention), with a
               `ci` interval (0.90 default, or 0.95) from `n_boot` parametric draws of the changed difference
               (independent samples per cell, so the time points are independent given the variance).
               Columns `changed_difference_change_point`, `changed_difference_change_point_lo`,
               `changed_difference_change_point_hi`, for features with the call "difference changed" only.
               `first_changed_difference_time` stays the
               first step-down-significant time point and carries its detection delay. The `timing` argument and `ci`
               concern this start of the changed difference (changed_difference_change_point) only; the columns
               `peak_time_p`, `peak_time_q`, `peak_time_call`,
               `peak_time_margin`, `peak_time_reason` and `.attrs["peak_time_draws"]` belong to the peak-time test and
               do not depend on them.

    Returns a DataFrame with one row per feature; `.attrs` carries the contrast, the time points used
    (`time_points`), `first_time_point`, the variance rule, and the floor if requested. Under pool_variance="weighted"
    it also carries `time_point_weights` (dict time point -> weight, geometric mean 1 over arrays when estimated) and
    `time_point_weights_fit` (method, prior_n, features used, iterations, stopping reason).

    Call columns (`kudirect.calls(res)` returns them): `difference_changed_call` ("difference changed" |
    "not significant"); `changed_difference_time_call` ("changed difference at 2, 3, 5" with the time points of
    attrs["confirmed_time_points"], "not significant at
    every t" for a feature that passes the screen with no confirmed time point, "not tested" outside the screen);
    `peak_time_call` ("peak later", "peak earlier", "not significant", "not tested") and
    `size_changed_call` ("size changed" | "not significant" | "not tested", from `size_changed_q` and
    `size_changed_p`), both present when profile=True.
    `.attrs["screened"]` holds the rows that pass the screen.
    """
    groups = (control, intervention)
    second_levels = (second_control, second_intervention)
    _check_fdr(fdr)                                                    # checks of the inputs
    _check_columns(meta, group_col=group_col, second_col=second_col, time_col=time_col)
    _check_distinct(control, intervention)
    _check_distinct(second_control, second_intervention, "second_control and second_intervention")
    if timing == "change_point":
        _check_n_boot(n_boot)
    from .timevariance import resolve
    pool_variance = resolve(pool_variance, batch_col, subject_col)
    if time_point_weights is not None and pool_variance != "weighted":
        raise ValueError("time_point_weights applies only to pool_variance='weighted'")
    if batch_col is not None and pool_variance != "all":
        raise ValueError("batch_col is available with pool_variance='all' only")
    if batch_col is not None and n_perm > 0:
        raise ValueError("batch_col is not available with n_perm > 0: the null draws of the floor are not defined with a "
                         "batch term; run test_second_intervention() with n_perm=0")
    if subject_col is not None:
        if batch_col is not None:
            raise ValueError("subject_col is not available together with batch_col")
        if pool_variance != "all":
            raise ValueError("subject_col is available with pool_variance='all' only")
        if n_perm > 0:
            raise ValueError("subject_col is not available with n_perm > 0: the null draws of the floor are not defined "
                             "with a subject term; run with n_perm=0")
        _subject.check_model(_subject_model)
        if subject_col not in meta.columns:
            raise ValueError(f"subject_col {subject_col!r} is not a column of meta")
    if not any(np.isclose(ci, c) for c in TIMING_CI):
        raise ValueError(f"ci must be one of {TIMING_CI}")
    if confirm not in ("stagewise", "full"):
        raise ValueError("confirm must be 'stagewise' or 'full' (one family in the effect modification test)")
    labels = (matrix[label_col].astype(str)
              if (label_col and label_col in matrix.columns) else None)
    sample_cols = [s for s in matrix.columns if s in meta.index]
    _check_samples([c for c in matrix.columns if c != label_col], meta, len(sample_cols))
    meta = meta.loc[sample_cols].copy()
    _check_time(meta.loc[meta[second_col].isin(second_levels) & meta[group_col].isin(groups), time_col], time_col)
    meta["__t"] = meta[time_col]
    cols = list(meta.index)
    V = matrix[cols].apply(pd.to_numeric, errors="coerce")

    if isinstance(min_reps, bool) or not isinstance(min_reps, (int, np.integer)) or min_reps < 2:
        raise ValueError("min_reps must be an integer >= 2")
    times = _usable_days(meta, group_col, second_col, groups, second_levels, min_reps)
    if len(times) < 3:
        raise ValueError(f"only {len(times)} time points have >={min_reps} replicates in all four "
                         f"{second_col} x {group_col} cells — not enough for the effect modification test")
    in4 = meta[meta[second_col].isin(second_levels) & meta[group_col].isin(groups)]
    times_all = sorted(in4["__t"].unique())
    first_sampled, first_time_point = _first_time_points(
        times_all, times, f"all four {second_col} x {group_col} cells", min_reps, warn_first_time_point)

    bser = None
    if batch_col is not None:
        if batch_col not in meta.columns:
            raise ValueError(f"batch_col {batch_col!r} is not a column of meta")
        bser = meta[batch_col]
    subject_used = False
    if subject_col is not None:
        E, P, info = _interaction_subject(V, meta, times, group_col, second_col, groups, second_levels,
                                          meta[subject_col], _subject_model, details=True)
        subject_used = not isinstance(info, str)
        if not subject_used:
            _subject.warn_not_repeated(subject_col)
        else:
            in_times = meta[meta["__t"].isin(times) & meta[second_col].isin(second_levels)
                            & meta[group_col].isin(groups)]
            _subject.warn_few_subjects(subject_col, _subject.subjects_per_group(
                in_times[subject_col].astype(str).to_numpy(),
                (in_times[second_col].astype(str) + "|" + in_times[group_col].astype(str)).to_numpy()))
    if not subject_used:
        E, P, info = _interaction(V, meta, times, group_col, second_col, groups, second_levels,
                                  pool_variance=pool_variance, details=True,
                                  time_point_weights=time_point_weights, weights_prior_n=weights_prior_n, batch=bser)
    # covariance of the differences over the time points (subject_col or batch_col) and between the two levels
    # (subjects or batches at both)
    difference_cov = info.get("difference_cov")
    difference_cross = info.get("difference_cross")
    winfo = info if pool_variance == "weighted" else None
    r = _call(E, P, times, fdr, peak_nan=peak_nan, confirm=confirm)
    out = pd.DataFrame({k: r[k] for k in
                        ["first_changed_difference_time", "max_abs_changed_difference_time",
                         "changed_difference_direction"]}, index=V.index)
    changed = np.asarray(r["difference_changed"], bool)         # the call "difference changed"
    # time points at which the changed difference is confirmed (rows as `out`, columns as `times`)
    confirmed_time_points = r["confirmed"]
    if timing == "change_point":
        penalty = CHANGE_POINT_PENALTY if change_point_penalty is None else float(change_point_penalty)
        SE = info["se"]
        with np.errstate(invalid="ignore", divide="ignore"):
            cp = _change_point(E / SE, times, penalty)
        keys = feature_keys(V.index)                    # each feature's own stream
        lo = np.full(len(cp), np.nan); hi = np.full(len(cp), np.nan)
        sel = np.where(changed)[0]
        for c0 in range(0, sel.size, 2000):
            ix = sel[c0:c0 + 2000]
            gens = feature_rngs(seed + 7919, keys[ix])  # `seed` also drives the floor draws
            zd = _stack_draws(gens, lambda g: g.standard_normal((n_boot, len(times))))
            if info.get("eff_cov") is None:
                Ed = E[ix][:, None, :] + SE[ix][:, None, :] * zd
            else:                                       # joint draws for differences sharing subjects or batches
                Ed = E[ix][:, None, :] + np.einsum("pij,pbj->pbi", _batch.draw_factor(info["eff_cov"][ix]), zd)
                if info.get("cov_from") == "batch":
                    # a feature without a value in a cell has no covariance: its time points are drawn independently
                    nocov = ~np.isfinite(info["eff_cov"][ix]).all(axis=(1, 2))
                    Ed[nocov] = E[ix][nocov][:, None, :] + SE[ix][nocov][:, None, :] * zd[nocov]
            with np.errstate(invalid="ignore", divide="ignore"):
                td = _change_point(Ed / SE[ix][:, None, :], times, penalty)
            td = np.where(np.isnan(td), np.inf, td)
            with np.errstate(invalid="ignore"):         # a quantile between two draws without a change point (inf)
                lo[ix] = np.quantile(td, (1 - ci) / 2, axis=1)
                hi[ix] = np.quantile(td, (1 + ci) / 2, axis=1)
        out["changed_difference_change_point"] = np.where(changed, cp, np.nan)
        out["changed_difference_change_point_lo"], out["changed_difference_change_point_hi"] = lo, hi
    elif timing is not None:
        raise ValueError("timing must be None or 'change_point'")
    if profile:
        pt = profile_test(info["difference"], info["difference_seu"], info["s2_post"], info["day_w"],
                          info["df_total"], fdr=fdr)
        if subject_used:
            # the profile test takes the time points (and the levels) as independent, which repeated measures of the
            # same subjects contradict; it is not a value of the paper and is not reported with subject_col
            nF = len(pt["p"])
            pt = dict(pt, stat=np.full(nF, np.nan), scale_ratio=np.full(nF, np.nan), p=np.full(nF, np.nan),
                      q=np.full(nF, np.nan), changed=np.zeros(nF, bool))
        out["profile_stat"] = pt["stat"]; out["scale_ratio"] = pt["scale_ratio"]
        out["profile_p"] = pt["p"]; out["profile_q"] = pt["q"]
        out["profile_changed"] = pt["changed"]
        # the size of the difference, whatever its shape (size_test)
        st = size_test(info["difference"], info["difference_seu"], info["s2_post"], info["day_w"], info["df_total"],
                       fdr=fdr, cov=difference_cov, cross=difference_cross)
        out["size_ratio"] = st["size_ratio"]; out["size_changed_p"] = st["p"]; out["size_changed_q"] = st["q"]
        # peak-time test: did the second intervention move the time at which the difference peaks?
        pk = peak_time_test(info["difference"], info["difference_seu"], info["s2_post"], info["day_w"],
                            info["df_total"], times, changed, fdr=fdr, seed=seed + 104729, ids=V.index,
                            cov=difference_cov, cross=difference_cross,
                            condition_alpha=fdr)  # the conditions of the test are checked at fdr
        out["second_control_peak_time"] = pk["peak_1"]; out["second_intervention_peak_time"] = pk["peak_2"]
        out["peak_shift"] = pk["peak_shift"]
        out["peak_time_margin"] = pk["margin"]
        out["peak_later_p"] = pk["p_later"]; out["peak_earlier_p"] = pk["p_earlier"]
        out["peak_time_p"] = pk["p"]; out["peak_time_q"] = pk["q"]
        out["peak_time_reason"] = pk["reason"]
        T = np.asarray(pk["changed"], bool) & changed
        # size of a feature whose peak moved: the size test on the overlapping time points after aligning the peaks
        pa = aligned_size_p(info["difference"], info["difference_seu"], info["s2_post"], info["day_w"],
                            info["df_total"], times, pk["k_1"], pk["k_2"], T, cov=difference_cov,
                            cross=difference_cross)
        # read at the stagewise level of the peak-time test, P G / R
        qa = aligned_size_q(pa, T, len(pa), int(changed.sum()))
        out["size_aligned_p"] = pa; out["size_aligned_q"] = qa
    # the P values and adjusted values behind the calls, the estimates with their intervals and the reason of
    # each "not tested" call.
    from .core import _simes, _bh_all, _stepdown_p, max_abs_interval
    screened = np.asarray(r["screened"], bool)
    R_, G_ = int(screened.sum()), len(out)
    level = fdr * R_ / G_ if confirm != "full" else fdr
    out["difference_changed_screen_p"] = _simes(P)
    out["difference_changed_screen_q"] = _bh_all(out["difference_changed_screen_p"].to_numpy(float))
    adj = _stepdown_p(P)
    with np.errstate(invalid="ignore"):
        dft_ = np.asarray(info["df_total"], float)
        cT = np.where(np.isfinite(dft_), stats.t.isf(fdr / 2, np.where(np.isfinite(dft_), dft_, 1.0)),
                      stats.norm.isf(fdr / 2))
    for k, time_point in enumerate(times):
        out[f"changed_difference@{time_point:g}"] = E[:, k]
        out[f"changed_difference_lo@{time_point:g}"] = E[:, k] - cT[:, k] * info["se"][:, k]
        out[f"changed_difference_hi@{time_point:g}"] = E[:, k] + cT[:, k] * info["se"][:, k]
        out[f"changed_difference_p@{time_point:g}"] = P[:, k]
        out[f"changed_difference_p_stepdown@{time_point:g}"] = adj[:, k]
    out["changed_difference_time_level"] = level
    out["changed_difference_time_reason"] = np.where(screened, "", "interaction screen not passed").astype(object)
    with np.errstate(invalid="ignore"):
        est, lo_, hi_ = max_abs_interval(E, info["se"], info["df_total"], fdr)
    out["max_abs_changed_difference"], out["max_abs_changed_difference_lo"], out["max_abs_changed_difference_hi"] = est, lo_, hi_
    if profile:
        out["peak_shift_lo"], out["peak_shift_hi"] = pk["shift_lo"], pk["shift_hi"]
        with np.errstate(invalid="ignore", divide="ignore", over="ignore"):    # an unbounded ratio: inf
            cq = stats.t.isf(fdr / 2, np.where(np.isfinite(st["df"]), st["df"], 1e6))
            log_r = np.log(st["size_ratio"])
            out["size_ratio_lo"] = np.exp(log_r - cq * st["se_log"] / 2)
            out["size_ratio_hi"] = np.exp(log_r + cq * st["se_log"] / 2)
        missing_size = ~np.isfinite(st["p"])
        out["size_changed_reason"] = np.where(
            missing_size, "missing values at a sampled time",
            np.where(~np.asarray(st["positive"], bool), "no positive noise-corrected size at a level (P = 1)",
                     "")).astype(object)
    if labels is not None:
        out.insert(0, "label", labels.reindex(V.index).values)
    out.attrs.update(contrast=f"({groups[1]}-{groups[0]}) in {second_levels[1]} vs in {second_levels[0]}",
                     time_points=times, n_samples=len(meta), first_time_point=first_time_point,
                     first_sampled_time_point=first_sampled,
                     dropped_time_points=[t for t in times_all if t not in times],
                     pool_variance=pool_variance, confirm=confirm)
    if profile:
        out.attrs["profile_inflation"] = pt["inflation"]
        out.attrs["peak_time_draws"] = dict(B=pk["B"], B_fine=pk["B_fine"], B_screened=pk["B_screened"])
    if batch_col is not None:
        out.attrs["batch_col"] = batch_col
    if subject_col is not None:
        out.attrs["subject_col"] = subject_col
        out.attrs["subject_fit"] = info.get("subject_fit") if subject_used else None
    if winfo is not None:
        out.attrs["time_point_weights"] = winfo["time_point_weights"]
        out.attrs["time_point_weights_fit"] = winfo["time_point_weights_fit"]

    if n_perm > 0:
        wkw = (dict(time_point_weights=time_point_weights, weights_prior_n=weights_prior_n)
               if pool_variance == "weighted" else {})
        out.attrs["floor"] = null_floor(V, meta, times, group_col, second_col, *groups, *second_levels,
                                        time_col="__t", fdr=fdr, n_perm=n_perm, seed=seed, null=null,
                                        pool_variance=pool_variance, confirm=confirm, **wkw)
        out.attrs["floor_null"] = null
        out.attrs["floor_n_perm"] = n_perm
    out.attrs["confirmed_time_points"] = confirmed_time_points
    out.attrs["screened"] = np.asarray(r["screened"], bool)   # rows that pass the screen (read by the call columns)
    _callcols.add_second_intervention_calls(out, changed, *((pk["value"], st["changed"]) if profile else ()))
    if n_needed is not False:
        from ._replicates import add_second_intervention, second_counts
        counts = second_counts(meta[meta["__t"].isin(times)], group_col, second_col, groups, second_levels, times,
                               subject_col if subject_used else None)
        out = add_second_intervention(out, n_needed, E, P, info, times, counts, fdr, confirm, seed + 104729, V.index,
                                      marginal_from_p=subject_used, profile=profile)
    return out




def _rescale(resid, groups):
    """Variance restoration for residuals regrouped across k cells: sqrt((N-1)/(N-k)) per feature,
    N and k from that feature's own non-missing counts, clipped to [1, 2]."""
    F = resid.shape[0]
    sc = np.ones((F, resid.shape[1]))
    for cols in groups:
        allp = np.concatenate(cols)
        N = (~np.isnan(resid[:, allp])).sum(axis=1).astype(float)
        k = np.zeros(F)
        for u in cols:
            k += (~np.isnan(resid[:, u])).any(axis=1).astype(float)
        with np.errstate(invalid="ignore", divide="ignore"):
            c2 = (N - 1.0) / np.maximum(N - k, 1e-9)
        c2[(N - k) <= 0] = 1.0
        sc[:, allp] = np.sqrt(np.clip(c2, 1.0, 4.0))[:, None]
    return sc


def _additive_draws(V, meta, times, group_col, second_col, groups, second_levels, fdr, n_perm, seed,
                    pool_variance, time_point_weights=None, weights_prior_n=WEIGHTS_PRIOR_N,
                    confirm="stagewise"):
    """Fractions of features with the call "difference changed" under the additive-projection null (no changed
    difference)."""
    cells4 = [(level, group) for level in second_levels for group in groups]
    sgn = {(second_levels[1], groups[1]): +1.0, (second_levels[1], groups[0]): -1.0,
           (second_levels[0], groups[1]): -1.0, (second_levels[0], groups[0]): +1.0}
    cols = list(V.columns)
    md = meta.loc[cols]
    A = V.to_numpy(float)
    F = A.shape[0]
    ix = {s: i for i, s in enumerate(cols)}
    pos = {(t, level, group): np.array([ix[s] for s in md.index[(md["__t"] == t) & (md[second_col] == level)
                                                        & (md[group_col] == group)]], dtype=int)
           for t in times for level, group in cells4}
    used = np.sort(np.concatenate([pos[k] for k in pos]))
    upos = {k: np.searchsorted(used, v) for k, v in pos.items()}
    time_of_used = md.iloc[used]["__t"].to_numpy()

    fit, res = {}, np.empty((F, len(used)))
    for t in times:
        cm = {}
        for level, group in cells4:
            v = A[:, pos[(t, level, group)]]
            mu = _nanmean_rows(v)              # a cell with no value: NaN
            cm[(level, group)] = mu
            res[:, upos[(t, level, group)]] = v - mu[:, None]
        eff = ((cm[(second_levels[1], groups[1])] - cm[(second_levels[1], groups[0])])
               - (cm[(second_levels[0], groups[1])] - cm[(second_levels[0], groups[0])]))
        for level, group in cells4:
            # remove ONLY the interaction component of the four cell means of this time point
            fit[(t, level, group)] = cm[(level, group)] - sgn[(level, group)] * eff / 4.0
    by_time_point = [[upos[(t, level, group)] for level, group in cells4] for t in times]
    res = res * _rescale(res, by_time_point)

    rng = np.random.default_rng(seed)
    frac = []
    for _ in range(n_perm):
        buf = np.empty((F, len(used)))
        for t in times:
            sl = np.where(time_of_used == t)[0]
            buf[:, sl] = res[:, rng.permutation(sl)]
            for level, group in cells4:
                buf[:, upos[(t, level, group)]] += fit[(t, level, group)][:, None]
        An = A.copy(); An[:, used] = buf
        Ep, Pp = _interaction(pd.DataFrame(An, index=V.index, columns=V.columns), md, times,
                              group_col, second_col, groups, second_levels, pool_variance=pool_variance,
                              time_point_weights=time_point_weights, weights_prior_n=weights_prior_n)
        if Ep is None:
            continue
        frac.append(float(_call(Ep, Pp, times, fdr, confirm=confirm)["difference_changed"].mean()))
    return frac


def _label_swap_draws(V, meta, times, group_col, second_col, groups, second_levels, fdr, n_perm, seed,
                      pool_variance, axis, time_point_weights=None, weights_prior_n=WEIGHTS_PRIOR_N,
                      confirm="stagewise"):
    rng = np.random.default_rng(seed + (0 if axis == second_col else 1))
    frac = []
    for _ in range(n_perm):
        ov = {}
        for t in times:
            sel = meta["__t"] == t
            base = {(level, group): meta.index[sel & (meta[second_col] == level) & (meta[group_col] == group)]
                    for level in second_levels for group in groups}
            if axis == second_col:
                for group in groups:
                    pool = list(base[(second_levels[0], group)]) + list(base[(second_levels[1], group)])
                    pm = rng.permutation(pool)
                    n0 = len(base[(second_levels[0], group)])
                    ov[(t, second_levels[0], group)] = pd.Index(pm[:n0])
                    ov[(t, second_levels[1], group)] = pd.Index(pm[n0:])
            else:
                for level in second_levels:
                    pool = list(base[(level, groups[0])]) + list(base[(level, groups[1])])
                    pm = rng.permutation(pool)
                    n0 = len(base[(level, groups[0])])
                    ov[(t, level, groups[0])] = pd.Index(pm[:n0])
                    ov[(t, level, groups[1])] = pd.Index(pm[n0:])
        Ep, Pp = _interaction(V, meta, times, group_col, second_col, groups, second_levels, ov,
                              pool_variance=pool_variance, time_point_weights=time_point_weights,
                              weights_prior_n=weights_prior_n)
        if Ep is None:
            continue
        frac.append(float(_call(Ep, Pp, times, fdr, confirm=confirm)["difference_changed"].mean()))
    return frac


def null_floor(matrix, meta, times, group_col, second_col, control, intervention, second_control,
               second_intervention, time_col="day", fdr=FDR, n_perm=200, seed=0,
               null="additive", pool_variance="all", return_draws=False, time_point_weights=None,
               weights_prior_n=WEIGHTS_PRIOR_N, confirm="stagewise"):
    """The floor a "difference changed" call has to clear: the 95th percentile of the fraction of features with
    that call over `n_perm` null draws, each run through the SAME fit of the changed difference and the same screen.

    matrix : features x samples; meta : the sample table with `group_col`, `second_col` and `time_col` (the time
    point of each sample, default "day"); times : the usable time points; control, intervention : the two groups, values of
    `group_col`; second_control, second_intervention : the two levels of the second intervention, values of
    `second_col`.

    null="additive" (default) -- the ADDITIVE-PROJECTION null, without a changed difference.
        Per time point, the four (second intervention, group) cell means are projected onto the additive subspace by
        subtracting sgn * changed difference / 4 from each, which removes ONLY the changed difference (the group x
        second intervention interaction) of that time point. It keeps the main effects of the time point, the group
        and the second intervention, and their two interactions with the time point. The fitted
        values get back the within-cell residuals, variance-restored by sqrt((N-1)/(N-k)) per
        feature and permuted (without replacement) across all samples of the same time point. Whole
        residual columns move, so the across-feature dependence of each sample is kept.
        WHAT IT DESTROYS: the changed difference, and nothing else in the mean structure;
        in the residuals it also exchanges values between the four cells of a time point, so a variance
        difference between those cells is averaged away. Floors under this null are often
        exactly 0 -- permutation without replacement leaves little room for the null to produce
        calls -- which says the screen is not fooled by the main effects, not that any
        excess is large. Keys: {"additive_p95", "floor"}.

    null="label_swap" -- two whole-sample label permutations, one per axis.
        Swapping the label of the second intervention inside each (time point, group) cell does NOT leave the rest of
        the structure intact, because it removes every term involving the second intervention --
        its main effect and its interaction with the time point as well as the changed difference -- so it is a
        null of no effect of the second intervention, not a null of no changed difference. The swapped cells mix
        samples whose means differ by that main effect, which inflates their residual variance by it. Swapping
        the group label inside each (time point, second intervention) cell likewise destroys every term involving
        the group. And the swap space in each cell is C(2n, n) -- 20 at n = 3 -- including the
        identity and the complete swap, which keep the real changed difference (or its mirror image) in
        that cell, so some draws carry real signal: the resulting distribution is bimodal with a
        heavy upper tail, and a 95th percentile from few draws is not stable. Keys: {"<second_col>_swap_p95",
        "<group_col>_swap_p95", "floor"} with floor = the larger.

    n_perm defaults to 200. `pool_variance` must match the analysis the floor is for.
    `return_draws=True` adds the per-draw fractions under "draws".
    Under pool_variance="weighted", `time_point_weights=None` re-estimates the weights of the time points in every
    draw (as in the observed analysis); given weights are reused in every draw.
    """
    _check_columns(meta, group_col=group_col, second_col=second_col, time_col=time_col)
    if time_col != "__t":                       # the draws read the time point of a sample from "__t"
        meta = meta.assign(**{"__t": meta[time_col].to_numpy()})
    V, time_points = matrix, times
    groups, second_levels = (control, intervention), (second_control, second_intervention)
    if null not in NULLS:
        raise ValueError(f"null must be one of {NULLS}")
    wkw = (dict(time_point_weights=time_point_weights, weights_prior_n=weights_prior_n)
           if pool_variance == "weighted" else {})
    floors, draws = {}, {}
    if null == "additive":
        frac = _additive_draws(V, meta, time_points, group_col, second_col, groups, second_levels, fdr, n_perm,
                               seed, pool_variance, confirm=confirm, **wkw)
        floors["additive_p95"] = float(np.quantile(frac, 0.95)) if frac else float("nan")
        draws["additive"] = frac
    else:
        for axis in (second_col, group_col):
            frac = _label_swap_draws(V, meta, time_points, group_col, second_col, groups, second_levels, fdr,
                                     n_perm, seed, pool_variance, axis, confirm=confirm, **wkw)
            floors[f"{axis}_swap_p95"] = (float(np.quantile(frac, 0.95)) if frac
                                          else float("nan"))
            draws[axis] = frac
    floors["floor"] = max(v for k, v in floors.items() if k.endswith("_p95"))
    if return_draws:
        floors["draws"] = draws
    return floors
