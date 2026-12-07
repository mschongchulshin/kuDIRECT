# -*- coding: utf-8 -*-
"""Repeated measures of the same subject (`subject_col`).

Without `subject_col` the samples of a group x time cell are independent draws. When the same subject (participant,
animal, plant, culture) is sampled at several time points, a sample is cell mean + subject effect + residual, and the
package fits, per feature, the mixed model y = X beta + Z b + e with X the cell indicator, Z the subject indicator,
Var(b) = sigma_b2 and Var(e) = sigma_w2.

The strata fit. The residual space of X splits into the between-subject stratum (the directions
spanned by P Z, P the residual projection of X; mean square ms_b, which estimates sigma_w2 + lambda sigma_b2) and
the within-subject stratum (the other directions; mean square ms_w, which estimates sigma_w2). Each mean square is
moderated across features by its own limma prior (`fit_prior`), giving ms_w~ on nu_w and ms_b~ on nu_b degrees
of freedom. The between mean square used is ms_b* = max(ms_b~, ms_w~) and sigma_b2~ = (ms_b* - ms_w~) /
lambda. The cell means are the generalised least squares
estimates under V = sigma_w2~ I + sigma_b2~ Z Z' and their covariance is C = (X' V^-1 X)^-1. The fit is handed to the
tests in the form the batch model uses: a posterior variance s2 = sigma_b2~ + sigma_w2~ (the total variance)
and the unit covariance U = C / s2 of the cell means. The variance of a contrast c is v = s2 c' U c = v_w + v_b with
v_b = s2 c' Ub c the part that scales with ms_b*. With the between share s = v_b / v its degrees of freedom are
1 / (s / nu_b + (1 - s) / nu_w) (`contrast_df`): nu_w for a contrast within subjects, nu_b for a contrast between
subjects, and for a mixed contrast a value that is never above the Satterthwaite value
1 / (s^2 / nu_b + (1 - s)^2 / nu_w). The Satterthwaite value itself is too large here, because the shares are computed
from the same two estimated mean squares as the variance (a low between mean square lowers the standard error and
raises the degrees of freedom together); with it the P values of a difference at one time point are too small with
two to six subjects per group, with the share-weighted value they are not. Outside
0 <= s <= 1 (possible in unbalanced designs) the larger of |s| and s^2, and of |1 - s| and (1 - s)^2, is used, which
again is never above Satterthwaite. The between-subject part keeps nu_b also when ms_b~ does not exceed ms_w~
(sigma_b2~ = 0): the variation between subjects is then still known from the between-subject stratum only.

A group's own variance (baseline_variance="own") comes from a fit of that group alone. The cell means stay those of the
joint fit, and their covariance under the group's own variance components is computed for exactly that estimator
(`SubjectFit.recovariance`), so that estimate and standard error belong together in unbalanced designs as well.

The model of the package functions (internal name "robust"). The strata fit, except that a contrast at one time point
(the difference at a time point in test_intervention, the changed difference at a time point in
test_second_intervention) is tested against the variance between
the subjects at that time point alone, moderated across features, on the degrees of freedom of that time point (S - G
plus the prior; if subjects are sampled in several cells of a time point, the strata fit of that time point alone).
Subjects are independent at one time point whatever the covariance of a subject over time is, so
these tests do not rest on compound symmetry (a subject effect that drifts, or a variance that differs between time
points). The screen, the flat parts, the tails and the draws are those of the strata fit. The package functions offer
this model only; they take `subject_col` and no choice of model. The strata fit with the pooled variance at one time
point too (internal name "strata") is reachable only
through the private keyword `_subject_model` of the internal functions, for the tests.

Few subjects. With fewer than FEW_SUBJECTS (six) subjects in a group the functions give a SubjectWarning and the
calls are returned.

`fit(..., model="consensus")` is limma's duplicateCorrelation (one within-subject
correlation for all features, tanh of the 15 % trimmed mean of atanh of the per-feature estimates, not below 0;
generalised least squares under V = (1 - rho) I + rho Z Z'; one residual variance on n - K degrees of freedom and one
prior). The package functions do not use it; the tests check the generalised least squares fit against limma with it.

Features with missing values are fitted on their observed samples (one fit per pattern of missing samples).
"""
import warnings

import numpy as np
from scipy import stats

from .ebayes import fit_prior

MODELS = ("robust", "strata")          # internal: "robust" is the model of the package functions, "strata" the strata
                                       # fit with the pooled variance at one time point too (private keyword only)
STRATA = MODELS                        # both have two moderated strata and share-weighted degrees of freedom
FEW_SUBJECTS = 6                       # a group with fewer subjects gives a SubjectWarning
FIT_MODELS = MODELS + ("consensus",)   # `fit` also offers the comparison fit (limma duplicateCorrelation)
TRIM = 0.15                 # limma duplicateCorrelation
BETWEEN_SHARE = 0.5         # a direction of the screen counts as between-subject above this share of its variance
DF_CAP = 1e8                # finite stand-in for infinite nominal degrees of freedom
_CHUNK = 2000


class SubjectWarning(UserWarning):
    """subject_col could not be used as given (for example every subject sampled once), or a group has few subjects."""


def subject_labels(meta, subject_col, index=None):
    """The subject of each sample (strings), in the order of `index` (default the rows of meta). Missing values raise."""
    if subject_col not in meta.columns:
        raise ValueError(f"subject_col {subject_col!r} is not a column of meta")
    b = meta[subject_col] if index is None else meta.loc[index, subject_col]
    if b.isna().any():
        raise ValueError(f"subject_col {subject_col!r} has missing values in {int(b.isna().sum())} samples used; "
                         "every sample needs a subject")
    return b.astype(str).to_numpy()


def repeated(subj):
    """True if some subject has more than one sample (otherwise the model is the independent model)."""
    return len(set(subj)) < len(subj)


def usable(cells, subj):
    """True if the complete design has both strata: some subject is sampled more than once and the subjects are not a
    function of the cells alone (otherwise the subject variance cannot be told from the residual variance)."""
    if not repeated(subj):
        return False
    D, Z, _, _ = _indicators(np.asarray(cells), np.asarray(subj))
    PZ = Z - D @ ((D.T @ Z) / D.sum(0)[:, None])
    sv = np.linalg.svd(PZ, compute_uv=False)
    mb = int((sv > 1e-8 * max(1.0, sv.max(initial=0.0))).sum())
    return 0 < mb < len(cells) - D.shape[1]


def _indicators(ci, si):
    ck, sk = sorted(set(ci.tolist())), sorted(set(si.tolist()))
    D = (ci[:, None] == np.array(ck)[None, :]).astype(float)
    Z = (si[:, None] == np.array(sk)[None, :]).astype(float)
    return D, Z, ck, sk


def _safe_prior(th, m):
    """fit_prior, or (median, 0 prior df) when fewer than three usable features (no moderation)."""
    th = np.asarray(th, float)
    ok = np.isfinite(th) & (th > 0) & (np.asarray(m) > 0)
    if ok.sum() < 3:
        return (float(np.median(th[ok])) if ok.any() else 1.0), 0.0
    return fit_prior(np.where(ok, th, np.nan), np.where(ok, m, 0))


def _posterior(th, m, prior):
    s0, d0 = prior
    th = np.asarray(th, float)
    m = np.asarray(m, float)
    # a feature without degrees of freedom in this stratum has no estimate: NaN, not the prior value
    if not np.isfinite(d0):
        return np.where(m > 0, s0, np.nan), np.where(m > 0, np.inf, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        post = (d0 * s0 + m * np.where(m > 0, th, 0.0)) / (d0 + m)
    post = np.where(m > 0, post, np.nan)
    return post, np.where(m > 0, d0 + m, np.nan)


def contrast_df(share, nu_w, nu_b):
    """Degrees of freedom of a contrast whose variance has the between-subject share `share` (see the module docstring):
    1 / (max(|s|, s^2) / nu_b + max(|1 - s|, (1 - s)^2) / nu_w). Infinite where both terms vanish."""
    sh = np.asarray(share, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        wb = np.maximum(np.abs(sh), sh * sh)
        ww = np.maximum(np.abs(1.0 - sh), (1.0 - sh) ** 2)
        den = np.where(wb > 0, wb / nu_b, 0.0) + np.where(ww > 0, ww / nu_w, 0.0)
        return np.where(den > 0, 1.0 / den, np.inf)


class SubjectFit:
    """Result of `fit`. M, N (P x J), s2 (P, posterior total variance), df (P, nominal), col {cell: column},
    U and Ub (P x J x J, unit covariance of the cell means and its between-subject part), nu_w and nu_b (P),
    prior (the pair handed to moderated_t), rho (P, fitted within-subject correlation), info (dict)."""

    def __init__(self, **kw):
        self.__dict__.update(kw)

    def sat_df(self, uv, uvb):
        """Degrees of freedom (`contrast_df`, never above Satterthwaite) of contrasts with unit variance `uv` and
        between-subject part `uvb` (arrays, first axis the features)."""
        uv = np.asarray(uv, float)
        uvb = np.asarray(uvb, float)
        shape = (-1,) + (1,) * (uv.ndim - 1)
        nw, nb = self.nu_w.reshape(shape), self.nu_b.reshape(shape)
        with np.errstate(invalid="ignore", divide="ignore"):
            df = contrast_df(uvb / uv, nw, nb)
        return np.where(np.isfinite(uv) & (uv > 0), df, np.nan)

    def contrast_stats(self, e, uv, uvb):
        """(se, df, two-sided P) of the estimates e with unit variance uv and between-subject part uvb."""
        with np.errstate(invalid="ignore", divide="ignore"):
            se = np.sqrt(self.s2.reshape((-1,) + (1,) * (np.ndim(uv) - 1)) * uv)
            df = self.sat_df(uv, uvb)
            p = 2.0 * stats.t.sf(np.abs(e / se), np.where(np.isfinite(df), df, 1e12))
        return se, df, p

    def recovariance(self, own):
        """The cell means of this fit with their covariance under the variance components of `own` (a strata fit of a
        subset of the samples, for example one group): U and Ub of the estimator beta = C X' V^-1 y of this fit when
        Var(y) = sigma_w2(own) I + sigma_b2(own) Z Z', that is C [sigma_w2 X' V^-2 X + sigma_b2 H H'] C with
        H = X' V^-1 Z; its between-subject part is (ms_b*(own) / lambda(own)) C H H' C. s2, nu_w, nu_b, df and the
        prior are those of `own`. With balanced data this is the covariance of the fit of the subset itself."""
        d = self._design
        _, C, Cb = _gls(d["X"], d["cache"], d["P"], d["J"], self.sw2, self.sb2, own.sw2, own.sb2,
                        np.where(own.has_b, own.tb_eff / own.lam, 0.0), means=False)
        with np.errstate(invalid="ignore", divide="ignore"):
            U, Ub = C / own.s2[:, None, None], Cb / own.s2[:, None, None]
        new = dict(self.__dict__)
        new.update(U=U, Ub=Ub, s2=own.s2, df=own.df, nu_w=own.nu_w, nu_b=own.nu_b, prior=own.prior, rho=own.rho,
                   sw2_cov=own.sw2, sb2_cov=own.sb2, info=dict(own.info))
        return SubjectFit(**new)

    def screen_p(self, E, Vu, Vub):
        """P of H0: every entry of the series E (P x K) is zero, with covariance s2 * Vu and between-subject part
        s2 * Vub (P x K x K). The series is rotated to directions that are independent under its covariance; the
        directions whose variance is mostly between-subject give one F, the others one F, each on the smallest
        df (`contrast_df`) of its directions, and the two P values are combined on the chi-square scale. Returns
        (P value, number of entries used)."""
        P, K = E.shape
        fin = np.isfinite(E) & np.isfinite(np.einsum("pkk->pk", Vu))
        k = fin.sum(axis=1)
        out = np.full(P, np.nan)
        pats, inv = np.unique(fin, axis=0, return_inverse=True)
        inv = np.asarray(inv).ravel()
        for pi, pat in enumerate(pats):
            rows = np.where(inv == pi)[0]
            idx = np.where(pat)[0]
            if idx.size == 0:
                continue
            V = Vu[np.ix_(rows, idx, idx)] * self.s2[rows][:, None, None]
            Vb = Vub[np.ix_(rows, idx, idx)] * self.s2[rows][:, None, None]
            e = E[np.ix_(rows, idx)]
            ok = np.isfinite(V).all(axis=(1, 2)) & np.isfinite(Vb).all(axis=(1, 2))
            res = np.full(rows.size, np.nan)
            if ok.any():
                r = np.where(ok)[0]
                try:
                    L = np.linalg.cholesky(V[r])
                except np.linalg.LinAlgError:
                    w_, Q_ = np.linalg.eigh(V[r])
                    L = Q_ * np.sqrt(np.clip(w_, 1e-10 * np.abs(w_).max(axis=1, keepdims=True), None))[:, None, :]
                Li = np.linalg.inv(L)
                Bm = Li @ Vb[r] @ np.transpose(Li, (0, 2, 1))
                sh, Q = np.linalg.eigh(0.5 * (Bm + np.transpose(Bm, (0, 2, 1))))
                # the share is not clipped: in unbalanced designs it can leave [0, 1], and the degrees of freedom of a
                # direction are then those sat_df gives for the same contrast
                z = np.einsum("pji,pj->pi", Q, np.einsum("pij,pj->pi", Li, e[r]))
                nw, nb = self.nu_w[rows][r][:, None], self.nu_b[rows][r][:, None]
                dfj = contrast_df(sh, nw, nb)                # the same rule as for a single contrast
                x = np.zeros(r.size)
                for mask in (sh > BETWEEN_SHARE, sh <= BETWEEN_SHARE):
                    kg = mask.sum(axis=1)
                    Fg = np.where(kg > 0, (z * z * mask).sum(axis=1) / np.maximum(kg, 1), 0.0)
                    dg = np.min(np.where(mask, dfj, np.inf), axis=1)
                    fin_d = np.isfinite(dg)
                    with np.errstate(invalid="ignore", divide="ignore"):
                        pg = np.where(fin_d, stats.f.sf(Fg, np.maximum(kg, 1), np.where(fin_d, dg, 1.0)),
                                      stats.chi2.sf(Fg * kg, np.maximum(kg, 1)))
                        x += np.where(kg > 0, stats.chi2.isf(np.clip(pg, 1e-300, 1.0), np.maximum(kg, 1)), 0.0)
                res[r] = stats.chi2.sf(x, idx.size)
            out[rows] = res
        return out, k


def _patterns(X):
    obs = ~np.isnan(X)
    pats, inv = np.unique(obs, axis=0, return_inverse=True)
    return obs, pats, np.asarray(inv).ravel()


def _gls(X, cache, P, J, sw2, sb2, cw2, cb2, bscale, means=True, quad=False):
    """Generalised least squares per feature under V = sw2 I + sb2 Z Z' (the weights), with the covariance of the
    estimator under cw2 I + cb2 Z Z' (the variance model; equal to the weights for a fit's own covariance).
    Returns (M, C, Cb): the cell means (P x J; None with means=False), their covariance (P x J x J) and
    bscale * C H H' C, the part of the covariance that scales with the between mean square. With quad=True a fourth
    value, the weighted residual sum of squares r' V^-1 r (P), is returned (the comparison fit)."""
    M = np.full((P, J), np.nan) if means else None
    C_ = np.full((P, J, J), np.nan)
    Cb_ = np.full((P, J, J), np.nan)
    Qd = np.full(P, np.nan) if quad else None
    for c in cache:
        if c is None:
            continue
        rows_all, S, D, Z, cp, sp, nk = c
        Q = Z.T @ D                                   # subjects x cells: samples of subject s in cell k
        ns = Z.sum(0)
        for c0 in range(0, rows_all.size, _CHUNK):
            rows = rows_all[c0:c0 + _CHUNK]
            w2, b2 = sw2[rows], sb2[rows]
            good = np.isfinite(w2) & (w2 > 0) & np.isfinite(b2)
            if means and (~good).any():               # no variance estimate: the plain cell means, as without the option
                M[np.ix_(rows[~good], cp)] = ((D.T @ X[np.ix_(rows[~good], S)].T) / nk[:, None]).T
            if not good.any():
                continue
            rows, w2, b2 = rows[good], w2[good], b2[good]
            den = w2[:, None] + ns[None, :] * b2[:, None]              # F x S'
            a = b2[:, None] / den
            A = (np.diag(nk)[None] - np.einsum("fs,sk,sl->fkl", a, Q, Q, optimize=True)) / w2[:, None, None]
            C = np.linalg.inv(A)
            if means or quad:
                Y = X[np.ix_(rows, S)].T
                bvec = ((D.T @ Y).T - np.einsum("fs,sk,fs->fk", a, Q, (Z.T @ Y).T, optimize=True)) / w2[:, None]
                Mh = np.einsum("fkl,fl->fk", C, bvec)
                if means:
                    M[np.ix_(rows, cp)] = Mh
                if quad:
                    r = Y - D @ Mh.T
                    Qd[rows] = (np.sum(r * r, axis=0) - np.sum(a * (Z.T @ r).T ** 2, axis=1)) / w2
            H = Q.T[None, :, :] / den[:, None, :]                         # F x K' x S': X' V^-1 Z
            CH = C @ H
            HH = CH @ np.transpose(CH, (0, 2, 1))
            cw, cb = cw2[rows], cb2[rows]
            if cw is w2 or (np.array_equal(cw, w2, equal_nan=True) and np.array_equal(cb, b2, equal_nan=True)):
                Cv = C
            else:
                # X' V^-2 X = (D - sum_s (2 a_s - n_s a_s^2) q_s q_s') / sw2^2
                c2 = 2.0 * a - ns[None, :] * a * a
                A2 = (np.diag(nk)[None] - np.einsum("fs,sk,sl->fkl", c2, Q, Q, optimize=True)) / (w2 * w2)[:, None, None]
                Cv = cw[:, None, None] * (C @ A2 @ C) + cb[:, None, None] * HH
            C_[np.ix_(rows, cp, cp)] = Cv
            Cb_[np.ix_(rows, cp, cp)] = bscale[rows][:, None, None] * HH
    return (M, C_, Cb_, Qd) if quad else (M, C_, Cb_)


def fit(X, cells, subj, model="strata", rho=None):
    """Subject fit of features x samples X (NaN = missing) with cell labels `cells` and subject labels `subj`.
    model: "strata" or "robust" (the same fit; "robust" differs in the tests of one time point, which the test
    functions run), or "consensus", the comparison fit (limma duplicateCorrelation; `rho` fixes its correlation, None estimates
    it). Returns a SubjectFit (see the module docstring)."""
    if model not in FIT_MODELS:
        raise ValueError(f"model must be one of {FIT_MODELS}")
    X = np.asarray(X, float)
    P, n = X.shape
    cells = np.asarray(cells)
    keys = sorted(set(cells.tolist()))
    col = {k: j for j, k in enumerate(keys)}
    J = len(keys)
    ci = np.array([col[c] for c in cells.tolist()])
    slev = sorted(set(np.asarray(subj).tolist()))
    sidx = {s: j for j, s in enumerate(slev)}
    si = np.array([sidx[s] for s in np.asarray(subj).tolist()])
    obs, pats, inv = _patterns(X)
    N = np.zeros((P, J))
    for j in range(J):
        N[:, j] = obs[:, ci == j].sum(axis=1)

    # ---- pass 1: the two mean squares of each feature
    th_w = np.full(P, np.nan); th_b = np.full(P, np.nan)
    m_w = np.zeros(P); m_b = np.zeros(P); lam = np.full(P, np.nan)
    th_t = np.full(P, np.nan); m_t = np.zeros(P)        # the pooled residual variance and its df (all directions)
    single = np.zeros(P, bool)                          # features whose observed samples have one stratum only
    cache = []
    for pi, pat in enumerate(pats):
        rows = np.where(inv == pi)[0]
        S = np.where(pat)[0]
        if S.size == 0:
            cache.append(None)
            continue
        D, Z, cp, sp = _indicators(ci[S], si[S])
        nk = D.sum(0)
        m = S.size - D.shape[1]
        Y = X[np.ix_(rows, S)].T
        R = Y - D @ ((D.T @ Y) / nk[:, None])
        SS = np.sum(R * R, axis=0)
        PZ = Z - D @ ((D.T @ Z) / nk[:, None])
        Uz, sv, _ = np.linalg.svd(PZ, full_matrices=False)
        keep = sv > 1e-8 * max(1.0, sv.max(initial=0.0))
        mb = int(keep.sum())
        mw = m - mb
        cache.append((rows, S, D, Z, cp, sp, nk))
        if m <= 0:
            continue
        th_t[rows], m_t[rows] = SS / m, m
        if mb > 0 and mw > 0:
            ub = Uz[:, keep].T @ R
            SSb = np.sum(ub * ub, axis=0)
            th_b[rows] = SSb / mb
            th_w[rows] = np.clip(SS - SSb, 0.0, None) / mw
            m_b[rows], m_w[rows] = mb, mw
            lam[rows] = float(np.mean(sv[keep] ** 2))
        else:
            # one stratum only for this pattern (for example every subject observed once): the residual mean square
            # estimates the total variance. The feature is fitted as independent samples with that variance, moderated
            # by the prior of the pooled residual variance, and stays out of the fit of the within-subject prior
            single[rows] = True

    has_b = m_b > 0
    info = dict(model=model, n_subjects=len(slev))
    design = dict(X=X, cache=cache, P=P, J=J)
    if model in STRATA:
        pw = _safe_prior(th_w, m_w)
        pb = _safe_prior(np.where(has_b, th_b, np.nan), m_b)
        tw, nu_w = _posterior(th_w, m_w, pw)
        if single.any():
            pt = _safe_prior(th_t, m_t)
            tt, nu_t = _posterior(th_t, m_t, pt)
            tw, nu_w = np.where(single, tt, tw), np.where(single, nu_t, nu_w)
            info.update(prior_total=pt, features_one_stratum=int(single.sum()))
        tb, nu_b = _posterior(np.where(has_b, th_b, np.nan), m_b, pb)
        # the between mean square that is used: not below the within mean square (sigma_b2 = 0 there). The between-
        # subject part of every contrast still scales with it and keeps nu_b
        with np.errstate(invalid="ignore"):
            tb_eff = np.where(has_b, np.fmax(tb, tw), np.nan)
        with np.errstate(invalid="ignore", divide="ignore"):
            sb2 = np.where(has_b, (tb_eff - tw) / lam, 0.0)
        sb2 = np.where(np.isfinite(sb2), np.clip(sb2, 0.0, None), 0.0)
        sw2 = np.asarray(tw, float)
        nu_b = np.where(has_b, nu_b, np.inf)
        info.update(prior_within=pw, prior_between=pb)
        with np.errstate(invalid="ignore", divide="ignore"):
            a_b = np.where(has_b, tb_eff / lam, 0.0)                    # s2 = a_w + a_b, the two mean-square parts
        M, C, Cb = _gls(X, cache, P, J, sw2, sb2, sw2, sb2, a_b)
        s2 = sw2 + sb2
        s2 = np.where(np.isfinite(C).any(axis=(1, 2)), s2, np.nan)
        with np.errstate(invalid="ignore", divide="ignore"):
            U, Ub = C / s2[:, None, None], Cb / s2[:, None, None]
            df = contrast_df(a_b / s2, nu_w, nu_b)                      # nominal df of the total variance
        df = np.where(np.isfinite(s2), np.minimum(df, DF_CAP), 0.0)
        s2 = np.where(df > 0, s2, np.nan)
        prior = (1.0, 0.0)                                              # s2 is already the posterior variance
        with np.errstate(invalid="ignore", divide="ignore"):
            rho_g = np.where(s2 > 0, sb2 / s2, np.nan)
        info.update(median_correlation=float(np.nanmedian(rho_g)) if np.isfinite(rho_g).any() else float("nan"),
                    share_no_subject_variance=float(np.mean(sb2[np.isfinite(s2)] == 0)) if np.isfinite(s2).any() else float("nan"))
        return SubjectFit(M=M, N=N, s2=s2, df=df, col=col, U=U, Ub=Ub, nu_w=np.asarray(nu_w, float),
                          nu_b=np.asarray(nu_b, float), prior=prior, rho=rho_g, model=model, info=info,
                          sw2=sw2, sb2=sb2, tb_eff=tb_eff, lam=lam, has_b=has_b, _design=design)
    # ---- the comparison fit: one correlation for all features (limma duplicateCorrelation)
    with np.errstate(invalid="ignore", divide="ignore"):
        sbr = (th_b - th_w) / lam
        rg = sbr / (sbr + th_w)
    okr = has_b & np.isfinite(rg)
    rho_c = 0.0
    if okr.any():
        rho_c = float(np.tanh(stats.trim_mean(np.arctanh(np.clip(rg[okr], -0.99, 0.99)), TRIM)))
    if rho is not None:
        rho_c = float(rho)
    rho_c = min(max(rho_c, 0.0), 0.99)
    sw2 = np.full(P, 1.0 - rho_c)
    sb2 = np.full(P, rho_c)
    info.update(consensus_correlation=rho_c)
    M, U, _, quad = _gls(X, cache, P, J, sw2, sb2, sw2, sb2, np.zeros(P), quad=True)
    df = np.zeros(P)
    for c in cache:
        if c is not None:
            df[c[0]] = c[1].size - c[2].shape[1]
    with np.errstate(invalid="ignore", divide="ignore"):
        s2 = np.where(df > 0, quad / df, np.nan)
    prior = fit_prior(s2, df)
    dtot = df + prior[1]
    return SubjectFit(M=M, N=N, s2=s2, df=df, col=col, U=U, Ub=np.zeros_like(U), nu_w=dtot, nu_b=dtot, prior=prior,
                      rho=np.full(P, rho_c), model=model, info=info, sw2=sw2, sb2=sb2, _design=design)


def residuals(X, fitobj, cells):
    """Marginal residuals y - fitted cell mean (features x samples)."""
    return np.asarray(X, float) - fitobj.M[:, [fitobj.col[c] for c in np.asarray(cells).tolist()]]


def subjects_per_group(subj, groups):
    """The smallest number of distinct subjects over the groups (`groups`: one label per sample)."""
    subj, groups = np.asarray(subj), np.asarray(groups)
    return min(len(set(subj[groups == g].tolist())) for g in sorted(set(groups.tolist())))


def warn_few_subjects(subject_col, n, stacklevel=3):
    """SubjectWarning if the smallest group has fewer than FEW_SUBJECTS subjects. The calls are returned."""
    if n < FEW_SUBJECTS:
        warnings.warn(f"subject_col {subject_col!r}: the smallest group has {n} subjects; with fewer than "
                      f"{FEW_SUBJECTS} subjects per group the calls are provisional.",
                      SubjectWarning, stacklevel=stacklevel)


def check_model(model):
    """The private keyword `_subject_model` of the test functions names a model of MODELS."""
    if model not in MODELS:
        raise ValueError(f"the model of the subject fit must be one of {MODELS}")


def warn_not_repeated(subject_col, stacklevel=3):
    warnings.warn(f"subject_col {subject_col!r}: the subject variance cannot be separated from the residual variance "
                  "(every subject is sampled once, or the subjects are a function of the group x time cells), so the "
                  "model is the independent model and the analysis runs without subject_col.",
                  SubjectWarning, stacklevel=stacklevel)
