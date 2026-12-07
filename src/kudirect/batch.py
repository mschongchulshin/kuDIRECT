# -*- coding: utf-8 -*-
"""Batch-adjusted cell means (`batch_col`).

With a batch column the cell means of a feature are not the plain group x time averages but the cell coefficients of the
linear model with one coefficient per cell and treatment-coded batch dummies (limma: ~ 0 + cell + batch, which is
~ 0 + group:time + batch for two groups; with a second intervention a cell is level x group x time), evaluated at
the sample-weighted average batch, so that the levels stay on the data scale. The residual variance and its degrees of
freedom, n - rank(X), go into the same empirical Bayes prior fit as without a batch. Every standard error is the
moderated variance times the quadratic form c' U c of the unit covariance U = A (X'X)^-1 A' of the cell means, where A
maps the coefficients to the cell means; with no batch U is diag(1/n) and the formulas reduce to independent cell means.

Features with missing values are fitted on their own observed samples (one fit per pattern of missing samples). A feature
whose observed samples do not separate the batch from the cells gets missing means and variance (the call then
reads as for any feature without data).
"""
import numpy as np

CONFOUNDED = ("batch_col {col!r} cannot be separated from the groups and time points: the batch is constant within "
              "every cell it occurs in, or is otherwise a linear combination of the cells, so the design with one "
              "coefficient per cell and the batch has rank {rank} for {ncol} coefficients{where}. Add samples of "
              "another batch to some cells, or drop batch_col.")


def batch_labels(meta, batch_col, index=None):
    """The batch of each sample (strings), in the order of `index` (default the rows of meta). Missing values raise."""
    if batch_col not in meta.columns:
        raise ValueError(f"batch_col {batch_col!r} is not a column of meta")
    b = meta[batch_col] if index is None else meta.loc[index, batch_col]
    if b.isna().any():
        raise ValueError(f"batch_col {batch_col!r} has missing values in {int(b.isna().sum())} samples used; "
                         "every sample needs a batch")
    return b.astype(str).to_numpy()


def _design(ci, bi, cells, levels):
    """Design of the samples: one indicator per cell in `cells`, then treatment-coded dummies of `levels[1:]`."""
    n = len(ci)
    D = np.zeros((n, len(cells) + max(len(levels) - 1, 0)))
    for k, c in enumerate(cells):
        D[ci == c, k] = 1.0
    for k, lv in enumerate(levels[1:]):
        D[bi == lv, len(cells) + k] = 1.0
    return D


def check_separable(cells, batch, col_name, where=""):
    """Raise ValueError if the batch cannot be separated from the cells (rank of the full design)."""
    keys = sorted(set(cells))
    ci = np.array([keys.index(c) for c in cells])
    lv = sorted(set(batch))
    bi = np.array([lv.index(b) for b in batch])
    D = _design(ci, bi, list(range(len(keys))), list(range(len(lv))))
    r = np.linalg.matrix_rank(D)
    if r < D.shape[1]:
        raise ValueError(CONFOUNDED.format(col=col_name, rank=r, ncol=D.shape[1], where=where))
    return len(lv)


def cell_fit(X, cells, batch, col_name="batch", where="", resid=False):
    """Cell means at the average batch, counts, residual variance, residual df and the unit covariance of the means.

    X       : features x samples (NaN = missing)
    cells   : sample -> cell label (array)
    batch   : sample -> batch label (array of strings)
    Returns (M, N, s2, df, col, U): M, N as `_cell_stats` (P x J), s2 and df (P), col {cell: column}, U (P x J x J), the
    covariance of the means in units of the residual variance (NaN for a cell without a value). With resid=True a seventh
    value, the residuals of the fit (features x samples, NaN where missing), is returned.
    """
    X = np.asarray(X, float)
    P, n = X.shape
    keys = sorted(set(cells))
    col = {k: j for j, k in enumerate(keys)}
    J = len(keys)
    ci = np.array([col[c] for c in cells])
    levels = sorted(set(batch))
    bi = np.array([levels.index(b) for b in batch])
    check_separable(cells, batch, col_name, where)
    obs = ~np.isnan(X)
    N = np.zeros((P, J))
    for j in range(J):
        N[:, j] = obs[:, ci == j].sum(axis=1)
    M = np.full((P, J), np.nan)
    U = np.full((P, J, J), np.nan)
    s2 = np.full(P, np.nan)
    df = np.zeros(P)
    RES = np.full((P, n), np.nan) if resid else None
    pats, inv = np.unique(obs, axis=0, return_inverse=True)
    inv = np.asarray(inv).ravel()
    for pi, pat in enumerate(pats):
        rows = np.where(inv == pi)[0]
        S = np.where(pat)[0]
        if S.size == 0:
            continue
        cp = sorted(set(ci[S]))
        lp = sorted(set(bi[S]))
        D = _design(ci[S], bi[S], cp, lp)
        p = D.shape[1]
        if np.linalg.matrix_rank(D) < p:
            continue                                          # this feature's observed samples do not separate the batch
        G = np.linalg.inv(D.T @ D)
        Y = X[np.ix_(rows, S)].T                              # |S| x |rows|
        B = G @ (D.T @ Y)                                     # p x |rows|
        R = Y - D @ B
        SS = np.sum(R * R, axis=0)
        if resid:
            RES[np.ix_(rows, S)] = R.T
        d = S.size - p
        # average batch of the observed samples: dummy columns of the levels after the first present one
        bbar = np.array([np.mean(bi[S] == lv) for lv in lp[1:]])
        A = np.zeros((len(cp), p))
        A[np.arange(len(cp)), np.arange(len(cp))] = 1.0
        if bbar.size:
            A[:, len(cp):] = bbar[None, :]
        M[np.ix_(rows, cp)] = (A @ B).T
        Uc = A @ G @ A.T
        for a, ca in enumerate(cp):
            for b, cb in enumerate(cp):
                U[rows, ca, cb] = Uc[a, b]
        df[rows] = d
        if d > 0:
            s2[rows] = SS / d
    s2[df <= 0] = np.nan
    if resid:
        return M, N, s2, df, col, U, RES
    return M, N, s2, df, col, U


def unit_cov(U, plus, minus=None):
    """Unit covariance (P x K x K) of the series c_k'M with c_k = e_plus[k] - e_minus[k] (minus: one column or a list)."""
    P, J, _ = U.shape
    plus = list(plus)
    K = len(plus)
    C = np.zeros((K, J))
    C[np.arange(K), plus] = 1.0
    if minus is not None:
        m = [minus] * K if np.isscalar(minus) else list(minus)
        C[np.arange(K), m] -= 1.0
    return np.einsum("ki,pij,lj->pkl", C, U, C, optimize=True)


def unit_var(U, plus, minus):
    """Unit variance of e_plus - e_minus per feature (`plus`, `minus` column indices)."""
    return U[:, plus, plus] + U[:, minus, minus] - 2.0 * U[:, plus, minus]


def quad_form(E, Vu, scale):
    """e' V^-1 e / k per row over the finite entries of E, with V = scale * Vu (the F of the contrasts, as limma's eBayes).
    Returns (F, k)."""
    P, K = E.shape
    fin = np.isfinite(E) & np.isfinite(np.einsum("pkk->pk", Vu))
    F = np.full(P, np.nan)
    k = fin.sum(axis=1)
    pats, inv = np.unique(fin, axis=0, return_inverse=True)
    inv = np.asarray(inv).ravel()
    for pi, pat in enumerate(pats):
        rows = np.where(inv == pi)[0]
        idx = np.where(pat)[0]
        if idx.size == 0:
            continue
        V = Vu[np.ix_(rows, idx, idx)] * scale[rows][:, None, None]
        e = E[np.ix_(rows, idx)]
        ok = np.isfinite(V).all(axis=(1, 2)) & np.isfinite(scale[rows])
        out = np.full(rows.size, np.nan)
        if ok.any():
            try:
                z = np.linalg.solve(V[ok], e[ok][..., None])[..., 0]
            except np.linalg.LinAlgError:
                z = np.stack([np.linalg.pinv(v) @ x for v, x in zip(V[ok], e[ok])])
            out[ok] = np.sum(e[ok] * z, axis=1) / idx.size
        F[rows] = out
    return F, k


def draw_factor(Uab):
    """A factor L (P x m x m) with L L' = Uab, by Cholesky or, where that fails, the symmetric square root.
    Rows with missing entries (a cell without a value) get the identity: their centres are missing as well."""
    Uab = np.array(Uab, float)
    bad = ~np.isfinite(Uab).all(axis=(1, 2))
    m = Uab.shape[1]
    Uab[bad] = np.eye(m)
    try:
        return np.linalg.cholesky(Uab)
    except np.linalg.LinAlgError:
        w, V = np.linalg.eigh(Uab)
        return V * np.sqrt(np.clip(w, 0, None))[:, None, :]
