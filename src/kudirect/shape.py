# -*- coding: utf-8 -*-
"""Descriptive summaries of the persistence ratio and of steady-state differences.

persistence_contrast compares, across sets of modules, how often the difference persistence ratio lies below a
threshold, and computes a module relabelling P value. plateau_flags and plateau summarise the steadiness
of a time series and the difference at which it settles.
"""
import itertools
from math import comb

import numpy as np
import pandas as pd

from .core import _nanmean_rows


# --------------------------------------------------------------------------- persistence contrast
def _relabellings(G, k, max_relabellings, seed):
    total = comb(G, k)
    if total <= max_relabellings:
        RL = np.zeros((total, G), bool)
        for r, c in enumerate(itertools.combinations(range(G), k)):
            RL[r, list(c)] = True
        return RL, True
    rng = np.random.default_rng(seed)
    RL = np.zeros((max_relabellings, G), bool)
    for r in range(max_relabellings):
        RL[r, rng.choice(G, k, replace=False)] = True
    return RL, False


def _delta(num, den, labs_b):
    """Pooled rate of side A minus pooled rate of side B, for every row of labs_b (True = B)."""
    R = np.atleast_2d(labs_b).astype(float)
    nb, db = R @ num, R @ den
    na, da = num.sum() - nb, den.sum() - db
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where((da > 0) & (db > 0), na / np.where(da > 0, da, np.nan)
                        - nb / np.where(db > 0, db, np.nan), np.nan)


def persistence_contrast(res, module_of, side_of, sides, threshold=0.5,
                         min_members=3, min_divergence=2, modules=None, key="label",
                         max_relabellings=20000, seed=0):
    """Module-level contrast in how often the difference falls below a share of its largest value by the last time
    point, with an exact or Monte Carlo relabelling p.

    res        : `test_intervention()` output (needs `divergence_call` and `difference_persistence_ratio`)
    module_of  : mapping feature key -> module name (features mapped to no module are ignored)
    side_of    : mapping module name -> one of the two names in `sides`
    sides      : (A, B); delta = rate of A - rate of B, rates pooled over the features with the call "divergence"
                 of each side's modules
    threshold  : a feature with the call "divergence" is counted when |difference_persistence_ratio| < threshold,
                 an effect-size ratio whose expectation does not depend on the number of replicates
    min_members, min_divergence : a module enters with >= min_members features mapped in `res`
                 and >= min_divergence of them with the call "divergence" -- unless `modules` lists them explicitly
                 (use that to apply one filter across several analyses, for example two results)
    key        : "label" (use res["label"]) or "index"

    A feature with the call "divergence" whose difference_persistence_ratio is not estimable (its difference at the
    last time point is missing) counts in its module's denominator as not below the threshold.

    The p-value is two-sided over all C(G, k) assignments of the G modules to sides with k on
    side B (exact when C(G, k) <= max_relabellings, Monte Carlo otherwise).

    Monte Carlo P uses (b+1)/(B+1); exhaustive P remains b/B.
    Returns a dict: delta, p, n_relabellings, exact, modules, side_B (bool per module), threshold, definition
    ("ratio", the name of the rule above) and `table`, a per-module DataFrame (side, members, divergence,
    below_threshold, rate).
    """
    A, B = sides
    keys = res["label"] if (key == "label" and "label" in res) else pd.Series(res.index,
                                                                                index=res.index)
    mod = keys.map(lambda k: module_of.get(k)).to_numpy(dtype=object)
    diverged = (res["divergence_call"] == "divergence").to_numpy()
    ratio = res["difference_persistence_ratio"].to_numpy(float)
    below = np.abs(np.nan_to_num(ratio, nan=np.inf)) < threshold

    if modules is None:
        cand = sorted({m for m in mod if m is not None and side_of.get(m) in (A, B)})
        modules = [m for m in cand if (mod == m).sum() >= min_members
                   and ((mod == m) & diverged).sum() >= min_divergence]
    modules = list(modules)
    rows = []
    for m in modules:
        k = (mod == m) & diverged
        rows.append(dict(module=m, side=side_of[m], members=int((mod == m).sum()),
                         divergence=int(k.sum()), below_threshold=int((k & below).sum())))
    tab = pd.DataFrame(rows, columns=["module", "side", "members", "divergence", "below_threshold"])
    with np.errstate(invalid="ignore", divide="ignore"):
        tab["rate"] = tab["below_threshold"] / tab["divergence"].where(tab["divergence"] > 0)
    num, den = tab["below_threshold"].to_numpy(float), tab["divergence"].to_numpy(float)
    labs_b = (tab["side"] == B).to_numpy()
    G, kb = len(tab), int(labs_b.sum())
    out = dict(modules=modules, side_B=labs_b, table=tab, definition="ratio",
               threshold=threshold)
    if G == 0 or kb == 0 or kb == G:
        out.update(delta=np.nan, p=np.nan, n_relabellings=0, exact=True)
        return out
    obs = float(_delta(num, den, labs_b)[0])
    RL, exact = _relabellings(G, kb, max_relabellings, seed)
    st = _delta(num, den, RL)
    fin = np.isfinite(st)
    # Exhaustive enumeration includes the observed assignment; Monte Carlo
    # adds it explicitly, so a resampling P can never be zero.
    b = int(np.sum(np.abs(st[fin]) >= abs(obs) - 1e-12))
    B = int(fin.sum())
    p = ((b / B if exact else (b + 1) / (B + 1))
         if np.isfinite(obs) and B else np.nan)
    out.update(delta=obs, p=p, n_relabellings=int(fin.sum()), exact=exact)
    return out


# --------------------------------------------------------------------------- plateau
PLATEAU_DEFINITIONS = ("settled", "max_referenced")


def plateau_flags(difference, scale, tail=3, hold=0.80, drift=0.20, snr=2.0, definition="settled"):
    """Does the between-group difference reach and hold a steady state inside the window?

    difference   : features x time points, the signed between-group difference
    scale : per-feature residual sd (the magnitude requirement's unit)
    reach    R = max_t |difference(t)|
    FLAT       |difference(last) - difference(last - tail + 1)| <= drift * R   -- it has stopped moving
    ABOVE      R >= snr * scale                                  -- and the difference was real
    HELD       |difference(last)| >= hold * R                           -- still near its own maximum
    settled_ratio = difference(last) / difference at its largest (signed; 1 = at its peak, 0 = back at zero)

    definition="settled" (default): plateau = FLAT & ABOVE. An interior peak that settles at a
        lower level passes, and so does a difference that settles at zero; `settled_ratio` says which.
    definition="max_referenced":
        plateau = HELD & FLAT & ABOVE. Fails every interior peak by construction.

    Descriptive outputs: plateau,
    held, flat, above, reach and settled_ratio.
    Returns a DataFrame (one row per feature) with reach, held, flat, above, settled_ratio,
    plateau.
    """
    if definition not in PLATEAU_DEFINITIONS:
        raise ValueError(f"definition must be one of {PLATEAU_DEFINITIONS}")
    G = np.asarray(difference, float)
    sc = np.asarray(scale, float)
    T = G.shape[1]
    A = np.abs(G)
    fin = np.isfinite(A).any(axis=1)
    R = np.full(G.shape[0], np.nan)
    R[fin] = np.nanmax(A[fin], axis=1)
    k = np.argmax(np.where(np.isfinite(A), A, -1.0), axis=1)
    last = G[:, -1]
    back = G[:, -min(tail, T)]
    with np.errstate(invalid="ignore", divide="ignore"):
        held = np.abs(last) >= hold * R
        flat = np.abs(last - back) <= drift * R
        above = R >= snr * sc
        gpk = G[np.arange(G.shape[0]), k]
        ratio = np.where(fin & (gpk != 0), last / gpk, np.nan)
    pl = (held & flat & above) if definition == "max_referenced" else (flat & above)
    return pd.DataFrame(dict(reach=R, held=held, flat=flat, above=above,
                             settled_ratio=ratio, plateau=pl))


def plateau(matrix, meta, group_col, control, intervention, time_col="day", min_reps=2, tail=3, hold=0.80,
            drift=0.20, snr=2.0, definition="settled", batch_col=None):
    """`plateau_flags` on the intervention-minus-control difference of a `test_intervention()`-style contrast.

    Uses the same usable time points as `test_intervention()` (>= min_reps in both groups). The scale is the
    residual sd pooled over all of the contrast's cells, per feature. With batch_col (a column of `meta`) the differences
    are those of the cell coefficients of the model with the batch dummies at the average batch and the scale is the
    residual sd of that model (n - rank df); a batch that cannot be separated from the cells raises a ValueError.
    Returns the
    `plateau_flags` DataFrame indexed like `matrix`, with `.attrs["time_points"]`.
    """
    meta = meta.loc[[s for s in matrix.columns if s in meta.index]]
    meta = meta[meta[group_col].isin([control, intervention])]
    counts = meta.groupby([time_col, group_col]).size().unstack(fill_value=0)
    times = sorted(t for t in counts.index
                   if counts.loc[t].get(control, 0) >= min_reps and counts.loc[t].get(intervention, 0) >= min_reps)
    if len(times) < 3:
        raise ValueError(f"only {len(times)} usable time points")
    X = matrix[meta.index].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    if batch_col is not None:
        from . import batch as _batch
        meta = meta[meta[time_col].isin(times)]
        X = matrix[meta.index].apply(pd.to_numeric, errors="coerce").to_numpy(float)
        cells = (meta[group_col].astype(str) + "@" + meta[time_col].astype(str)).to_numpy()
        M, _, s2, df_, col, _ = _batch.cell_fit(X, cells, _batch.batch_labels(meta, batch_col), batch_col)
        differences = [M[:, col[f"{intervention}@{t}"]] - M[:, col[f"{control}@{t}"]] for t in times]
        out = plateau_flags(np.column_stack(differences), np.sqrt(s2), tail=tail, hold=hold, drift=drift, snr=snr,
                            definition=definition)
        out.index = matrix.index
        out.attrs["time_points"] = times
        out.attrs["definition"] = definition
        return out
    differences, SS, df = [], np.zeros(X.shape[0]), np.zeros(X.shape[0])
    for t in times:
        mu = {}
        for g in (control, intervention):
            j = ((meta[time_col] == t) & (meta[group_col] == g)).to_numpy()
            v = X[:, j]
            mu[g] = _nanmean_rows(v)              # a cell with no value: NaN
            r = v - mu[g][:, None]
            SS += np.nansum(r * r, axis=1)
            df += np.maximum(np.sum(~np.isnan(v), axis=1) - 1, 0)
        differences.append(mu[intervention] - mu[control])
    with np.errstate(invalid="ignore", divide="ignore"):
        sd = np.sqrt(np.where(df > 0, SS / df, np.nan))
    out = plateau_flags(np.column_stack(differences), sd, tail=tail, hold=hold, drift=drift, snr=snr,
                        definition=definition)
    out.index = matrix.index
    out.attrs["time_points"] = times
    out.attrs["definition"] = definition
    return out
