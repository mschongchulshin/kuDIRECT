"""Features constant or unmeasured within a genotype, dropped before every test of the influenza analysis.

Before a test, a feature is dropped when, among the samples of a genotype that the test reads, it has no finite value
(unmeasured) or all its finite values are equal (constant: the largest and the smallest finite value differ by less
than TOL). The separate analyses and the joint analysis of a genotype read the samples of that genotype. The effect
modification test and the order of one feature between layers for the dose x genotype interaction read both
genotypes, so a feature is dropped when it is constant or unmeasured in either genotype. Such a feature carries no
information on the dose within the genotype: an RNA gene without reads in every sample of the genotype, a metabolite
feature never measured in the genotype. Left in, it enters the false discovery rate of the test with P = 1. The filter
reads only the values, not the dose or day labels.

run_influenza.py sets KUDIRECT_FLU_CONSTANT to "drop" (the default: the filter is applied) or to "keep" (option
--keep-constant: every feature is kept, as in the analysis without the filter). In both modes keep() counts the
unmeasured and the constant features of every test for the log tables (constant_features.tsv).
"""
import os
import sys

import numpy as np
import pandas as pd

TOL = 1e-9
MODE = os.environ.get("KUDIRECT_FLU_CONSTANT", "drop")
if MODE not in ("drop", "keep"):
    sys.exit(f"KUDIRECT_FLU_CONSTANT must be 'drop' or 'keep', not {MODE!r}")
COLUMNS = ["analysis", "layer", "genotype", "samples", "features", "unmeasured", "constant", "dropped", "tested",
           "filter"]


def status(X):
    """Per feature (row) of X: 'unmeasured' (no finite value in the columns of X), 'constant' (finite values that differ
    by less than TOL) or '' (two or more distinct values)."""
    A = X.to_numpy(float)
    fin = np.isfinite(A)
    anyv = fin.any(axis=1)
    hi = np.where(fin, A, -np.inf).max(axis=1) if A.shape[1] else np.full(len(X), -np.inf)
    lo = np.where(fin, A, np.inf).min(axis=1) if A.shape[1] else np.full(len(X), np.inf)
    out = np.full(len(X), "", dtype=object)
    with np.errstate(invalid="ignore"):
        out[anyv & (hi - lo < TOL)] = "constant"
    out[~anyv] = "unmeasured"
    return pd.Series(out, index=X.index)


def keep(X, column_sets, analysis, layer, genotype, log=None):
    """Boolean Series over the rows of X: True for the features kept for a test that reads the columns in column_sets
    (one list of columns per genotype). A feature unmeasured or constant within any of the sets is dropped (with
    KUDIRECT_FLU_CONSTANT=keep nothing is dropped). With a list `log`, one row of counts is appended to it."""
    st = [status(X.loc[:, list(c)]) for c in column_sets]
    unmeasured = np.logical_or.reduce([s.eq("unmeasured").to_numpy() for s in st])
    flagged = np.logical_or.reduce([s.ne("").to_numpy() for s in st])
    k = pd.Series(~flagged if MODE == "drop" else np.ones(len(X), bool), index=X.index)
    if log is not None:
        log.append(dict(analysis=analysis, layer=layer, genotype=genotype, samples=sum(len(c) for c in column_sets),
                        features=len(X), unmeasured=int(unmeasured.sum()), constant=int((flagged & ~unmeasured).sum()),
                        dropped=int((~k).sum()), tested=int(k.sum()), filter=MODE))
    return k


def keep_by_layer(X, layer_of, column_sets, analysis, genotype, log=None):
    """keep() for a joint matrix: the same filter, with one log row per layer (layer_of: the layer of every row of X)."""
    parts = [keep(X.loc[layer_of.index[layer_of.values == n]], column_sets, analysis, n, genotype, log)
             for n in pd.unique(layer_of.values)]
    k = pd.concat(parts).reindex(X.index)
    assert k.notna().all()
    return k.astype(bool)


def table(log):
    return pd.DataFrame(log, columns=COLUMNS)
