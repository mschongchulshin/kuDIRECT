# -*- coding: utf-8 -*-
"""Batch-adjusted contrasts, variance and resampling."""
import glob
import os
import shutil
import subprocess
import warnings

import numpy as np
import pandas as pd
import pytest

import kudirect
from kudirect import calls
from kudirect import test_intervention as intervention_test, test_second_intervention as second_intervention_test
from kudirect import test_order_between_layers as order_test
from kudirect.extra import plateau

warnings.filterwarnings("ignore")

def find_rscript():
    p = os.environ.get("RSCRIPT") or shutil.which("Rscript")
    if p:
        return p
    hits = sorted(glob.glob(r"C:\Program Files\R\R-*\bin\x64\Rscript.exe"))
    return hits[-1] if hits else None


def sim(seed=0, G=150, T=5, nrep=3, shift=1.3, effect=True, aligned=False):
    """Two groups, T time points, nrep replicates; batch 2 holds 2 of 3 case and 1 of 3 control samples, the layout turned
    over at even time points; part of the features have a real group effect from time 3 on."""
    rng = np.random.default_rng(seed)
    s = 0.3 * np.exp(rng.normal(0, 0.3, G))
    m = rng.uniform(6, 10, G)
    eff = np.where(rng.random(G) < 0.3, rng.choice([-1, 1], G) * rng.uniform(1, 4, G) * s, 0.0) if effect else 0 * s
    X, rows = [], []
    for group in ("control", "case"):
        for t in range(1, T + 1):
            for r in range(nrep):
                b2 = (r in (1, 2)) if group == "case" else (r == 2)
                if t % 2 == 0 and r == 0:
                    b2 = not b2
                if aligned and t <= 3:                    # the batch lies entirely in one group at the first time points
                    b2 = group == "case"
                mu = m + (eff * (t >= 3) if group == "case" else 0) + shift * s * b2 + 0.2 * s * t
                X.append(mu + s * rng.standard_normal(G))
                rows.append((f"{group}_{t}_{r}", group, float(t), "b2" if b2 else "b1"))
    X = pd.DataFrame(np.column_stack(X), index=[f"f{i}" for i in range(G)], columns=[r[0] for r in rows])
    meta = pd.DataFrame(rows, columns=["sample", "group", "time", "batch"]).set_index("sample")
    return X, meta


KW = dict(time_col="time", warn_first_time_point=False, n_boot=40, seed=1)


R_CODE = r'''
suppressMessages(library(limma))
a <- commandArgs(TRUE)
X <- as.matrix(read.table(a[1], sep="\t", header=TRUE, row.names=1, check.names=FALSE))
m <- read.table(a[2], sep="\t", header=TRUE, row.names=1, stringsAsFactors=FALSE)
m <- m[colnames(X), ]
cell <- factor(paste(m$group, m$time, sep="@")); batch <- factor(m$batch)
design <- model.matrix(~ 0 + cell + batch); colnames(design) <- sub("^cell", "", colnames(design))
times <- sort(unique(m$time))
cm <- sapply(times, function(t) { v <- rep(0, ncol(design)); names(v) <- colnames(design)
  v[paste0("case@", t)] <- 1; v[paste0("control@", t)] <- -1; v })
fit2 <- eBayes(contrasts.fit(lmFit(X, design), cm), legacy=TRUE)
write.table(data.frame(fit2$coefficients), file=a[3], sep="\t", quote=FALSE, col.names=NA)
write.table(data.frame(fit2$t), file=a[4], sep="\t", quote=FALSE, col.names=NA)
write.table(data.frame(fit2$p.value), file=a[5], sep="\t", quote=FALSE, col.names=NA)
write.table(data.frame(df.total=fit2$df.total), file=a[6], sep="\t", quote=FALSE, col.names=NA)
'''


@pytest.mark.skipif(find_rscript() is None, reason="Rscript with limma is not available")
def test_difference_contrasts_equal_limma(tmp_path):
    try:
        subprocess.run([find_rscript(), "-e", "library(limma)"], check=True, capture_output=True)
    except Exception:
        pytest.skip("limma is not installed")
    X, meta = sim(3, G=200)
    X.to_csv(tmp_path / "X.tsv", sep="\t")
    meta.to_csv(tmp_path / "m.tsv", sep="\t")
    (tmp_path / "l.R").write_text(R_CODE)
    outs = [str(tmp_path / f"{n}.tsv") for n in ("coef", "t", "p", "df")]
    subprocess.run([find_rscript(), str(tmp_path / "l.R"), str(tmp_path / "X.tsv"), str(tmp_path / "m.tsv")] + outs,
                   check=True, capture_output=True)
    coef, t, p, dft = [pd.read_csv(o, sep="\t", index_col=0).to_numpy() for o in outs]
    r = intervention_test(X, meta, "group", "control", "case", batch_col="batch", timing=None, **KW)
    gs = r.attrs["difference_stats"]
    assert np.abs(gs["estimate"] - coef).max() < 1e-6
    assert np.abs(gs["t"] - t).max() < 1e-6
    assert np.abs(gs["p"] - p).max() < 1e-6
    assert np.abs(gs["df"] - dft).max() < 1e-6


# ---------------------------------------------------------------- confounded and bad input
def test_confounded_batch_raises():
    X, meta = sim(0, G=40)
    meta["batch"] = np.where(meta.group == "case", "b2", "b1")                # the batch is the group
    with pytest.raises(ValueError, match="cannot be separated"):
        intervention_test(X, meta, "group", "control", "case", batch_col="batch", **KW)
    meta["batch"] = np.where(meta.time >= 3, "b2", "b1")                      # the batch is a block of time points
    with pytest.raises(ValueError, match="cannot be separated"):
        intervention_test(X, meta, "group", "control", "case", batch_col="batch", **KW)
    meta["batch"] = meta.index.str.replace(r"_\d$", "", regex=True)           # one batch per cell
    with pytest.raises(ValueError, match="cannot be separated"):
        intervention_test(X, meta, "group", "control", "case", batch_col="batch", **KW)


def test_bad_batch_column():
    X, meta = sim(0, G=40)
    with pytest.raises(ValueError, match="not a column"):
        intervention_test(X, meta, "group", "control", "case", batch_col="nope", **KW)
    meta.loc[meta.index[3], "batch"] = np.nan
    with pytest.raises(ValueError, match="missing values"):
        intervention_test(X, meta, "group", "control", "case", batch_col="batch", **KW)


def test_second_intervention_confounded_and_unsupported():
    Y, M2 = sim2()
    M2["bad"] = np.where(M2.geno == "KO", "b2", "b1")
    with pytest.raises(ValueError, match="cannot be separated"):
        second_intervention_test(Y, M2, "dose", "geno", "Low", "High", "WT", "KO", time_col="day", warn_first_time_point=False, batch_col="bad")
    with pytest.raises(ValueError, match="pool_variance"):
        second_intervention_test(Y, M2, "dose", "geno", "Low", "High", "WT", "KO", time_col="day", warn_first_time_point=False, batch_col="batch",
                pool_variance="per_time_point")
    with pytest.raises(ValueError, match="n_perm"):
        second_intervention_test(Y, M2, "dose", "geno", "Low", "High", "WT", "KO", time_col="day", warn_first_time_point=False, batch_col="batch",
                n_perm=3)


# ---------------------------------------------------------------- properties of the construction
def numeric_close(a, b, tol=1e-8):
    assert list(a.columns) == list(b.columns)
    for c in a.columns:
        if a[c].dtype.kind == "f":
            x, y = a[c].to_numpy(), b[c].to_numpy()
            assert np.array_equal(np.isnan(x), np.isnan(y)), c
            ok = np.isfinite(x)
            assert np.allclose(x[ok], y[ok], rtol=tol, atol=tol), c
        else:
            assert a[c].equals(b[c]), c


def test_single_level_batch_changes_nothing():
    X, meta = sim(5, G=120)
    meta["one"] = "x"
    numeric_close(intervention_test(X, meta, "group", "control", "case", pool_variance="all", **KW),
                  intervention_test(X, meta, "group", "control", "case", batch_col="one", **KW))


def test_missing_values_single_level():
    X, meta = sim(6, G=120)
    meta["one"] = "x"
    rng = np.random.default_rng(0)
    for g in range(0, 120, 4):
        X.iloc[g, rng.integers(0, X.shape[1])] = np.nan
    numeric_close(intervention_test(X, meta, "group", "control", "case", pool_variance="all", **KW),
                  intervention_test(X, meta, "group", "control", "case", batch_col="one", **KW))


def test_shift_of_a_batch_changes_nothing():
    X, meta = sim(7, G=120)
    X2 = X.copy()
    X2.loc[:, (meta.batch == "b2").to_numpy()] += 5.0
    a = intervention_test(X, meta, "group", "control", "case", batch_col="batch", **KW)
    b = intervention_test(X2, meta, "group", "control", "case", batch_col="batch", **KW)
    assert np.allclose(a.attrs["difference_stats"]["t"], b.attrs["difference_stats"]["t"], atol=1e-8)
    assert calls(a).equals(calls(b))


def test_batch_removes_a_difference_made_by_the_batch():
    # no group effect and a large batch effect that lies entirely in one group at three of five time points (the other two
    # time points mix the batches within the cells, which is what separates the batch from the groups)
    X, meta = sim(8, G=300, shift=4.0, effect=False, aligned=True)
    a = intervention_test(X, meta, "group", "control", "case", **KW)
    b = intervention_test(X, meta, "group", "control", "case", batch_col="batch", **KW)
    assert (a.divergence_call == "divergence").sum() > 50
    assert (b.divergence_call == "divergence").sum() <= 3


def test_missing_values_and_outputs_shape():
    X, meta = sim(9, G=100)
    X.iloc[0, 3] = np.nan
    X.iloc[1, :6] = np.nan                                       # a feature missing a whole cell: still returned
    r = intervention_test(X, meta, "group", "control", "case", batch_col="batch", **KW)
    assert len(r) == 100 and r.attrs["batch_col"] == "batch" and r.attrs["batch_levels"] == ["b1", "b2"]
    assert set(calls(r).columns) == set(kudirect.CALL_COLUMNS["test_intervention"])


# Batch adjustment for the effect modification test, plateaus and layer order
def sim2(seed=1, G=80):
    rng = np.random.default_rng(seed)
    s = 0.3 * np.exp(rng.normal(0, 0.3, G))
    mu = rng.uniform(6, 10, G)
    rows, Y = [], []
    for g in ("WT", "KO"):
        for dz in ("Low", "High"):
            for t in range(1, 5):
                for r in range(4):
                    b2 = (r % 2 == 1) if (g == "WT") == (dz == "High") else (r == 3)
                    eff = 1.5 * s * (t >= 2) * (dz == "High") * (1.0 if g == "WT" else 2.0)
                    Y.append(mu + eff + 0.8 * s * b2 + s * rng.standard_normal(G))
                    rows.append((f"{g}{dz}{t}{r}", g, dz, float(t), "b2" if b2 else "b1"))
    Y = pd.DataFrame(np.column_stack(Y), index=[f"f{i}" for i in range(G)], columns=[r[0] for r in rows])
    M2 = pd.DataFrame(rows, columns=["sample", "geno", "dose", "day", "batch"]).set_index("sample")
    return Y, M2


def test_second_intervention_single_level_batch_equals_none_and_batch_is_used():
    Y, M2 = sim2()
    M2["one"] = "x"
    kw = dict(time_col="day", warn_first_time_point=False, pool_variance="all")
    a = second_intervention_test(Y, M2, "dose", "geno", "Low", "High", "WT", "KO", **kw)
    b = second_intervention_test(Y, M2, "dose", "geno", "Low", "High", "WT", "KO", batch_col="one", **kw)
    numeric_close(a, b)
    c = second_intervention_test(Y, M2, "dose", "geno", "Low", "High", "WT", "KO", batch_col="batch", **kw)
    assert c.attrs["batch_col"] == "batch"
    assert np.isfinite(c["max_abs_changed_difference"]).any()


def test_plateau_single_level_and_batch():
    Y, M2 = sim2()
    W = M2[M2.geno == "WT"].assign(one="x")
    a = plateau(Y[W.index], W, "dose", "Low", "High", time_col="day", min_reps=2, tail=2)
    b = plateau(Y[W.index], W, "dose", "Low", "High", time_col="day", min_reps=2, tail=2, batch_col="one")
    assert a.index.equals(b.index)
    assert np.allclose(a.select_dtypes("number").to_numpy(float), b.select_dtypes("number").to_numpy(float),
                       equal_nan=True, atol=1e-8)
    plateau(Y[W.index], W, "dose", "Low", "High", time_col="day", min_reps=2, tail=2, batch_col="batch")


@pytest.mark.parametrize("second", [False, True])
def test_order_with_one_batch_equals_no_batch(second):
    Y, M2 = sim2()
    M2["one"] = "x"
    pairs = pd.DataFrame({"a": Y.index[:5], "b": Y.index[40:45]})
    kw = dict(time_col="day", n_boot=80, seed=2, pool_variance="all")
    if second:
        kw.update(second_col="geno", second_control="WT", second_intervention="KO")
    md = M2
    a = order_test(Y.iloc[:40][md.index], Y.iloc[40:][md.index], md, pairs, "dose", "Low", "High", **kw)
    b = order_test(Y.iloc[:40][md.index], Y.iloc[40:][md.index], md, pairs, "dose", "Low", "High", batch_col="one", **kw)
    cols = [c for c in a.columns if a[c].dtype.kind == "f"]
    assert np.allclose(a[cols].to_numpy(float), b[cols].to_numpy(float), equal_nan=True, atol=1e-8)
    assert a.layer_order_call.equals(b.layer_order_call)
    c = order_test(Y.iloc[:40][md.index], Y.iloc[40:][md.index], md, pairs, "dose", "Low", "High", batch_col="batch", **kw)
    assert len(c) == 5
