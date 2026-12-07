# -*- coding: utf-8 -*-
"""subject_col, repeated measures of the same subject in test_intervention(), test_second_intervention() and
test_order_between_layers().

The tests pin, on constructed data, (a) that a subject column with one sample per subject, and no subject column, give
the same output, (b) the two mean squares, the fitted covariance and the degrees of freedom of the strata model against
their closed forms in the balanced design, (c) that a stable subject effect does not give divergence calls and that a
real divergence is still called, (d) the design in which every subject is in both groups, (e) missing values and
unbalanced designs, (f) the comparison fit (one correlation for all features) against limma's duplicateCorrelation and
lmFit when Rscript with limma is available, and that the package functions do not accept it, (g) the errors and the
command line, (h) the degrees of freedom of a contrast, a group's own covariance in unbalanced designs, and designs in
which subjects are sampled at both levels of the second intervention."""
import glob
import os
import shutil
import subprocess
import sys
import warnings

import numpy as np
import pandas as pd
import pytest

import kudirect
from kudirect import calls, subject as ks
from kudirect import test_intervention as intervention_test, test_second_intervention as second_intervention_test
from kudirect import test_order_between_layers as order_test
from kudirect import batch as kb
from kudirect import core as kcore, second_order as kso, layerorder as klo

KW = dict(time_col="time", warn_first_time_point=False, n_boot=40, seed=1)


def find_rscript():
    p = os.environ.get("RSCRIPT") or shutil.which("Rscript")
    if p:
        return p
    hits = sorted(glob.glob(r"C:\Program Files\R\R-*\bin\x64\Rscript.exe"))
    return hits[-1] if hits else None


def sim(seed=0, G=300, T=5, S=4, rho=0.6, effect=0.0, crossed=False, hetero=False):
    """Two groups, T time points, S subjects per group, every subject at every time point. Total variance sd^2, of
    which rho is the subject effect. effect: 20 % of the features move by effect x sd in the group "case" from time 3 on.
    crossed: the same S subjects are sampled in both groups."""
    rng = np.random.default_rng(seed)
    sd = 0.3 * np.exp(rng.normal(0, 0.2, G))
    rg = rng.beta(4 * rho, 4 * (1 - rho), G) if (hetero and 0 < rho < 1) else np.full(G, rho)
    m = rng.uniform(6, 10, G)
    eff = np.where(np.arange(G) < G // 5, effect * sd, 0.0)
    shared = [np.sqrt(rg) * sd * rng.standard_normal(G) for _ in range(S)]
    X, rows = [], []
    for group in ("control", "case"):
        for s in range(S):
            b = shared[s] if crossed else np.sqrt(rg) * sd * rng.standard_normal(G)
            for t in range(1, T + 1):
                X.append(m + (eff * (t >= 3) if group == "case" else 0) + b + np.sqrt(1 - rg) * sd * rng.standard_normal(G))
                rows.append((f"{group}_{s}_{t}", group, float(t), f"s{s}" if crossed else f"{group}_s{s}"))
    X = pd.DataFrame(np.column_stack(X), index=[f"f{i}" for i in range(G)], columns=[r[0] for r in rows])
    meta = pd.DataFrame(rows, columns=["sample", "group", "time", "subject"]).set_index("sample")
    return X, meta


def run(X, meta, **kw):
    """test_intervention(); with `_subject_model` the internal function, which has this private keyword (the public
    function has one model and no such argument)."""
    kw = {**KW, **kw}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if "_subject_model" in kw:
            return kcore._test_intervention(X, meta, "group", "control", "case", **kw)
        return intervention_test(X, meta, "group", "control", "case", **kw)


def cells_of(meta):
    return (meta.group.astype(str) + "@" + meta.time.astype(str)).to_numpy()


# ---------------------------------------------------------------- (a) no repeated measures: the output of no option
def test_one_sample_per_subject_warns_and_equals_no_option():
    X, meta = sim(0, G=120)
    meta["subject"] = meta.index                        # every subject sampled once
    r0 = run(X, meta, pool_variance="all")
    for model in ks.MODELS:
        with pytest.warns(ks.SubjectWarning):
            r1 = intervention_test(X, meta, "group", "control", "case", subject_col="subject", **KW)
        pd.testing.assert_frame_equal(r0, r1)
        assert r1.attrs["subject_fit"] is None and r1.attrs["subject_col"] == "subject"


def test_subject_none_has_no_subject_attrs():
    X, meta = sim(0, G=60)
    r = run(X, meta)
    assert "subject_col" not in r.attrs and "subject_fit" not in r.attrs


def test_default_model_is_robust():
    X, meta = sim(0, G=60)
    r = run(X, meta, subject_col="subject", timing=None)
    assert not any("model" in key for key in r.attrs) and r.attrs["subject_fit"]["model"] == "robust"
    pd.testing.assert_frame_equal(r, run(X, meta, subject_col="subject", _subject_model="robust", timing=None))


# ---------------------------------------------------------------- (b) closed forms in the balanced design
def test_strata_mean_squares_and_covariance_closed_form():
    T, S = 5, 4
    X, meta = sim(3, G=80, T=T, S=S, rho=0.6)
    f = ks.fit(X.to_numpy(), cells_of(meta), meta.subject.to_numpy())
    # ANOVA by hand: subject means around the group mean (between), the rest (within)
    A = X.to_numpy().reshape(80, 2, S, T)                                  # features x group x subject x time
    cellmean = A.mean(axis=2, keepdims=True)
    R = A - cellmean
    sm = R.mean(axis=3, keepdims=True)                                     # subject means of the residuals
    th_b = T * (sm ** 2).sum(axis=(1, 2, 3)) / (2 * (S - 1))
    th_w = ((R - sm) ** 2).sum(axis=(1, 2, 3)) / (2 * (S - 1) * (T - 1))
    pw, pb = f.info["prior_within"], f.info["prior_between"]
    tw = (pw[1] * pw[0] + 2 * (S - 1) * (T - 1) * th_w) / (pw[1] + 2 * (S - 1) * (T - 1)) if np.isfinite(pw[1]) else np.full(80, pw[0])
    tb = (pb[1] * pb[0] + 2 * (S - 1) * th_b) / (pb[1] + 2 * (S - 1)) if np.isfinite(pb[1]) else np.full(80, pb[0])
    sb2 = np.clip((tb - tw) / T, 0, None)
    assert np.allclose(f.s2, tw + sb2, rtol=1e-9)
    assert np.allclose(f.rho, sb2 / (tw + sb2), rtol=1e-9, atol=1e-12)
    # the cell means are the plain averages, their variance is s2 / S, and two times of one group correlate rho
    assert np.allclose(f.M, np.column_stack([X.loc[:, cells_of(meta) == c].mean(axis=1) for c in sorted(f.col, key=f.col.get)]))
    ja, jb, jc = f.col["case@1.0"], f.col["case@2.0"], f.col["control@1.0"]
    assert np.allclose(f.U[:, ja, ja], 1 / S)
    assert np.allclose(f.U[:, ja, jb], f.rho / S, atol=1e-12)
    assert np.allclose(f.U[:, ja, jc], 0, atol=1e-12)
    # degrees of freedom: a change within a group is a within-subject contrast, the mean difference a between-subject one
    pos = sb2 > 0
    assert pos.any()
    df_within = f.sat_df(kb.unit_var(f.U, ja, jb), kb.unit_var(f.Ub, ja, jb))
    assert np.allclose(df_within[pos], f.nu_w[pos], rtol=1e-6)
    c = np.zeros(len(f.col))
    for t in range(1, T + 1):
        c[f.col[f"case@{float(t)}"]], c[f.col[f"control@{float(t)}"]] = 1 / T, -1 / T
    v = np.einsum("a,pab,b->p", c, f.U, c)
    vb = np.einsum("a,pab,b->p", c, f.Ub, c)
    assert np.allclose(v[pos] * f.s2[pos], 2 * tb[pos] / (S * T), rtol=1e-9)        # variance of the mean difference
    assert np.allclose(f.sat_df(v, vb)[pos], f.nu_b[pos], rtol=1e-6)
    # a difference at one time point is a mixture: its df lie between the two
    dg = f.sat_df(kb.unit_var(f.U, ja, jc), kb.unit_var(f.Ub, ja, jc))[pos]
    assert (dg >= np.minimum(f.nu_w, f.nu_b)[pos] - 1e-9).all() and (dg <= (f.nu_w + f.nu_b)[pos] + 1e-9).all()


def test_difference_standard_error_is_that_of_the_total_variance():
    X, meta = sim(4, G=100, rho=0.5)
    r = run(X, meta, subject_col="subject", _subject_model="strata", timing=None)
    f = ks.fit(X.to_numpy(), cells_of(meta), meta.subject.to_numpy())
    gs = r.attrs["difference_stats"]
    assert np.allclose(gs["se"], np.sqrt(f.s2 * 2 / 4)[:, None])
    assert r.attrs["subject_fit"]["model"] == "strata" and r.attrs["subject_fit"]["n_subjects"] == 8


def test_screen_is_two_f_tests_combined():
    """Balanced design: the mean difference (between subjects) gives an F on (1, nu_b), the deviations from it (within
    subjects) an F on (T - 1, nu_w), and the two P values are combined on the chi-square scale. This holds also for a
    feature fitted without subject variance, whose between-subject direction keeps nu_b."""
    from scipy import stats
    T, S = 5, 4
    for rho in (0.0, 0.6):
        X, meta = sim(5, G=200, T=T, S=S, rho=rho)
        f = ks.fit(X.to_numpy(), cells_of(meta), meta.subject.to_numpy())
        ja = [f.col[f"case@{float(t)}"] for t in range(1, T + 1)]
        jc = [f.col[f"control@{float(t)}"] for t in range(1, T + 1)]
        E = f.M[:, ja] - f.M[:, jc]
        p, k = f.screen_p(E, kb.unit_cov(f.U, ja, jc), kb.unit_cov(f.Ub, ja, jc))
        tw = f.s2 * (1 - f.rho)                                  # within mean square
        tb = tw + T * f.s2 * f.rho                               # between mean square that is used
        eb = E.mean(axis=1)
        Fb = eb ** 2 / (2 * tb / (S * T))
        Fw = ((E - eb[:, None]) ** 2).sum(axis=1) / (T - 1) / (2 * tw / S)
        x = stats.chi2.isf(stats.f.sf(Fb, 1, f.nu_b), 1) + stats.chi2.isf(stats.f.sf(Fw, T - 1, f.nu_w), T - 1)
        assert np.allclose(p, stats.chi2.sf(x, T), rtol=1e-6, atol=1e-300)
        assert (k == T).all()
        if rho == 0.0:
            assert (f.rho == 0).any()


# ---------------------------------------------------------------- (c) what the option is for
def test_stable_subject_effect_does_not_give_divergence():
    n0 = n1 = n2 = 0
    for seed in range(6):
        X, meta = sim(100 + seed, G=400, T=6, S=3, rho=0.7, hetero=True)
        n0 += int((calls(run(X, meta, timing=None)).divergence_call == "divergence").sum())
        n1 += int((calls(run(X, meta, timing=None, subject_col="subject", _subject_model="strata")).divergence_call == "divergence").sum())
        n2 += int((calls(run(X, meta, timing=None, subject_col="subject", _subject_model="robust")).divergence_call == "divergence").sum())
    assert n0 >= 8                       # without the option the subject effect reads as divergence
    assert n1 <= 2 and n2 <= 2


def test_real_divergence_is_called_with_the_option():
    X, meta = sim(7, G=300, T=6, S=6, rho=0.6, effect=3.0)
    for model in ("strata", "robust"):
        c = calls(run(X, meta, subject_col="subject", _subject_model=model))
        true = np.arange(300) < 60
        assert (c.divergence_call[true] == "divergence").mean() > 0.8
        assert (c.divergence_call[~true] == "divergence").sum() <= 3
        assert not kudirect.validate_calls(run(X, meta, subject_col="subject", _subject_model=model))


def test_robust_tests_each_time_point_against_its_own_variance():
    X, meta = sim(8, G=150, T=5, S=4, rho=0.5)
    r = run(X, meta, subject_col="subject", _subject_model="robust", timing=None)
    gs = r.attrs["difference_stats"]
    from kudirect.ebayes import fit_prior, moderated_t
    t = 3.0
    a = X.loc[:, (meta.group == "case") & (meta.time == t)].to_numpy()
    b = X.loc[:, (meta.group == "control") & (meta.time == t)].to_numpy()
    s2 = (((a - a.mean(1, keepdims=True)) ** 2).sum(1) + ((b - b.mean(1, keepdims=True)) ** 2).sum(1)) / 6
    _, p, dft, _, se = moderated_t(a.mean(1) - b.mean(1), np.sqrt(2 / 4), s2, np.full(150, 6.0), *fit_prior(s2, np.full(150, 6.0)))
    assert np.allclose(gs["se"][:, 2], se) and np.allclose(gs["p"][:, 2], p) and np.allclose(gs["df"][:, 2], dft)


# ---------------------------------------------------------------- (d) every subject in both groups
def test_crossed_design_difference_is_a_within_subject_contrast():
    S, T = 5, 5
    X, meta = sim(9, G=150, T=T, S=S, rho=0.8, crossed=True)
    f = ks.fit(X.to_numpy(), cells_of(meta), meta.subject.to_numpy())
    ja, jc = f.col["case@2.0"], f.col["control@2.0"]
    pos = f.rho > 0
    assert pos.mean() > 0.9
    uv, uvb = kb.unit_var(f.U, ja, jc), kb.unit_var(f.Ub, ja, jc)
    assert np.allclose(uv[pos] * f.s2[pos], 2 * (1 - f.rho[pos]) * f.s2[pos] / S, rtol=1e-8)   # 2 sigma_w^2 / S
    assert np.allclose(uvb[pos], 0, atol=1e-10)
    assert np.allclose(f.sat_df(uv, uvb)[pos], f.nu_w[pos], rtol=1e-6)
    # the option gains power here: the subject effect cancels from the difference
    Xe, me = sim(10, G=300, T=T, S=S, rho=0.8, crossed=True, effect=1.5)
    c0 = calls(run(Xe, me, timing=None)).divergence_call[:60]
    c1 = calls(run(Xe, me, timing=None, subject_col="subject")).divergence_call[:60]
    assert (c1 == "divergence").sum() > (c0 == "divergence").sum()


# ---------------------------------------------------------------- (e) missing values, unbalanced designs
def test_missing_values_and_unbalanced_design():
    X, meta = sim(11, G=120, T=5, S=4, rho=0.6, effect=3.0)
    X = X.copy()
    X.iloc[0, 3] = np.nan                               # one missing value in one feature
    X.iloc[1, :] = np.nan                               # a feature without data
    drop = [meta.index[7], meta.index[23]]              # two subjects miss one time point each
    X2, meta2 = X.drop(columns=drop), meta.drop(index=drop)
    for model in ks.MODELS:
        r = run(X2, meta2, subject_col="subject", _subject_model=model)
        assert len(r) == 120 and not kudirect.validate_calls(r)
        assert calls(r).divergence_call.iloc[1] == "not significant"
        gs = r.attrs["difference_stats"]
        assert np.isfinite(gs["se"][0]).all() and np.isnan(gs["se"][1]).all()
    f = ks.fit(X2.to_numpy(), cells_of(meta2), meta2.subject.to_numpy())
    # generalised least squares on the unbalanced design against the direct formula for one feature
    i = 5
    cells, subj = cells_of(meta2), meta2.subject.to_numpy()
    keys = sorted(f.col, key=f.col.get)
    D = (cells[:, None] == np.array(keys)[None, :]).astype(float)
    Z = (subj[:, None] == np.unique(subj)[None, :]).astype(float)
    sw2, sb2 = f.s2[i] * (1 - f.rho[i]), f.s2[i] * f.rho[i]
    V = sw2 * np.eye(len(cells)) + sb2 * Z @ Z.T
    C = np.linalg.inv(D.T @ np.linalg.solve(V, D))
    assert np.allclose(C, f.U[i] * f.s2[i], rtol=1e-8, atol=1e-14)
    assert np.allclose(C @ D.T @ np.linalg.solve(V, X2.to_numpy()[i]), f.M[i], rtol=1e-10)
    # the between-subject part of the variance is the derivative with respect to the between mean square
    eps = 1e-6
    V2 = sw2 * np.eye(len(cells)) + sb2 * (1 + eps) * Z @ Z.T
    dC = (np.linalg.inv(D.T @ np.linalg.solve(V2, D)) - C) / (eps * sb2)            # dC / d sigma_b2
    tb_over_lam = (f.Ub[i] * f.s2[i]) / np.where(np.abs(dC) > 1e-12, dC, np.nan)   # constant = between mean square / lambda
    ratio = tb_over_lam[np.isfinite(tb_over_lam)]
    assert np.allclose(ratio, ratio[0], rtol=1e-3)


# ---------------------------------------------------------------- (f) the consensus model against limma
R_CODE = r'''
suppressMessages(library(limma))
a <- commandArgs(trailingOnly=TRUE)
X <- as.matrix(read.delim(a[1], row.names=1, check.names=FALSE))
m <- read.delim(a[2], row.names=1, check.names=FALSE)
cell <- factor(paste0(m$group, "@", m$time))
design <- model.matrix(~ 0 + cell); colnames(design) <- levels(cell)
dc <- duplicateCorrelation(X, design, block=m$subject)
rho <- as.numeric(a[7])
fit <- lmFit(X, design, block=m$subject, correlation=rho)
times <- sort(unique(m$time))
cm <- sapply(times, function(t) { v <- rep(0, ncol(design)); names(v) <- colnames(design)
  v[paste0("case@", t)] <- 1; v[paste0("control@", t)] <- -1; v })
fit2 <- eBayes(contrasts.fit(fit, cm), legacy=TRUE)
write.table(data.frame(fit2$coefficients), file=a[3], sep="\t", quote=FALSE, col.names=NA)
write.table(data.frame(fit2$t), file=a[4], sep="\t", quote=FALSE, col.names=NA)
write.table(data.frame(fit2$p.value), file=a[5], sep="\t", quote=FALSE, col.names=NA)
write.table(data.frame(df.total=fit2$df.total, rho=dc$consensus.correlation), file=a[6], sep="\t", quote=FALSE, col.names=NA)
'''


@pytest.mark.skipif(find_rscript() is None, reason="Rscript with limma is not available")
def test_comparison_fit_equals_limma_duplicate_correlation(tmp_path):
    try:
        subprocess.run([find_rscript(), "-e", "library(limma)"], check=True, capture_output=True)
    except Exception:
        pytest.skip("limma is not installed")
    from kudirect.ebayes import moderated_t
    X, meta = sim(12, G=250, T=5, S=4, rho=0.5, effect=2.0)
    f = ks.fit(X.to_numpy(), cells_of(meta), meta.subject.to_numpy(), "consensus")
    rho = f.info["consensus_correlation"]
    X.to_csv(tmp_path / "X.tsv", sep="\t")
    meta.to_csv(tmp_path / "m.tsv", sep="\t")
    (tmp_path / "l.R").write_text(R_CODE)
    outs = [str(tmp_path / f"{n}.tsv") for n in ("coef", "t", "p", "df")]
    subprocess.run([find_rscript(), str(tmp_path / "l.R"), str(tmp_path / "X.tsv"), str(tmp_path / "m.tsv")] + outs
                   + [repr(rho)], check=True, capture_output=True)
    coef, t, p = [pd.read_csv(o, sep="\t", index_col=0).to_numpy() for o in outs[:3]]
    dfo = pd.read_csv(outs[3], sep="\t", index_col=0)
    # the same generalised least squares fit, moderated t, df and P at the same correlation
    for k, day in enumerate(range(1, 6)):
        ja, jc = f.col[f"case@{float(day)}"], f.col[f"control@{float(day)}"]
        tt, pp, dft, _, _ = moderated_t(f.M[:, ja] - f.M[:, jc], np.sqrt(kb.unit_var(f.U, ja, jc)), f.s2, f.df, *f.prior)
        assert np.abs(f.M[:, ja] - f.M[:, jc] - coef[:, k]).max() < 1e-6
        assert np.abs(tt - t[:, k]).max() < 1e-6 and np.abs(pp - p[:, k]).max() < 1e-6
        assert np.abs(dft - dfo["df.total"].to_numpy()).max() < 1e-6
    # the consensus correlation itself: limma estimates each feature by REML, here by the two mean squares
    assert abs(rho - float(dfo["rho"].iloc[0])) < 0.02


def test_consensus_is_not_a_model_of_the_package_functions():
    X, meta = sim(12, G=40)
    assert "consensus" not in ks.MODELS
    with pytest.raises(ValueError, match="must be one of"):
        run(X, meta, subject_col="subject", _subject_model="consensus")
    X2, meta2 = sim2(3, G=40)
    with pytest.raises(ValueError, match="must be one of"):
        run2(X2, meta2, subject_col="subject", _subject_model="consensus")
    pairs = pd.DataFrame({"a": X.index[:4], "b": X.index[4:8]}, index=["p1", "p2", "p3", "p4"])
    with pytest.raises(ValueError, match="must be one of"):
        klo._test_order_between_layers(X, X, meta, pairs, "group", "control", "case", time_col="time", n_boot=50, subject_col="subject",
                        _subject_model="consensus")


# ---------------------------------------------------------------- second intervention and layers
def sim2(seed=0, G=200, T=6, S=4, rho=0.6, change=0.0):
    """Group x second intervention, S subjects in each of the four groups at every time point. A difference of 2.5 SD from time 2
    in 30 % of the features at both levels; `change` adds change x SD to the difference at the second intervention from
    time 3 (first 10 %)."""
    rng = np.random.default_rng(seed)
    sd = 0.3 * np.exp(rng.normal(0, 0.2, G))
    m = rng.uniform(6, 10, G)
    difference = np.where(np.arange(G) < 0.3 * G, 2.5 * sd, 0.0)
    extra = np.where(np.arange(G) < 0.1 * G, change * sd, 0.0)
    X, rows = [], []
    for lvl in ("WT", "KO"):
        for group in ("Low", "High"):
            for s in range(S):
                b = np.sqrt(rho) * sd * rng.standard_normal(G)
                for t in range(1, T + 1):
                    mu = m + (difference * (t >= 2) if group == "High" else 0)
                    if group == "High" and lvl == "KO":
                        mu = mu + extra * (t >= 3)
                    X.append(mu + b + np.sqrt(1 - rho) * sd * rng.standard_normal(G))
                    rows.append((f"{lvl}_{group}_{s}_{t}", group, lvl, float(t), f"{lvl}_{group}_s{s}"))
    X = pd.DataFrame(np.column_stack(X), index=[f"f{i}" for i in range(G)], columns=[r[0] for r in rows])
    meta = pd.DataFrame(rows, columns=["sample", "group", "geno", "time", "subject"]).set_index("sample")
    return X, meta


def run2(X, meta, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if "_subject_model" in kw:
            return kso._test_second_intervention(X, meta, "group", "geno", "Low", "High", "WT", "KO", time_col="time", warn_first_time_point=False, **kw)
        return second_intervention_test(X, meta, group_col="group", control="Low", intervention="High", second_col="geno", second_control="WT",
                       second_intervention="KO", time_col="time", warn_first_time_point=False, **kw)


def test_second_intervention_with_subject():
    X, meta = sim2(1, change=4.0)
    for model in ks.MODELS:
        r = run2(X, meta, subject_col="subject", _subject_model=model)
        assert not kudirect.validate_calls(r)
        c = calls(r)
        assert (c.difference_changed_call[:20] == "difference changed").mean() > 0.7
        assert (c.difference_changed_call[20:] == "difference changed").sum() <= 3
        assert r.attrs["subject_fit"]["model"] == model
    # the standard error of the interaction of a day is that of the total variance (four groups of S subjects)
    r = run2(X, meta, subject_col="subject")
    X0, meta0 = sim2(2, change=0.0)
    n0 = n1 = 0
    for seed in range(4):
        X0, meta0 = sim2(20 + seed, S=3, rho=0.8)
        n0 += int((calls(run2(X0, meta0)).size_changed_call == "size changed").sum())
        n1 += int((calls(run2(X0, meta0, subject_col="subject")).size_changed_call == "size changed").sum())
    assert n1 <= max(2, n0)


def test_second_intervention_errors_and_fallback():
    X, meta = sim2(3, G=60)
    with pytest.raises(ValueError, match="not a column"):
        run2(X, meta, subject_col="nope")
    with pytest.raises(ValueError, match="n_perm"):
        run2(X, meta, subject_col="subject", n_perm=5)
    with pytest.raises(ValueError, match="pool_variance"):
        run2(X, meta, subject_col="subject", pool_variance="per_time_point")
    meta["batch"] = "b1"
    with pytest.raises(ValueError, match="batch_col"):
        run2(X, meta, subject_col="subject", batch_col="batch")
    with pytest.raises(ValueError, match="the model of the subject fit must be one of"):
        run2(X, meta, subject_col="subject", _subject_model="x")
    meta["one"] = meta.index
    r0 = run2(X, meta, pool_variance="all")
    with pytest.warns(ks.SubjectWarning):
        r1 = second_intervention_test(X, meta, group_col="group", control="Low", intervention="High", second_col="geno", second_control="WT",
                       second_intervention="KO", time_col="time", warn_first_time_point=False, subject_col="one")
    pd.testing.assert_frame_equal(r0, r1)


def test_size_test_with_diagonal_covariance_is_the_size_test():
    from kudirect.profile import size_test
    rng = np.random.default_rng(0)
    difference = rng.normal(0, 1, (2, 50, 6)) + 2
    seu = np.full((2, 50, 6), 0.5)
    s2 = np.full((50, 6), 0.8)
    dft = np.full((50, 6), 20.0)
    a = size_test(difference, seu, s2, np.ones(6), dft)
    cov = np.zeros((2, 50, 6, 6))
    cov[:, :, np.arange(6), np.arange(6)] = 0.25 * 0.8
    b = size_test(difference, seu, s2, np.ones(6), dft, cov=cov)
    assert np.allclose(a["p"], b["p"]) and np.allclose(a["size_ratio"], b["size_ratio"], equal_nan=True)


def test_layer_order_with_subject():
    X, meta = sim(13, G=80, T=6, S=5, rho=0.6, effect=4.0)
    rng = np.random.default_rng(5)
    B = X + rng.normal(0, 0.05, X.shape)
    B.index = [f"p{i}" for i in range(len(B))]
    pairs = pd.DataFrame({"a": X.index[:16], "b": B.index[:16]}, index=[f"pair{i}" for i in range(16)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for model in ks.MODELS:
            r = klo._test_order_between_layers(X, B, meta, pairs, "group", "control", "case", time_col="time", n_boot=200,
                                subject_col="subject", _subject_model=model)
            assert not kudirect.validate_calls(r)
            assert not r.layer_order_call.isin(["B later", "B earlier"]).any()      # the two layers change together
        meta["one"] = meta.index
        r0 = order_test(X, B, meta, pairs, "group", "control", "case", time_col="time", n_boot=100, pool_variance="all")
    with pytest.warns(ks.SubjectWarning):
        r1 = order_test(X, B, meta, pairs, "group", "control", "case", time_col="time", n_boot=100, subject_col="one")
    pd.testing.assert_frame_equal(r0, r1)


# ---------------------------------------------------------------- (g) errors and the command line
def test_errors():
    X, meta = sim(14, G=40)
    with pytest.raises(ValueError, match="not a column"):
        run(X, meta, subject_col="nope")
    with pytest.raises(ValueError, match="the model of the subject fit must be one of"):
        run(X, meta, subject_col="subject", _subject_model="x")
    meta["batch"] = np.where(np.arange(len(meta)) % 2, "b1", "b2")
    with pytest.raises(ValueError, match="batch_col"):
        run(X, meta, subject_col="subject", batch_col="batch")
    meta.loc[meta.index[0], "subject"] = np.nan
    with pytest.raises(ValueError, match="missing values"):
        run(X, meta, subject_col="subject")


def test_cli_subject_col(tmp_path):
    X, meta = sim(15, G=60, T=5, S=4, rho=0.6, effect=3.0)
    Xo = X.copy(); Xo.index.name = "feature"
    Xo.to_csv(tmp_path / "X.tsv", sep="\t")
    mo = meta.copy(); mo.index.name = "sample_id"
    mo.to_csv(tmp_path / "m.tsv", sep="\t")
    env = dict(os.environ, PYTHONPATH=os.path.dirname(os.path.dirname(kudirect.__file__)), PYTHONUTF8="1")
    for extra in ([], ["--subject-col", "subject"]):
        out = tmp_path / ("r" + str(len(extra)) + ".tsv")
        subprocess.run([sys.executable, "-m", "kudirect.cli", "first", "--matrix", str(tmp_path / "X.tsv"), "--meta",
                        str(tmp_path / "m.tsv"), "--group-col", "group", "--control", "control", "--intervention", "case",
                        "--time-col", "time", "-o", str(out)] + extra, check=True, capture_output=True, env=env)
        assert "divergence_call" in pd.read_csv(out, sep="\t").columns


# ---------------------------------------------------------------- features whose observed samples lack a stratum
def test_feature_without_residual_df_has_no_call():
    """One observation per cell: no variance estimate, so no P value and no call, as without the option."""
    X, meta = sim(21, G=200, T=4, S=4, rho=0.8)
    X = X.copy()
    one = meta.groupby(["group", "time"]).head(1).index
    X.iloc[:40, [j for j, c in enumerate(X.columns) if c not in one]] = np.nan
    r0 = run(X, meta, timing=None)
    for model in ks.MODELS:
        r = run(X, meta, timing=None, subject_col="subject", _subject_model=model)
        gs = r.attrs["difference_stats"]
        assert np.isnan(gs["p"][:40]).all() and not r.attrs["screened"][:40].any()
        assert (calls(r).divergence_call[:40] == "not significant").all()
        assert np.allclose(gs["estimate"][:40], r0.attrs["difference_stats"]["estimate"][:40])


def test_feature_with_one_stratum_uses_the_total_variance():
    """A feature observed at one time point per subject only: its residual mean square is the total variance, it is not
    shrunk to the within-subject prior and it stays out of that prior."""
    S, T = 6, 5
    X, meta = sim(22, G=400, T=T, S=S, rho=0.9)
    f_all = ks.fit(X.to_numpy(), cells_of(meta), meta.subject.to_numpy())
    X2 = X.copy()
    rng = np.random.default_rng(1)
    # the first 80 features: every subject keeps one time point (three subjects of a group per time point where possible)
    keep = []
    for group in ("control", "case"):
        for s_ in range(S):
            keep.append(f"{group}_{s_}_{1 + s_ % 2}")
    X2.iloc[:80, [j for j, c in enumerate(X2.columns) if c not in keep]] = np.nan
    f = ks.fit(X2.to_numpy(), cells_of(meta), meta.subject.to_numpy())
    assert f.info["features_one_stratum"] == 80
    assert (f.rho[:80] == 0).all()
    total = (0.3 ** 2) * np.exp(2 * 0.2 ** 2)                    # mean total variance of the simulated features
    assert 0.6 * total < np.median(f.s2[:80]) < 1.6 * total      # the total variance, not the within variance (a tenth)
    assert np.allclose(f.info["prior_within"][0], f_all.info["prior_within"][0], rtol=0.15)
    r = run(X2, meta, timing=None, subject_col="subject", _subject_model="strata")
    assert (r.attrs["difference_stats"]["p"][:80] < 0.001).mean() < 0.03


def test_robust_statistic_is_the_plain_mean_difference_with_missing_values():
    X, meta = sim(23, G=120, T=5, S=4, rho=0.6)
    X = X.copy()
    X.iloc[:30, 2] = np.nan                                      # control subject 0 misses time 3 in 30 features
    r = run(X, meta, timing=None, subject_col="subject", _subject_model="robust")
    gs = r.attrs["difference_stats"]
    a = X.loc[:, (meta.group == "case") & (meta.time == 3.0)]
    b = X.loc[:, (meta.group == "control") & (meta.time == 3.0)]
    raw = (a.mean(axis=1) - b.mean(axis=1)).to_numpy()
    from scipy import stats
    t_from_p = stats.t.isf(gs["p"][:, 2] / 2, gs["df"][:, 2])
    assert np.allclose(np.abs(raw / gs["se"][:, 2]), t_from_p, rtol=1e-6, atol=1e-8)


# ---------------------------------------------------------------- (h) degrees of freedom and a group's own covariance
def test_contrast_df_bounds():
    """nu_w within subjects, nu_b between subjects, never above Satterthwaite in between, and below nu_b when the
    between share exceeds one."""
    nw, nb = 40.0, 6.0
    sh = np.array([0.0, 0.2, 0.5, 0.9, 1.0, 1.3, -0.2])
    d = ks.contrast_df(sh, nw, nb)
    sat = 1 / (sh ** 2 / nb + (1 - sh) ** 2 / nw)
    assert np.isclose(d[0], nw) and np.isclose(d[4], nb)
    assert (d <= sat + 1e-9).all()
    assert d[5] < nb and d[6] < nw
    assert np.isclose(d[2], 1 / (0.5 / nb + 0.5 / nw))
    assert np.isinf(ks.contrast_df(0.0, np.inf, 5.0)) and np.isclose(ks.contrast_df(1.0, np.inf, 5.0), 5.0)


def test_between_subject_part_keeps_its_df_without_subject_variance():
    """A feature whose between mean square does not exceed its within mean square (sigma_b2 = 0): the mean difference is still
    read on nu_b, not on nu_w."""
    T, S = 5, 3
    X, meta = sim(31, G=300, T=T, S=S, rho=0.0)
    f = ks.fit(X.to_numpy(), cells_of(meta), meta.subject.to_numpy())
    zero = f.rho == 0
    assert zero.sum() > 30
    c = np.zeros(len(f.col))
    for t in range(1, T + 1):
        c[f.col[f"case@{float(t)}"]], c[f.col[f"control@{float(t)}"]] = 1 / T, -1 / T
    v, vb = np.einsum("a,pab,b->p", c, f.U, c), np.einsum("a,pab,b->p", c, f.Ub, c)
    assert np.allclose(vb[zero], v[zero], rtol=1e-9)
    assert np.allclose(f.sat_df(v, vb)[zero], f.nu_b[zero], rtol=1e-9)
    ja, jb = f.col["case@1.0"], f.col["case@2.0"]
    assert np.allclose(f.sat_df(kb.unit_var(f.U, ja, jb), kb.unit_var(f.Ub, ja, jb)), f.nu_w, rtol=1e-6)


def test_null_difference_p_values_are_not_too_small_with_three_subjects():
    """The calibration that the plain Satterthwaite value does not reach: P < 0.01 of the difference at one time point under
    the null, 3 subjects per group, strong subject effect."""
    rng = np.random.default_rng(5)
    G, T, S = 40000, 5, 3
    sd = np.exp(rng.normal(0, 0.4, G))
    cols, cells, subj = [], [], []
    for group in ("a", "b"):
        for s_ in range(S):
            b = np.sqrt(0.5) * sd * rng.standard_normal(G)
            for t in range(T):
                cols.append(b + np.sqrt(0.5) * sd * rng.standard_normal(G))
                cells.append(f"{group}@{t}"); subj.append(f"{group}{s_}")
    f = ks.fit(np.column_stack(cols), np.array(cells), np.array(subj))
    ja, jb = f.col["a@0"], f.col["b@0"]
    p = f.contrast_stats(f.M[:, ja] - f.M[:, jb], kb.unit_var(f.U, ja, jb), kb.unit_var(f.Ub, ja, jb))[2]
    assert (p < 0.01).mean() < 0.0105 and (p < 0.001).mean() < 0.0013


def test_recovariance_is_the_covariance_of_the_joint_estimator():
    """A group's own variance components with the cell means of the joint fit: the covariance is that of the joint
    generalised least squares estimator under the group's components (unbalanced design, direct formula), and with
    balanced data it is the covariance of the group's own fit."""
    X, meta = sim(32, G=60, T=5, S=4, rho=0.6)
    drop = [meta.index[3], meta.index[11], meta.index[27]]
    X2, meta2 = X.drop(columns=drop), meta.drop(index=drop)
    cells, subj = cells_of(meta2), meta2.subject.to_numpy()
    fj = ks.fit(X2.to_numpy(), cells, subj)
    sel = (meta2.group == "case").to_numpy()
    fo = ks.fit(X2.to_numpy()[:, sel], cells[sel], subj[sel])
    fr = fj.recovariance(fo)
    keys = sorted(fj.col, key=fj.col.get)
    D = (cells[:, None] == np.array(keys)[None, :]).astype(float)
    Z = (subj[:, None] == np.unique(subj)[None, :]).astype(float)
    case = [fj.col[k] for k in keys if k.startswith("case")]
    for i in (0, 7, 33):
        Vj = fj.sw2[i] * np.eye(len(cells)) + fj.sb2[i] * Z @ Z.T
        Vo = fo.sw2[i] * np.eye(len(cells)) + fo.sb2[i] * Z @ Z.T
        W = np.linalg.inv(D.T @ np.linalg.solve(Vj, D)) @ D.T @ np.linalg.inv(Vj)        # the joint estimator
        direct = W @ Vo @ W.T
        got = fr.U[i] * fr.s2[i]
        assert np.allclose(got[np.ix_(case, case)], direct[np.ix_(case, case)], rtol=1e-8, atol=1e-14)
        assert np.allclose(W @ X2.to_numpy()[i], fj.M[i], rtol=1e-10)
        assert np.allclose(fr.M[i], fj.M[i])
    assert np.allclose(fr.s2, fo.s2, equal_nan=True) and np.allclose(fr.nu_b, fo.nu_b, equal_nan=True)
    # balanced: the group's own fit
    cb, sb = cells_of(meta), meta.subject.to_numpy()
    fj = ks.fit(X.to_numpy(), cb, sb)
    selb = (meta.group == "case").to_numpy()
    fo = ks.fit(X.to_numpy()[:, selb], cb[selb], sb[selb])
    fr = fj.recovariance(fo)
    ix = [fj.col[k] for k in sorted(fo.col, key=fo.col.get)]
    assert np.allclose(fr.U[:, ix][:, :, ix], fo.U, rtol=1e-9, atol=1e-14)
    assert np.allclose(fr.Ub[:, ix][:, :, ix], fo.Ub, rtol=1e-9, atol=1e-14)


def sim2_crossed(seed=0, G=200, T=6, S=5, rho=0.7, change=0.0):
    """Group x second intervention; the same S subjects of a group are sampled at both levels of the second
    intervention (for example two tissues or two conditions of the same animal) at every time point."""
    rng = np.random.default_rng(seed)
    sd = 0.3 * np.exp(rng.normal(0, 0.2, G))
    m = rng.uniform(6, 10, G)
    prof = np.array([0.0, 1.0, 2.0, 3.0, 2.0, 1.0][:T]) / 3.0
    difference = np.where(np.arange(G) < 0.4 * G, 3.0 * sd, 0.0)[:, None] * prof[None, :]
    extra = np.where(np.arange(G) < 0.1 * G, change, 1.0)[:, None]
    X, rows = [], []
    for group in ("Low", "High"):
        for s_ in range(S):
            b = np.sqrt(rho) * sd * rng.standard_normal(G)
            for lvl in ("WT", "KO"):
                for t in range(T):
                    mu = m + (difference[:, t] * (extra[:, 0] if lvl == "KO" else 1.0) if group == "High" else 0.0)
                    X.append(mu + b + np.sqrt(1 - rho) * sd * rng.standard_normal(G))
                    rows.append((f"{lvl}_{group}_{s_}_{t + 1}", group, lvl, float(t + 1), f"{group}_s{s_}"))
    X = pd.DataFrame(np.column_stack(X), index=[f"f{i}" for i in range(G)], columns=[r[0] for r in rows])
    meta = pd.DataFrame(rows, columns=["sample", "group", "geno", "time", "subject"]).set_index("sample")
    return X, meta


def test_second_intervention_subjects_at_both_levels():
    """The differences of the two levels covary when the same subjects are sampled at both levels; the size test and the
    peak-time draws use that covariance."""
    from kudirect import second_order as so
    from kudirect.profile import size_test
    X, meta = sim2_crossed(41, change=1.0)
    m2 = meta.copy(); m2["__t"] = m2["time"]
    days = sorted(m2["__t"].unique())
    E, P, info = so._interaction_subject(X, m2, days, "group", "geno", ("Low", "High"), ("WT", "KO"), m2["subject"],
                                         "strata", details=True)
    cross = info["difference_cross"]
    assert cross is not None and np.nanmax(np.abs(cross)) > 0
    # direct formula for one feature:
    # Cov(difference at the second control, difference at the second intervention) = CG1 C CG2'
    ids = list(X.columns)
    f = ks.fit(X.to_numpy(), np.array([f"{r.time}|{r.geno}|{r.group}" for r in meta.itertuples()]), meta.subject.to_numpy())
    i = 3
    C = f.U[i] * f.s2[i]
    c1 = np.zeros((len(days), len(f.col))); c2 = np.zeros((len(days), len(f.col)))
    for k, d in enumerate(days):
        c1[k, f.col[f"{d}|WT|High"]], c1[k, f.col[f"{d}|WT|Low"]] = 1, -1
        c2[k, f.col[f"{d}|KO|High"]], c2[k, f.col[f"{d}|KO|Low"]] = 1, -1
    assert np.allclose(cross[i], c1 @ C @ c2.T, rtol=1e-8, atol=1e-14)
    assert (np.diag(cross[i]) > 0).all()                      # the subject effect is shared by the two levels
    # the size test: a zero cross-covariance is the test without it, a positive one shortens the standard error
    a = size_test(info["difference"], info["difference_seu"], info["s2_post"], info["day_w"], info["df_total"], cov=info["difference_cov"])
    b = size_test(info["difference"], info["difference_seu"], info["s2_post"], info["day_w"], info["df_total"], cov=info["difference_cov"],
                  cross=np.zeros_like(cross))
    c = size_test(info["difference"], info["difference_seu"], info["s2_post"], info["day_w"], info["df_total"], cov=info["difference_cov"],
                  cross=cross)
    assert np.allclose(a["p"], b["p"], equal_nan=True)
    ok = np.isfinite(a["stat"]) & np.isfinite(c["stat"])
    assert ok.sum() > 20 and (np.abs(c["stat"][ok]) >= np.abs(a["stat"][ok]) - 1e-9).mean() > 0.9
    # the calls: under the null (the same difference at both levels) no size call; a 2.5 times larger difference is called
    n_false = n_true = 0
    for seed in range(3):
        X0, meta0 = sim2_crossed(50 + seed, change=1.0)
        n_false += int((calls(run2(X0, meta0, subject_col="subject")).size_changed_call == "size changed").sum())
        X1, meta1 = sim2_crossed(60 + seed, change=2.5)
        n_true += int((calls(run2(X1, meta1, subject_col="subject")).size_changed_call[:20] == "size changed").sum())
    assert n_false <= 2 and n_true >= 40


def test_peak_time_joint_draws_equal_separate_draws_without_cross_covariance():
    from kudirect.peaktime import peak_time_test
    rng = np.random.default_rng(3)
    F, K = 30, 6
    prof = np.array([0.0, 1.0, 3.0, 2.0, 1.0, 0.0])
    difference = np.stack([4 * prof[None, :] + rng.normal(0, 0.3, (F, K)), 4 * np.roll(prof, 2)[None, :] + rng.normal(0, 0.3, (F, K))])
    seu = np.full((2, F, K), 0.5); s2 = np.full((F, K), 0.4); dft = np.full((F, K), 20.0)
    cov = np.zeros((2, F, K, K)); cov[:, :, np.arange(K), np.arange(K)] = 0.25 * 0.4
    kw = dict(days=np.arange(1.0, K + 1), screen=np.ones(F, bool), seed=4)
    a = peak_time_test(difference, seu, s2, np.ones(K), dft, cov=cov, **kw)
    b = peak_time_test(difference, seu, s2, np.ones(K), dft, cov=cov, cross=np.zeros((F, K, K)), **kw)
    assert np.allclose(a["p"], b["p"], equal_nan=True) and (a["value"] == b["value"]).all()


def test_profile_test_is_not_reported_with_subject_col():
    X, meta = sim2(3, G=80)
    r = run2(X, meta, subject_col="subject")
    assert r["profile_p"].isna().all() and r["profile_stat"].isna().all() and not r["profile_changed"].any()
    assert not kudirect.validate_calls(r)
    assert run2(X, meta)["profile_p"].notna().any()


# ---------------------------------------------------------------- one model, and the warning for few subjects
def test_public_functions_have_one_model_and_no_model_argument(tmp_path):
    import inspect
    for fn in (intervention_test, second_intervention_test, order_test):
        assert "subject_col" in inspect.signature(fn).parameters
        assert not any("model" in name for name in inspect.signature(fn).parameters)
    X, meta = sim(51, G=40)
    with pytest.raises(TypeError):
        intervention_test(X, meta, "group", "control", "case", subject_col="subject", _subject_model="strata", **KW)
    # the command line has no option for the model
    from kudirect.cli import main
    with pytest.raises(SystemExit):
        main(["first", "--matrix", "x.tsv", "--meta", "m.tsv", "--group-col", "group", "--control", "control",
              "--intervention", "case", "--subject-col", "subject", "--subject-model", "robust"])
    # the public function is the internal function with the model "robust"
    r = run(X, meta, subject_col="subject")
    pd.testing.assert_frame_equal(r, run(X, meta, subject_col="subject", _subject_model="robust"))


def test_warning_with_fewer_than_six_subjects():
    """Fewer than six subjects in a group: a SubjectWarning that names the number; the calls are returned and are
    those of the run with the warning silenced. Six or more subjects: no SubjectWarning."""
    X, meta = sim(52, G=80, T=5, S=4, rho=0.6, effect=3.0)
    with pytest.warns(ks.SubjectWarning, match="smallest group has 4 subjects"):
        r = intervention_test(X, meta, "group", "control", "case", subject_col="subject", **KW)
    assert not kudirect.validate_calls(r) and (calls(r).divergence_call == "divergence").any()
    pd.testing.assert_frame_equal(r, run(X, meta, subject_col="subject"))
    # unequal groups: the smaller one counts
    drop = meta.index[(meta.subject == "case_s3")]
    with pytest.warns(ks.SubjectWarning, match="smallest group has 3 subjects"):
        intervention_test(X.drop(columns=drop), meta.drop(index=drop), "group", "control", "case", subject_col="subject", **KW)
    X6, meta6 = sim(53, G=60, T=5, S=6, rho=0.6)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ks.SubjectWarning)
        intervention_test(X6, meta6, "group", "control", "case", subject_col="subject", **KW)
        intervention_test(X6, meta6, "group", "control", "case", **KW)                 # and never without subject_col
        intervention_test(X, meta, "group", "control", "case", **KW)
    # the second intervention (four groups) and the order between layers
    X2, meta2 = sim2(54, G=60, S=4)
    with pytest.warns(ks.SubjectWarning, match="smallest group has 4 subjects"):
        second_intervention_test(X2, meta2, group_col="group", control="Low", intervention="High", second_col="geno", second_control="WT",
                second_intervention="KO", time_col="time", warn_first_time_point=False, subject_col="subject")
    pairs = pd.DataFrame({"a": X.index[:4], "b": X.index[4:8]}, index=["p1", "p2", "p3", "p4"])
    with pytest.warns(ks.SubjectWarning, match="smallest group has 4 subjects"):
        order_test(X, X, meta, pairs, "group", "control", "case", time_col="time", n_boot=50, subject_col="subject")
    X26, meta26 = sim2(55, G=40, S=6)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ks.SubjectWarning)
        second_intervention_test(X26, meta26, group_col="group", control="Low", intervention="High", second_col="geno", second_control="WT",
                second_intervention="KO", time_col="time", warn_first_time_point=False, subject_col="subject")
        order_test(X6, X6, meta6, pairs.assign(a=X6.index[:4], b=X6.index[4:8]), "group", "control", "case", time_col="time",
                    n_boot=50, subject_col="subject")
