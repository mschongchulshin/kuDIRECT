# -*- coding: utf-8 -*-
"""Subject variance, batch covariance, interval certificates and input validation."""
import warnings

import numpy as np
import pandas as pd
import pytest

import kudirect
from kudirect import test_intervention as intervention_test, test_second_intervention as second_intervention_test
from kudirect import test_order_between_layers as order_test
from kudirect import core as kcore, second_order as kso, layerorder as klo, batch as kb, subject as ks
from kudirect.ebayes import bh


# ---------------------------------------------------------------- (a) order between layers with subject_col
def sim_subjects(seed=3, G=120, S=6, days=(1, 2, 3, 5, 7), levels=("L1",)):
    """Subjects nested in level x group, every subject at every time point; the subject effect drifts over time and the
    residual variance grows with time, so the pooled variance of the strata fit differs from the variance at a time
    point. The first 20 features have a difference from day 3."""
    rng = np.random.default_rng(seed)
    rows = [(lv, g, f"{lv}{g}{s}", float(d)) for lv in levels for g in ("ref", "alt") for s in range(S) for d in days]
    meta = pd.DataFrame(rows, columns=["level", "group", "subject", "day"])
    meta.index = [f"s{i}" for i in range(len(meta))]
    b0 = {s: rng.normal(0, .5, G) for s in meta.subject.unique()}
    b1 = {s: rng.normal(0, .25, G) for s in meta.subject.unique()}
    X = np.column_stack([b0[s] + b1[s] * (d - 1) + rng.normal(0, .2 + .05 * d, G) for s, d in zip(meta.subject, meta.day)])
    X[:20, ((meta.group == "alt") & (meta.day >= 3)).to_numpy()] += 2.0
    return pd.DataFrame(X + 8, index=[f"f{i}" for i in range(G)], columns=meta.index), meta


def fit_layer(X, meta, second, model):
    days = sorted(meta.day.unique())
    levels = [None] if not second else ["L1", "L2"]
    code = np.zeros(len(meta), int) if not second else (meta.level == "L2").to_numpy(int)
    group_id = code * 2 + (meta.group == "alt").to_numpy(int)
    cells = group_id * len(days) + pd.Index(days).get_indexer(meta.day)
    columns = np.arange(2 * len(levels) * len(days)).reshape(len(levels), 2, len(days))
    return klo._fit_layer(X.loc[:, meta.index], cells, group_id, columns, days, second, kcore.ORDER_Z, None,
                          meta.subject.astype(str).to_numpy(), model)


def test_order_subject_uses_the_variance_of_the_time_point():
    X, meta = sim_subjects()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        g = {m: kcore._test_intervention(X, meta, "group", "ref", "alt", time_col="day", subject_col="subject", warn_first_time_point=False,
                             n_boot=20, _subject_model=m).attrs["difference_stats"] for m in ks.MODELS}
    f = {m: fit_layer(X, meta, False, m) for m in ks.MODELS}
    # the model of the package functions: standard errors and the q of the difference at t_1 are those of
    # test_intervention
    assert np.allclose(f["robust"]["se"], g["robust"]["se"], rtol=1e-12, atol=0)
    assert np.allclose(f["robust"]["pre_q"], bh(g["robust"]["p"][:, 0]), rtol=1e-12, atol=0)
    # the strata model keeps the pooled variance, and the two differ on these data
    assert np.allclose(f["strata"]["se"], g["strata"]["se"], rtol=1e-12, atol=0)
    assert np.nanmax(np.abs(f["robust"]["se"] / f["strata"]["se"] - 1)) > 0.2


def test_order_subject_second_uses_the_variance_of_the_time_point():
    X, meta = sim_subjects(seed=4, levels=("L1", "L2"))
    days = sorted(meta.day.unique())
    md = meta.assign(__t=meta.day)
    se = {m: kso._interaction_subject(X, md, days, "group", "level", ("ref", "alt"), ("L1", "L2"), md["subject"], m,
                                      details=True)[2]["se"] for m in ks.MODELS}
    for m in ks.MODELS:
        assert np.allclose(fit_layer(X, meta, True, m)["se"], se[m], rtol=1e-12, atol=0)
    assert np.nanmax(np.abs(se["robust"] / se["strata"] - 1)) > 0.2


def test_order_subject_groups_have_their_own_variance():
    """The draws of the cell means of a group use the variance of a subject fit of that group alone (as the standard
    errors of test_intervention): a group with a ten times larger spread has the larger posterior variance."""
    X, meta = sim_subjects(seed=5)
    treated = (meta.group == "alt").to_numpy()
    Xw = X.copy()
    Xw.loc[:, treated] = (X.loc[:, treated] - 8) * 10 + 8
    f = fit_layer(Xw, meta, False, "robust")
    K = meta.day.nunique()
    assert np.nanmedian(f["post"][:, K:] / f["post"][:, :K]) > 30         # columns: control cells, then intervention cells
    own = ks.fit(Xw.loc[:, treated].to_numpy(float), np.asarray(meta.day[treated]), meta.subject[treated].to_numpy())
    assert np.allclose(f["post"][:, K], own.s2, rtol=1e-12, atol=0)


def test_order_subject_runs_and_calls_are_valid():
    X, meta = sim_subjects(seed=6, G=60)
    B = X + np.random.default_rng(1).normal(0, .05, X.shape)
    B.index = [f"b{i}" for i in range(len(B))]
    pairs = pd.DataFrame({"a": X.index[:30], "b": B.index[:30]}, index=[f"p{i}" for i in range(30)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = order_test(X, B, meta, pairs, group_col="group", control="ref", intervention="alt",
                        time_col="day", n_boot=200, subject_col="subject")
    assert not kudirect.validate_calls(r)
    assert not r.layer_order_call.isin(["B later", "B earlier"]).any()     # the two layers change together
    assert (r.layer_order_call.iloc[:20] != "not tested").sum() >= 15


# ---------------------------------------------------------------- (b) second intervention with batch_col
def sim_batch2(seed=1, G=60, T=5, n=3, balanced=False):
    """level x group x day cells with n replicates. balanced: batch = replicate number (every cell once in every batch);
    otherwise three batches drawn at random over the samples, so that the batch coefficients are estimated from an
    unbalanced design and the cell means covary over the days and the levels."""
    rng = np.random.default_rng(seed)
    rows = [(lv, g, float(d), r) for lv in ("WT", "KO") for g in ("Low", "High") for d in range(1, T + 1)
            for r in range(n)]
    meta = pd.DataFrame(rows, columns=["geno", "dose", "day", "rep"])
    meta.index = [f"s{i}" for i in range(len(meta))]
    meta["batch"] = ("r" + meta.rep.astype(str)) if balanced else ["u%d" % x for x in rng.integers(0, 3, len(meta))]
    s = 0.3 * np.exp(rng.normal(0, 0.2, G))
    X = 8 + s[:, None] * rng.standard_normal((G, len(meta)))
    X += (0.8 * s)[:, None] * (meta.batch.isin(["r1", "u1"]).to_numpy())[None, :]
    hi = (meta.dose == "High").to_numpy()
    prof = np.array([0.0, 1.0, 2.0, 1.5, 1.0][:T])
    eff = prof[(meta.day.to_numpy() - 1).astype(int)]
    X[:25] += (2.0 * s[:25])[:, None] * (hi * eff * np.where(meta.geno == "KO", 2.0, 1.0))[None, :]
    return pd.DataFrame(X, index=[f"f{i}" for i in range(G)], columns=meta.index), meta


ARGS2 = dict(group_col="dose", control="Low", intervention="High", second_col="geno", second_control="WT",
             second_intervention="KO", time_col="day", warn_first_time_point=False)


def batch_info(X, meta):
    days = sorted(meta.day.unique())
    md = meta.assign(__t=meta.day)
    return kso._interaction_batch(X, md, days, "dose", "geno", ("Low", "High"), ("WT", "KO"), md["batch"], details=True)


def test_batch_covariance_of_the_differences_is_that_of_the_linear_model():
    X, meta = sim_batch2()
    E, P, info = batch_info(X, meta)
    days = sorted(meta.day.unique())
    T = len(days)
    # the linear model ~ 0 + cell + batch by hand, for all features (no missing values: one design)
    cell = (meta.day.astype(str) + "|" + meta.geno + "|" + meta.dose).to_numpy()
    keys = sorted(set(cell))
    lv = sorted(set(meta.batch))
    D = np.column_stack([(cell == k).astype(float) for k in keys] + [(meta.batch == b).to_numpy(float) for b in lv[1:]])
    G_ = np.linalg.inv(D.T @ D)
    A = np.zeros((len(keys), D.shape[1]))
    A[np.arange(len(keys)), np.arange(len(keys))] = 1.0
    A[:, len(keys):] = [np.mean(meta.batch == b) for b in lv[1:]]
    Uc = A @ G_ @ A.T
    col = {k: j for j, k in enumerate(keys)}
    CG = np.zeros((2, T, len(keys))); CI = np.zeros((T, len(keys)))
    for k, d in enumerate(days):
        for g, p in enumerate(("WT", "KO")):
            CG[g, k, col[f"{d}|{p}|High"]], CG[g, k, col[f"{d}|{p}|Low"]] = 1.0, -1.0
        CI[k] = CG[1, k] - CG[0, k]
    s2p = info["s2_post"][:, 0]
    for g in (0, 1):
        assert np.allclose(info["difference_cov"][g], s2p[:, None, None] * (CG[g] @ Uc @ CG[g].T)[None], rtol=1e-9, atol=1e-14)
    assert np.allclose(info["difference_cross"], s2p[:, None, None] * (CG[0] @ Uc @ CG[1].T)[None], rtol=1e-9, atol=1e-14)
    assert np.allclose(info["eff_cov"], s2p[:, None, None] * (CI @ Uc @ CI.T)[None], rtol=1e-9, atol=1e-14)
    # the diagonals are the squared standard errors that the tests read, and the days covary in this design
    assert np.allclose(np.einsum("pkk->pk", info["eff_cov"]), info["se"] ** 2, rtol=1e-9)
    assert np.allclose(np.einsum("gpkk->gpk", info["difference_cov"]), info["difference_seu"] ** 2 * info["s2_post"][None], rtol=1e-9)
    off = info["eff_cov"][0] - np.diag(np.diag(info["eff_cov"][0]))
    assert np.abs(off).max() > 1e-3 * np.diag(info["eff_cov"][0]).max()


def _without_covariance(monkeypatch):
    """test_second_intervention with cross-time covariance omitted."""
    orig = kso._interaction_batch

    def without(*a, **k):
        out = orig(*a, **k)
        if len(out) == 3 and isinstance(out[2], dict):
            for key in ("difference_cov", "difference_cross", "eff_cov", "cov_from"):
                out[2].pop(key, None)
        return out
    monkeypatch.setattr(kso, "_interaction_batch", without)


def test_batch_balanced_design_is_unchanged_and_unbalanced_design_uses_the_covariance(monkeypatch):
    res = {}
    for balanced in (True, False):
        X, meta = sim_batch2(balanced=balanced)
        res[balanced, "with"] = second_intervention_test(X, meta, batch_col="batch", **ARGS2)
    assert batch_info(*sim_batch2(balanced=True))[2]["difference_cross"] is None
    _without_covariance(monkeypatch)
    for balanced in (True, False):
        X, meta = sim_batch2(balanced=balanced)
        res[balanced, "without"] = second_intervention_test(X, meta, batch_col="batch", **ARGS2)
    a, b = res[True, "with"], res[True, "without"]                # balanced over the cells: no covariance, same output
    for c in a.columns:
        if pd.api.types.is_numeric_dtype(a[c]) and not pd.api.types.is_bool_dtype(a[c]):
            assert np.allclose(a[c].to_numpy(float), b[c].to_numpy(float), rtol=1e-8, atol=1e-12, equal_nan=True), c
        else:
            assert (a[c].astype(str) == b[c].astype(str)).all(), c
    a, b = res[False, "with"], res[False, "without"]                   # unbalanced: the size test reads the covariance
    assert not kudirect.validate_calls(a)
    assert np.nanmax(np.abs(a.size_changed_p - b.size_changed_p)) > 1e-6
    changed = [(r.difference_changed_call == "difference changed").to_numpy() for r in (a, b)]
    assert np.array_equal(*changed)                                               # estimates and the screen stay
    for c in ("first_changed_difference_time", "max_abs_changed_difference_time", "max_abs_changed_difference",
              "changed_difference_change_point", "size_ratio"):
        assert np.allclose(a[c].to_numpy(float), b[c].to_numpy(float), rtol=1e-8, atol=1e-12, equal_nan=True), c


def test_batch_feature_with_an_empty_cell_keeps_its_draws(monkeypatch):
    """A feature without a value in one cell has no covariance; its change point draws are those without it."""
    X, meta = sim_batch2(seed=2)
    cellmask = ((meta.day == 2) & (meta.geno == "WT") & (meta.dose == "Low")).to_numpy()
    X.iloc[0, cellmask] = np.nan
    with_cov = second_intervention_test(X, meta, batch_col="batch", **ARGS2)
    _without_covariance(monkeypatch)
    without_cov = second_intervention_test(X, meta, batch_col="batch", **ARGS2)
    for c in ("changed_difference_change_point", "changed_difference_change_point_lo",
              "changed_difference_change_point_hi"):
        assert np.array_equal(with_cov[c].to_numpy(float)[:1], without_cov[c].to_numpy(float)[:1], equal_nan=True)


# ---------------------------------------------------------------- (c) the interval certificate without the point certificate
def sim_plain(seed=7, G=150, n=4, T=6):
    rng = np.random.default_rng(seed)
    rows = [(g, float(d), r) for g in ("Low", "High") for d in range(1, T + 1) for r in range(n)]
    meta = pd.DataFrame(rows, columns=["dose", "day", "rep"])
    meta.index = [f"s{i}" for i in range(len(meta))]
    X = 8 + 0.3 * rng.standard_normal((G, len(meta)))
    hi = (meta.dose == "High").to_numpy()
    for i in range(60):
        X[i, hi & (meta.day.to_numpy() >= 1 + i % 5)] += 1.0 + (i % 3)
    return pd.DataFrame(X, index=[f"f{i}" for i in range(G)], columns=meta.index), meta


@pytest.mark.parametrize("margin", ["sd:2&peak:0.5", "sd:2", 0.7])
def test_interval_certificate_keeps_the_margins_and_skips_the_point_certificate(margin, monkeypatch):
    X, meta = sim_plain()
    kw = dict(group_col="dose", control="Low", intervention="High", time_col="day", warn_first_time_point=False, n_boot=30,
              timing_margin=margin)
    point = intervention_test(X, meta, timing_certificate="point", **kw)

    def fail(*a, **k):
        raise AssertionError("the point certificate of the onset time ran under timing_certificate='interval'")
    full = kcore._time_test
    seen = []

    def spy(*a, **k):
        seen.append(k.get("margin_only", False))
        return full(*a, **k)
    monkeypatch.setattr(kcore, "_onset_time_test", fail)
    monkeypatch.setattr(kcore, "_time_test", spy)
    interval = intervention_test(X, meta, timing_certificate="interval", **kw)
    assert seen == [True, True]                                   # the two margins, no P value of the point certificate
    for c in ("divergence_time_margin", "onset_time_margin"):   # the diagnostic margins are those of the point run
        assert np.array_equal(interval[c].to_numpy(float), point[c].to_numpy(float), equal_nan=True)
    extra = ["divergence_time_lo", "divergence_time_hi", "onset_time_lo", "onset_time_hi"]     # the columns of the interval certificate
    assert [c for c in interval.columns if c not in extra] == list(point.columns)
    assert np.isfinite(interval.divergence_time_p).any() and not kudirect.validate_calls(interval)


def test_time_test_margin_only_is_the_margin_of_the_full_test():
    rng = np.random.default_rng(3)
    G, K = 200, 6
    E = rng.normal(0, 1, (G, K)) + np.where(np.arange(K) >= 3, 4.0, 0.0)
    SE = np.full((G, K), 0.8)
    DF = np.full((G, K), 12.0)
    from scipy import stats
    Pm = 2 * stats.t.sf(np.abs(E / SE), DF)
    cp = np.where(rng.random(G) < 0.8, 4.0, np.nan)
    days = np.arange(1, K + 1)
    for spec in ("sd:2", "sd:2&peak:0.5", 0.7):
        m = kcore._parse_margin(spec)
        args = (E, SE, DF, Pm, cp, days, np.full(G, 0.01), np.full(G, 1.0), m)
        kwargs = dict(base_n=np.full(G, 4.0), n=np.full((G, K), 4.0), alpha_ref=0.05)
        p, d = kcore._time_test(*args, **kwargs)
        p0, d0 = kcore._time_test(*args, margin_only=True, **kwargs)
        assert p0 is None and np.array_equal(d, d0, equal_nan=True)


# ---------------------------------------------------------------- (d) checks of the inputs
V_ARGS = dict(group_col="dose", control="Low", intervention="High", time_col="day")


def _three(X, meta, **kw):
    """the three functions that read a matrix and a sample table, as callables"""
    pairs = pd.DataFrame({"a": X.index[:3], "b": X.index[3:6]})
    w = meta[meta.geno == "WT"] if "geno" in meta.columns else meta
    return [lambda: intervention_test(X, w, n_boot=10, **V_ARGS, **kw),
            lambda: second_intervention_test(X, meta, second_col="geno", second_control="WT", second_intervention="KO", n_boot=10,
                            **V_ARGS, **kw),
            lambda: order_test(X, X, w, pairs, n_boot=10, **V_ARGS, **kw)]


def sim_valid(seed=0):
    rng = np.random.default_rng(seed)
    rows = [(lv, g, d, r) for lv in ("WT", "KO") for g in ("Low", "High") for d in (1, 2, 3, 4, 5) for r in range(3)]
    meta = pd.DataFrame(rows, columns=["geno", "dose", "day", "rep"])
    meta.index = [f"s{i}" for i in range(len(meta))]
    X = pd.DataFrame(rng.normal(8, .3, (40, len(meta))), index=[f"f{i}" for i in range(40)], columns=meta.index)
    X.iloc[:10, ((meta.dose == "High") & (meta.day >= 3)).to_numpy()] += 2
    return X, meta


@pytest.mark.parametrize("bad", [2, 0, 1, -0.1, 1.5, "0.05", None, True, float("nan")])
def test_fdr_outside_0_1_raises(bad):
    X, meta = sim_valid()
    for fn in _three(X, meta, fdr=bad):
        with pytest.raises(ValueError, match="fdr must be a number greater than 0 and smaller than 1"):
            fn()


def test_fdr_of_the_lag_tests():
    X, meta = sim_valid()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = intervention_test(X, meta[meta.geno == "WT"], n_boot=10, **V_ARGS)
        for kw, name in ((dict(fdr=2), "fdr"), (dict(alpha=0), "alpha")):
            with pytest.raises(ValueError, match=f"{name} must be a number greater than 0 and smaller than 1"):
                kudirect.test_lag_between_layers(r, "rna", **kw)
            with pytest.raises(ValueError, match=f"{name} must be a number greater than 0 and smaller than 1"):
                kudirect.test_lag_change(r, r, "rna", **kw)


@pytest.mark.parametrize("convert", [lambda d: f"day{d}", str])
def test_time_column_of_text_raises(convert):
    X, meta = sim_valid()
    for fn in _three(X, meta.assign(day=meta.day.map(convert))):
        with pytest.raises(ValueError, match="time_col 'day' must hold numbers"):
            fn()


def test_numeric_time_columns_are_accepted():
    X, meta = sim_valid()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        expected = [fn() for fn in _three(X, meta)]
        for col in (meta.day.astype(float), meta.day.astype("int32"), meta.day.astype(object), meta.day.astype(np.float32)):
            for a, fn in zip(expected, _three(X, meta.assign(day=col))):
                b = fn()
                assert a.select_dtypes("number").equals(b.select_dtypes("number"))


def test_meta_not_indexed_by_the_sample_ids_raises():
    X, meta = sim_valid()
    for fn in _three(X, meta.reset_index(drop=True)):
        with pytest.raises(ValueError, match="meta is not indexed by the sample ids"):
            fn()
    pairs = pd.DataFrame({"a": X.index[:3], "b": X.index[3:6]})
    with pytest.raises(ValueError, match="the two layers share no sample"):
        order_test(X, X.rename(columns=lambda c: "x" + c), meta, pairs, n_boot=10, **V_ARGS)


def test_missing_columns_of_meta_raise():
    X, meta = sim_valid()
    for fn in _three(X, meta.drop(columns="day")):
        with pytest.raises(ValueError, match="time_col 'day' is not a column of meta"):
            fn()
    for fn in _three(X, meta.rename(columns={"dose": "Dose"})):
        with pytest.raises(ValueError, match="group_col 'dose' is not a column of meta"):
            fn()
