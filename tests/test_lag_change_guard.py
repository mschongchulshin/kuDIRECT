# -*- coding: utf-8 -*-
"""The lag change test with the guard of matched detectability, the guard of the lag test: "lag changed" needs
the difference of the two lags at matched detectability beyond the margin as well (an intersection-union test), so a
change of the lag that comes only from weaker features of the layer in one analysis is not called. matched=False and a
result without max_abs_difference and residual_sd give the test of the Hodges-Lehmann lags alone; the columns of those lags are the
same with and without the guard."""
import warnings

import numpy as np
import pandas as pd
import pytest

import kudirect
from kudirect import layers

HL_COLUMNS = ["layer", "lag_a", "lag_b", "lag_difference", "lag_difference_lo", "lag_difference_hi",
              "lag_unchanged_lower_p", "lag_unchanged_upper_p", "lag_unchanged_p", "lag_changed_unguarded_p",
              "lag_difference_p", "n_features_min", "lag_margin"]


def _result(ref, lay, seed):
    """The table of a joint analysis on days 1-7: `ref` (the reference layer) and `lay` are lists of (number of
    features, change point days to draw from, (low, high) of max_abs_difference); residual SD 1, every feature
    screened."""
    rng = np.random.default_rng(seed)
    rows = []
    for prefix, groups in (("rna", ref), ("gut", lay)):
        for n, days, (lo, hi) in groups:
            t = rng.choice(np.asarray(days, float), n)
            g = rng.uniform(lo, hi, n)
            rows += [(t_, g_) for t_, g_ in zip(t, g)]
    names = [f"rna:r{i}" for i in range(sum(g[0] for g in ref))] + [f"gut:g{i}" for i in range(sum(g[0] for g in lay))]
    r = pd.DataFrame({"divergence_screen_q": 0.0, "divergence_change_point": [x[0] for x in rows],
                      "max_abs_difference": [x[1] for x in rows], "residual_sd": 1.0}, index=names)
    r.attrs.update(time_points=list(range(1, 8)), fdr=0.05)
    return r


STRONG, WEAK = (2.0, 4.0), (0.5, 1.0)
EARLY, LATE, LATER = [2, 3, 4], [4, 5, 6], [5, 6, 7]


def _weak_pair():
    """Analysis a: reference and layer strong and early (no lag). Analysis b: the layer's features are weak and dated
    later, as are the weak reference features; at matched detectability the layer does not lag in either analysis."""
    a = _result([(60, EARLY, STRONG)], [(40, EARLY, STRONG)], seed=1)
    b = _result([(60, EARLY, STRONG), (20, LATER, WEAK)], [(40, LATER, WEAK)], seed=2)
    return a, b


def _true_pair():
    """A lag change of two days at equal detectability."""
    a = _result([(60, EARLY, STRONG)], [(40, EARLY, STRONG)], seed=3)
    b = _result([(60, EARLY, STRONG)], [(40, LATE, STRONG)], seed=4)
    return a, b


def test_a_lag_change_that_comes_from_weaker_features_is_not_called_with_the_guard():
    a, b = _weak_pair()
    hl = layers._test_lag_change(a, b, "rna", matched=False).iloc[0]
    guard = layers._test_lag_change(a, b, "rna").iloc[0]
    assert hl.lag_difference > 1.2 and hl.lag_changed_call == "lag changed"
    assert guard.lag_changed_call in ("not significant", "lag unchanged*")
    assert guard.lag_changed_p >= hl.lag_changed_p


def test_a_lag_change_at_equal_detectability_stays_called():
    a, b = _true_pair()
    out = layers._test_lag_change(a, b, "rna")
    r = out.iloc[0]
    assert r.lag_difference > 1.5 and r.lag_changed_call == "lag changed" and r.lag_changed_q < 0.05
    assert out.attrs["matched"] is True and out.attrs["k"] == 5


def test_the_guard_changes_only_the_p_value_of_the_change_and_the_columns_read_from_it():
    for a, b in (_weak_pair(), _true_pair()):
        on = layers._test_lag_change(a, b, "rna")
        off = layers._test_lag_change(a, b, "rna", matched=False)
        pd.testing.assert_frame_equal(on[HL_COLUMNS], off[HL_COLUMNS])
        assert (on.lag_changed_p >= off.lag_changed_p).all()
        assert off.attrs["matched"] is False


def test_without_detectability_columns_the_test_falls_back_to_the_hodges_lehmann_lags():
    a, b = _weak_pair()
    with pytest.warns(UserWarning, match="max_abs_difference or residual_sd"):
        fb = layers._test_lag_change(a.drop(columns=["max_abs_difference", "residual_sd"]), b, "rna")
    off = layers._test_lag_change(a, b, "rna", matched=False)
    assert fb.attrs["matched"] is False
    pd.testing.assert_frame_equal(fb, off)


def test_test_lag_change_passes_matched_and_k():
    a, b = _weak_pair()
    for kw in (dict(), dict(matched=False), dict(k=3)):
        public = kudirect.test_lag_change(a, b, reference_layer="rna", **kw, resampling="features")
        private = layers._test_lag_change(a, b, "rna", **kw)
        pd.testing.assert_frame_equal(public, private)
    assert kudirect.test_lag_change(a, b, "rna", k=3, resampling="features").attrs["k"] == 3


def test_too_few_features_is_not_tested_with_and_without_the_guard():
    a = _result([(60, EARLY, STRONG)], [(6, EARLY, STRONG)], seed=5)
    b = _result([(60, EARLY, STRONG)], [(6, LATE, STRONG)], seed=6)
    for m in (True, False):
        r = layers._test_lag_change(a, b, "rna", matched=m).iloc[0]
        assert r.lag_changed_call == "not tested" and np.isnan(r.lag_changed_p) and r.n_features_min == 6


def test_the_guard_does_not_depend_on_the_order_of_the_rows():
    a, b = _weak_pair()
    rng = np.random.default_rng(0)
    a2, b2 = a.iloc[rng.permutation(len(a))], b.iloc[rng.permutation(len(b))]
    a2.attrs, b2.attrs = dict(a.attrs), dict(b.attrs)
    pd.testing.assert_frame_equal(layers._test_lag_change(a, b, "rna", n_boot=300),
                                  layers._test_lag_change(a2, b2, "rna", n_boot=300))


def test_guard_matches_detectability_in_each_analysis():
    """The lag at matched detectability of each analysis, using the lag test's matching guard, puts the weak layer of analysis b
    on the reference (no lag) while its Hodges-Lehmann lag is late."""
    from kudirect.layers import _matched_lag, _widths
    a, b = _weak_pair()
    w = _widths(np.arange(1.0, 8.0))
    for r, hl_late in ((a, False), (b, True)):
        ref, lay = r.index.str.startswith("rna"), r.index.str.startswith("gut")
        t = r.divergence_change_point.to_numpy() - w(r.divergence_change_point.to_numpy()) / 2
        d = np.log(r.max_abs_difference.to_numpy() / r.residual_sd.to_numpy())
        m = _matched_lag(t[ref], d[ref], t[lay], d[lay], 5)
        assert abs(m) < 0.5
        L = kudirect.test_lag_between_layers(r, "rna", matched=False, resampling="features").iloc[0]
        assert (L.lag > 1.2) == hl_late
    with warnings.catch_warnings():
        warnings.simplefilter("error")                 # the detectability columns are present: no fallback warning
        layers._test_lag_change(a, b, "rna", n_boot=100, time_estimate="divergence_change_point")     # hand-made tables hold divergence_change_point only
