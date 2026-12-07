"""Tests of P and q values of the divergence time, the onset time and the lag between layers."""
import numpy as np
import pandas as pd
import pytest

import kudirect
from kudirect.core import _holm, _stepdown_p, _time_test, _parse_margin

DAYS = np.arange(1, 8)


def _design(pattern, n=6, G=1500, seed=0, onset_too=True):
    """Two groups, days 1-7, G features whose difference follows `pattern` (in residual SD units, one value per day) with a
    random sign. With onset_too the intervention group carries the pattern (onset = divergence); otherwise both groups
    share the pattern's first value from day 1 (no onset of the intervention group against its first day)."""
    rng = np.random.default_rng(seed)
    s = 0.3 * np.exp(rng.normal(0, 0.3, G))
    sg = rng.choice([-1, 1], G)
    effect = sg[:, None] * np.asarray(pattern, float)[None, :] * s[:, None]
    ctrl = np.zeros_like(effect)
    cols, X = [], []
    for group, mu in (("Low", ctrl), ("High", effect)):
        for j, t in enumerate(DAYS):
            for r in range(n):
                X.append(8 + mu[:, j] + s * rng.standard_normal(G))
                cols.append((f"{group}_{t}_{r}", group, t))
    X = pd.DataFrame(np.column_stack(X), index=[f"g{i}" for i in range(G)], columns=[c[0] for c in cols])
    meta = pd.DataFrame(cols, columns=["s", "group", "day"]).set_index("s")
    return X, meta


def _call(X, meta, **kw):
    return kudirect.test_intervention(X, meta, "group", "Low", "High", warn_first_time_point=False, n_boot=50, **kw)


def test_stepdown_adjusted_p_matches_the_stepdown_rejections():
    rng = np.random.default_rng(1)
    P = rng.uniform(size=(400, 7)) ** 3
    P[rng.uniform(size=P.shape) < 0.05] = np.nan
    A = _stepdown_p(P)
    for a in (0.001, 0.01, 0.05, 0.2):
        assert np.array_equal(_holm(P, a), A <= a)
    assert (A >= np.where(np.isfinite(P), P, 1.0)).all() and (A <= 1).all()


def test_time_statistics_column_order_and_screen_nesting():
    X, meta = _design([0, 0, 0, 4, 4, 4, 4], G=600)
    r = _call(X, meta)
    n_calls = len(kudirect.CALL_COLUMNS["test_intervention"])       # the call columns are appended after all others
    # P values, estimates, intervals, levels and reasons, appended before the call columns
    added = ("divergence_screen_p", "difference@", "difference_lo@", "difference_hi@", "difference_p@", "difference_p_stepdown@", "difference_time_level", "difference_time_reason",
             "pre_existing_p", "pre_existing_q", "max_abs_difference", "tail_", "control_tail_", "difference_persistence_level",
             "response_persistence_level", "control_response_persistence_level", "divergence_time_reason", "onset_time_reason",
             "onset_minus_divergence", "onset_divergence_order_reason")
    r = r.drop(columns=[c for c in r.columns if c.startswith(added)])
    assert list(r.columns[-n_calls:]) == kudirect.CALL_COLUMNS["test_intervention"]
    r = r.iloc[:, :-n_calls].copy()
    r.attrs = _call(X, meta).attrs
    last = ["divergence_time_p", "divergence_time_q", "onset_time_p", "onset_time_q", "divergence_time_margin",
           "onset_time_margin", "divergence_time_lo", "divergence_time_hi", "onset_time_lo", "onset_time_hi", "half_peak_time"]
    # the ends of the certified intervals (timing_certificate="interval") and the half-peak time of the difference
    assert list(r.columns[-len(last):]) == last and list(r.columns).index("reliable") == len(r.columns) - len(last) - 1
    for c, s in (("divergence_change_point", "divergence_time"), ("onset_change_point", "onset_time")):
        p, q = r[f"{s}_p"].to_numpy(float), r[f"{s}_q"].to_numpy(float)
        cp = r[c].to_numpy(float)
        assert np.array_equal(np.isfinite(p), np.isfinite(cp))
        assert np.array_equal(np.isfinite(q), np.isfinite(p))
        assert ((p[np.isfinite(p)] >= 0) & (p[np.isfinite(p)] <= 1)).all() and (q[np.isfinite(q)] >= p[np.isfinite(q)] - 1e-15).all()
    ok = r.divergence_time_q < r.attrs["fdr"]
    assert (r.divergence_screen_q[ok] < r.attrs["fdr"]).all()           # a certified divergence time implies a screened feature
    assert r.attrs["timing_margin"] == "sd:2&peak:0.5"


def test_a_step_on_day_4_is_certified_in_its_interval():
    X, meta = _design([0, 0, 0, 4, 4, 4, 4], n=30, G=400)
    r = _call(X, meta)
    lab = r.divergence_time_call.value_counts()
    assert lab.get("began in (3, 4]", 0) >= 0.7 * len(r)
    wrong = r.divergence_time_call.str.startswith("began") & (r.divergence_time_call != "began in (3, 4]")
    assert wrong.mean() < 0.05                                # a wrong interval at most at the level of the test
    on = r.onset_time_call.value_counts()
    assert on.get("began in (3, 4]", 0) >= 0.7 * len(r) and not on.index.str.startswith("at or before").any()
    # the call uses q at fdr, and the interval is chosen by the certificate and its two ends
    # are returned, divergence_change_point stays the change point estimate
    cert = r.divergence_time_call.str.startswith("began")
    ok = r.divergence_time_call == "began in (3, 4]"
    assert (r.divergence_time_q[cert] < 0.05).all() and (r.divergence_time_lo[ok] == 3).all() and (r.divergence_time_hi[ok] == 4).all()
    # timing_certificate="point": the label sits on the change point
    rp = _call(X, meta, timing_certificate="point")
    assert (rp.divergence_change_point[rp.divergence_time_call == "began in (3, 4]"] == 4).all()


def test_no_change_is_never_certified():
    X, meta = _design([0] * 7, G=1500)
    r = _call(X, meta)
    assert not r.divergence_time_call.str.startswith("began").any() and not r.divergence_time_call.str.startswith("at or before").any()
    assert not r.onset_time_call.str.startswith("began").any()


def test_a_difference_present_from_the_first_day_is_dated_at_or_before_the_first_time_point():
    """A change point at the first sampled time point gets the time value "at or before 1" (the difference departs from zero at the
    first time point, P = max(screen P, step-down P / its share)); no call of the time tests says pre-existing, and no later
    interval is certified."""
    from kudirect.core import TIME_SHARES
    X, meta = _design([4] * 7, n=6, G=600)
    r = _call(X, meta)
    first = r.divergence_change_point == 1
    ab = r.divergence_time_call == "at or before 1"
    assert first.mean() > 0.8 and ab.mean() > 0.5 and (r.divergence_change_point[ab] == 1).all()
    assert r.divergence_time_p[first].notna().all() and r.divergence_time_margin[first].isna().all()
    assert (r.divergence_time_q[ab] >= r.divergence_screen_q[ab] - 1e-15).all()         # the screen P enters the P by max
    assert r.divergence_time_call.str.startswith("began").mean() < 0.01
    assert not r.divergence_time_call.str.contains("pre-existing").any() and not r.onset_time_call.str.contains("pre-existing").any()
    assert not r.onset_time_call.str.startswith("at or before").any()
    assert (r.pre_existing_call[ab] == "pre-existing").mean() > 0.95      # the time value agrees with Pre-existing difference


def test_false_certification_under_the_boundary_configuration_is_at_most_alpha():
    """Null days, a difference exactly at the margin min(2 s, half the step) on day 3, a step of 4 s from day 4. A claim
    on day 1 or 2 is too early and a claim on day 4 or later too late; only day 3 is right. Without the Bonferroni
    split of the two parts the sum of the two kinds of error can exceed the level."""
    X, meta = _design([0, 0, 2, 4, 4, 4, 4], n=6, G=3000, seed=4)
    r = _call(X, meta)
    for c, s in (("divergence_change_point", "divergence_time"), ("onset_change_point", "onset_time")):
        wrong = (r[f"{s}_p"] < 0.05) & (r[c] != 3)
        assert wrong.mean() < 0.05


def test_margin_spec_is_validated_and_a_number_is_one_margin():
    X, meta = _design([0, 0, 0, 4, 4, 4, 4], G=300)
    for bad in ("tail:2", "sd:0", None, -1.0):     # "peak:0.5" alone is a margin (tests/test_margin_arguments.py)
        with pytest.raises(ValueError):
            _call(X, meta, timing_margin=bad)
    r = _call(X, meta, timing_margin=0.6)
    assert np.allclose(r.divergence_time_margin.dropna(), 0.6)
    assert _parse_margin("sd:2") == (2.0, None, None) and _parse_margin(1.5) == (None, None, 1.5)
    assert _parse_margin("sd:2&peak:0.5") == (2.0, 0.5, None)


def test_time_test_parts():
    """Two features on days 1-4: the first steps on day 3 and is flat before, the second was already beyond the
    margin on day 2. At day 3 the first passes and the second fails the flat part; on day 1 there is no flat part.
    The reported margin is half the simultaneous lower bound of the peak at the reference level, capped at 2 SD."""
    from scipy import stats
    from kudirect.core import _t_sf, TIME_SHARES
    E = np.array([[0.0, 0.0, 3.0, 3.0], [0.0, 3.0, 3.0, 3.0]])
    SE = np.full_like(E, 0.3)
    DF = np.full_like(E, 30.0)
    Pm = 2 * _t_sf(np.abs(E / SE), DF)
    p, d = _time_test(E, SE, DF, Pm, np.array([3.0, 3.0]), np.arange(1, 5), np.zeros(2), np.full(2, 1.0),
                      _parse_margin("sd:2&peak:0.5"), alpha_ref=0.05)
    c = stats.t.ppf(1 - TIME_SHARES[2] * 0.05 / (2 * 4), 30)
    assert np.allclose(d, min(2.0, 0.5 * (3.0 - c * 0.3))) and p[0] < 0.01 and p[1] > 0.5
    assert np.isclose(p[0], _stepdown_p(Pm)[0, 2] / TIME_SHARES[0])          # the flat part is 0 here, the difference part binds
    E1 = np.array([[1.0, 3.0, 3.0, 3.0], [0.0, 0.0, 0.0, 0.0]])
    P1 = 2 * _t_sf(np.abs(E1 / SE), DF)
    p1, _ = _time_test(E1, SE, DF, P1, np.array([1.0, np.nan]), np.arange(1, 5), np.zeros(2), np.ones(2),
                       _parse_margin("sd:2"))
    assert np.isclose(p1[0], min(1.0, 2 * _stepdown_p(P1)[0, 0])) and np.isnan(p1[1])   # day 1: the difference part alone


def test_the_p_value_is_the_smallest_level_that_certifies():
    """With the peak part the margin depends on the level; the P value is the smallest level at which the feature
    is certified, so it is certified just above P and not just below it."""
    import kudirect.core as C
    X, meta = _design([0, 0, 0, 3, 3, 3, 3], n=6, G=400, seed=8)
    r = _call(X, meta, timing_certificate="point")
    i = np.where((r.divergence_change_point == 4) & (r.divergence_time_p > 1e-4) & (r.divergence_time_p < 0.5))[0][:5]
    assert len(i) > 0
    # rebuild the inputs of _time_test for these rows through a second analysis with a recording wrapper
    seen = {}
    orig = C._time_test

    def rec(*a, **kw):
        if "b" not in seen:
            seen["b"] = (a, kw)
        return orig(*a, **kw)
    C._time_test = rec
    try:
        _call(X, meta, timing_certificate="point")
    finally:
        C._time_test = orig
    (E, SE, DF, Pm, cp, days, scr, sd, margin), kw = seen["b"]
    w_g, w_f, w_m = C.TIME_SHARES
    K = E.shape[1]
    for j in i:
        P = r.divergence_time_p.iloc[j]
        k = int(np.searchsorted(days, cp[j]))
        for a, expect in ((P * 1.001, True), (P * 0.99, False)):
            q = 1 - w_m * a / (2 * K)
            from scipy import stats
            cq = stats.t.ppf(q, DF[j].min())
            dl = min(2 * sd[j], 0.5 * max(0.0, np.max(np.abs(E[j]) - cq * SE[j])))
            pf = C._flat_part(E[[j]], SE[[j]], DF[[j]], np.array([k]), np.array([dl]))[0]
            ok = (scr[j] <= a) and (_stepdown_p(Pm)[j, k] <= w_g * a) and (pf <= w_f * a)
            assert ok == expect


def test_a_small_earlier_difference_is_not_dated_late_under_the_default_margin():
    """0.75 SD on day 3, then 1.5 SD from day 4 (30 replicates): the divergence began on day 3. Under the default
    margin a claim on a later day is rare; with a fixed margin of 2 SD the earlier 0.75 SD counts as no difference, so the
    later interval is certified for many features (the reason the peak part is the default)."""
    X, meta = _design([0, 0, 0.75, 1.5, 1.5, 1.5, 1.5], n=30, G=600, seed=9)
    late = lambda r: ((r.divergence_time_p < 0.05) & (r.divergence_change_point > 3)).mean()
    assert late(_call(X, meta)) < 0.05
    assert late(_call(X, meta, timing_margin="sd:2")) > 0.10


def _fake_call(lag, n_reference=60, n_lay=40, seed=0, weak=False):
    rng = np.random.default_rng(seed)
    t_ref = rng.integers(2, 5, n_reference).astype(float)
    t_lay = np.clip(rng.integers(2, 5, n_lay).astype(float) + lag, 1, 7)
    difference = np.r_[rng.uniform(2, 4, n_reference), rng.uniform(0.5, 1.0, n_lay) if weak else rng.uniform(2, 4, n_lay)]
    idx = [f"rna:r{i}" for i in range(n_reference)] + [f"gut:g{i}" for i in range(n_lay)]
    r = pd.DataFrame({"divergence_screen_q": 0.0, "divergence_change_point": np.r_[t_ref, t_lay], "max_abs_difference": difference,
                      "residual_sd": 1.0}, index=idx)
    r.attrs.update(time_points=list(range(1, 8)), fdr=0.05)
    return r


def test_layer_delay_calls_a_two_day_lag_and_not_a_zero_lag():
    L = kudirect.test_lag_between_layers(_fake_call(2, seed=1), "rna", resampling="features").iloc[0]
    assert L.lag_call == "lag" and L.lag_p < 0.01 and L.lag_q == L.lag_p and L.n_reference_features == 60
    L0 = kudirect.test_lag_between_layers(_fake_call(0, seed=2), "rna", resampling="features").iloc[0]
    assert L0.lag_call == "not significant" and L0.lag_p > 0.05
    Lm = kudirect.test_lag_between_layers(_fake_call(-2, seed=3), "rna", resampling="features").iloc[0]
    assert Lm.lag_call == "lead"
    assert "lag_equivalence_q" not in L.index and np.isfinite(L0.lag_equivalence_p)
    M = kudirect.extra.matched_layer_lag(_fake_call(2, seed=1), "rna", n_boot=300).iloc[0]
    assert M.lag_call == "lag" and M.lag_p < 0.01


def test_layer_delay_keeps_its_interval_and_needs_enough_features():
    r = _fake_call(2, n_lay=6, seed=4)
    L = kudirect.test_lag_between_layers(r, "rna", resampling="features").iloc[0]
    assert L.lag_call == "not tested" and np.isnan(L.lag_p) and np.isnan(L.lag_q)
    L2 = kudirect.test_lag_between_layers(r, "rna", min_features=5, resampling="features").iloc[0]
    assert L2.lag_call in ("lag", "not significant") and np.isfinite(L2.lag_p)
    for c in ("lag", "lag_lo", "lag_hi"):                    # the test draws come after the interval draws
        assert L[c] == L2[c] == kudirect.test_lag_between_layers(r, "rna", matched=False, resampling="features")[c].iloc[0]


def test_lag_test_without_detectability_columns_uses_the_hl_lag_alone():
    r = _fake_call(2, seed=5).drop(columns=["max_abs_difference", "residual_sd"])
    with pytest.warns(UserWarning, match="max_abs_difference"):
        L = kudirect.test_lag_between_layers(r, "rna", resampling="features")
    assert L.attrs["matched"] is False and L.lag_call.iloc[0] == "lag"


def test_a_layer_dated_later_only_by_weakness_is_not_called_lagging_by_the_matched_part():
    """The layer's change points sit one day later and its features are weak: the reference features of matching
    detectability (none here) cannot be told apart, so the matched part decides."""
    r = _fake_call(1, seed=6)
    a = kudirect.test_lag_between_layers(r, "rna", matched=False, resampling="features").iloc[0]
    b = kudirect.test_lag_between_layers(r, "rna", resampling="features").iloc[0]
    assert b.lag_p >= a.lag_p


def test_a_lag_on_the_margin_is_not_called_and_an_uneven_grid_widens_the_margin():
    """Reference at day 2 and layer at day 3 in every feature: the draws sit on the one-day margin, inside the null.
    On an uneven grid the margin is the widest interval that ends at a compared change point."""
    idx = [f"rna:r{i}" for i in range(20)] + [f"gut:g{i}" for i in range(20)]
    r = pd.DataFrame({"divergence_screen_q": 0.0, "divergence_change_point": [2.0] * 20 + [3.0] * 20, "max_abs_difference": 3.0,
                      "residual_sd": 1.0}, index=idx)
    r.attrs.update(time_points=list(range(1, 8)), fdr=0.05)
    L = kudirect.test_lag_between_layers(r, "rna", resampling="features").iloc[0]
    assert L.lag == 1.0 and L.lag_margin == 1.0 and L.lag_call == "not significant"
    rng = np.random.default_rng(0)
    r2 = pd.DataFrame({"divergence_screen_q": 0.0,
                       "divergence_change_point": np.r_[rng.choice([7.0, 10.0], 40), rng.choice([10.0, 14.0], 40)],
                       "max_abs_difference": 3.0, "residual_sd": 1.0},
                      index=[f"rna:r{i}" for i in range(40)] + [f"gut:g{i}" for i in range(40)])
    r2.attrs.update(time_points=[0, 1, 2, 3, 5, 7, 10, 14], fdr=0.05)
    L2 = kudirect.test_lag_between_layers(r2, "rna", resampling="features").iloc[0]
    assert L2.lag_margin == 4.0 and L2.lag_call == "not significant"
    assert kudirect.test_lag_between_layers(r2, "rna", margin=2.0, resampling="features").iloc[0].lag_margin == 2.0


def _call_pair(shift, n=40, seed=0, ref_day=3.0):
    rng = np.random.default_rng(seed)
    idx = [f"rna:r{i}" for i in range(n)] + [f"gut:g{i}" for i in range(n)]
    t = np.r_[rng.choice([2.0, 3.0, 4.0], n), np.clip(rng.choice([2.0, 3.0, 4.0], n) + shift, 1, 7)]
    r = pd.DataFrame({"divergence_screen_q": 0.0, "divergence_change_point": t}, index=idx)
    r.attrs.update(time_points=list(range(1, 8)), fdr=0.05)
    return r


def test_lag_change_calls_a_changed_lag_and_preserves_output_order():
    a, b = _call_pair(0, seed=1), _call_pair(3, seed=2)
    d = kudirect.test_lag_change(a, b, "rna", n_boot=500, resampling="features").iloc[0]
    assert d.lag_changed_call == "lag changed" and d.lag_changed_q == d.lag_changed_p < 0.05 and d.n_features_min == 40
    first = ["layer", "lag_a", "lag_b", "lag_difference", "lag_difference_lo", "lag_difference_hi", "lag_unchanged_lower_p",
             "lag_unchanged_upper_p", "lag_unchanged_p", "lag_changed_unguarded_p", "lag_difference_p"]
    out = kudirect.test_lag_change(a, _call_pair(0, seed=3), "rna", n_boot=500, resampling="features")
    assert list(out.columns[:len(first)]) == first
    assert set(out.lag_changed_call) <= {"lag changed", "lag unchanged*", "not significant", "not tested"}


def test_lag_change_needs_enough_features_and_counts_a_tie_for_the_null():
    a, b = _call_pair(0, n=6, seed=1), _call_pair(3, n=6, seed=2)
    d = kudirect.test_lag_change(a, b, "rna", n_boot=200, resampling="features").iloc[0]
    assert d.lag_changed_call == "not tested" and np.isnan(d.lag_changed_p) and d.n_features_min == 6
    # every feature on one day in both analyses: the draws sit exactly on the one-day margin
    def flat(day):
        r = pd.DataFrame({"divergence_screen_q": 0.0, "divergence_change_point": [2.0] * 20 + [day] * 20},
                         index=[f"rna:r{i}" for i in range(20)] + [f"gut:g{i}" for i in range(20)])
        r.attrs.update(time_points=list(range(1, 8)), fdr=0.05)
        return r
    t = kudirect.test_lag_change(flat(2.0), flat(3.0), "rna", n_boot=200, resampling="features").iloc[0]
    assert t.lag_difference == 1.0 and t.lag_changed_p == 1.0
    assert t.lag_changed_call in ("not significant", "lag unchanged*")


def _return_design(tail, n=6, G=3000, seed=11):
    """Intervention group 0, 6, 6, 6, 6 then `tail` on days 6-7 (residual SD units) against a flat control."""
    return _design([0, 6, 6, 6, 6, tail, tail], n=n, G=G, seed=seed)


def test_pooled_tail_of_a_group_uses_the_covariance_of_its_first_time_point():
    """The two tail changes from the first time point share the mean of the first time point: at equal replicates the
    pooled variance is 3/2 of the independent one, so the P values of the independent tail covariance are smaller."""
    X, meta = _return_design(0.0, G=400)
    independent = _call(X, meta, tail_covariance="independent", margin_test="shifted")
    shared = _call(X, meta, tail_covariance="shared", margin_test="shifted")
    ok = independent.response_back_to_baseline_p.notna() & shared.response_back_to_baseline_p.notna()
    assert (shared.response_back_to_baseline_p[ok] >= independent.response_back_to_baseline_p[ok] - 1e-12).all()
    # the differences between the groups are independent
    assert np.allclose(shared.difference_transient_p, independent.difference_transient_p, equal_nan=True)
    assert shared.attrs["tail_covariance"] == "shared" and shared.attrs["margin_test"] == "shifted"
    with pytest.raises(ValueError):
        _call(X, meta, tail_covariance="pooled")
    with pytest.raises(ValueError):
        _call(X, meta, margin_test="exact")


def test_back_and_sustained_hold_their_level_at_the_margin():
    """Tail exactly at the margin 2 SD (the SD part binds under a peak of 6 SD): both calls are false. The independent
    tail covariance with the shifted t test falls below P < 0.05 more often."""
    X, meta = _return_design(2.0)
    r = _call(X, meta)
    for c in ("response_back_to_baseline_p", "response_sustained_p", "difference_transient_p", "difference_persistent_p"):
        assert (r[c] < 0.05).mean() < 0.065, c
    independent = _call(X, meta, tail_covariance="independent", margin_test="shifted")
    assert (independent.response_sustained_p < 0.05).mean() > (r.response_sustained_p < 0.05).mean()


def test_noncentral_t_tails_are_finite_far_out():
    from kudirect.core import _nct_cdf, _nct_sf
    v = _nct_cdf(np.array([-30.0, -60.0, 10.0]), np.array([40.0, 200.0, np.inf]), np.array([8.0, 12.0, 8.0]))
    w = _nct_sf(np.array([30.0, 10.0]), np.array([40.0, 40.0]), np.array([8.0, 8.0]))
    assert np.isfinite(v).all() and np.isfinite(w).all() and v[0] < 1e-10 and abs(w[1] - 0.0969) < 1e-3


def test_own_sd_margin_holds_its_level_when_the_tested_group_is_quieter():
    """Intervention group at half the SD of the control, tail exactly at 2 of its own SD: with the group's own SD in the
    margin (baseline_sd="own") the calls keep their level; with the pooled SD the margin is wider than the group's
    own 2 SD and "back to baseline" is certified more often."""
    rng = np.random.default_rng(13)
    G, n = 3000, 6
    s = 0.3 * np.exp(rng.normal(0, 0.3, G))
    pat = np.array([0, 6, 6, 6, 6, 2, 2.0])
    sg = rng.choice([-1, 1], G)
    cols, X = [], []
    for group, f, mu in (("Low", 1.0, np.zeros((G, 7))), ("High", 0.5, sg[:, None] * pat[None, :] * 0.5 * s[:, None])):
        for j, t in enumerate(DAYS):
            for k in range(n):
                X.append(8 + mu[:, j] + f * s * rng.standard_normal(G)); cols.append((f"{group}_{t}_{k}", group, t))
    X = pd.DataFrame(np.column_stack(X), index=[f"g{i}" for i in range(G)], columns=[c[0] for c in cols])
    meta = pd.DataFrame(cols, columns=["s", "group", "day"]).set_index("s")
    own = _call(X, meta)
    pooled = _call(X, meta, baseline_sd="pooled")
    assert (own.response_back_to_baseline_p < 0.05).mean() < 0.065 and (own.response_sustained_p < 0.05).mean() < 0.065
    assert (pooled.response_back_to_baseline_p < 0.05).mean() > (own.response_back_to_baseline_p < 0.05).mean()


def test_difference_persistence_with_a_binding_peak_margin_holds_its_level():
    """A plateau of 3 SD and a tail at half of it (1.5 SD < 2 SD, so the peak part binds): difference transient and
    difference persistent are both false. The simultaneous bound on the peak keeps them at their level; the one-SE margin
    lacks the simultaneous bound."""
    X, meta = _design([0, 3, 3, 3, 3, 1.5, 1.5], n=6, G=3000, seed=21)
    r = _call(X, meta)
    one_se = _call(X, meta, persistence_peak="se")
    assert (r.difference_transient_p < 0.05).mean() < 0.065 and (r.difference_persistent_p < 0.05).mean() < 0.065
    assert (one_se.difference_transient_p < 0.05).mean() > (r.difference_transient_p < 0.05).mean()
    assert r.attrs["persistence_peak"] == "bound" and r.attrs["baseline_sd"] == "own"
    for bad in (dict(baseline_sd="group"), dict(persistence_peak="lcb")):
        with pytest.raises(ValueError):
            _call(X.iloc[:50], meta, **bad)


def test_order_of_a_pre_existing_feature_without_an_order_is_not_tested():
    X, meta = _design([4] * 7, n=6, G=400)
    r = _call(X, meta)
    pe = r.pre_existing_call == "pre-existing"
    assert pe.mean() > 0.5
    assert not ((r.onset_divergence_order_call == "not significant") & pe).any()
    assert not ((r.onset_divergence_order_call == "same sampling interval") & pe).any()


def test_cli_first_defaults_to_the_f_screen():
    import argparse
    from kudirect import cli
    with open(cli.__file__, encoding="utf-8") as fh:
        src = fh.read()
    assert 'choices=["f", "simes", "simes_f", "union"], default="f"' in src


def _crossed(shift=0.0, scale=1.0, n=10, G=300, seed=0, amp=5.0, peak=4.0, width=1.0):
    """group x genotype x day 1-7: the difference between the groups is a pulse peaking at `peak` in WT and at peak + shift
    (times scale) in KO."""
    rng = np.random.default_rng(seed)
    s = 0.3 * np.exp(rng.normal(0, 0.2, G))
    sg = rng.choice([-1, 1], G)
    pulse = lambda p: np.exp(-0.5 * ((DAYS - p) / width) ** 2)
    d1 = sg[:, None] * amp * s[:, None] * pulse(peak)[None, :]
    d2 = scale * sg[:, None] * amp * s[:, None] * pulse(peak + shift)[None, :]
    cols, X = [], []
    for geno in ("WT", "KO"):
        for group in ("Low", "High"):
            for j, t in enumerate(DAYS):
                for r in range(n):
                    mu = 8 + (d2[:, j] if geno == "KO" else d1[:, j]) * (group == "High")
                    X.append(mu + s * rng.standard_normal(G)); cols.append((f"{geno}_{group}_{t}_{r}", group, geno, t))
    X = pd.DataFrame(np.column_stack(X), index=[f"g{i}" for i in range(G)], columns=[c[0] for c in cols])
    meta = pd.DataFrame(cols, columns=["s", "group", "geno", "day"]).set_index("s")
    return X, meta


def _second(X, meta, **kw):
    return kudirect.test_second_intervention(X, meta, "group", "geno", "Low", "High", "WT", "KO", warn_first_time_point=False, n_boot=20, **kw)


def test_peak_time_test_calls_a_two_day_shift_and_not_a_size_change():
    r = _second(*_crossed(shift=2.0))
    peak_cols = ["second_control_peak_time", "second_intervention_peak_time", "peak_shift", "peak_time_margin", "peak_later_p",
           "peak_earlier_p", "peak_time_p", "peak_time_q", "peak_time_call", "peak_time_reason", "size_aligned_p",
           "size_aligned_q"]
    assert all(c in r.columns for c in peak_cols)
    assert set(r.peak_time_call) <= {"peak later", "peak earlier", "not significant", "not tested"}
    assert (r.peak_time_call == "peak later").mean() > 0.5 and not (r.peak_time_call == "peak earlier").any()
    # the peak moved and the size on the aligned time points did not change
    assert (r.peak_time_call.isin(["peak later", "peak earlier"]) & ~(r.size_aligned_q < 0.05)).mean() > 0.4
    s = _second(*_crossed(shift=0.0, scale=2.0, seed=1))
    assert not s.peak_time_call.isin(["peak later", "peak earlier"]).any()
    assert (s.size_changed_call == "size changed").mean() > 0.8


def test_peak_time_p_is_twice_the_smaller_direction_and_needs_the_screen():
    r = _second(*_crossed(shift=2.0, seed=2))
    t = r.peak_time_p.notna()
    assert np.allclose(r.peak_time_p[t], np.minimum(1, 2 * np.minimum(r.peak_later_p[t], r.peak_earlier_p[t])))
    changed = r.difference_changed_call == "difference changed"
    both = t & changed & (r.peak_time_reason == "")
    one = t & r.peak_time_reason.str.startswith("only ")
    assert both.any() and not (r.peak_time_reason[both] != "").any()
    assert (r.peak_earlier_p[one & r.peak_time_reason.str.startswith("only later")] == 1).all()
    q_ok = r.peak_time_q.notna()
    assert (changed[q_ok]).all() and (r.peak_time_q[q_ok] >= r.peak_time_p[q_ok] - 1e-12).all()
    assert (r.peak_time_call[~changed] == "not tested").all()
    assert r.peak_time_reason[~changed].str.endswith("interaction screen not passed").all()
    nt = r.peak_time_call == "not tested"
    assert (r.peak_time_reason[nt] != "").all()                 # a reason exists for every feature not tested


def test_no_change_gives_no_peak_time_call_and_no_size_change():
    r = _second(*_crossed(shift=0.0, scale=1.0, seed=3))
    assert not r.peak_time_call.isin(["peak later", "peak earlier"]).any()
    assert (r.size_changed_call != "size changed").mean() > 0.95


def _peaks(F, n_shift, scale=40.0, seed=0):
    """Differences of two levels on days 1-7: the first n_shift features peak at 2.5 (second control) and 6 (second
    intervention), the rest are noise; residual SD 1, 20 df."""
    t = np.arange(1, 8.)
    rng = np.random.default_rng(seed)
    pulse = lambda p: np.exp(-0.5 * (t - p) ** 2)
    difference = 0.01 * rng.standard_normal((2, F, 7))
    difference[0, :n_shift] += scale * pulse(2.5); difference[1, :n_shift] += scale * pulse(6.0)
    return difference, np.ones((2, F, 7)), np.ones((F, 7)), np.ones(7), np.full((F, 7), 20.0), t


def test_peak_time_redraws_let_a_rare_screen_reach_a_tenth_of_fdr():
    from kudirect.peaktime import peak_time_test, floor_draws, B_FINE
    assert floor_draws(2000, 500, 0.05) == B_FINE and floor_draws(2000, 0, 0.05) == B_FINE
    for G, R, fdr in [(4000, 4, 0.05), (20000, 10, 0.05), (20000, 7, 0.10)]:
        B = floor_draws(G, R, fdr)
        assert 2.0 / (B + 1) * G / R < fdr / 10 <= 2.0 / B * G / R
    difference, seu, s2, dw, dft, t = _peaks(4000, 6)
    screen = np.zeros(4000, bool); screen[:4] = True            # R / G = 0.1%: 40,000 redraws cannot reach fdr
    r = peak_time_test(difference, seu, s2, dw, dft, t, screen, fdr=0.05)
    Bs = floor_draws(4000, 4, 0.05)
    assert r["B"] == 2000 and r["B_fine"] == B_FINE and r["B_screened"] == Bs > B_FINE
    assert (r["draws"][:4] == Bs).all() and (r["draws"][4:6] == B_FINE).all()
    assert np.allclose(r["p_later"][:4], 1.0 / (Bs + 1))           # no draw against the shift
    assert (r["q"][:4] < 0.05 / 10).all() and (r["value"][:4] == "later").all()
    assert (r["value"][4:] == "not tested").all() and np.isnan(r["q"][4:]).all()


def test_batched_peak_time_draws_are_one_stream_per_feature():
    from kudirect.core import feature_rngs, feature_keys
    from kudirect.peaktime import _draw_counts, _draw_counts_batched
    difference, seu, s2, dw, dft, t = _peaks(6, 6, scale=1.5)
    y, sd, df, m = difference, np.sqrt(s2)[None] * seu, np.full(6, 20.0), np.ones(6)
    keys = feature_keys(range(6))
    one = _draw_counts(y, sd, df, t, 900, feature_rngs(1, keys), m)
    same = _draw_counts_batched(y, sd, df, t, 900, feature_rngs(1, keys), m, step=900)
    assert all(np.array_equal(a, b) for a, b in zip(one, same))
    g = feature_rngs(1, keys)
    a1 = _draw_counts(y, sd, df, t, 400, g, m); a2 = _draw_counts(y, sd, df, t, 400, g, m)
    split = _draw_counts_batched(y, sd, df, t, 800, feature_rngs(1, keys), m, step=400)
    assert all(np.array_equal(x + z, w) for x, z, w in zip(a1, a2, split))


def test_aligned_size_test_is_read_at_the_stagewise_level():
    r = _second(*_crossed(shift=2.0, scale=2.0, seed=5))
    G, R = len(r), int((r.difference_changed_call == "difference changed").sum())
    T = r.peak_time_call.isin(["peak later", "peak earlier"])
    assert T.sum() > 20 and r.size_aligned_q[~T].isna().all()
    p = r.size_aligned_p[T].fillna(1.0)
    assert np.allclose(r.size_aligned_q[T], np.minimum(1.0, p * G / R))
    both = T & (r.size_aligned_q < 0.05)
    assert both.any()
    assert set(r.attrs["peak_time_draws"]) == {"B", "B_fine", "B_screened"}
    assert r.attrs["peak_time_draws"]["B_screened"] >= r.attrs["peak_time_draws"]["B_fine"]


def _hour_call(every, n=600):
    """A result on a 6-hour grid (hours 0-48): reference changes at 12, 18 and 24 h, the layer at the same times, with
    every `every`-th layer feature 6 h later (0: none). every=3 gives a lag of 2 h."""
    t_ref = np.tile([12.0, 18.0, 24.0], n // 3)
    shift = np.zeros(n)
    if every:
        shift[::every] = 6.0
    r = pd.DataFrame({"divergence_screen_q": 0.0, "divergence_change_point": np.r_[t_ref, t_ref + shift]},
                     index=[f"rna:r{i}" for i in range(n)] + [f"gut:g{i}" for i in range(n)])
    r.attrs.update(time_points=list(range(0, 49, 6)), fdr=0.05)
    return r


def test_lag_difference_margin_follows_the_sampling_grid():
    a, b = _hour_call(0), _hour_call(3)
    d = kudirect.test_lag_change(a, b, "rna", n_boot=300, resampling="features").iloc[0]
    assert d.lag_difference == pytest.approx(2.0) and d.lag_margin == 6.0
    assert d.lag_changed_call != "lag changed" and not d.lag_changed_unguarded_p < 0.05
    fixed = kudirect.test_lag_change(a, b, "rna", n_boot=300, margin=1.0, resampling="features").iloc[0]
    assert fixed.lag_margin == 1.0 and fixed.lag_changed_call == "lag changed"


def test_lag_difference_margin_on_the_unit_grid_is_one_day():
    out = kudirect.test_lag_change(_call_pair(0, seed=1), _call_pair(3, seed=2), "rna", n_boot=200, resampling="features")
    assert out.lag_margin.iloc[0] == 1.0
    explicit = kudirect.test_lag_change(_call_pair(0, seed=1), _call_pair(3, seed=2), "rna", n_boot=200, margin=1.0, resampling="features")
    pd.testing.assert_frame_equal(out, explicit)


def test_lag_difference_alpha_defaults_to_the_fdr_of_the_analyses():
    a, b = _call_pair(0, seed=1), _call_pair(3, seed=2)
    for r in (a, b):
        r.attrs["fdr"] = 0.10
    assert kudirect.test_lag_change(a, b, "rna", n_boot=100, resampling="features").attrs["alpha"] == 0.10
    assert kudirect.test_lag_change(a, b, "rna", n_boot=100, fdr=0.05, resampling="features").attrs["alpha"] == 0.05
    b.attrs["fdr"] = 0.05
    with pytest.warns(UserWarning, match="different fdr"):
        assert kudirect.test_lag_change(a, b, "rna", n_boot=100, resampling="features").attrs["alpha"] == 0.05


def test_the_call_lag_unchanged_reads_the_two_one_sided_tests():
    """The call is "lag unchanged*" only when the test of a changed lag is "not significant" and lag_unchanged_p < alpha,
    else "not significant"."""
    a = _call_pair(0, seed=1)
    same = kudirect.test_lag_change(a, _call_pair(0, seed=1), "rna", n_boot=200, resampling="features")
    s = same.iloc[0]
    assert s.lag_unchanged_p < same.attrs["alpha"] == 0.05
    assert s.lag_changed_call == "lag unchanged*"
    moved = kudirect.test_lag_change(a, _call_pair(3, seed=2), "rna", n_boot=200, resampling="features").iloc[0]
    assert moved.lag_changed_call == "lag changed"
    # no screened layer feature in one analysis: no P values, no call of an unchanged lag
    empty = _call_pair(0, seed=2)
    empty["divergence_screen_q"] = np.where(empty.index.str.startswith("gut"), 1.0, 0.0)
    e = kudirect.test_lag_change(a, empty, "rna", n_boot=50, resampling="features").iloc[0]
    assert np.isnan(e.lag_unchanged_p) and np.isnan(e.lag_margin) and e.lag_changed_call != "lag unchanged*"
    # the call reads lag_unchanged_p at the level: at a level below every attainable P it is not significant
    tight = kudirect.test_lag_change(a, _call_pair(0, seed=1), "rna", n_boot=200, alpha=1e-6, resampling="features").iloc[0]
    assert tight.lag_changed_call != "lag unchanged*"
    # fewer than min_features features in a set (n_features_min < min_features): lag_changed_call is "not tested", and
    # the two one-sided tests are not read even where lag_unchanged_p is below alpha
    few = kudirect.test_lag_change(a, _call_pair(0, seed=1), "rna", n_boot=200, min_features=41, resampling="features").iloc[0]
    assert few.n_features_min == 40 < 41 and few.lag_changed_call == "not tested" and few.lag_unchanged_p < 0.05


def test_matched_layer_lag_counts_layer_features_without_a_reference():
    r = _fake_call(2, n_lay=20, seed=1)
    r["divergence_screen_q"] = np.where(r.index.str.startswith("rna"), 1.0, 0.0)
    m = kudirect.extra.matched_layer_lag(r, "rna", n_boot=50).iloc[0]
    L = kudirect.test_lag_between_layers(r, "rna", n_boot=50, resampling="features").iloc[0]
    assert m.n_features == L.n_features == 20 and m.n_reference_features == 0 and np.isnan(m.lag)


def test_default_onset_dates_a_first_interval_step():
    X, meta = _design([0, 4, 4, 4, 4, 4, 4], n=6, G=400)
    r = _call(X, meta)
    assert (r.onset_time_call == "began in (1, 2]").mean() > 0.8
    assert not r.onset_time_call.str.startswith("at or before").any()
    assert r.attrs["time_test"]["onset_first_share"] == 0.5
    no_share = _call(X, meta, onset_first_share=0)
    unchanged = [c for c in r if c not in ("onset_time_p", "onset_time_q")]
    pd.testing.assert_frame_equal(r[unchanged], no_share[unchanged], check_exact=True)


def test_onset_share_validation():
    X, meta = _design([0] * 7, G=20)
    for bad in (-0.1, 1, np.nan, True, "0.5"):
        with pytest.raises(ValueError, match="onset_first_share"):
            _call(X, meta, onset_first_share=bad)
