import numpy as np
import pandas as pd
import pytest

import kudirect
def _layer(name, animals, shift, F=60, seed=0, drop=()):
    rng = np.random.default_rng(seed)
    days = np.repeat(np.arange(1, 8), 6)
    group = np.tile(["Low", "Low", "Low", "High", "High", "High"], 7)
    ids = [f"{name}_{a}" for a in animals]
    X = pd.DataFrame(rng.normal(size=(F, len(ids))), index=[f"f{i}" for i in range(F)], columns=ids)
    on = (group == "High") & (days >= 2 + shift)
    X.loc[X.index[:20], np.array(ids)[on]] += 4.0
    meta = pd.DataFrame({"day": days, "group": group, "animal": [str(a) for a in animals]}, index=ids)
    keep = [i for i, a in zip(ids, animals) if a not in drop]
    return X[keep], meta.loc[keep]


def test_join_stacks_shared_animals_and_zscores_within_layer():
    animals = list(range(42))
    A = _layer("rna", animals, 0, seed=1)
    B = _layer("taxa", animals, 2, seed=2, drop=(5, 6))
    J, meta = kudirect.join_layers({"rna": A, "taxa": B}, "animal", check_cols=["group", "day"])
    assert J.shape == (120, 40) and list(J.columns) == list(meta.index)
    assert set(J.attrs["layer"]) == {"rna", "taxa"}
    z = J.loc["rna:f30"]
    assert z.notna().all()
    # z-scored over the layer's own 42 samples, before the two animals missing from taxa are dropped
    full = A[0].loc["f30"]
    exp = (full - full.mean()) / full.std()
    np.testing.assert_allclose(z.values, exp[[f"rna_{a}" for a in meta.index]].values)


def test_join_drops_sparse_features():
    animals = list(range(42))
    A = _layer("rna", animals, 0, seed=1); B = _layer("taxa", animals, 0, seed=2)
    X = A[0].copy(); X.iloc[0, :20] = np.nan          # 22 of 42 present, under 70%
    J, _ = kudirect.join_layers({"rna": (X, A[1]), "taxa": B}, "animal")
    assert "rna:f0" not in J.index and "rna:f1" in J.index


def test_join_rejects_bad_input():
    animals = list(range(42))
    A = _layer("rna", animals, 0); B = _layer("taxa", animals, 0)
    m = B[1].copy(); m.loc[m.index[0], "group"] = "High" if m.iloc[0]["group"] == "Low" else "Low"
    with pytest.raises(ValueError, match="disagrees"):
        kudirect.join_layers({"rna": A, "taxa": (B[0], m)}, "animal", check_cols=["group"])
    m2 = B[1].copy(); m2.loc[m2.index[1], "animal"] = m2.iloc[0]["animal"]
    with pytest.raises(ValueError, match="more than one sample"):
        kudirect.join_layers({"rna": A, "taxa": (B[0], m2)}, "animal")
    with pytest.raises(ValueError, match="at least two"):
        kudirect.join_layers({"rna": A}, "animal")


def test_lag_recovers_a_planted_two_day_delay():
    animals = list(range(42))
    J, meta = kudirect.join_layers({"rna": _layer("rna", animals, 0, seed=1),
                                  "taxa": _layer("taxa", animals, 2, seed=2)}, "animal")
    r = kudirect.test_intervention(J, meta, "group", "Low", "High", warn_first_time_point=False, n_boot=50)
    lag = kudirect.test_lag_between_layers(r, "rna", n_boot=50, resampling="features")
    row = lag.set_index("layer").loc["taxa"]
    assert abs(row.lag - 2.0) < 0.1 and row.lag_lo <= row.lag <= row.lag_hi
    assert kudirect.test_lag_between_layers(r, "rna", n_boot=50, resampling="features").equals(lag)


def test_lag_needs_timing_columns():
    animals = list(range(42))
    J, meta = kudirect.join_layers({"rna": _layer("rna", animals, 0), "taxa": _layer("taxa", animals, 1)}, "animal")
    r = kudirect.test_intervention(J, meta, "group", "Low", "High", warn_first_time_point=False, timing=None)
    with pytest.raises(ValueError, match="timing='change_point'"):
        kudirect.test_lag_between_layers(r, "rna", resampling="features")


def _fake_result(lag, n_reference=80, n_lay=40, seed=0, weak=False):
    """The table of a joint analysis: features with the call divergence, with change points, max_abs_difference and
    residual_sd."""
    rng = np.random.default_rng(seed)
    t_ref = rng.integers(2, 4, n_reference).astype(float)
    t_lay = rng.integers(2, 4, n_lay).astype(float) + lag
    difference = np.r_[rng.uniform(2, 4, n_reference), rng.uniform(0.5, 1.0, n_lay) if weak else rng.uniform(2, 4, n_lay)]
    idx = [f"rna:r{i}" for i in range(n_reference)] + [f"gut:g{i}" for i in range(n_lay)]
    return pd.DataFrame({"divergence_call": "divergence", "divergence_change_point": np.r_[t_ref, t_lay],
                         "max_abs_difference": difference, "residual_sd": 1.0}, index=idx)


def test_lag_difference_reads_a_shift_and_certifies_none():
    a, b = _fake_result(0, seed=1), _fake_result(2, seed=2)
    d = kudirect.test_lag_change(a, b, "rna", times=range(1, 8), resampling="features").set_index("layer").loc["gut"]
    assert abs(d.lag_difference - 2.0) < 0.25 and d.lag_changed_unguarded_p < 0.05
    same = kudirect.test_lag_change(a, _fake_result(0, seed=1), "rna", times=range(1, 8), resampling="features").set_index("layer").loc["gut"]
    assert same.lag_difference == 0.0 and same.lag_unchanged_p < 0.05 and not same.lag_changed_unguarded_p < 0.05


def test_interval_lag_is_the_median_of_the_spread_pairwise_differences():
    """Each change point uniform over the sampling interval that ends at it, on an uneven grid (the pairwise
    differences are trapezoids), against a brute-force Monte Carlo of the same spread."""
    from kudirect.layers import _hl_interval, _widths
    grid = np.array([1.0, 2.0, 3.0, 5.0, 7.0])
    w = _widths(grid)
    assert np.allclose(w(grid), [1, 1, 1, 2, 2])
    rng = np.random.default_rng(5)
    for va, ca, vb, cb in (([3.0, 5.0], [4, 3], [5.0, 7.0], [2, 5]), ([1.0, 2.0], [5, 1], [2.0, 3.0, 5.0], [1, 3, 2])):
        va, vb = np.array(va), np.array(vb)
        ia = rng.choice(len(va), 400000, p=np.array(ca) / sum(ca))
        ib = rng.choice(len(vb), 400000, p=np.array(cb) / sum(cb))
        brute = np.median(vb[ib] - rng.random(ib.size) * w(vb[ib]) - (va[ia] - rng.random(ia.size) * w(va[ia])))
        assert abs(_hl_interval(va, ca, vb, cb, w)[0] - brute) < 0.01


def test_interval_lag_takes_the_middle_of_a_flat_median():
    from kudirect.layers import _hl_interval, _widths
    w = _widths(np.arange(1.0, 8.0))
    assert abs(_hl_interval(np.array([1.0]), [3], np.array([1.0, 4.0]), [3, 3], w)[0] - 1.5) < 1e-6


def test_lag_unchanged_is_certified_when_whole_day_lags_agree():
    """Change points on whole days: the whole-day lags of the two analyses are both 0, and draws of a whole-day
    median would put about a quarter of the differences exactly on the one-day margin."""
    def result(seed):
        rng = np.random.default_rng(seed)
        t_ref = rng.choice([2.0, 3.0, 4.0], 40)
        t_lay = np.clip(rng.permutation(t_ref) + np.round(rng.normal(0, 1, 40)), 2, 7)
        return pd.DataFrame({"divergence_call": "divergence", "divergence_change_point": np.r_[t_ref, t_lay]},
                            index=[f"rna:r{i}" for i in range(40)] + [f"gut:g{i}" for i in range(40)])
    rows = [kudirect.test_lag_change(result(2 * s), result(2 * s + 1), "rna", times=range(1, 8), resampling="features").iloc[0]
            for s in range(6)]
    # the two one-sided tests show an unchanged lag (both P values below the level) and the one-sided test beyond the
    # margin does not show a changed lag, at the level 0.05 of the calls
    assert sum(c.lag_unchanged_p < 0.05 and not c.lag_changed_unguarded_p < 0.05 for c in rows) >= 4
    assert not any(c.lag_changed_unguarded_p < 0.05 for c in rows)


def test_lag_difference_spreads_each_analysis_over_its_own_grid():
    """Two analyses that kept different time points: reference at day 4 and layer at day 5 in both. On days
    1-7 the lag is 1 day; an analysis that dropped days 2 and 3 spreads day 4 over (1, 4], so its lag is
    1 + (3 - 1) / 2."""
    def result(times):
        r = pd.DataFrame({"divergence_screen_q": 0.0, "divergence_change_point": [4.0] * 20 + [5.0] * 20},
                         index=[f"rna:r{i}" for i in range(20)] + [f"gut:g{i}" for i in range(20)])
        r.attrs.update(time_points=list(times), fdr=0.05)
        return r
    a, b = result(range(1, 8)), result([1, 4, 5, 6, 7])
    for t in (None, (range(1, 8), [1, 4, 5, 6, 7])):
        x = kudirect.test_lag_change(a, b, "rna", n_boot=50, times=t, resampling="features").iloc[0]
        assert abs(x.lag_a - 1.0) < 1e-6 and abs(x.lag_b - 2.0) < 1e-6
    assert abs(kudirect.test_lag_between_layers(b, "rna", resampling="features").lag.iloc[0] - 2.0) < 1e-6


def test_matched_lag_compares_features_of_equal_detectability():
    res = _fake_result(1, seed=3)
    m = kudirect.extra.matched_layer_lag(res, "rna", n_boot=200, times=range(1, 8)).set_index("layer").loc["gut"]
    assert m.n_features == 40 and m.lag_lo <= m.lag <= m.lag_hi and 0.5 < m.lag < 1.5
    with pytest.raises(ValueError):
        kudirect.extra.matched_layer_lag(res.drop(columns="residual_sd"), "rna")
