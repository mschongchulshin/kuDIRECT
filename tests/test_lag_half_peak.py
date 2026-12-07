# -*- coding: utf-8 -*-
"""the half-peak time read by the lag tests and the guard that is used only where the layers differ in
detectability (matched="auto")."""
import warnings

import numpy as np
import pandas as pd
import pytest

import kudirect
from kudirect import layers
from kudirect.core import half_peak_time


def test_half_peak_time_is_the_first_time_point_at_half_of_the_signed_peak():
    Z = np.array([[0.1, 0.5, 2.0, 4.0, 3.0],        # peak 4 at the fourth time point, half reached at the third
                  [0.2, -1.0, -6.0, -2.0, 0.0],     # negative peak: the sign of the peak is used
                  [3.0, -8.0, 1.0, 0.0, 0.0],       # a positive value before a negative peak does not count
                  [np.nan, np.nan, np.nan, np.nan, np.nan]])
    t = half_peak_time(Z, [1, 2, 3, 4, 5])
    assert t[:3].tolist() == [3.0, 3.0, 2.0] and np.isnan(t[3])


def test_half_peak_time_does_not_depend_on_the_size_of_the_series():
    Z = np.array([[0.0, 1.0, 2.0, 3.0, 4.0, 4.0]])
    assert half_peak_time(Z, range(6))[0] == half_peak_time(10 * Z, range(6))[0] == 2.0


def _joint(seed, n=6, s_other=1.0):
    """two layers of 60 features, 30 with a gradual change from day 3 on; the other layer `s_other` times as large"""
    rng = np.random.default_rng(seed)
    days = np.arange(1, 8)
    meta = pd.DataFrame([(g, d, f"{g}_{d}_{r}") for g in ("control", "case") for d in days for r in range(n)],
                        columns=["group", "time", "sample"]).set_index("sample")
    case, tm = (meta.group == "case").to_numpy(), meta.time.to_numpy()
    rows, idx = [], []
    for name, s in (("ref", 8.0), ("other", 8.0 * s_other)):
        for k in range(60):
            mu = np.where(case & (tm >= 3), s * np.minimum(1.0, (tm - 2) / 4.0), 0.0) if k < 30 else 0.0
            rows.append(mu + rng.standard_normal(len(meta)))
            idx.append(f"{name}:f{k:02d}")
    X = pd.DataFrame(np.vstack(rows), index=idx, columns=meta.index)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return kudirect.test_intervention(X, meta, "group", "control", "case", time_col="time", warn_first_time_point=False, n_boot=50, seed=1)


def test_the_result_has_half_peak_time_where_it_has_a_change_point():
    r = _joint(0)
    assert "half_peak_time" in r.columns
    assert (r.half_peak_time.notna() == r.divergence_change_point.notna()).all()
    g = r.attrs["difference_stats"]
    ok = r.divergence_change_point.notna().to_numpy()
    assert np.array_equal(r.half_peak_time.to_numpy()[ok], half_peak_time(g["t"], g["time_points"])[ok])


def test_a_weaker_layer_with_the_same_course_is_not_dated_later_by_the_half_peak_time():
    r = _joint(1, s_other=0.3)
    half = kudirect.test_lag_between_layers(r, "ref", matched=False).iloc[0]
    change_point = kudirect.test_lag_between_layers(r, "ref", time_estimate="divergence_change_point",
                                                    matched=False).iloc[0]
    assert abs(half.lag) < 0.5 < change_point.lag
    assert half.lag_call == "not significant"


def test_auto_uses_the_guard_only_where_the_layers_differ_in_detectability():
    same, weak = _joint(2), _joint(3, s_other=0.3)
    a = kudirect.test_lag_between_layers(same, "ref").iloc[0]
    b = kudirect.test_lag_between_layers(weak, "ref").iloc[0]
    assert 1 / 1.5 <= a.lag_detectability_ratio <= 1.5 and not a.lag_matched
    assert b.lag_detectability_ratio < 1 / 1.5 and b.lag_matched
    off = kudirect.test_lag_between_layers(same, "ref", matched=False).iloc[0]
    assert a.lag_p == off.lag_p
    c = kudirect.test_lag_change(same, weak, "ref").iloc[0]
    assert c.lag_matched and c.lag_detectability_ratio_change < 1 / 1.5
    assert not kudirect.test_lag_change(same, _joint(4), "ref").iloc[0].lag_matched


def test_a_table_without_half_peak_time_takes_it_from_the_difference_statistics_or_falls_back():
    r = _joint(5)
    bare = r.drop(columns="half_peak_time")  # Fitted difference statistics remain available in attrs.
    pd.testing.assert_frame_equal(kudirect.test_lag_between_layers(bare, "ref"), kudirect.test_lag_between_layers(r, "ref"))
    disk = pd.DataFrame(bare)                              # a table read from disk: no attrs
    disk.attrs = dict(time_points=r.attrs["time_points"], fdr=r.attrs["fdr"])
    with pytest.warns(UserWarning, match="half_peak_time"):
        fb = kudirect.test_lag_between_layers(disk, "ref", resampling="features")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        expected = kudirect.test_lag_between_layers(r, "ref", time_estimate="divergence_change_point", matched=True,
                                                    resampling="features")
    assert fb.attrs["time_estimate"] == "divergence_change_point" and fb.attrs["matched"] is True and fb.attrs["time_fallback"]
    pd.testing.assert_frame_equal(fb, expected)
