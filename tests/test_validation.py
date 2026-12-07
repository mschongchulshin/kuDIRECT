"""Missing cells read as missing, not as a zero difference; argument checks for screen, persistence_margin and
confirm/screen; the `reliable` threshold as an argument; the constants of the time tests in attrs; a design with three
time points."""
import warnings

import numpy as np
import pandas as pd
import pytest

import kudirect
from kudirect.core import _change_point, _parse_persistence_margin

from test_time_tests import _design

STEP3 = [0, 0, 6, 6, 6, 6, 6]


def _call(X, meta, **kw):
    return kudirect.test_intervention(X, meta, "group", "Low", "High", warn_first_time_point=False, n_boot=50, **kw)


def _blank(X, meta, rows, day, group):
    Xm = X.copy()
    Xm.loc[rows, meta.index[(meta.day == day) & (meta.group == group)]] = np.nan
    return Xm


# ------------------------------------------------------------------ missing cells
def test_change_point_reads_a_missing_day_as_missing():
    z = np.array([[0.1, -0.2, 0.3, np.nan, 5, 6, 5],          # step from day 4, day 4 missing
                  [0.1, -0.2, 0.3, 0.1, 0.2, -0.1, np.nan],   # never moves, last day missing
                  [0.1, -0.2, 0.3, 4.0, 5, 6, 5]])            # the complete series
    days = np.arange(1, 8)
    point = _change_point(z, days, 3.84)
    assert point[0] == 4 and point[2] == 4                   # not 5: a missing day is not read as a zero difference
    assert np.isnan(point[1])                                # a free segment needs an observed day
    # complete series: the change point minimising sum_{j<k} z_j^2 + penalty (K - k)
    rng = np.random.default_rng(0)
    Z = rng.normal(size=(500, 7)) + np.where(np.arange(7) >= rng.integers(0, 8, 500)[:, None], 3.0, 0.0)
    K = Z.shape[1]
    cost = np.concatenate([np.zeros((500, 1)), np.cumsum(Z * Z, 1)], 1) + 3.84 * (K - np.arange(K + 1))
    k = cost.argmin(1)
    expected = np.where(k < K, days[np.minimum(k, K - 1)], np.nan)
    assert np.array_equal(_change_point(Z, days, 3.84), expected, equal_nan=True)


def test_missing_cell_time_and_persistence_columns():
    """A cell missing on the divergence day, on an earlier day or in the tail: no warning, the change point stays on
    its day, no time value is certified that the missing cell would have to support, and difference_persistence_call
    under "each" is never "difference transient" where a tail cell is missing."""
    X, meta = _design(STEP3, G=300, seed=5)
    rows = X.index[:100]
    full = _call(X, meta)
    assert (full.loc[rows, "divergence_time_call"] == "began in (2, 3]").sum() > 50
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        on_day = _call(_blank(X, meta, rows, 3, "High"), meta)
        earlier = _call(_blank(X, meta, rows, 2, "Low"), meta)
        tail_mean = _call(_blank(X, meta, rows, 7, "High"), meta)
        tail_each = _call(_blank(X, meta, rows, 7, "High"), meta, persistence_tail="each")
    a = on_day.loc[rows]
    assert (a.divergence_change_point == 3).mean() > 0.9                # not moved to day 4
    assert not a.divergence_time_call.str.startswith("began in").any()  # the difference on day 3 is not observed
    assert not a.onset_time_call.str.startswith("began in").any()
    b = earlier.loc[rows]
    # the flat part cannot be shown over a missing day
    assert not b.divergence_time_call.str.startswith("began in").any()
    for r in (on_day, earlier, tail_mean, tail_each):
        x = r.loc[rows]
        # every change point has a P (P = 1 where it cannot be certified), and the order P values are valid
        assert np.array_equal(np.isfinite(x.divergence_time_p), np.isfinite(x.divergence_change_point))
        for c in ("onset_first_p", "divergence_first_p", "same_sampling_interval_p"):
            v = x[c].to_numpy(float)
            assert ((v[np.isfinite(v)] > 0) & (v[np.isfinite(v)] <= 1)).all()
        assert set(x.difference_persistence_call) <= {"difference transient", "difference persistent", "undetermined",
                                                      "divergence not significant", "not tested"}
        assert set(x.response_persistence_call) <= {"response back to baseline", "response sustained", "undetermined",
                                                    "onset not significant", "not tested"}
        assert (r.drop(index=rows).divergence_time_call.str.startswith("began in")).sum() > 60   # other rows unharmed
    assert (tail_each.loc[rows, "difference_persistence_call"] != "difference transient").all()
    assert tail_each.loc[rows, "difference_transient_p"].isna().all()
    assert np.isfinite(tail_mean.loc[rows, "difference_transient_p"]).all()     # mean of the observed tail time
    assert (tail_mean.loc[rows, "difference_persistence_call"] == "difference persistent").mean() > 0.9
    # the tail cell is not needed for the time values
    assert (tail_mean.loc[rows, "divergence_time_call"] == "began in (2, 3]").sum() > 30


def test_missing_cell_makes_the_order_draws_conservative():
    """With the intervention cell on the change day missing, the draws cannot put both change points in one sampling
    interval with certainty, so "same sampling interval" is not claimed for those features."""
    X, meta = _design(STEP3, G=300, seed=5)
    rows = X.index[:100]
    full = _call(X, meta)
    assert (full.loc[rows, "onset_divergence_order_call"] == "same sampling interval").mean() > 0.9
    r = _call(_blank(X, meta, rows, 3, "High"), meta)
    call = r.loc[rows, "onset_divergence_order_call"]
    assert (call != "same sampling interval").all()
    assert (call != "onset first").all() and (call != "divergence first").all()


# ------------------------------------------------------------------ screen and confirm
@pytest.mark.parametrize("screen", ["F", "Simes", "simse", "", None])
def test_unknown_screen_raises(screen):
    X, meta = _design(STEP3, G=60, seed=1)
    with pytest.raises(ValueError, match="screen must be one of"):
        _call(X, meta, screen=screen, timing=None)


def test_joint_refuses_union_and_records_its_screen():
    X, meta = _design(STEP3, G=120, seed=1)
    with pytest.raises(ValueError, match="union"):
        _call(X, meta, confirm="joint", screen="union", timing=None)
    j_f = _call(X, meta, confirm="joint", timing=None)
    j_s = _call(X, meta, confirm="joint", screen="simes", timing=None)
    assert j_f.attrs["screen"] == j_s.attrs["screen"] == "joint simes"
    assert (j_f.divergence_screen_q == j_s.divergence_screen_q).all()
    assert (j_f.divergence_call == j_s.divergence_call).all()
    s = _call(X, meta, timing=None)
    assert s.attrs["screen"] == s.attrs["screen_requested"] == "f"


# ------------------------------------------------------------------ persistence_margin
@pytest.mark.parametrize("bad", ["sd:0", "sd:-2", "peak:2", "peak:0", "sd:2&sd:3", "sd", "sd:abc", "sd:inf",
                                 "width:3", "sd:2&", 0, -1.0, float("nan"), True])
def test_bad_persistence_margin_raises(bad):
    with pytest.raises(ValueError, match="persistence_margin"):
        _parse_persistence_margin(bad)


@pytest.mark.parametrize("ok", [None, 2.0, 1, "sd:2", "peak:0.5", "peak:1", "sd:2&peak:0.5", "peak:0.5&sd:2"])
def test_good_persistence_margin_passes(ok):
    _parse_persistence_margin(ok)


def test_bad_persistence_margin_raises_before_any_work():
    X, meta = _design(STEP3, G=60, seed=1)
    with pytest.raises(ValueError, match="persistence_margin"):
        _call(X, meta, persistence_margin="sd:2&peak:2")


# ------------------------------------------------------------------ attrs
def test_reliable_threshold_is_an_argument():
    X, meta = _design(STEP3, G=120, seed=2)
    r = _call(X, meta, timing=None)
    assert r.attrs["reliable_sd"] == 0.40 and (r.reliable == (r.residual_sd < 0.40)).all()
    t = _call(X, meta, timing=None, reliable_sd=0.25)
    assert t.attrs["reliable_sd"] == 0.25 and (t.reliable == (t.residual_sd < 0.25)).all()
    assert 0 < t.reliable.sum() < r.reliable.sum()
    pd.testing.assert_frame_equal(r.drop(columns="reliable"), t.drop(columns="reliable"))
    for bad in (0, -1, "0.4", True, float("nan")):
        with pytest.raises(ValueError, match="reliable_sd"):
            _call(X, meta, timing=None, reliable_sd=bad)


def test_time_test_constants_are_recorded():
    X, meta = _design(STEP3, G=120, seed=2)
    r = _call(X, meta)
    tt = r.attrs["time_test"]
    assert tt["shares"] == tuple(kudirect.core.TIME_SHARES) and tt["parts"] == ("difference", "flat", "margin")
    assert tt["flat"] == kudirect.core.TIME_FLAT and tt["difference"] == "zero"
    assert r.attrs["persistence_bound_share"] == kudirect.core.PERSISTENCE_BOUND_SHARE
    s = _call(X, meta, timing_margin="sd:2")
    assert s.attrs["time_test"]["shares"] == (0.5, 0.5)
    assert _call(X, meta, timing=None).attrs["time_test"] is None
    assert _call(X, meta, persistence_peak="se", timing=None).attrs["persistence_bound_share"] is None


# ------------------------------------------------------------------ K = 3 time points
def _design3(n=6, G=300, seed=1):
    """Two groups, days 1-3, a step of 5 residual SD from day 2 in the first half of the features."""
    rng = np.random.default_rng(seed)
    s = 0.3 * np.exp(rng.normal(0, 0.3, G))
    mu = np.where(np.arange(G)[:, None] < G // 2, np.array([0.0, 5.0, 5.0])[None, :], 0.0) * s[:, None]
    cols, X = [], []
    for group, m in (("Low", np.zeros_like(mu)), ("High", mu)):
        for j, t in enumerate((1, 2, 3)):
            for r in range(n):
                X.append(8 + m[:, j] + s * rng.standard_normal(G))
                cols.append((f"{group}_{t}_{r}", group, t))
    X = pd.DataFrame(np.column_stack(X), index=[f"g{i}" for i in range(G)], columns=[c[0] for c in cols])
    return X, pd.DataFrame(cols, columns=["s", "group", "day"]).set_index("s")


@pytest.mark.parametrize("kw", [{}, {"persistence_tail": "each"}, {"confirm": "joint"}, {"screen": "simes"}])
def test_three_sampled_times(kw):
    X, meta = _design3()
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        r = _call(X, meta, **kw)
    hit, null = r.iloc[:150], r.iloc[150:]
    assert r.attrs["time_points"] == [1, 2, 3]
    div_hit, div_null = hit.divergence_call == "divergence", null.divergence_call == "divergence"
    assert div_hit.mean() > 0.9 and div_null.mean() < 0.05
    assert (hit.divergence_change_point[div_hit] == 2).mean() > 0.9
    # the onset series has two times (2, 3) and no time before its tail, so the peak part of its margin is skipped
    assert (hit.onset_time_call == "began in (1, 2]").mean() > 0.9
    assert hit.onset_time_margin.isna().all()                # the first possible onset: the difference part alone
    assert (hit.difference_persistence_call == "difference persistent").mean() > 0.9
    assert (hit.difference_persistence_call == "difference transient").sum() == 0
    assert (hit.response_persistence_call == "response sustained").mean() > 0.5
    for c in ("divergence_time_call", "onset_time_call"):    # false values within the FDR of the column
        assert null[c].str.startswith("began in").sum() <= 0.05 * max(1, r[c].str.startswith("began in").sum())
    assert set(r.onset_divergence_order_call) <= {"onset first", "divergence first", "same sampling interval",
                                                  "not significant", "not tested"}
