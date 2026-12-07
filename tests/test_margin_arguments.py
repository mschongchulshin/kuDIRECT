"""Supported margin syntax and the resulting tests."""
import inspect

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import kudirect
from kudirect.core import _flat_joint, _margin_parts, _parse_persistence_margin, _parse_margin, _sd_margin

DAYS = np.arange(1, 8)
GOOD = ["sd:2", "peak:0.5", "peak:1", "sd:2&peak:0.5", "peak:0.5&sd:2", "sd:0.5", 2.0, 1, 0.7]
BAD = ["sd:0", "sd:-2", "peak:2", "peak:0", "peak:1.5", "sd:2&sd:3", "peak:0.5&peak:0.5", "sd", "peak", "sd:abc",
       "sd:inf", "sd:nan", "width:3", "tail:2", "sd:2&", "&peak:0.5", "", "sd:2:3", 0, -1.0, float("nan"),
       float("inf"), True, False, [2.0], ("sd", 2)]


def _design(pattern, n=6, G=400, seed=11):
    """Two groups, days 1 to 7, G features; the difference of every feature follows `pattern` (residual SD units, one value
    per day, random sign) and the intervention group carries it."""
    rng = np.random.default_rng(seed)
    s = 0.3 * np.exp(rng.normal(0, 0.3, G))
    sg = rng.choice([-1, 1], G)
    effect = sg[:, None] * np.asarray(pattern, float)[None, :] * s[:, None]
    cols, X = [], []
    for group, mu in (("Low", np.zeros_like(effect)), ("High", effect)):
        for j, t in enumerate(DAYS):
            for r in range(n):
                X.append(8 + mu[:, j] + s * rng.standard_normal(G))
                cols.append((f"{group}_{t}_{r}", group, t))
    X = pd.DataFrame(np.column_stack(X), index=[f"g{i}" for i in range(G)], columns=[c[0] for c in cols])
    return X, pd.DataFrame(cols, columns=["s", "group", "day"]).set_index("s")


def _call(X, meta, **kw):
    return kudirect.test_intervention(X, meta, "group", "Low", "High", warn_first_time_point=False, n_boot=50, **kw)


def _raises(parse, spec):
    try:
        parse(spec)
    except ValueError:
        return True
    return False


def _same(a, b):
    assert list(a.columns) == list(b.columns)
    for c in a.columns:
        x, y = a[c], b[c]
        if x.dtype.kind == "f":
            assert np.allclose(x.to_numpy(float), y.to_numpy(float), rtol=1e-9, atol=1e-12, equal_nan=True), c
        else:
            assert (x.astype(str).to_numpy() == y.astype(str).to_numpy()).all(), c


@pytest.mark.parametrize("spec", GOOD)
def test_a_margin_is_accepted_by_both_arguments(spec):
    assert not _raises(_parse_margin, spec) and not _raises(_parse_persistence_margin, spec)


@pytest.mark.parametrize("spec", BAD)
def test_a_bad_margin_is_rejected_by_both_arguments_with_its_own_name(spec):
    with pytest.raises(ValueError, match="timing_margin must be"):
        _parse_margin(spec)
    with pytest.raises(ValueError, match="persistence_margin must be"):
        _parse_persistence_margin(spec)


def test_none_switches_the_persistence_tests_off_and_is_no_timing_margin():
    assert _parse_persistence_margin(None) is None
    with pytest.raises(ValueError, match="timing_margin must be"):
        _parse_margin(None)


def test_parsed_parts():
    assert _parse_margin("sd:2&peak:0.5") == (2.0, 0.5, None) == _parse_margin("peak:0.5&sd:2")
    assert _parse_margin("sd:2") == (2.0, None, None)
    assert _parse_margin("peak:0.5") == (None, 0.5, None)
    assert _parse_margin(1.5) == (None, None, 1.5) and _parse_margin(2) == (None, None, 2.0)
    assert _margin_parts("sd:0") is None and _margin_parts(None) is None
    sd = np.array([0.5, 2.0])
    assert np.array_equal(_sd_margin((2.0, 0.5, None), sd, 2), [1.0, 4.0])
    assert np.array_equal(_sd_margin((None, None, 0.7), sd, 2), [0.7, 0.7])
    assert np.isposinf(_sd_margin((None, 0.5, None), sd, 2)).all()


def test_the_defaults_are_the_same_margin():
    for f in (kudirect.test_intervention, kudirect.core._test_intervention):
        par = inspect.signature(f).parameters
        assert par["timing_margin"].default == par["persistence_margin"].default == "sd:2&peak:0.5"


def test_an_infinite_margin_is_the_limit_of_the_flat_test():
    """_flat_joint with an infinite margin: P 0 where the earlier values are known (a missing value keeps P 1); the P
    of a finite margin falls to that limit as the margin grows, and a finite margin gives the noncentral F value."""
    rng = np.random.default_rng(0)
    E = rng.normal(0, 1, (50, 4))
    SE, DF = np.full((50, 4), 0.8), np.full((50, 4), 12.0)
    E[0, 1] = np.nan
    for kk in (1, 2, 3):
        p = _flat_joint(E, SE, DF, kk, np.full(50, np.inf))
        assert p[0] == (1.0 if kk >= 2 else 0.0) and (p[1:] == 0).all()
        seq = [_flat_joint(E, SE, DF, kk, np.full(50, d))[1:] for d in (1.0, 3.0, 9.0, 27.0)]
        assert all((b <= a + 1e-12).all() for a, b in zip(seq, seq[1:])) and seq[-1].max() < 1e-12
    S = np.sum((E[1:, :2] / SE[1:, :2]) ** 2, axis=1)
    assert np.array_equal(_flat_joint(E, SE, DF, 2, np.full(50, 2.0))[1:], stats.ncf.cdf(S / 2, 2, 12.0, 4.0 / (0.8 * 0.8)))


@pytest.fixture(scope="module")
def stepped():
    X, meta = _design([0, 0, 0, 8, 8, 8, 8])
    X.iloc[:3, 2] = np.nan                               # a few missing values in early samples
    return X, meta


@pytest.mark.parametrize("certificate", ["interval", "point"])
def test_peak_alone_is_the_margin_whose_sd_part_never_binds(stepped, certificate):
    """timing_margin="peak:0.5" gives the results of "sd:1000&peak:0.5"
    (an SD part of 1,000 residual SD never binds), in every column; attrs record the argument as given."""
    X, meta = stepped
    kw = dict(timing_certificate=certificate, persistence_margin="peak:0.5")
    alone = _call(X, meta, timing_margin="peak:0.5", **kw)
    wide = _call(X, meta, timing_margin="sd:1000&peak:0.5", **kw)
    assert alone.attrs["timing_margin"] == "peak:0.5" and alone.attrs["persistence_margin"] == "peak:0.5"
    _same(alone, wide)
    assert alone["divergence_time_call"].astype(str).str.startswith("began in").sum() > 100  # intervals with a lower end
    margin = alone["divergence_time_margin"]
    assert np.isfinite(margin).sum() > 100 and (margin.dropna() > 0).all()


def test_peak_alone_changes_the_time_tests_only(stepped):
    """Without the SD part the earlier values need to lie below the share of the peak only, so the time tests can
    differ from the default; every other column is that of the default, and no margin gets smaller."""
    X, meta = stepped
    default = _call(X, meta)
    explicit = _call(X, meta, timing_margin="sd:2&peak:0.5", persistence_margin="sd:2&peak:0.5")
    pd.testing.assert_frame_equal(default, explicit, check_exact=True)
    alone = _call(X, meta, timing_margin="peak:0.5")
    time_cols = {"divergence_time_p", "divergence_time_q", "onset_time_p", "onset_time_q", "divergence_time_margin",
                 "onset_time_margin", "divergence_time_lo", "divergence_time_hi", "onset_time_lo", "onset_time_hi",
                 "divergence_time_call", "onset_time_call"}
    other = [c for c in default.columns if c not in time_cols]
    pd.testing.assert_frame_equal(default[other], alone[other], check_exact=True)
    m0, m1 = default["divergence_time_margin"].to_numpy(float), alone["divergence_time_margin"].to_numpy(float)
    ok = np.isfinite(m0) & np.isfinite(m1)
    assert ok.sum() > 100 and (m1[ok] >= m0[ok] - 1e-12).all() and (m1[ok] > m0[ok] + 1e-9).any()


def test_replicates_needed_with_peak_alone(stepped):
    """The replicate bound of the divergence time reads the same margin: "peak:0.5" equals "sd:1000&peak:0.5"."""
    X, meta = stepped
    alone = _call(X.iloc[:120], meta, timing_margin="peak:0.5", n_needed="up")
    wide = _call(X.iloc[:120], meta, timing_margin="sd:1000&peak:0.5", n_needed="up")
    assert [c for c in alone.columns if c.startswith("divergence_time_n_needed")]
    _same(alone, wide)


def test_a_bad_margin_raises_before_any_work(stepped):
    X, meta = stepped
    for bad in ("sd:1&sd:2", "sd:inf", "peak:2", "sd:2&peak:0"):
        with pytest.raises(ValueError, match="timing_margin must be"):
            _call(X, meta, timing_margin=bad)
        with pytest.raises(ValueError, match="persistence_margin must be"):
            _call(X, meta, persistence_margin=bad)
    _call(X.iloc[:40], meta, timing_margin="sd:1&sd:2", timing=None)      # not read without the time tests
