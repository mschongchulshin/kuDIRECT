# -*- coding: utf-8 -*-
"""The tail of the persistence test. persistence_tail="last" tests the last usable time point alone, with the margin
rule of the other tails: the peak part of the margin reads the time points before the tail, which for "last" are all
time points before the last. The default ("mean", the precision-weighted mean of the last two usable time points)
also checks the individual tail points. The persistence options are options of `kudirect first`."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import kudirect
from kudirect.cli import main
from kudirect.core import _t_sf

DAYS = np.arange(1, 8)
EXAMPLE = Path(__file__).resolve().parents[1] / "example"
MATRIX, META_KO = (str(EXAMPLE / n) for n in ("example_matrix.tsv", "example_meta_KO.tsv"))

RETURNING = [0, 2, 4, 6, 8, 12, 0]        # peaks at the second-to-last time point, back at zero at the last
PERSISTENT = [0, 2, 4, 6, 8, 8, 8]        # a difference at both of the last two time points
NULL = [0] * 7


def _design(groups, n=6, seed=0, days=DAYS):
    """Two groups (Low, High), n replicates per time point. `groups` is a list of (pattern, number of features); a
    pattern is the change of the High group in residual SD units, one value per time point, with a random sign per
    feature; the Low group is flat. Each feature has its own residual SD."""
    rng = np.random.default_rng(seed)
    pats = np.vstack([np.tile(np.asarray(p, float), (g, 1)) for p, g in groups])
    G = len(pats)
    s = 0.3 * np.exp(rng.normal(0, 0.3, G))
    sign = rng.choice([-1.0, 1.0], G)
    high = sign[:, None] * pats * s[:, None]
    cols, X = [], []
    for group, mu in (("Low", np.zeros_like(high)), ("High", high)):
        for j, t in enumerate(days):
            for r in range(n):
                X.append(8 + mu[:, j] + s * rng.standard_normal(G))
                cols.append((f"{group}_{t}_{r}", group, t))
    X = pd.DataFrame(np.column_stack(X), index=[f"g{i}" for i in range(G)], columns=[c[0] for c in cols])
    meta = pd.DataFrame(cols, columns=["s", "group", "day"]).set_index("s")
    return X, meta


def _call(X, meta, **kw):
    return kudirect.test_intervention(X, meta, "group", control="Low", intervention="High",
                                      warn_first_time_point=False, n_boot=20, **kw)


@pytest.mark.parametrize(("tail", "difference_call", "response_call"), [
    ((4, -4), "difference persistent", "response sustained"),
    ((0, 0), "difference transient", "response back to baseline"),
    ((4, 4), "difference persistent", "response sustained"),
])
def test_default_persistence_checks_the_mean_and_individual_tail_points(tail, difference_call, response_call):
    X, meta = _design([([0, 0, 4, 4, 4, *tail], 24)], n=128, seed=113)
    result = _call(X, meta)
    assert (result["difference_persistence_call"] == difference_call).all()
    assert (result["response_persistence_call"] == response_call).all()


@pytest.fixture(scope="module")
def tails():
    X, meta = _design([(RETURNING, 150), (PERSISTENT, 150), (NULL, 300)])
    out = {t: _call(X, meta, persistence_tail=t) for t in ("mean", "each", "last")}
    out["default"] = _call(X, meta)
    return out


def test_a_difference_back_at_zero_at_the_last_time_point_is_persistent_under_the_mean_and_not_under_last(tails):
    returning = tails["mean"].index[:150]
    divergence = tails["mean"].loc[returning, "divergence_call"] == "divergence"
    assert divergence.mean() > 0.95
    mean = tails["mean"].loc[returning[divergence], "difference_persistence_call"]
    last = tails["last"].loc[returning[divergence], "difference_persistence_call"]
    assert (mean == "difference persistent").mean() > 0.95
    assert not (last == "difference persistent").any()
    assert (last == "difference transient").mean() > 0.5
    # the same for the response of the intervention group against its first time point
    resp_mean = tails["mean"].loc[returning, "response_persistence_call"]
    resp_last = tails["last"].loc[returning, "response_persistence_call"]
    assert (resp_mean == "response sustained").mean() > 0.9
    assert not (resp_last == "response sustained").any()


def test_a_persistent_difference_stays_persistent_under_last(tails):
    pers = tails["mean"].index[150:300]
    for t in ("mean", "last"):
        call = tails[t].loc[pers, "difference_persistence_call"]
        assert (call == "difference persistent").mean() > 0.9, t
        assert not (call == "difference transient").any(), t
    assert (tails["last"].loc[pers, "response_persistence_call"] == "response sustained").mean() > 0.9


def test_the_default_is_the_mean_and_last_changes_only_the_persistence_columns(tails):
    d, m, l = tails["default"], tails["mean"], tails["last"]
    assert d.attrs["persistence_tail"] == "mean" and l.attrs["persistence_tail"] == "last"
    pd.testing.assert_frame_equal(d, m)
    changed = {"difference_transient_p", "difference_persistent_p", "response_back_to_baseline_p",
               "response_sustained_p", "control_response_back_to_baseline_p", "control_response_sustained_p",
               "difference_persistence_call", "response_persistence_call", "control_response_persistence_call"}
    # the tail values of the persistence tests, their intervals and margins (columns of the persistence test)
    changed |= {c for c in m.columns if c.startswith(("tail_", "control_tail_"))}
    for c in m.columns:
        if c in changed:
            continue
        a, b = m[c].to_numpy(), l[c].to_numpy()
        if a.dtype.kind == "f":
            assert np.array_equal(a, b, equal_nan=True), c
        else:
            assert (a == b).all(), c
    assert not m["difference_persistence_call"].equals(l["difference_persistence_call"])


def test_the_tail_values_and_their_p_values_against_a_fixed_margin():
    """Check shifted central t tests for the last difference, the mean and the individual tail differences."""
    X, meta = _design([(RETURNING, 40), (PERSISTENT, 40), (NULL, 120)], seed=3)
    m = 0.5
    for tail in ("mean", "last"):
        r = _call(X, meta, persistence_tail=tail, persistence_margin=m)
        g = r.attrs["difference_stats"]
        e, se, df = g["estimate"], g["se"], g["df"]
        if tail == "last":
            b, s, d = e[:, -1], se[:, -1], df[:, -1]
        else:
            w = 1.0 / se[:, -2:] ** 2
            b = (w * e[:, -2:]).sum(1) / w.sum(1)
            s, d = 1.0 / np.sqrt(w.sum(1)), df[:, -2:].min(1)
        transient = np.maximum(_t_sf((b + m) / s, d), _t_sf((m - b) / s, d))
        persistent = np.clip(_t_sf((np.abs(b) - m) / s, d) + _t_sf((np.abs(b) + m) / s, d), 0, 1)
        if tail == "mean":
            pt_e, pt_se, pt_df = np.abs(e[:, -2:]), se[:, -2:], df[:, -2:]
            points = _t_sf((pt_e - m) / pt_se, pt_df) + _t_sf((pt_e + m) / pt_se, pt_df)
            persistent = np.minimum(1, np.minimum(persistent / 0.9, points.min(axis=1) / 0.05))
        assert np.allclose(r["difference_transient_p"].to_numpy(), transient, rtol=1e-12, atol=0), tail
        assert np.allclose(r["difference_persistent_p"].to_numpy(), persistent, rtol=1e-12, atol=0), tail


def test_the_peak_part_of_the_margin_reads_the_second_to_last_time_point_under_last():
    """The difference peaks at the second-to-last time point (8 SD) and halves at the last (4 SD). With the margin 'peak:0.5'
    the mean of the last two (6 SD) lies far beyond half the earlier peak (1 SD), so the mean calls it persistent; with
    "last" the peak part reads the 8 SD of the second-to-last time point, and 4 SD is neither beyond nor within half
    of it."""
    X, meta = _design([([0, 1, 1, 1, 1, 8, 4], 100), (NULL, 200)], seed=5)
    mean = _call(X, meta, persistence_margin="peak:0.5")
    last = _call(X, meta, persistence_margin="peak:0.5", persistence_tail="last")
    rows = mean.index[:100][(mean.divergence_call.iloc[:100] == "divergence").to_numpy()]
    assert len(rows) > 90
    assert (mean.loc[rows, "difference_persistence_call"] == "difference persistent").mean() > 0.9
    assert (last.loc[rows, "difference_persistence_call"] == "difference persistent").mean() < 0.1


def test_last_with_three_time_points_and_a_missing_last_value():
    X, meta = _design([(RETURNING[4:], 60), (PERSISTENT[4:], 60), (NULL[4:], 120)], seed=7, days=np.arange(1, 4))
    r = _call(X, meta, persistence_tail="last")
    assert kudirect.validate_calls(r) == [] and r.attrs["time_points"] == [1, 2, 3]
    assert (r.difference_persistence_call.iloc[60:120] == "difference persistent").mean() > 0.8
    X, meta = _design([(PERSISTENT, 60), (NULL, 120)], seed=8)
    X.loc["g0", meta.index[(meta.group == "High") & (meta.day == 7)]] = np.nan     # no value at the last time point
    r = _call(X, meta, persistence_tail="last")
    assert r.loc["g0", "divergence_call"] == "divergence"
    assert r.loc["g0", "difference_persistence_call"] == "undetermined"
    assert np.isnan(r.loc["g0", "difference_transient_p"])


def test_persistence_tail_is_checked():
    X, meta = _design([(PERSISTENT, 10), (NULL, 30)], seed=9)
    with pytest.raises(ValueError, match="'mean', 'each' or 'last'"):
        _call(X, meta, persistence_tail="first")


# ------------------------------------------------------------------------------------------------ command line
def _example():
    X = pd.read_csv(MATRIX, sep="\t", index_col=0).drop(columns="geneSymbol")
    m = pd.read_csv(META_KO, sep="\t").set_index("sample_id")
    return X[m.index], m


def _table(path):
    return pd.read_csv(path, sep="\t", index_col=0, keep_default_na=False)[kudirect.CALL_COLUMNS["test_intervention"]]


FIRST = ["first", "--matrix", MATRIX, "--meta", META_KO, "--group-col", "dose_str", "--control", "Low",
         "--intervention", "High"]


@pytest.mark.parametrize("options, kwargs", [
    (["--persistence-tail", "last"], dict(persistence_tail="last")),
    (["--persistence-margin", "none"], dict(persistence_margin=None)),
    (["--persistence-margin", "0.5", "--persistence-tail", "each"],
     dict(persistence_margin=0.5, persistence_tail="each")),
    (["--persistence-margin", "sd:3", "--persistence-peak", "se", "--margin-test", "shifted", "--tail-covariance",
      "independent", "--baseline-sd", "pooled"],
     dict(persistence_margin="sd:3", persistence_peak="se", margin_test="shifted", tail_covariance="independent",
          baseline_sd="pooled")),
])
def test_first_passes_the_persistence_options(tmp_path, capsys, options, kwargs):
    out = tmp_path / "first.tsv"
    assert main(FIRST + options + ["-o", str(out)]) == 0
    capsys.readouterr()
    X, m = _example()
    expected = kudirect.calls(kudirect.test_intervention(X, m, "dose_str", control="Low", intervention="High", **kwargs))
    got = _table(out)
    assert got.index.equals(expected.index) and (got.to_numpy() == expected.to_numpy()).all()
    if kwargs.get("persistence_margin", "") is None:
        div = expected["divergence_call"] == "divergence"
        assert div.any() and (expected.loc[div, "difference_persistence_call"] == "not tested").all()


def test_first_default_persistence_options_are_those_of_test_intervention(tmp_path, capsys):
    default, explicit = tmp_path / "d.tsv", tmp_path / "e.tsv"
    assert main(FIRST + ["-o", str(default)]) == 0
    assert main(FIRST + ["--persistence-margin", "sd:2&peak:0.5", "--persistence-tail", "mean", "--persistence-peak",
                         "bound", "--margin-test", "noncentral", "--tail-covariance", "shared", "--baseline-sd", "own",
                         "-o", str(explicit)]) == 0
    capsys.readouterr()
    assert default.read_bytes() == explicit.read_bytes()


@pytest.mark.parametrize("bad", [["--persistence-margin", "sd:0"], ["--persistence-margin", "peak:2"],
                                 ["--persistence-margin", "-1"], ["--persistence-tail", "first"]])
def test_first_refuses_a_bad_persistence_option(tmp_path, capsys, bad):
    with pytest.raises(SystemExit) as e:
        main(FIRST + bad + ["-o", str(tmp_path / "x.tsv")])
    assert e.value.code == 2
    assert ("persistence_margin must be" in capsys.readouterr().err) or bad[0] == "--persistence-tail"
