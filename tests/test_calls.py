"""Call columns: one string column per value of the paper's table (kudirect.callcols).

Every entry is one of the allowed strings, every column agrees with the statistics behind it row by row (the columns and
attrs of kudirect.callcols.SOURCES, read again here by an independent loop), and the step that adds the columns changes
no existing column."""
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import kudirect
from kudirect import calls, validate_calls, CALL_COLUMNS
from kudirect import callcols

from test_time_tests import _design, _call, _fake_call, _call_pair
from test_weighted import ARGS, design, noise
from test_layerorder import _design as _lo_design, _run as _lo_run

EXAMPLE = Path(__file__).resolve().parents[1] / "example"


def _fmt(t):
    return format(float(t), "g")


def _intervention_designs():
    out = {}
    for name, pat in {"persistent": [0, 0, 0, 10, 10, 10, 10], "transient": [0, 3, 4, 3, 0, 0, 0],
                      "pre-existing": [3, 3, 3, 3, 3, 3, 3], "late": [0, 0, 0, 0, 0, 2, 4]}.items():
        out[name] = _call(*_design(pat, G=500, seed=len(name)))
    return out


@pytest.fixture(scope="module")
def intervention_results():
    return _intervention_designs()


@pytest.fixture(scope="module")
def example_ko():
    X = pd.read_csv(EXAMPLE / "example_matrix.tsv", sep="\t", index_col=0).drop(columns="geneSymbol")
    m = pd.read_csv(EXAMPLE / "example_meta.tsv", sep="\t").set_index("sample_id")
    m = m[m.genotype == "KO"]
    return kudirect.test_intervention(X[m.index], m, "dose_str", "Low", "High", time_col="day",
                                      warn_first_time_point=False)


@pytest.fixture(scope="module")
def second_intervention_result():
    meta = design()
    X = noise(meta, F=600, seed=3)
    days = np.array(sorted(meta.day.unique()))
    wt = np.clip((days - 1) / 2.0, 0, 1) * 6.0
    late = np.clip((days - 4) / 2.0, 0, 1) * 6.0
    peak = lambda c: 6.0 * np.exp(-0.5 * ((days - c) / 0.8) ** 2)
    cell = lambda d, level, g: meta.index[(meta.day == d) & (meta.dose_str == level) & (meta.genotype == g)]
    for t, d in enumerate(days):
        X.loc[X.index[:100], cell(d, "High", "WT")] += wt[t]                  # scaled copy in KO: size
        X.loc[X.index[:50], cell(d, "High", "KO")] += 0.5 * wt[t]
        X.loc[X.index[50:100], cell(d, "High", "KO")] += late[t]
        X.loc[X.index[100:160], cell(d, "High", "WT")] += peak(3)[t]            # the peak moves from day 3 to 6
        X.loc[X.index[100:160], cell(d, "High", "KO")] += peak(6)[t]
    return kudirect.test_second_intervention(X, meta, *ARGS[:2], *ARGS[2], *ARGS[3], n_perm=0)


def _no_calls(monkeypatch):
    for fn in ("add_intervention_calls", "add_second_intervention_calls", "add_lag_change_calls"):
        monkeypatch.setattr(callcols, fn, lambda res, *a, **k: res)


def _time_call(q, lower, upper, fdr):
    """The call of a divergence time or an onset time from its q and the two ends of its interval: "not tested"
    without a q, "began in (lower, upper]" or "at or before upper" (no lower end) where q is below fdr, else
    "not significant"."""
    if not np.isfinite(q):
        return "not tested"
    if not q < fdr:
        assert np.isnan(lower) and np.isnan(upper)
        return "not significant"
    assert np.isfinite(upper)
    return f"at or before {_fmt(upper)}" if lower == -np.inf else f"began in ({_fmt(lower)}, {_fmt(upper)}]"


def _onset_divergence_order(row, fdr):
    """The order of onset and divergence from its P and q columns."""
    if not np.isfinite(row.onset_first_p):
        return "not tested"
    if row.onset_divergence_order_q < fdr:
        return "onset first" if row.onset_first_p < row.divergence_first_p else "divergence first"
    if row.same_sampling_interval_q < fdr:
        return "same sampling interval"
    return "not tested" if row.pre_existing_q < fdr else "not significant"


def _persistence_calls(p_first, p_second, level, first, second):
    """The calls that the two P values of a persistence test allow at its level. `first` (difference transient,
    response back to baseline) needs its P below the level, and with the default tail also no single tail time point
    beyond the margin (a P that is not returned), so where its P is below the level the call is `first` or the call
    of the other P; `second` (difference persistent, response sustained) needs its P below the level; otherwise
    "undetermined"."""
    other = second if p_second < level else "undetermined"
    return {first, other} if p_first < level else {other}


# ------------------------------------------------------------------------------------------- intervention
def test_intervention_entries_are_allowed_strings(intervention_results, example_ko):
    for name, r in list(intervention_results.items()) + [("example KO", example_ko)]:
        assert list(r.columns[-len(CALL_COLUMNS["test_intervention"]):]) == CALL_COLUMNS["test_intervention"], name
        assert validate_calls(r) == [], name
        assert list(calls(r).columns) == CALL_COLUMNS["test_intervention"]
    seen = pd.concat([calls(r) for r in list(intervention_results.values()) + [example_ko]])
    assert set(seen.divergence_call) == {"divergence", "not significant"}
    assert {"difference transient", "difference persistent"} <= set(seen.difference_persistence_call)
    assert "pre-existing" in set(seen.pre_existing_call)
    assert any(s.startswith("difference at ") for s in seen.difference_time_call)
    assert any(s.startswith("began in (") for s in seen.divergence_time_call)


def test_intervention_calls_agree_with_their_sources_row_by_row(intervention_results, example_ko):
    for name, r in list(intervention_results.items()) + [("example KO", example_ko)]:
        times, fdr = r.attrs["time_points"], r.attrs["fdr"]
        D = np.asarray(r.attrs["confirmed_time_points"], bool)
        assert set(callcols.SOURCES["test_intervention"]) == set(CALL_COLUMNS["test_intervention"])
        for source in callcols.SOURCES["test_intervention"].values():
            assert all(s[6:] in r.attrs if s.startswith("attrs:") else s in r.columns for s in source), (name, source)
        for i, (idx, row) in enumerate(r.iterrows()):
            screened = row.divergence_screen_q < fdr
            assert screened == bool(r.attrs["screened"][i])
            divergence = bool(screened and D[i].any())
            assert row.divergence_call == ("divergence" if divergence else "not significant")
            if D[i].any():
                assert row.difference_time_call == "difference at " + ", ".join(_fmt(t) for t, h in zip(times, D[i]) if h)
                assert screened
            else:
                assert row.difference_time_call == ("not significant at every t" if screened else "not tested")
            assert row.pre_existing_call == ("pre-existing" if row.pre_existing_q < fdr else "not significant")
            assert row.divergence_time_call == _time_call(row.divergence_time_q, row.divergence_time_lo,
                                                          row.divergence_time_hi, fdr)
            assert row.onset_time_call == _time_call(row.onset_time_q, row.onset_time_lo, row.onset_time_hi, fdr)
            assert row.onset_divergence_order_call == _onset_divergence_order(row, fdr)
            if not divergence:
                assert row.difference_persistence_call == "divergence not significant"
            else:
                assert row.difference_persistence_call in _persistence_calls(
                    row.difference_transient_p, row.difference_persistent_p, row.difference_persistence_level,
                    "difference transient", "difference persistent")
            # the onset screen of the intervention group is in onset_time_reason; that of the control group is not
            # returned for each feature (a confirmed response of the control group implies it; its count is below)
            if row.onset_time_reason == "onset screen not passed":
                assert row.response_persistence_call == "onset not significant"
            else:
                assert row.response_persistence_call in _persistence_calls(
                    row.response_back_to_baseline_p, row.response_sustained_p, row.response_persistence_level,
                    "response back to baseline", "response sustained")
            if row.control_response_persistence_call == "onset not significant":
                assert np.isnan(row.control_first_response_time)
            else:
                assert row.control_response_persistence_call in _persistence_calls(
                    row.control_response_back_to_baseline_p, row.control_response_sustained_p,
                    row.control_response_persistence_level, "response back to baseline", "response sustained")
            if row.divergence_time_call.startswith("at or before"):
                assert row.divergence_time_call == f"at or before {_fmt(times[0])}"
                assert row.divergence_change_point == times[0]
            m = re.fullmatch(r"began in \((.+), (.+)\]", row.divergence_time_call)
            if m:
                k = times.index(row.divergence_change_point)
                assert (float(m.group(1)), float(m.group(2))) == (times[k - 1], times[k])
        # the number of features that pass the onset screen of each group, from the stagewise level R * fdr / G
        for column, family in (("response_persistence_call", "response"),
                               ("control_response_persistence_call", "control_response")):
            passed = round(r.attrs["confirm_level"][family] * len(r) / fdr)
            assert (r[column] != "onset not significant").sum() == passed, (name, column)


def test_adding_intervention_calls_changes_no_existing_column(intervention_results, monkeypatch):
    pattern = [0, 0, 0, 10, 10, 10, 10]
    X, meta = _design(pattern, G=500, seed=len("persistent"))
    with_calls = _call(X, meta)
    _no_calls(monkeypatch)
    without = _call(X, meta)
    assert not (set(CALL_COLUMNS["test_intervention"]) & set(without.columns))
    added = [c for c in with_calls.columns if c not in without.columns]
    assert added == CALL_COLUMNS["test_intervention"]
    pd.testing.assert_frame_equal(with_calls.drop(columns=added), without)     # every other column, bit for bit
    assert list(with_calls.columns[:len(without.columns)]) == list(without.columns)    # same names, same order
    assert set(with_calls.attrs) - set(without.attrs) == set()
    np.testing.assert_array_equal(with_calls.attrs["confirmed_time_points"], without.attrs["confirmed_time_points"])


def test_intervention_without_time_tests_or_persistence(monkeypatch):
    X, meta = _design([0, 0, 0, 4, 4, 4, 4], G=300, seed=2)
    r = _call(X, meta, timing=None)
    assert not {"divergence_time_call", "onset_time_call", "onset_divergence_order_call"} & set(r.columns)
    assert validate_calls(r) == []
    r = _call(X, meta, persistence_margin=None)
    assert validate_calls(r) == []                                   # attrs: the test was switched off
    table = r.copy()
    table.attrs = {}                                                 # a table read from a file has no attrs
    assert validate_calls(table) != [] and validate_calls(table, strict=False) == []
    assert set(r.difference_persistence_call[r.divergence_call == "divergence"]) == {"not tested"}


# ------------------------------------------------------------------------------------------- second intervention
def test_second_intervention_entries_and_agreement(second_intervention_result):
    r = second_intervention_result
    assert list(r.columns[-4:]) == CALL_COLUMNS["test_second_intervention"] and validate_calls(r) == []
    assert list(calls(r).columns) == CALL_COLUMNS["test_second_intervention"]
    times, fdr = r.attrs["time_points"], 0.05
    D = np.asarray(r.attrs["confirmed_time_points"], bool)
    scr = np.asarray(r.attrs["screened"], bool)
    changed = (r.difference_changed_call == "difference changed").to_numpy()
    assert (scr | ~changed).all()
    assert set(callcols.SOURCES["test_second_intervention"]) == set(CALL_COLUMNS["test_second_intervention"])
    for source in callcols.SOURCES["test_second_intervention"].values():
        assert all(s[6:] in r.attrs if s.startswith("attrs:") else s in r.columns for s in source), source
    for i, (idx, row) in enumerate(r.iterrows()):
        assert scr[i] == (row.difference_changed_screen_q < fdr)
        assert row.difference_changed_call == ("difference changed" if scr[i] and D[i].any() else "not significant")
        if D[i].any():
            assert row.changed_difference_time_call == "changed difference at " + ", ".join(_fmt(t) for t, h in zip(times, D[i]) if h)
            assert scr[i] and changed[i]
        else:
            assert row.changed_difference_time_call == ("not significant at every t" if scr[i] else "not tested")
        if not np.isfinite(row.peak_time_q):
            assert row.peak_time_call == "not tested"
        elif row.peak_time_q < fdr:
            assert row.peak_time_call == ("peak later" if row.peak_later_p <= row.peak_earlier_p else "peak earlier")
        else:
            assert row.peak_time_call == "not significant"
        if not np.isfinite(row.size_changed_p):
            assert row.size_changed_call == "not tested"
        else:
            assert row.size_changed_call == ("size changed" if row.size_changed_q < fdr else "not significant")
    assert set(r.peak_time_call) <= {"peak later", "peak earlier", "not significant", "not tested"}
    assert set(r.size_changed_call) == {"size changed", "not significant"}
    assert "difference changed" in set(r.difference_changed_call) and set(r.peak_time_call) - {"not tested"}


def test_adding_second_intervention_calls_changes_no_existing_column(second_intervention_result, monkeypatch):
    meta = design()
    X = noise(meta, F=120, seed=5)
    X.iloc[:40, np.where(meta.genotype == "KO")[0]] += 1.5
    a = kudirect.test_second_intervention(X, meta, *ARGS[:2], *ARGS[2], *ARGS[3], n_perm=0)
    _no_calls(monkeypatch)
    b = kudirect.test_second_intervention(X, meta, *ARGS[:2], *ARGS[2], *ARGS[3], n_perm=0)
    assert [c for c in a.columns if c not in b.columns] == CALL_COLUMNS["test_second_intervention"]
    pd.testing.assert_frame_equal(a.drop(columns=CALL_COLUMNS["test_second_intervention"]), b)


def test_second_intervention_without_profile_has_no_peak_time_or_size_call():
    meta = design()
    X = noise(meta, F=60, seed=1)
    r = kudirect.test_second_intervention(X, meta, *ARGS[:2], *ARGS[2], *ARGS[3], n_perm=0, profile=False)
    assert list(r.columns[-2:]) == ["difference_changed_call", "changed_difference_time_call"] and validate_calls(r) == []


# ------------------------------------------------------------------------------------------- lags and order
def test_lag_calls_are_allowed_strings():
    for lag in (0, 2, -2):
        L = kudirect.test_lag_between_layers(_fake_call(lag, seed=lag + 5), "rna", resampling="features")
        assert validate_calls(L) == [] and list(calls(L).columns) == ["lag_call"]
        M = kudirect.extra.matched_layer_lag(_fake_call(lag, seed=lag + 5), "rna", n_boot=200)
        assert validate_calls(M) == []
    L = kudirect.test_lag_between_layers(_fake_call(2, seed=1), "rna", resampling="features")
    assert L.lag_call.iloc[0] == "lag"
    assert kudirect.test_lag_between_layers(_fake_call(-2, seed=3), "rna", resampling="features").lag_call.iloc[0] == "lead"
    assert kudirect.test_lag_between_layers(_fake_call(0, n_lay=5, seed=3), "rna", resampling="features").lag_call.iloc[0] == "not tested"
    assert L.lag_call.iloc[0] == np.select([L.lag_q.iloc[0] < 0.05], ["lag"], "not significant")


def test_lag_changed_call_reads_the_two_lag_columns(monkeypatch):
    got = {}
    for name, (a, b) in {"changed": (_call_pair(0, seed=1), _call_pair(3, seed=2)),
                         "same": (_call_pair(0, seed=1), _call_pair(0, seed=1)),
                         "few": (_call_pair(0, n=5, seed=1), _call_pair(0, n=5, seed=2))}.items():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = kudirect.test_lag_change(a, b, "rna", n_boot=300, resampling="features")
        got[name] = out
        assert validate_calls(out) == [] and list(calls(out).columns) == ["lag_changed_call"]
        assert out.columns[-1] == "lag_changed_call"
        alpha = out.attrs["alpha"]
        assert all(s in out.columns for s in callcols.SOURCES["test_lag_change"]["lag_changed_call"])
        for _, r in out.iterrows():
            if not np.isfinite(r.lag_changed_q):
                assert r.lag_changed_call == "not tested"
            elif r.lag_changed_q < alpha:
                assert r.lag_changed_call == "lag changed"
            elif r.lag_unchanged_p < alpha:
                assert r.lag_changed_call == "lag unchanged*"
            else:
                assert r.lag_changed_call == "not significant"
    assert got["changed"].lag_changed_call.iloc[0] == "lag changed"
    assert got["same"].lag_changed_call.iloc[0] in ("lag unchanged*", "not significant")
    assert got["few"].lag_changed_call.iloc[0] == "not tested"
    # no existing column changes
    a, b = _call_pair(0, seed=1), _call_pair(3, seed=2)
    with_ = kudirect.test_lag_change(a, b, "rna", n_boot=300, resampling="features")
    _no_calls(monkeypatch)
    without = kudirect.test_lag_change(a, b, "rna", n_boot=300, resampling="features")
    pd.testing.assert_frame_equal(with_.drop(columns="lag_changed_call"), without)


def test_layer_order_calls_are_allowed_strings():
    a = _lo_run(*_lo_design())
    assert validate_calls(a) == [] and set(a.layer_order_call) <= set(callcols.ALLOWED["test_order_between_layers"]["layer_order_call"])
    assert (a.loc[["p0", "p1", "p2"], "layer_order_call"] == "B later").all()
    b = _lo_run(*_lo_design(start_b=2))
    assert validate_calls(b) == [] and "same sampling interval" in set(b.layer_order_call)
    assert list(calls(a).columns) == ["layer_order_call"]


def test_validate_calls_flags_a_wrong_string(intervention_results):
    r = intervention_results["persistent"].copy()
    r.loc[r.index[0], "difference_time_call"] = "difference at"
    r.loc[r.index[1], "divergence_call"] = "divergent"
    bad = validate_calls(r)
    assert {b[1] for b in bad} == {"difference_time_call", "divergence_call"}


def test_calls_rejects_other_frames():
    with pytest.raises(ValueError):
        calls(pd.DataFrame({"x": [1]}))
