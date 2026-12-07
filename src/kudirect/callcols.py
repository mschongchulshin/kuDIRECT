# -*- coding: utf-8 -*-
"""Call columns: one string column per value of the paper's specification (the Methods of the paper; the 15 values and their calls are listed in Supplementary Table 1).

Every column holds exactly one of the call strings that its value can take. Each test function decides its calls by
the criteria of the table and writes them here; `SOURCES` names the returned columns and attrs that hold the statistics
of each call.

    kudirect.calls(res)      the call columns of a result of test_intervention(), test_second_intervention(),
                             test_lag_between_layers() (or extra.matched_layer_lag()), test_lag_change() or
                             test_order_between_layers(), as one DataFrame with the index of `res`
    kudirect.CALL_COLUMNS    {function: [column, ...]} in the order of the columns of the result
    kudirect.validate_calls(res)   the entries that are not an allowed call string of the table (empty list = all fine)

test_intervention()  (added at the end of the result; the three time columns need ``timing="change_point"``, the default)

    divergence_call           "divergence" (the feature passes the divergence screen, `divergence_screen_q` below fdr,
                              and has a confirmed time point) | "not significant"
    difference_time_call      "difference at 2, 3, 5" (the time points with a confirmed difference, written as the time column is)
                              | "not significant at every t" (the feature passes the screen and no time point is
                              confirmed) | "not tested" (the feature does not pass the screen)
                              from attrs["confirmed_time_points"], attrs["time_points"] and attrs["screened"]
    pre_existing_call         "pre-existing" (`pre_existing_q` below fdr) | "not significant"
    divergence_time_call      "began in (a, b]" | "at or before t_1" | "not significant" | "not tested"
                              (`divergence_time_q`, `divergence_time_lo`, `divergence_time_hi`)
    onset_time_call           "began in (a, b]" | "not significant" | "not tested"
                              (`onset_time_q`, `onset_time_lo`, `onset_time_hi`)
    onset_divergence_order_call   "onset first" | "divergence first" | "same sampling interval" | "not significant"
                              | "not tested"   (`onset_first_p`, `divergence_first_p`, `onset_divergence_order_q`,
                              `same_sampling_interval_q`)
    difference_persistence_call   "difference transient" | "difference persistent" | "undetermined" | "divergence not significant"
                              (`difference_transient_p`, `difference_persistent_p`, `difference_persistence_level`)
    response_persistence_call "response back to baseline" | "response sustained" | "undetermined"
                              | "onset not significant"
                              (`response_back_to_baseline_p`, `response_sustained_p`, `response_persistence_level`)
    control_response_persistence_call   the same for the control group
                              (`control_response_back_to_baseline_p`, `control_response_sustained_p`,
                              `control_response_persistence_level`)

    With ``persistence_margin=None`` the persistence test does not run: `difference_persistence_call` reads "not tested"
    for a feature with the call "divergence" and "divergence not significant" for every other feature, and
    `response_persistence_call` and `control_response_persistence_call` read "not tested" for every feature (the paper's
    table has no state "not tested" in these columns because the test is always run).

    With ``n_needed=True`` (or "up"/"down" to specify a difference direction), the result appends the replicates needed.
    `divergence_screen_n_needed` is for the screen alone and `divergence_n_needed` also requires a confirmed difference.
    `difference_time_n_needed@t` is for the difference at each time point. `divergence_time_n_needed@t` is for a
    width-one interval ending at t, with the earliest feasible crossing summarised by `divergence_time_n_needed`.
    `difference_persistence_n_needed` is for either tail decision ("up"/"down": persistent on that side, or transient
    for a series whose largest value has that sign). Further columns are `pre_existing_n_needed`, `onset_time_n_needed`
    (and `@t`), `onset_divergence_order_n_needed`, `response_persistence_n_needed` and
    `control_response_persistence_n_needed` (kudirect._replicates; subject_col, timing_width other than 1 and
    timing_certificate="point" are covered too). Every one has a matching `_n_needed_normal` and `_n_needed_reason`
    column, before any @t suffix. Resolved calls have empty cells. An unreachable call has NaN and a reason. These are
    numeric diagnostics and are omitted from `calls()`.

    Columns of every result (see the README, "P values, estimates, intervals, reasons and replicates needed of
    every value"): `divergence_screen_p` (screen P of divergence_screen_q), `difference@t`, `difference_lo@t`, `difference_hi@t`, `difference_p@t`, `difference_p_stepdown@t` and
    `difference_time_level` (a time point is confirmed when the feature passes the screen and its step-down adjusted P is at
    most the level), `difference_time_reason`, `pre_existing_p`, `pre_existing_q`, `max_abs_difference` with `_lo`, `_hi`,
    `tail_difference`, `tail_response`, `control_tail_response` with `_lo`, `_hi`, `_margin`, `difference_persistence_level`, `response_persistence_level`,
    `control_response_persistence_level`, `divergence_time_reason`, `onset_time_reason`, `onset_minus_divergence` with `_lo`, `_hi`, and
    `onset_divergence_order_reason`.

test_second_intervention()  (added at the end of the result)

    difference_changed_call          "difference changed" (the feature passes the interaction screen,
                              `difference_changed_screen_q` below fdr, and has a confirmed time point) | "not significant"
    changed_difference_time_call     "changed difference at 2, 3, 5" | "not significant at every t" | "not tested"
                              from attrs["confirmed_time_points"], attrs["time_points"] and attrs["screened"]
    peak_time_call            "peak later" | "peak earlier" | "not significant" | "not tested"
                              (`peak_time_q`, `peak_later_p`, `peak_earlier_p`)
    size_changed_call         "size changed" | "not significant" | "not tested"      (`size_changed_q`, `size_changed_p`)
    (peak_time_call and size_changed_call need ``profile=True``, the default)
    size_changed_call is the result of the unaligned size test alone (`size_changed_p`, `size_changed_q`), and
    "not tested" where the size test has no P (a missing value at a sampled time point; `size_changed_reason`).
    Additional columns include `difference_changed_screen_p`, `difference_changed_screen_q` (the screen of difference
    changed), `changed_difference@t`, `changed_difference_lo@t`, `changed_difference_hi@t`,
    `changed_difference_p@t`, `changed_difference_p_stepdown@t`, `changed_difference_time_level`, `changed_difference_time_reason`,
    `max_abs_changed_difference` with `_lo`, `_hi`, `peak_shift_lo`, `peak_shift_hi`, `size_ratio_lo`, `size_ratio_hi`,
    `size_changed_reason`; with n_needed `difference_changed_screen_n_needed`, `difference_changed_n_needed`,
    `changed_difference_time_n_needed@t`, `peak_time_n_needed`, `size_changed_n_needed` (each with _normal and _reason). The size
    test on the time points that overlap after the sampled peaks are aligned (`size_aligned_p`, `size_aligned_q`) is
    not read by any call column.

test_lag_between_layers(), extra.matched_layer_lag()   `lag_call`: "lag" | "lead" | "not significant" | "not tested"
    For sample resampling with ``n_needed=True``, `lag_n_needed`, `lag_n_needed_normal` and `lag_n_needed_reason`
    give the replicates needed for unresolved lag/lead calls.

test_lag_change()                  `lag_changed_call`: "lag changed" | "lag unchanged*" | "not significant" | "not tested"
                                   ("lag changed" from `lag_changed_q`; "lag unchanged*" where the change is not
                                   significant and lag_unchanged_p < alpha).
test_order_between_layers()        `layer_order_call`: "B later" | "B earlier" | "same sampling interval" |
                                   "not significant" | "not tested"
"""
import re

import numpy as np
import pandas as pd

_PEAK_CALL = {"later": "peak later", "earlier": "peak earlier"}

CALL_COLUMNS = {
    "test_intervention": ["divergence_call", "difference_time_call", "pre_existing_call", "divergence_time_call", "onset_time_call",
               "onset_divergence_order_call", "difference_persistence_call", "response_persistence_call",
               "control_response_persistence_call"],
    "test_second_intervention": ["difference_changed_call", "changed_difference_time_call", "peak_time_call", "size_changed_call"],
    "test_lag_between_layers": ["lag_call"],
    "test_lag_change": ["lag_changed_call"],
    "test_order_between_layers": ["layer_order_call"],
}

# the returned columns and attrs that hold the statistics of every call column
SOURCES = {
    "test_intervention": {"divergence_call": ("divergence_screen_q", "attrs:confirmed_time_points"),
               "difference_time_call": ("attrs:confirmed_time_points", "attrs:time_points", "attrs:screened"),
               "pre_existing_call": ("pre_existing_q",),
               "divergence_time_call": ("divergence_time_q", "divergence_time_lo", "divergence_time_hi"),
               "onset_time_call": ("onset_time_q", "onset_time_lo", "onset_time_hi"),
               "onset_divergence_order_call": ("onset_first_p", "divergence_first_p", "onset_divergence_order_q",
                                               "same_sampling_interval_q"),
               "difference_persistence_call": ("difference_transient_p", "difference_persistent_p",
                                               "difference_persistence_level"),
               "response_persistence_call": ("response_back_to_baseline_p", "response_sustained_p",
                                             "response_persistence_level"),
               "control_response_persistence_call": ("control_response_back_to_baseline_p", "control_response_sustained_p",
                                                     "control_response_persistence_level")},
    "test_second_intervention": {"difference_changed_call": ("difference_changed_screen_q", "attrs:confirmed_time_points"),
                "changed_difference_time_call": ("attrs:confirmed_time_points", "attrs:time_points", "attrs:screened"),
                "peak_time_call": ("peak_time_q", "peak_later_p", "peak_earlier_p"),
                "size_changed_call": ("size_changed_q", "size_changed_p")},
    "test_lag_between_layers": {"lag_call": ("lag_q", "lag")},
    "test_lag_change": {"lag_changed_call": ("lag_changed_q", "lag_unchanged_p")},
    "test_order_between_layers": {"layer_order_call": ("b_later_p", "b_earlier_p", "layer_order_q",
                                                       "same_sampling_interval_q")},
}

_NS, _NT = "not significant", "not tested"
ALLOWED = {
    "test_intervention": {
        "divergence_call": ("divergence", _NS),
        "pre_existing_call": ("pre-existing", _NS),
        "onset_divergence_order_call": ("onset first", "divergence first", "same sampling interval", _NS, _NT),
        "difference_persistence_call": ("difference transient", "difference persistent", "undetermined", "divergence not significant"),
        "response_persistence_call": ("response back to baseline", "response sustained", "undetermined",
                                      "onset not significant"),
        "control_response_persistence_call": ("response back to baseline", "response sustained", "undetermined",
                                          "onset not significant"),
    },
    "test_second_intervention": {
        "difference_changed_call": ("difference changed", _NS),
        "peak_time_call": ("peak later", "peak earlier", _NS, _NT),
        "size_changed_call": ("size changed", _NS, _NT),
    },
    "test_lag_between_layers": {"lag_call": ("lag", "lead", _NS, _NT)},
    "test_lag_change": {"lag_changed_call": ("lag changed", "lag unchanged*", _NS, _NT)},
    "test_order_between_layers": {"layer_order_call": ("B later", "B earlier", "same sampling interval", _NS, _NT)},
}
# columns whose strings carry time points: regular expressions (a time point is written with format "g")
_T = r"-?\d+(?:\.\d+)?(?:e[+-]?\d+)?"
PATTERNS = {
    "test_intervention": {
        "difference_time_call": (rf"difference at {_T}(?:, {_T})*", "not significant at every t", _NT),
        "divergence_time_call": (rf"began in \({_T}, {_T}\]", rf"at or before {_T}", _NS, _NT),
        "onset_time_call": (rf"began in \({_T}, {_T}\]", _NS, _NT),
    },
    "test_second_intervention": {"changed_difference_time_call": (rf"changed difference at {_T}(?:, {_T})*", "not significant at every t", _NT)},
}
# states that exist only when a test is switched off by the user (test_intervention(persistence_margin=None))
_OFF = {"difference_persistence_call": (_NT,), "response_persistence_call": (_NT,), "control_response_persistence_call": (_NT,)}


def _fmt(t):
    return format(float(t), "g")


def _times_call(res, prefix):
    """'<prefix> 2, 3, 5' for the confirmed time points, 'not significant at every t' for a screened feature with none,
    'not tested' for a feature outside the screen."""
    D = np.asarray(res.attrs["confirmed_time_points"], bool)
    times = list(res.attrs["time_points"])
    scr = np.asarray(res.attrs["screened"], bool)
    out = np.full(len(res), _NT, dtype=object)
    out[scr] = "not significant at every t"
    for i in np.where(D.any(axis=1))[0]:
        out[i] = prefix + ", ".join(_fmt(t) for t, h in zip(times, D[i]) if h)
    return out


def add_intervention_calls(res, divergence, pre_existing, time_calls, difference_persistence, response_persistence,
                          control_response_persistence):
    """Append the call columns of test_intervention() to `res` in place and return it (see the module docstring).
    The calls are decided in kudirect.core and written here in the order of CALL_COLUMNS. `divergence`,
    `pre_existing`: boolean arrays. `time_calls`: None (timing=None) or the call strings of the divergence time, the
    onset time and the order of onset and divergence. The last three arguments: the call strings of the persistence
    tests."""
    res["divergence_call"] = np.where(np.asarray(divergence, bool), "divergence", _NS).astype(object)
    res["difference_time_call"] = _times_call(res, "difference at ")
    res["pre_existing_call"] = np.where(np.asarray(pre_existing, bool), "pre-existing", _NS).astype(object)
    if time_calls is not None:                  # timing="change_point"
        for name, value in zip(("divergence_time_call", "onset_time_call", "onset_divergence_order_call"), time_calls):
            res[name] = np.asarray(value, object).copy()
    res["difference_persistence_call"] = np.asarray(difference_persistence, object).copy()
    res["response_persistence_call"] = np.asarray(response_persistence, object).copy()
    res["control_response_persistence_call"] = np.asarray(control_response_persistence, object).copy()
    return res


def add_second_intervention_calls(res, difference_changed, peak_time=None, size_changed=None):
    """Append the call columns of test_second_intervention() to `res` in place and return it. `difference_changed`:
    boolean array. `peak_time`, `size_changed` (profile=True): the values of the peak-time test ("later", "earlier",
    "not significant", "not tested") and the boolean array of the size test."""
    res["difference_changed_call"] = np.where(np.asarray(difference_changed, bool), "difference changed", _NS).astype(object)
    res["changed_difference_time_call"] = _times_call(res, "changed difference at ")
    if peak_time is not None:                   # profile=True
        res["peak_time_call"] = np.array([_PEAK_CALL.get(v, v) for v in peak_time], dtype=object)   # later/earlier -> peak later/peak earlier
        res["size_changed_call"] = np.where(np.asarray(size_changed, bool), "size changed", _NS).astype(object)
        if "size_changed_p" in res:                     # no size P (a missing value at a sampled time point): not tested
            res.loc[~np.isfinite(res["size_changed_p"].to_numpy(float)), "size_changed_call"] = "not tested"
    return res


def add_lag_change_calls(out, changed, unchanged):
    """Append lag_changed_call to the result of test_lag_change() in place and return it. `changed`: the result of
    the test of a changed lag ("lag changed", "not significant", "not tested"); `unchanged`: True where the lag is
    unchanged by the equivalence test."""
    out["lag_changed_call"] = np.where(np.asarray(unchanged, bool), "lag unchanged*", np.asarray(changed, object)).astype(object)
    return out


def _kind(res):
    c = res.columns
    if "divergence_call" in c:
        return "test_intervention"
    if "difference_changed_call" in c:
        return "test_second_intervention"
    if "lag_changed_call" in c:
        return "test_lag_change"
    if "lag_call" in c:
        return "test_lag_between_layers"
    if "layer_order_call" in c:
        return "test_order_between_layers"
    raise ValueError("calls(): `res` is not the result of test_intervention(), test_second_intervention(), "
                     "test_lag_between_layers(), test_lag_change() or test_order_between_layers()")


def calls(res):
    """The call columns of a result of test_intervention(), test_second_intervention(), test_lag_between_layers(),
    test_lag_change() or test_order_between_layers(), as a DataFrame with the index of `res`. Each column holds the call strings of the paper's table
    (see `kudirect.CALL_COLUMNS` for the columns of each function and the module docstring for their strings)."""
    kind = _kind(res)
    columns = [c for c in CALL_COLUMNS[kind] if c in res.columns]
    out = pd.DataFrame({c: res[c] for c in columns}, index=res.index)
    out.attrs = {}
    return out


def validate_calls(res, kind=None, strict=True):
    """Entries of the call columns of `res` that are not a call string of the paper's table, as a list of
    (index label, column, entry). Empty when every entry is allowed. The state "not tested" of the persistence
    columns is accepted for a result made with ``persistence_margin=None`` (read from its attrs) and, with
    ``strict=False``, for any table, for example one read from a file."""
    kind = kind or _kind(res)
    switched_off = not strict or res.attrs.get("persistence_margin", "") is None
    bad = []
    for col in CALL_COLUMNS[kind]:
        if col not in res.columns:
            continue
        series = res[col]
        exact = set(ALLOWED[kind].get(col, ()))
        pats = [re.compile(p + r"\Z") for p in PATTERNS.get(kind, {}).get(col, ())]
        if switched_off:
            exact |= set(_OFF.get(col, ()))
        for idx, v in series.items():
            if v in exact or (isinstance(v, str) and any(p.match(v) for p in pats)):
                continue
            bad.append((idx, col, v))
    return bad
