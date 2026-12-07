# -*- coding: utf-8 -*-
"""Subject fits, interval certificates and lag estimates on joined layers."""
import warnings

import numpy as np
import pandas as pd

import kudirect

ENDS = ["divergence_time_lo", "divergence_time_hi", "onset_time_lo", "onset_time_hi"]


def _sim(seed=0, G=300, T=6, S=8, rho=0.5, effect=4.0):
    """Two groups, T time points, S subjects per group sampled at every time point; a share rho of the variance is a
    stable subject effect; the first 60 features move by effect x sd in the group "case" from time 3 on."""
    rng = np.random.default_rng(seed)
    sd = 0.3 * np.exp(rng.normal(0, 0.2, G))
    m = rng.uniform(6, 10, G)
    eff = np.where(np.arange(G) < 60, effect * sd, 0.0)
    X, rows = [], []
    for group in ("control", "case"):
        for s in range(S):
            b = np.sqrt(rho) * sd * rng.standard_normal(G)
            for t in range(1, T + 1):
                X.append(m + (eff * (t >= 3) if group == "case" else 0) + b + np.sqrt(1 - rho) * sd * rng.standard_normal(G))
                rows.append((f"{group}_{s}_{t}", group, float(t), f"{group}_s{s}"))
    X = pd.DataFrame(np.column_stack(X), index=[f"f{i}" for i in range(G)], columns=[r[0] for r in rows])
    meta = pd.DataFrame(rows, columns=["sample", "group", "time", "subject"]).set_index("sample")
    return X, meta


def _call(X, meta, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("error")                     # eight subjects per group: no SubjectWarning
        return kudirect.test_intervention(X, meta, "group", "control", "case", time_col="time", warn_first_time_point=False, n_boot=40,
                                          seed=1, **kw)


def test_subject_col_with_the_interval_certificate_and_the_half_peak_time():
    X, meta = _sim()
    r = _call(X, meta, subject_col="subject")
    assert r.attrs["subject_col"] == "subject" and r.attrs["timing_certificate"] == "interval"
    assert all(c in r.columns for c in ENDS + ["half_peak_time"])
    resp = r.iloc[:60]
    # the onset time is a within-subject contrast and is certified; the divergence time rests on the eight subjects per
    # group and is certified by neither certificate on these data
    ok = resp.onset_time_call == "began in (2, 3]"
    assert ok.mean() > 0.6
    assert (resp.loc[ok, "onset_time_lo"] == 2).all() and (resp.loc[ok, "onset_time_hi"] == 3).all()
    assert (resp.half_peak_time == 3).mean() > 0.8               # a step: the difference is at half of its peak from time 3 on
    assert not kudirect.validate_calls(r)
    # the point certificate with the subject term: the ends are not returned, every column that the certificate does not
    # write is the same
    p = _call(X, meta, subject_col="subject", timing_certificate="point")
    assert not any(c in p.columns for c in ENDS)
    changed = {"divergence_time_p", "divergence_time_q", "onset_time_p", "onset_time_q", "divergence_time_call",
               "onset_time_call"}
    for c in p.columns:
        if c not in changed:
            pd.testing.assert_series_equal(r[c], p[c], check_names=False)


def test_without_subject_col_the_subject_code_is_not_reached():
    X, meta = _sim(seed=2)
    a = _call(X, meta)
    b = _call(X, meta.drop(columns="subject"))
    pd.testing.assert_frame_equal(a, b)
    assert "subject_col" not in a.attrs
    s = _call(X, meta, subject_col="subject")
    assert (s.divergence_screen_q.to_numpy() != a.divergence_screen_q.to_numpy()).any()      # the subject term changes the screen
