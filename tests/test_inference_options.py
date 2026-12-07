"""Profile, persistence and change point options."""
import numpy as np
import pandas as pd
import pytest

from kudirect import test_intervention as intervention_test, test_second_intervention as second_intervention_test
from kudirect.profile import profile_test, _p_conditional
from kudirect.core import _change_point

from test_weighted import ARGS, design, noise

DAYS = np.arange(1, 8)


def _two_groups(n=6, G=600, seed=0, kind=None):
    """The control group "ref" is flat; the intervention group "alt" follows `kind`: 'sustained' (rise from day 2,
    stays), 'transient' (rise, back to exactly 0 on days 6-7). First 200 features carry the signal, the rest are null."""
    rng = np.random.default_rng(seed)
    up = np.clip((DAYS - 1) / 2.0, 0, 1) * 4.0
    traj = up if kind == "sustained" else np.where(DAYS >= 6, 0.0, up)
    rows, cols = [], []
    for group in ("ref", "alt"):
        for di, d in enumerate(DAYS):
            for r in range(n):
                mu = np.zeros(G)
                if group == "alt":
                    mu[:200] = traj[di]
                rows.append(mu + rng.normal(0, 1, G))
                cols.append(dict(sid=f"{group}_{d}_{r}", group=group, day=d))
    meta = pd.DataFrame(cols).set_index("sid")
    return pd.DataFrame(np.column_stack(rows), columns=meta.index), meta


# ---------------------------------------------------------------- profile test
def test_conditional_pvalue_is_uniform_ish_and_bounded():
    rng = np.random.default_rng(1)
    T, R = 7, 20000
    G = 10 * np.outer([0.86, 0.51], np.sin(np.linspace(0.3, 2.8, T)) / 1.9) \
        + rng.standard_normal((R, 2, T))
    ev = np.linalg.eigvalsh(G @ G.transpose(0, 2, 1))
    p = _p_conditional(ev[:, 0], ev[:, 1], T - 1, np.full(R, np.inf))
    assert np.all((p >= 0) & (p <= 1))
    assert 0.035 < np.mean(p < 0.05) < 0.06          # rank-one null, well identified


def test_profile_columns_and_calls():
    meta = design()
    X = noise(meta, F=600, seed=3)
    days = np.array(sorted(meta.day.unique()))
    wt = np.clip((days - 1) / 2.0, 0, 1) * 6.0
    late = np.clip((days - 4) / 2.0, 0, 1) * 6.0
    hw = lambda d: meta.index[(meta.day == d) & (meta.dose_str == "High") & (meta.genotype == "WT")]
    hk = lambda d: meta.index[(meta.day == d) & (meta.dose_str == "High") & (meta.genotype == "KO")]
    for t, d in enumerate(days):
        X.loc[X.index[:150], hw(d)] += wt[t]                    # all four: WT responds
        X.loc[X.index[:75], hk(d)] += 0.5 * wt[t]               # scaled copy: amplitude only
        X.loc[X.index[75:150], hk(d)] += late[t]                # delayed: profile changed
    r = second_intervention_test(X, meta, *ARGS[:2], *ARGS[2], *ARGS[3])
    for c in ("profile_stat", "scale_ratio", "profile_p", "profile_q", "profile_changed"):
        assert c in r.columns
    assert r.attrs["profile_inflation"] >= 1.0
    assert r.profile_changed.iloc[75:150].mean() > 0.5
    assert r.profile_changed.iloc[:75].mean() < 0.1
    assert r.profile_changed.iloc[150:].mean() < 0.02
    assert np.allclose(r.scale_ratio.iloc[:75].median(), 0.5, atol=0.15)
    for c in ("size_ratio", "size_changed_p", "size_changed_q", "size_changed_call"):
        assert c in r.columns
    peak_moved = r.peak_time_call.isin(["peak later", "peak earlier"])
    size_only = (r.size_changed_call == "size changed") & ~peak_moved
    assert size_only.iloc[:75].mean() > 0.8                                        # scaled copy
    # the delayed responses are steps whose difference peaks at the last time point, so the peak-time test does not
    # test them ("not tested", peak at an edge)
    assert not peak_moved.iloc[75:150].any()
    assert (r.peak_time_call.iloc[75:150] == "not tested").mean() > 0.9
    assert (r.size_changed_call.iloc[150:] == "size changed").mean() < 0.02        # no response
    assert np.allclose(r.size_ratio.iloc[:75].median(), 0.5, atol=0.15)
    r0 = second_intervention_test(X, meta, *ARGS[:2], *ARGS[2], *ARGS[3], profile=False)
    assert "profile_p" not in r0.columns


# ---------------------------------------------------------------- persistence test
def test_persistence_and_timing_run_by_default():
    X, meta = _two_groups(kind="transient")
    r = intervention_test(X, meta, "group", "ref", "alt", warn_first_time_point=False)
    assert r.attrs["persistence_margin"] == "sd:2&peak:0.5" and r.attrs["persistence_tail"] == "mean"
    assert r.attrs["timing"] == "change_point"
    divergence = r.divergence_call == "divergence"
    assert "not tested" not in set(r.difference_persistence_call[divergence])
    assert r.difference_transient_p[divergence].notna().all()
    # a series with the call "divergence" whose standardised differences never justify a free day under the penalty
    # 3.84 has no change point, so a few of these features may carry NaN here
    assert r.divergence_change_point[divergence].notna().mean() > 0.95


def test_numeric_persistence_margin_and_disabled_timing():
    X, meta = _two_groups(kind="transient")
    r = intervention_test(X, meta, "group", "ref", "alt", warn_first_time_point=False, persistence_margin="sd:2",
                          persistence_tail="each")
    assert r.attrs["persistence_margin"] == "sd:2" and r.attrs["persistence_tail"] == "each"
    assert r.difference_transient_p[r.divergence_call == "divergence"].notna().all()


def test_persistence_and_timing_can_be_disabled():
    X, meta = _two_groups(kind="transient")
    r = intervention_test(X, meta, "group", "ref", "alt", warn_first_time_point=False, timing=None,
                          persistence_margin=None)
    assert set(r.difference_persistence_call[r.divergence_call == "divergence"]) == {"not tested"}
    assert r.difference_transient_p.isna().all() and "divergence_change_point" not in r.columns


@pytest.mark.parametrize("margin", ["sd:2", 2.0, "peak:0.5"])
def test_persistence_three_way(margin):
    # The peak-only margin uses simultaneous bounds. Give the weighted Bonferroni test of a persistent difference
    # enough replicates to detect a substantial share of sustained effects.
    n = 8 if margin == "peak:0.5" else 6
    Xc, meta = _two_groups(n=n, kind="transient", seed=4)
    Xs, _ = _two_groups(n=n, kind="sustained", seed=5)
    rc = intervention_test(Xc, meta, "group", "ref", "alt", warn_first_time_point=False, persistence_margin=margin)
    rs = intervention_test(Xs, meta, "group", "ref", "alt", warn_first_time_point=False, persistence_margin=margin)
    sig_c, sig_s = rc.iloc[:200], rs.iloc[:200]
    div_c, div_s = sig_c.divergence_call == "divergence", sig_s.divergence_call == "divergence"
    assert (sig_c.difference_persistence_call[div_c] == "difference transient").mean() > 0.3
    assert (sig_c.difference_persistence_call == "difference persistent").mean() < 0.05
    persistent_s = sig_s.difference_persistence_call[div_s] == "difference persistent"
    assert persistent_s.mean() > (0.35 if margin == "peak:0.5" else 0.5)
    assert (sig_s.difference_persistence_call == "difference transient").sum() == 0
    assert set(rc.difference_persistence_call[rc.divergence_call != "divergence"]) <= {"divergence not significant"}


def test_persistence_rejects_bad_margin():
    X, meta = _two_groups()
    with pytest.raises(ValueError):
        intervention_test(X, meta, "group", "ref", "alt", warn_first_time_point=False, persistence_margin="width:3")


# ---------------------------------------------------------------- change point timing
def test_change_point_basic():
    z = np.array([[0.1, -0.3, 5, 6, 7], [0, 0, 0, 0, 0], [4, 5, 6, 7, 8]], float)
    t = _change_point(z, [1, 2, 3, 4, 5], 2.0)
    assert t[0] == 3 and np.isnan(t[1]) and t[2] == 1


def test_timing_columns_intervals_and_seed():
    X, meta = _two_groups(kind="sustained", seed=6, n=3)
    kw = dict(warn_first_time_point=False, timing="change_point", n_boot=100, seed=1)
    a = intervention_test(X, meta, "group", "ref", "alt", **kw)
    b = intervention_test(X, meta, "group", "ref", "alt", **kw)
    for c in ("divergence_change_point", "divergence_change_point_lo", "divergence_change_point_hi", "onset_change_point",
              "onset_first_p", "divergence_first_p"):
        assert c in a.columns
        assert a[c].equals(b[c])
    m = a.divergence_change_point.notna()
    assert m.sum() > 100
    assert ((a.divergence_change_point_lo[m] <= a.divergence_change_point[m])
            | (a.divergence_change_point_lo[m] == np.inf)).mean() > 0.9
    assert (a.divergence_change_point_lo[m] <= a.divergence_change_point_hi[m]).all()
    # the true divergence begins on day 2; the estimate must sit on it for most signal features
    assert (a.divergence_change_point.iloc[:200] == 2).mean() > 0.6
    pf = a.onset_first_p.dropna()
    assert ((pf > 0) & (pf <= 1)).all()
    with pytest.raises(ValueError):
        intervention_test(X, meta, "group", "ref", "alt", warn_first_time_point=False, timing="first")


def test_order_of_onset_and_divergence_reads_bh_adjusted_p_values_at_fdr():
    X, meta = _two_groups(kind="transient")
    r = intervention_test(X, meta, "group", "ref", "alt", warn_first_time_point=False, n_boot=100, seed=1)
    call = r.onset_divergence_order_call
    assert set(call) <= {"onset first", "divergence first", "same sampling interval", "not significant",
                         "not tested"}
    tested = np.isfinite(r.onset_first_p.to_numpy())
    assert (call[~tested] == "not tested").all()
    from kudirect.extra import bh
    np.testing.assert_allclose(r.onset_divergence_order_p[tested], np.minimum(1, 2 * np.minimum(
        r.onset_first_p[tested], r.divergence_first_p[tested])))
    np.testing.assert_allclose(r.onset_divergence_order_q[tested], bh(r.onset_divergence_order_p[tested].to_numpy()))
    directional = tested & (r.onset_divergence_order_q < 0.05)
    assert ((call == "onset first") == (directional & (r.onset_first_p < r.divergence_first_p))).all()
    assert ((call == "divergence first") == (directional & ~(r.onset_first_p < r.divergence_first_p))).all()
    remaining = tested & ~directional & ~(r.pre_existing_call == "pre-existing")
    np.testing.assert_allclose(r.same_sampling_interval_q[remaining],
                               bh(r.same_sampling_interval_p[remaining].to_numpy()))
    assert r.onset_divergence_order_q[~tested].isna().all() and r.same_sampling_interval_q[~remaining].isna().all()
    assert ((call == "same sampling interval") == (remaining & (r.same_sampling_interval_q < 0.05))).all()
    assert np.isfinite(r.same_sampling_interval_p.to_numpy()).sum() == tested.sum()
    no_timing = intervention_test(X, meta, "group", "ref", "alt", warn_first_time_point=False, timing=None)
    assert "onset_divergence_order_call" not in no_timing.columns


def test_simultaneous_change_is_called_same_sampling_interval_but_never_when_pre_existing():
    X, meta = _two_groups(kind="sustained", n=30)    # strong simultaneous signal survives same-interval BH
    treated = meta.index[meta.group == "alt"]
    X.loc[X.index[:50], treated] += 3.0                # a difference already present at day 1 in 50 of the 200
    r = intervention_test(X, meta, "group", "ref", "alt", warn_first_time_point=False, n_boot=200, seed=1)
    pre = (r.pre_existing_call == "pre-existing").to_numpy()
    call = r.onset_divergence_order_call
    resp = np.arange(len(r)) < 200
    assert pre[:50].mean() > 0.9
    assert not ((call == "same sampling interval") & pre).any()
    clean = resp & ~pre
    assert (call[clean] == "same sampling interval").mean() > 0.1      # strong agreement must survive across-feature BH
    assert call[clean].isin(["onset first", "divergence first"]).mean() < 0.05
    assert not (call[~resp] == "same sampling interval").any()


def test_a_later_simultaneous_change_is_called_same_sampling_interval():
    rng = np.random.default_rng(3)
    rows, cols = [], []
    for group in ("ref", "alt"):
        for d in DAYS:
            for r in range(10):
                mu = np.zeros(300)
                if group == "alt" and d >= 4:
                    mu[:100] = 3.0
                rows.append(mu + rng.normal(0, 1, 300))
                cols.append(dict(sid=f"{group}_{d}_{r}", group=group, day=d))
    meta = pd.DataFrame(cols).set_index("sid")
    X = pd.DataFrame(np.column_stack(rows), columns=meta.index)
    r = intervention_test(X, meta, "group", "ref", "alt", warn_first_time_point=False, n_boot=200, seed=1)
    assert (r.onset_divergence_order_call.iloc[:100] == "same sampling interval").mean() > 0.8
    assert not r.onset_divergence_order_call.iloc[:100].isin(["onset first", "divergence first"]).any()


def test_ci_accepts_90_and_95_percent_and_95_is_never_narrower():
    X, meta = _two_groups(kind="transient")
    r90 = intervention_test(X, meta, "group", "ref", "alt", warn_first_time_point=False, n_boot=100, seed=1)
    r95 = intervention_test(X, meta, "group", "ref", "alt", warn_first_time_point=False, n_boot=100, seed=1, ci=0.95)
    ok = np.isfinite(r90.divergence_change_point_hi) & np.isfinite(r95.divergence_change_point_hi)
    assert (r95.divergence_change_point_lo[ok] <= r90.divergence_change_point_lo[ok]).all()
    assert (r95.divergence_change_point_hi[ok] >= r90.divergence_change_point_hi[ok]).all()
    assert (r90.divergence_change_point.dropna() == r95.divergence_change_point.dropna()).all()
    with pytest.raises(ValueError):
        intervention_test(X, meta, "group", "ref", "alt", warn_first_time_point=False, ci=0.8)


def test_response_persistence_has_three_outcomes():
    X, meta = _two_groups(kind="transient")
    r = intervention_test(X, meta, "group", "ref", "alt", warn_first_time_point=False, n_boot=50, seed=1)
    allowed = {"response back to baseline", "response sustained", "undetermined", "onset not significant"}
    assert set(r.response_persistence_call) <= allowed and set(r.control_response_persistence_call) <= allowed
    assert set(r.difference_persistence_call) <= {"difference transient", "difference persistent", "undetermined",
                                                  "divergence not significant"}
    back = r.response_persistence_call == "response back to baseline"
    assert (r.loc[back, "response_back_to_baseline_p"] < 0.05).all()
    assert (r.loc[r.response_persistence_call == "response sustained", "response_sustained_p"] < 0.05).all()
    off = intervention_test(X, meta, "group", "ref", "alt", warn_first_time_point=False, persistence_margin=None,
                            timing=None)
    assert "response_persistence_call" in off.columns


def test_order_bh_many_simultaneous_features_and_strong_order():
    """Directional nulls are simultaneous changes, not absence of response."""
    from kudirect.extra import bh
    from test_time_tests import _design
    X, meta = _design([0, 0, 0, 5, 5, 5, 5], n=30, G=400, seed=801)
    # Twenty features move in both groups on day 2, then diverge on day 4.
    for level in ("Low", "High"):
        cols = meta.index[(meta.group == level) & (meta.day >= 2)]
        X.loc[X.index[:20], cols] += 4
    r = intervention_test(X, meta, "group", "Low", "High", n_boot=999, seed=5, warn_first_time_point=False)
    tested = np.isfinite(r.onset_first_p)
    p = np.minimum(1, 2 * np.minimum(r.onset_first_p[tested], r.divergence_first_p[tested]))
    allowed = bh(p.to_numpy()) < .05
    called = r.onset_divergence_order_call.isin(["onset first", "divergence first"])
    np.testing.assert_array_equal(called[tested], allowed)
    assert called.sum() <= allowed.sum()
    assert not called.iloc[20:].any()  # 380 simultaneous null features
    assert (r.onset_divergence_order_call.iloc[:20] == "onset first").all()


def test_order_bh_rejects_uncorrected_directional_calls(monkeypatch):
    """Small marginal P values must not bypass the across-feature family."""
    import importlib
    core = importlib.import_module("kudirect.core")
    original = core._change_point_timing
    def timing(*args, **kwargs):
        cols = original(*args, **kwargs)
        size = len(cols["same_sampling_interval_p"])
        cols["onset_first_p"] = np.full(size, .8)
        cols["divergence_first_p"] = np.full(size, .8)
        cols["same_sampling_interval_p"] = np.full(size, .8)
        cols["onset_first_p"][:10] = .02  # without the family across features all ten would be called
        cols["onset_first_p"][10:30] = 1e-6  # strong order survives
        cols["divergence_first_p"][30:50] = 1e-6
        cols["onset_first_p"][-1] = np.nan
        return cols
    monkeypatch.setattr(core, "_change_point_timing", timing)
    X, meta = _two_groups(G=600, kind="sustained")
    r = intervention_test(X, meta, "group", "ref", "alt", warn_first_time_point=False, n_boot=10)
    assert (r.onset_divergence_order_call.iloc[:10] != "onset first").all()
    assert (r.onset_divergence_order_call.iloc[10:30] == "onset first").all()
    assert (r.onset_divergence_order_call.iloc[30:50] == "divergence first").all()
    assert r.onset_divergence_order_call.iloc[-1] == "not tested"
