"""every draw of a feature comes from its own stream, seeded by `seed` and a stable hash of the feature id, so
that its draws depend neither on the order of the rows nor on which other features were screened. Values
read from the eBayes prior can still differ at floating-point rounding with the row order (fit_prior sums in row order)."""
import numpy as np
import pandas as pd
import pytest

import kudirect
from kudirect import core, second_order
from kudirect.core import feature_keys, feature_rngs
from kudirect.peaktime import peak_time_test

from test_time_tests import _design, _fake_call
from test_weighted import ARGS, design, noise

DRAWN = ["divergence_change_point_lo", "divergence_change_point_hi", "onset_change_point_lo", "onset_change_point_hi",
         "onset_first_p", "divergence_first_p", "same_sampling_interval_p"]
STEP = [0, 0, 0, 2, 4, 4, 4]


def _direct(X, meta, **kw):
    return kudirect.test_intervention(X, meta, "group", "Low", "High", warn_first_time_point=False, n_boot=50, seed=3, **kw)


def _fixed_prior(monkeypatch):
    """One prior for every analysis, so that dropping rows changes only the screen and not the moderated variances."""
    for mod in (core, second_order):
        monkeypatch.setattr(mod, "fit_prior", lambda s2, df: (0.09, 4.0))


def test_feature_keys_are_stable_and_a_repeated_id_gets_its_own_stream():
    k = feature_keys(["g0", "g1", "g0"])
    assert [int(x) for x in k] == [8276862461557392695, 2737902941233224260, 16131257047440452819]
    assert int(feature_keys(pd.Index(["g1"]))[0]) == int(k[1])
    a, b = feature_rngs(0, k[:1]), feature_rngs(0, k[:1])
    assert a[0].standard_normal() == b[0].standard_normal()
    assert feature_rngs(0, k[:1])[0].standard_normal() != feature_rngs(1, k[:1])[0].standard_normal()
    assert feature_rngs(0, k[:1])[0].standard_normal() != feature_rngs(0, k[:1], tag=1)[0].standard_normal()


def test_direct_draws_do_not_depend_on_the_row_order():
    X, meta = _design(STEP, G=500, seed=11)
    a = _direct(X, meta)
    b = _direct(X.sample(frac=1.0, random_state=5), meta).loc[a.index]
    assert a["onset_first_p"].notna().sum() > 100
    for c in DRAWN + ["onset_divergence_order_call"]:
        assert a[c].equals(b[c]), c
    pd.testing.assert_frame_equal(a, b, check_exact=False, rtol=1e-9)


def test_direct_draws_do_not_depend_on_the_other_rows(monkeypatch):
    _fixed_prior(monkeypatch)
    X, meta = _design(STEP, G=500, seed=12)
    a = _direct(X, meta, pool_variance="all")
    keep = X.index[::3].append(X.index[1::3])                 # a third of the rows dropped
    b = _direct(X.loc[keep], meta, pool_variance="all")
    a = a.loc[keep]
    for c in DRAWN:
        both = a[c].notna() & b[c].notna()
        assert both.sum() > 50, c
        assert np.array_equal(a.loc[both, c].to_numpy(), b.loc[both, c].to_numpy()), c


def _two_level():
    meta = design()
    X = noise(meta, F=300, seed=21)
    days = np.array(sorted(meta.day.unique()))
    early = np.clip((days - 1) / 2.0, 0, 1) * 6.0 * (days <= 4)
    late = np.clip((days - 3) / 2.0, 0, 1) * 6.0
    hw = lambda d: meta.index[(meta.day == d) & (meta.dose_str == "High") & (meta.genotype == "WT")]
    hk = lambda d: meta.index[(meta.day == d) & (meta.dose_str == "High") & (meta.genotype == "KO")]
    for t, d in enumerate(days):
        X.loc[X.index[:120], hw(d)] += early[t]
        X.loc[X.index[:60], hk(d)] += early[t]
        X.loc[X.index[60:120], hk(d)] += late[t]               # peak moved later
    return X, meta


def test_second_intervention_draws_do_not_depend_on_the_row_order():
    X, meta = _two_level()
    a = kudirect.test_second_intervention(X, meta, *ARGS[:2], *ARGS[2], *ARGS[3], seed=4)
    b = kudirect.test_second_intervention(X.sample(frac=1.0, random_state=7), meta, *ARGS[:2], *ARGS[2], *ARGS[3], seed=4).loc[a.index]
    assert a["changed_difference_change_point_lo"].notna().sum() > 50 and a["peak_time_p"].notna().sum() > 50
    for c in ("changed_difference_change_point_lo", "changed_difference_change_point_hi", "peak_later_p", "peak_earlier_p",
              "peak_time_p", "peak_time_call"):
        assert a[c].equals(b[c]), c
    pd.testing.assert_frame_equal(a, b, check_exact=False, rtol=1e-9)


def test_second_intervention_change_point_draws_do_not_depend_on_the_other_rows(monkeypatch):
    _fixed_prior(monkeypatch)
    X, meta = _two_level()
    a = kudirect.test_second_intervention(X, meta, *ARGS[:2], *ARGS[2], *ARGS[3], seed=4, profile=False, pool_variance="all")
    keep = X.index[:150]
    b = kudirect.test_second_intervention(X.loc[keep], meta, *ARGS[:2], *ARGS[2], *ARGS[3], seed=4, profile=False, pool_variance="all")
    a = a.loc[keep]
    for c in ("changed_difference_change_point_lo", "changed_difference_change_point_hi"):
        both = a[c].notna() & b[c].notna()
        assert both.sum() > 50, c
        assert np.array_equal(a.loc[both, c].to_numpy(), b.loc[both, c].to_numpy()), c


def test_peak_time_draws_do_not_depend_on_the_order_or_the_other_rows():
    rng = np.random.default_rng(31)
    F, K = 120, 7
    days = np.arange(1, K + 1)
    bump = lambda c: 5.0 * np.exp(-0.5 * (days - c) ** 2)
    difference = np.stack([bump(3) + 0.3 * rng.standard_normal((F, K)), bump(5) + 0.3 * rng.standard_normal((F, K))])
    difference[:, 60:] = 0.3 * rng.standard_normal((2, 60, K))
    seu = np.full((2, F, K), np.sqrt(2 / 3))
    s2, dw, dft = np.full((F, K), 0.1), np.ones(K), np.full((F, K), 20.0)
    ids = np.array([f"f{i}" for i in range(F)])
    screen = np.ones(F, bool)
    kw = dict(fdr=0.05, seed=2, B=300, B_fine=600, refine=0.5)    # the band of the redraws is 0.5 in every run

    def run(rows):
        r = peak_time_test(difference[:, rows], seu[:, rows], s2[rows], dw, dft[rows], days, screen[rows], ids=ids[rows],
                           **kw)
        return pd.DataFrame({c: r[c] for c in ("p_later", "p_earlier", "p")}, index=ids[rows])
    a = run(np.arange(F))
    assert a["p"].notna().sum() > 50
    pd.testing.assert_frame_equal(run(rng.permutation(F)).loc[a.index], a, check_exact=True)
    sub = np.r_[0:40, 70:90]
    pd.testing.assert_frame_equal(run(sub), a.loc[ids[sub]], check_exact=True)


def test_lag_resamples_do_not_depend_on_the_row_order():
    r = _fake_call(2, seed=1)
    s = r.sample(frac=1.0, random_state=3)
    s.attrs = dict(r.attrs)
    pd.testing.assert_frame_equal(kudirect.test_lag_between_layers(r, "rna", resampling="features"), kudirect.test_lag_between_layers(s, "rna", resampling="features"))
    pd.testing.assert_frame_equal(kudirect.extra.matched_layer_lag(r, "rna", n_boot=300),
                                  kudirect.extra.matched_layer_lag(s, "rna", n_boot=300))
