"""Stagewise, joint and full confirmation levels."""
import numpy as np
import pandas as pd

from kudirect import test_intervention as intervention_test, test_second_intervention as second_intervention_test
from kudirect.extra import null_floor
from kudirect.core import _simes, _holm, _stagewise
from kudirect.ebayes import bh

from test_weighted import ARGS, design, noise, _md


def _intervention_data(seed=61):
    meta = design()
    X = noise(meta, F=400, seed=seed)
    hit = X.index[:60]
    X.loc[hit, meta.index[(meta.day >= 3) & (meta.dose_str == "High")]] += 2.5
    X.loc[X.index[60:80], meta.index[meta.dose_str == "High"]] += 2.0     # present from day 1
    return meta, X


def diverged(result):
    return result.divergence_call == "divergence"


def test_stagewise_helper_confirms_at_alpha_two():
    rng = np.random.default_rng(62)
    P = rng.uniform(size=(500, 7))
    P[:50] = rng.uniform(0, 1e-3, size=(50, 7))
    P[50:60, 3] = 1e-6
    q, screened, H, lvl = _stagewise(P, 0.05, "stagewise")
    R = int(screened.sum())
    assert np.allclose(q, bh(_simes(P)))
    assert lvl == 0.05 * R / 500
    assert (H == (_holm(P, lvl) & screened[:, None])).all()
    _, screened_f, H_f, lvl_f = _stagewise(P, 0.05, "full")
    assert lvl_f == 0.05 and (screened_f == screened).all()
    assert not (H & ~H_f).any()                        # alpha_II only removes confirmations
    _, g0, H0, _ = _stagewise(np.ones((20, 5)), 0.05, "stagewise")
    assert not g0.any() and not H0.any()


def test_stagewise_and_joint_are_nested_in_full():
    meta, X = _intervention_data()
    f = intervention_test(X, meta, "dose_str", "Low", "High", confirm="full")
    s = intervention_test(X, meta, "dose_str", "Low", "High")
    j = intervention_test(X, meta, "dose_str", "Low", "High", confirm="joint")
    assert s.attrs["confirm"] == "stagewise" and set(j.attrs["confirm_level"]) == {"joint"}
    assert (s.divergence_screen_q == f.divergence_screen_q).all()
    for r in (s, j):
        assert not (diverged(r) & ~diverged(f)).any()
        assert not ((r.pre_existing_call == "pre-existing") & ~(f.pre_existing_call == "pre-existing")).any()
        # a later or equal first time point with a difference, never an earlier one
        both = diverged(r) & diverged(f)
        assert (r.first_difference_time[both] >= f.first_difference_time[both]).all()
    lv = s.attrs["confirm_level"]["difference"]
    assert 0 < lv < 0.05


def test_joint_screens_the_three_families_together():
    meta, X = _intervention_data(seed=63)
    j = intervention_test(X, meta, "dose_str", "Low", "High", confirm="joint")
    assert j.divergence_screen_q.notna().all()
    lvl = j.attrs["confirm_level"]["joint"]
    assert np.isclose(lvl, 0.05 * (j.divergence_screen_q < 0.05).sum() / len(j))


def test_second_intervention_default_is_stagewise_and_floor_uses_it():
    meta = design()
    X = noise(meta, F=300, seed=64)
    hit = X.index[:30]
    X.loc[hit, meta.index[(meta.day >= 4) & (meta.dose_str == "High")
                          & (meta.genotype == "KO")]] += 3.0
    a = second_intervention_test(X, meta, *ARGS[:2], *ARGS[2], *ARGS[3])
    f = second_intervention_test(X, meta, *ARGS[:2], *ARGS[2], *ARGS[3], confirm="full")
    assert a.attrs["confirm"] == "stagewise"
    assert not ((a.difference_changed_call == "difference changed")
                & ~(f.difference_changed_call == "difference changed")).any()
    md, days = _md(meta)
    fl_full = null_floor(X[md.index], md, days, *ARGS[:2], *ARGS[2], *ARGS[3], n_perm=5, seed=2, confirm="full")
    assert null_floor(X[md.index], md.drop(columns="__t"), days, *ARGS[:2], *ARGS[2], *ARGS[3], time_col="day",
                      n_perm=5, seed=2, confirm="full") == fl_full
    with_floor = second_intervention_test(X, meta, *ARGS[:2], *ARGS[2], *ARGS[3], n_perm=5, seed=2, confirm="full")
    assert with_floor.attrs["floor"] == fl_full
