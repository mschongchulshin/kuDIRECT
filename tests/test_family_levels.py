"""Regression tests: family levels, censoring, missing P and Monte Carlo floors."""
import importlib
import numpy as np
import pandas as pd
import pytest
from kudirect import test_intervention as intervention_test
from kudirect.extra import persistence_contrast
from kudirect.core import _bh_all, _stagewise
from kudirect.profile import profile_test, size_test
from test_layerorder import _design, _run

core = importlib.import_module('kudirect.core')


def design():
    m = pd.DataFrame([(g, t) for g in ('r', 'a') for t in range(5) for _ in range(3)],
                     columns=['group', 'day'])
    m.index = [f's{i}' for i in range(len(m))]
    x = pd.DataFrame(np.random.default_rng(72).normal(size=(10, len(m))), columns=m.index)
    return x, m


@pytest.mark.parametrize('joint', [False, True])
def test_response_uses_own_family_level(monkeypatch, joint):
    x, m = design()
    seen = []
    def stage(p, alpha, confirm, screen_p=None):
        i = len(seen)
        seen.append(i)
        level = .04 if joint or i == 0 else (.0005 if i == 1 else .001)
        return np.zeros(len(p)), np.ones(len(p), bool), np.ones(p.shape, bool), level
    monkeypatch.setattr(core, '_stagewise', stage)
    monkeypatch.setattr(core, '_persistence_tests',
                        lambda b, *a: (np.full(len(b), .02), np.full(len(b), .03)))
    monkeypatch.setattr(core, '_cell_p', lambda b, *a: np.full(b.shape, .9))
    r = intervention_test(x, m, 'group', 'r', 'a', timing=None, persistence_margin=1.,
               confirm='joint' if joint else 'stagewise')
    assert r.difference_persistence_call.eq('difference transient').all()
    expected = 'response back to baseline' if joint else 'undetermined'
    assert r.response_persistence_call.eq(expected).all()
    assert r.control_response_persistence_call.eq(expected).all()
    if not joint:
        monkeypatch.setattr(core, '_persistence_tests',
                            lambda b, *a: (np.full(len(b), .5), np.full(len(b), .01)))
        seen.clear()
        r = intervention_test(x, m, 'group', 'r', 'a', timing=None, persistence_margin=1.)
        assert r.difference_persistence_call.eq('difference persistent').all()
        assert r.response_persistence_call.eq('undetermined').all()
        assert r.control_response_persistence_call.eq('undetermined').all()


@pytest.mark.parametrize('start_a,start_b', [(0, 0), (0, 2), (2, 0)])
def test_left_censored_pair_never_same(start_a, start_b):
    r = _run(*_design(start_a=start_a, start_b=start_b), n_boot=300)
    assert not r.layer_order_call.eq('same sampling interval').any()
    assert r.same_sampling_interval_q.isna().all()
    if start_a != start_b:
        assert r.loc['p0', 'layer_order_call'] == ('B later' if start_a == 0 else 'B earlier')


def test_missing_p_counts_in_all_feature_bh():
    q = _bh_all(np.array([.03, np.nan]))
    assert q[0] == pytest.approx(.06)
    assert np.isnan(q[1])
    q, screened, _, level = _stagewise(np.ones((2, 3)), .05, screen_p=np.array([.03, np.nan]))
    assert q[0] == pytest.approx(.06)
    assert not screened.any() and level == 0


def test_pre_existing_missing_feature_counts_as_one(monkeypatch):
    x, m = design()
    x = x.iloc[:2]
    original = core.moderated_t
    def moderated(*a, **kw):
        t, p, df, s2, se = original(*a, **kw)
        p = np.array([.03, np.nan])
        return t, p, df, s2, se
    monkeypatch.setattr(core, 'moderated_t', moderated)
    r = intervention_test(x, m, 'group', 'r', 'a', timing=None, persistence_margin=None)
    assert not r.pre_existing_call.eq('pre-existing').any()


def test_profile_and_size_keep_missing_features(monkeypatch):
    profile = importlib.import_module('kudirect.profile')
    difference = np.array([[[1., 2., 3.], [np.nan]*3], [[2., 4., 6.], [np.nan]*3]])
    unit = np.ones_like(difference)*.1
    s2 = np.ones((2, 3))
    df = np.ones((2, 3))*20
    monkeypatch.setattr(profile, '_p_conditional', lambda *a: np.array([.03]))
    r = profile_test(difference, unit, s2, np.ones(3), df, inflate=False)
    assert r['q'][0] == pytest.approx(.06)
    monkeypatch.setattr(profile.stats.t, 'sf', lambda *a: np.array([.015]))
    r = size_test(difference, unit, s2, np.ones(3), df)
    assert r['q'][0] == pytest.approx(.06)


def test_mc_zero_exceedances_has_positive_p(monkeypatch):
    shape = importlib.import_module('kudirect.shape')
    res = pd.DataFrame({'divergence_call': ['divergence']*4, 'difference_persistence_ratio': [0., 0., 1., 1.]},
                       index=list('abcd'))
    mods = dict(zip('abcd', 'ABCD'))
    sides = dict(zip('ABCD', ['left', 'left', 'right', 'right']))
    monkeypatch.setattr(shape, '_relabellings', lambda *a: (np.array([[1, 0, 1, 0]]*3, bool), False))
    r = persistence_contrast(res, mods, sides, ('left', 'right'), key='index',
                         min_members=1, min_divergence=1, max_relabellings=3)
    assert r['p'] == .25


def test_persistence_contrast_counts_modules_by_min_divergence():
    import inspect
    res = pd.DataFrame({'divergence_call': ['divergence', 'divergence', 'divergence', 'not significant', 'divergence',
                                            'divergence'],
                        'difference_persistence_ratio': [0., 0., 1., 0., 1., 1.]}, index=list('abcdef'))
    mods = dict(zip('abcdef', 'AABBCC'))
    sides = {'A': 'left', 'B': 'left', 'C': 'right'}
    two = persistence_contrast(res, mods, sides, ('left', 'right'), key='index', min_members=2, min_divergence=2)
    one = persistence_contrast(res, mods, sides, ('left', 'right'), key='index', min_members=2, min_divergence=1)
    assert two['modules'] == ['A', 'C'] and one['modules'] == ['A', 'B', 'C']      # B has one feature with divergence
    assert list(one['table'].divergence) == [2, 1, 2] and one['definition'] == 'ratio'
    assert list(inspect.signature(persistence_contrast).parameters) == [
        'res', 'module_of', 'side_of', 'sides', 'threshold', 'min_members', 'min_divergence', 'modules', 'key',
        'max_relabellings', 'seed']


def test_descriptive_columns_are_documented_and_returned():
    x, m = design()
    r = intervention_test(x, m, 'group', 'r', 'a', timing=None)
    for name in ('difference_persistence_ratio', 'residual_sd', 'reliable'):
        assert name in r
        assert name in core._test_intervention.__doc__
    assert 'Descriptive outputs' in core._test_intervention.__doc__
