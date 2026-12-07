"""Independent refinement removes coarse order floors and preserves timing intervals."""
import numpy as np
import pandas as pd
import pytest
import kudirect
from kudirect import core, layerorder
from kudirect.core import feature_keys, feature_rngs
from kudirect.order_bootstrap import refine_order, contradictions
from test_layerorder import _design
from test_time_tests import _design as core_design


def test_sparse_direction_budget_is_separate_from_same_interval_budget():
    p = np.tile([.5, .5, 1 / 201], (1200, 1))
    p[0] = [1 / 201, 1., 1.]
    draws = np.zeros(len(p), int)
    def draw(j, rng, count):
        draws[j] += count
        return np.array([0, count, count]) if j == 0 else np.array([count, count, 0])
    refined = refine_order(p, draw, feature_keys(range(len(p))), 0, .05, 200)
    assert 2 * refined[0, 0] * len(p) < .05 / 10
    assert draws[0] > draws[1] >= 40000
    assert (refined > 0).all()


def test_independent_streams_and_row_permutation():
    ids = np.array(['a', 'b', 'c'])
    p = np.array([[.001, 1., 1.], [1., 1., .001], [.8, .8, .8]])
    def run(rows):
        def draw(j, rng, count):
            return (rng.random((count, 3)) < .005).sum(axis=0)
        return refine_order(p[rows], draw, feature_keys(ids[rows]), 4, .05, 200)
    np.testing.assert_array_equal(run(np.array([1, 0, 2]))[[1, 0, 2]], run(np.arange(3)))
    np.testing.assert_array_equal(run(np.array([0, 1])), run(np.arange(3))[:2])
    assert not np.array_equal(feature_rngs(4, feature_keys(['a']))[0].random(10),
                              feature_rngs(4, feature_keys(['a']), tag=1)[0].random(10))


def test_layer_refines_probabilities_but_keeps_intervals():
    args = _design()
    a = layerorder._test_order_between_layers(*args, 'group', 'ref', 'alt', n_boot=200, order_refine=False)
    b = layerorder._test_order_between_layers(*args, 'group', 'ref', 'alt', n_boot=200)
    assert b.loc['p0', 'layer_order_p'] < 2 / 201
    for col in ['change_point_a', 'change_point_b', 'change_point_a_lo', 'change_point_b_hi', 'residual_correlation']:
        pd.testing.assert_series_equal(a[col], b[col], check_exact=True)
    c = layerorder._test_order_between_layers(*args[:3], args[3].iloc[::-1], 'group', 'ref', 'alt', n_boot=200)
    pd.testing.assert_frame_equal(b, c.loc[b.index], check_exact=True)


def test_core_refines_probabilities_but_keeps_intervals():
    x, meta = core_design([0, 0, 0, 2, 4, 4, 4], G=60, seed=11)
    kw = dict(warn_first_time_point=False, n_boot=50, seed=3)
    a = core._test_intervention(x, meta, 'group', 'Low', 'High', order_refine=False, **kw)
    b = core._test_intervention(x, meta, 'group', 'Low', 'High', **kw)
    assert (b.same_sampling_interval_p < 1 / 51).any()
    for col in ['divergence_change_point', 'onset_change_point', 'divergence_change_point_lo', 'onset_change_point_hi']:
        pd.testing.assert_series_equal(a[col], b[col], check_exact=True)


def test_core_chunk_size_preserves_every_order_draw(monkeypatch):
    x, meta = core_design([0, 0, 0, 2, 4, 4, 4], G=30, seed=11)
    original = core._change_point_timing
    def run(chunk):
        def timing(*args, **kwargs):
            return original(*args, **kwargs, chunk=chunk)
        monkeypatch.setattr(core, '_change_point_timing', timing)
        return core._test_intervention(x, meta, 'group', 'Low', 'High', warn_first_time_point=False, n_boot=50, seed=3)
    pd.testing.assert_frame_equal(run(1), run(17), check_exact=True)


def test_missing_or_infinite_draws_contradict_both_orders_and_same():
    np.testing.assert_array_equal(contradictions(np.array([1., np.inf]), np.array([4., np.inf]),
                                               np.array([2., np.inf]), np.array([5., np.inf])), [2, 2, 2])


def test_public_functions_forward_refinement_option():
    a, b, meta, pairs = _design()
    public = kudirect.test_order_between_layers(a, b, meta, pairs, 'group', 'ref', 'alt', order_refine=False)
    private = layerorder._test_order_between_layers(a, b, meta, pairs, 'group', 'ref', 'alt', order_refine=False)
    pd.testing.assert_frame_equal(public, private, check_exact=True)
    x, meta = core_design([0, 0, 0, 2, 4, 4, 4], G=30, seed=11)
    public = kudirect.test_intervention(x, meta, 'group', 'Low', 'High', order_refine=False, warn_first_time_point=False)
    private = core._test_intervention(x, meta, 'group', 'Low', 'High', order_refine=False, warn_first_time_point=False)
    pd.testing.assert_frame_equal(public, private, check_exact=True)


@pytest.mark.parametrize('value', [None, 1, 'yes'])
def test_refinement_requires_boolean(value):
    with pytest.raises(ValueError, match='order_refine'):
        layerorder._test_order_between_layers(*_design(), 'group', 'ref', 'alt', order_refine=value)
    x, meta = core_design([0, 0, 2, 4, 4, 4, 4], G=20)
    with pytest.raises(ValueError, match='order_refine'):
        core._test_intervention(x, meta, 'group', 'Low', 'High', order_refine=value)
