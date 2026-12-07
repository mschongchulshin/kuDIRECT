"""Sample and subject resampling for the two layer lag tests."""
import copy

import numpy as np
import pandas as pd
import pytest

import kudirect
from kudirect._lag_samples import SampleData, sample_times


def fitted(seed=8, subject=False):
    rng = np.random.default_rng(seed)
    meta = pd.DataFrame([(g, t, f'{g}{r}') for g in ('C', 'A')
                         for t in range(1, 8) for r in range(4)],
                        columns=['group', 'day', 'subject'])
    meta.index = [f's{i}' for i in range(len(meta))]
    x = rng.normal(0, .25, (40, len(meta)))
    x[:20] += ((meta.group == 'A') * np.clip((meta.day - 2) / 3, 0, 1)).to_numpy() * 2
    x[20:] += ((meta.group == 'A') * np.clip((meta.day - 4) / 3, 0, 1)).to_numpy() * 2
    x += rng.normal(0, .4, len(meta))[None, :]
    matrix = pd.DataFrame(x, columns=meta.index,
                          index=[f'{layer}:f{i}' for layer in ('rna', 'prot') for i in range(20)])
    return kudirect.test_intervention(matrix, meta, 'group', 'C', 'A', warn_first_time_point=False, n_boot=10,
                                     subject_col='subject' if subject else None)


@pytest.mark.parametrize('subject', [False, True])
def test_public_defaults_use_reproducible_sample_draws(subject):
    a, b = fitted(subject=subject), fitted(9, subject=subject)
    for fn, args in ((kudirect.test_lag_between_layers, (a,)), (kudirect.test_lag_change, (a, b))):
        first = fn(*args, 'rna', n_boot=30)
        second = fn(*args, 'rna', n_boot=30, resampling='samples')
        pd.testing.assert_frame_equal(first, second, check_exact=True)
        assert first.attrs['resampling'] == 'samples'
        by_features = fn(*args, 'rna', n_boot=30, resampling='features')
        assert by_features.attrs.get('resampling') is None


def test_sample_draws_preserve_identical_features_across_layers():
    res = fitted()
    data = res.attrs['lag_sample_data']
    data.values[20:] = data.values[:20]
    for key in ('estimate', 'se'):
        res.attrs['difference_stats'][key][20:] = res.attrs['difference_stats'][key][:20]
    times = sample_times(res, 'half_peak_time', 40, 12)
    np.testing.assert_array_equal(times[:, :20], times[:, 20:])


def test_whole_subject_weights_preserve_cross_time_relationship(monkeypatch):
    import kudirect.core as core
    meta = pd.DataFrame([(g, t, f'{g}{r}', r) for g in ('C','A')
                         for t in (1,2,3) for r in range(4)], columns=['g','t','s','r'])
    x = (meta.r.to_numpy() * meta.t.to_numpy())[None, :].astype(float)
    res = pd.DataFrame({'half_peak_time': [2.]}, index=['rna:x'])
    res.attrs['lag_sample_data'] = SampleData(x, res.index, meta.g.to_numpy(), meta.t.to_numpy(),
                                              meta.s.to_numpy(), 'C', 'A')
    res.attrs['difference_stats'] = dict(estimate=np.zeros((1,3)), se=np.ones((1,3)), time_points=[1,2,3])
    seen = []
    def record(z, times):
        seen.append(z.copy())
        return np.full(len(z), 2.)
    monkeypatch.setattr(core, 'half_peak_time', record)
    sample_times(res, 'half_peak_time', 30, 3)
    z = np.concatenate(seen)
    np.testing.assert_allclose(z[:, 1], 2*z[:, 0])
    np.testing.assert_allclose(z[:, 2], 3*z[:, 0])
    assert z[:, 0].std() > 0


def test_missing_context_and_invalid_options_are_explicit():
    res = fitted()
    del res.attrs['lag_sample_data']
    with pytest.raises(ValueError, match='in-memory'):
        kudirect.test_lag_between_layers(res, 'rna')
    with pytest.raises(ValueError, match='in-memory'):
        kudirect.test_lag_change(res, res, 'rna')
    for fn, args in ((kudirect.test_lag_between_layers, (res,)), (kudirect.test_lag_change, (res,res))):
        with pytest.raises(ValueError, match='resampling'):
            fn(*args, 'rna', resampling='unknown')


def test_context_is_a_snapshot_and_supports_reordered_results():
    res = fitted()
    before = sample_times(res, 'half_peak_time', 30, 1)
    reordered = res.iloc[::-1]
    after = sample_times(reordered, 'half_peak_time', 30, 1)
    np.testing.assert_array_equal(before, after[:, ::-1])


def test_change_uses_independent_draws_for_independent_analyses():
    res = fitted()
    out = kudirect.test_lag_change(res, copy.deepcopy(res), 'rna', n_boot=100, matched=False)
    assert out.iloc[0].lag_difference_hi > out.iloc[0].lag_difference_lo


def test_duplicating_the_feature_panel_does_not_narrow_sample_intervals():
    res = fitted()
    doubled = pd.concat([pd.DataFrame(res), pd.DataFrame(res)], ignore_index=True)
    doubled.index = list(res.index) + [name + '_copy' for name in res.index]
    doubled.attrs = copy.deepcopy(res.attrs)
    data = doubled.attrs['lag_sample_data']
    data.values = np.concatenate([data.values, data.values])
    data.index = doubled.index
    for key, value in list(doubled.attrs['difference_stats'].items()):
        if isinstance(value, np.ndarray) and value.shape[0] == len(res):
            doubled.attrs['difference_stats'][key] = np.concatenate([value, value])
    a = kudirect.test_lag_between_layers(res, 'rna', n_boot=60, matched=False).iloc[0]
    b = kudirect.test_lag_between_layers(doubled, 'rna', n_boot=60, matched=False).iloc[0]
    np.testing.assert_allclose(a[['lag','lag_lo','lag_hi','lag_p']].to_numpy(float),
                               b[['lag','lag_lo','lag_hi','lag_p']].to_numpy(float), atol=1e-12)


def test_omitting_sample_retention_changes_no_values_or_existing_attributes():
    from kudirect.core import _test_intervention as intervention_test
    import pickle
    res = fitted()
    data = res.attrs['lag_sample_data']
    matrix = pd.DataFrame(data.values, index=data.index)
    meta = pd.DataFrame({'group': data.groups, 'day': data.times})
    a = intervention_test(matrix, meta, 'group', 'C', 'A', warn_first_time_point=False, n_boot=10)
    b = intervention_test(matrix, meta, 'group', 'C', 'A', warn_first_time_point=False, n_boot=10, retain_samples=False)
    del a.attrs['lag_sample_data']
    pd.testing.assert_frame_equal(a, b, check_exact=True)
    assert pickle.dumps(a.attrs) == pickle.dumps(b.attrs)


def test_custom_interval_grid_does_not_drop_resampled_time_estimates():
    res = fitted()
    a = kudirect.test_lag_between_layers(res, 'rna', n_boot=40, matched=False, times=[0,2,4,6,8])
    assert np.isfinite(a[['lag_lo','lag_hi','lag_p']].to_numpy(float)).all()
    b = kudirect.test_lag_change(res, fitted(9), 'rna', n_boot=40, matched=False, times=[0,2,4,6,8])
    assert np.isfinite(b[['lag_difference_lo','lag_difference_hi','lag_changed_p']].to_numpy(float)).all()
