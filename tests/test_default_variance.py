"""The default residual variance model is "all"; "weighted" and "per_time_point" are explicit options."""
import numpy as np
import pandas as pd
import pytest

import kudirect as kd
from test_time_variance import fixture


def _second_args():
    x, meta = fixture()
    meta = pd.concat([meta.assign(level="L1"), meta.assign(level="L2")], ignore_index=True)
    meta.index = [f"s{i}" for i in range(len(meta))]
    rng = np.random.default_rng(5)
    x = pd.DataFrame(np.hstack([x.to_numpy(), rng.normal(size=x.shape) * np.where(meta.day[:x.shape[1]] >= 4, 2, 1)]),
                     columns=meta.index)
    x.iloc[:30, x.shape[1] // 2:] += 3 * ((meta.group[x.shape[1] // 2:] == "A") & (meta.day[x.shape[1] // 2:] >= 3)).to_numpy()
    return (x, meta, "group", "level", "C", "A", "L1", "L2")


def _same(a, b):
    pd.testing.assert_frame_equal(a, b, check_exact=True)


def _differs(a, b):
    num = [c for c in a.columns if pd.api.types.is_float_dtype(a[c]) and c in b.columns]
    assert any(not np.array_equal(a[c].to_numpy(), b[c].to_numpy(), equal_nan=True) for c in num)


def test_intervention_default_equals_all():
    x, meta = fixture()
    kw = dict(n_boot=20, warn_first_time_point=False)
    d = kd.test_intervention(x, meta, "group", "C", "A", **kw)
    a = kd.test_intervention(x, meta, "group", "C", "A", pool_variance="all", **kw)
    assert d.attrs["pool_variance"] == "all"
    _same(d, a)
    w = kd.test_intervention(x, meta, "group", "C", "A", pool_variance="weighted", **kw)
    assert w.attrs["pool_variance"] == "weighted"
    _differs(d, w)


def test_second_intervention_default_equals_all():
    args = _second_args()
    kw = dict(profile=False, warn_first_time_point=False, n_boot=20)
    d = kd.test_second_intervention(*args, **kw)
    a = kd.test_second_intervention(*args, pool_variance="all", **kw)
    assert d.attrs["pool_variance"] == "all"
    _same(d, a)
    w = kd.test_second_intervention(*args, pool_variance="weighted", **kw)
    assert w.attrs["pool_variance"] == "weighted"
    _differs(d, w)


def test_layer_order_default_equals_all():
    x, meta = fixture()
    pairs = pd.DataFrame({"a": x.index[:30], "b": x.index[:30]})
    kw = dict(n_boot=20)
    d = kd.test_order_between_layers(x, x, meta, pairs, "group", "C", "A", **kw)
    a = kd.test_order_between_layers(x, x, meta, pairs, "group", "C", "A", pool_variance="all", **kw)
    assert d.attrs["pool_variance"] == "all"
    _same(d, a)
    w = kd.test_order_between_layers(x, x, meta, pairs, "group", "C", "A", pool_variance="weighted", **kw)
    assert w.attrs["pool_variance"] == "weighted"
    _differs(d, w)


def test_resolve_default_and_options():
    from kudirect.timevariance import resolve
    assert resolve(None) == "all"
    assert resolve(None, batch_col="b") == "all"
    assert resolve("weighted") == "weighted"
    assert resolve("per_time_point") == "per_time_point"
    with pytest.raises(ValueError):
        resolve("weighted", batch_col="b")
