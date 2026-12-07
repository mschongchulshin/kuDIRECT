"""Variance consistency across order refinement, layer fits and sample lag draws."""
import numpy as np
import pandas as pd
import pytest

import kudirect as kd
from kudirect import core, layerorder, order_bootstrap, timevariance
from kudirect._lag_samples import sample_times
from test_time_variance import fixture
from test_subject_order_variance import fit as subject_fit
from test_design_and_input_validation import sim_subjects


def test_refined_core_counts_use_the_supplied_covariance():
    days = np.arange(2., 6.)
    fi, fc = np.array([0., 0., 1., 4., 4.]), np.zeros(5)
    scale = np.array([.1, 3., .2, 2., .3, .1, 2., .2, 1., .3])
    factor = np.eye(10)
    se_b, se_i = np.ones(5), np.ones(4)
    grid = np.r_[days, np.inf]
    model = (fi, fc, scale[:5], scale[5:], factor, scale, se_b, se_i, 2.576, 2.576, grid)
    rng = np.random.default_rng(98)
    yi = fi + scale[:5] * rng.standard_normal((300, 5))
    yc = fc + scale[5:] * rng.standard_normal((300, 5))
    il, ih = layerorder._draw_times((yi[:, 1:] - yi[:, :1]) / se_i, 2.576, days)
    bl, bh = layerorder._draw_times(((yi - yc) / se_b)[:, 1:], 2.576, days)
    expected = order_bootstrap.contradictions(il, ih, bl, bh)
    actual = order_bootstrap.core_counts(model, np.random.default_rng(98), 300)
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("mode", ["weighted", "per_time_point"])
def test_core_refinement_keeps_day_covariance(mode, monkeypatch):
    x, meta = fixture()
    original = order_bootstrap.core_counts
    models = []

    def counts(model, rng, n):
        models.append(model)
        return original(model, rng, n)

    def refine(p, draw, keys, seed, fdr, n_boot):
        for j in range(len(p)):
            draw(j, np.random.default_rng(j), 17)
        return p

    monkeypatch.setattr(order_bootstrap, "core_counts", counts)
    monkeypatch.setattr(order_bootstrap, "refine_order", refine)
    r = kd.test_intervention(x, meta, "group", "C", "A", pool_variance=mode,
                             n_boot=20, warn_first_time_point=False)
    labels = (meta.group + "@" + meta.day.astype(str)).to_numpy()
    days = sorted(meta.day.unique())
    _, _, _, _, weights = timevariance.fit(x.to_numpy(), labels, meta.day.to_numpy(), days, mode)
    expected = {}
    for group in ("A", "C"):
        take = meta.group.eq(group).to_numpy()
        expected[group] = timevariance.fit(x.to_numpy()[:, take], labels[take],
                                        meta.day.to_numpy()[take], days, mode, weights)[2]
    selected = np.flatnonzero(np.isfinite(r.same_sampling_interval_p))
    assert len(models) == len(selected) > 0
    for row, model in zip(selected, models):
        fi, fc, sdi, sdc, factor, scale, se_b, se_i, *_ = model
        covariance = factor @ factor.T * scale[:, None] * scale[None, :]
        np.testing.assert_allclose(covariance[:len(days), :len(days)], expected["A"][row])
        np.testing.assert_allclose(covariance[len(days):, len(days):], expected["C"][row])
        np.testing.assert_array_equal(se_b, r.attrs["difference_stats"]["se"][row])


@pytest.mark.parametrize("second", [False, True])
def test_subject_refinement_reads_matched_covariance(second, monkeypatch):
    x, meta = sim_subjects(S=6, G=40, levels=("L1", "L2") if second else ("L1",), seed=62)
    if second:
        x.iloc[:20, ((meta.level == "L2") & (meta.group == "alt") & (meta.day >= 3)).to_numpy()] += 8
    pairs = pd.DataFrame({"a": x.index[:20], "b": x.index[:20]})
    fits = []
    initial = []
    original = layerorder._fit_layer
    crossing = layerorder._draw_times

    def capture(*args, **kwargs):
        f = original(*args, **kwargs)
        fits.append(f)
        return f

    def times(z, threshold, grid):
        initial.append(z.copy())
        return crossing(z, threshold, grid)

    def refine(p, draw, keys, seed, fdr, n_boot):
        # Replaying the first stream isolates the draw model from seed differences.
        for j, rng in enumerate(core.feature_rngs(seed, keys)):
            result = draw(j, rng, n_boot)
            np.testing.assert_array_equal((1 + result) / (n_boot + 1), p[j])
        return p

    monkeypatch.setattr(layerorder, "_fit_layer", capture)
    monkeypatch.setattr(layerorder, "_draw_times", times)
    monkeypatch.setattr(order_bootstrap, "refine_order", refine)
    kw = dict(second_col="level", second_control="L1", second_intervention="L2") if second else {}
    kd.test_order_between_layers(x, x, meta, pairs, "group", "ref", "alt",
                                subject_col="subject", n_boot=30, **kw)
    assert len(initial) >= 4
    for f in fits:
        sd = np.sqrt(f["post"])
        covariance = f["U"] * sd[:, :, None] * sd[:, None, :]
        for t, js in enumerate(f["idx"].T):
            variance = np.einsum("a,pab,b->p", f["weights"], covariance[:, js][:, :, js], f["weights"])
            np.testing.assert_allclose(variance, f["se"][:, t] ** 2)


@pytest.mark.parametrize("mode", ["weighted", "per_time_point"])
def test_sample_resampling_uses_original_day_se(mode, monkeypatch):
    x, meta = fixture()
    r = kd.test_intervention(x, meta, "group", "C", "A", pool_variance=mode,
                             n_boot=20, warn_first_time_point=False)
    seen = []
    original = core.half_peak_time

    def capture(z, days):
        seen.append(z.copy())
        return original(z, days)

    monkeypatch.setattr(core, "half_peak_time", capture)
    sample_times(r, "half_peak_time", 2, 31)
    selected = np.isfinite(r.half_peak_time)
    values = x.to_numpy()[selected]
    rng = np.random.default_rng(31)
    means = []
    raw = []
    for group in ("C", "A"):
        mm, rr = [], []
        for day in r.attrs["time_points"]:
            take = np.flatnonzero((meta.group == group) & (meta.day == day))
            counts = rng.multinomial(len(take), np.full(len(take), 1 / len(take)))
            f = np.sqrt(len(take) / (len(take) - 1))       # deviation scaled to the variance of a cell mean
            rr.append(values[:, take].mean(1))
            mm.append(rr[-1] + f * (values[:, take] @ counts / len(take) - rr[-1]))
        means.append(np.column_stack(mm)); raw.append(np.column_stack(rr))
    difference = r.attrs["difference_stats"]
    expected = (difference["estimate"][selected] + means[1] - means[0] - raw[1] + raw[0]) / difference["se"][selected]
    np.testing.assert_allclose(seen[0], expected, atol=1e-13)
    assert len(seen) == 2


@pytest.mark.parametrize("mode", ["all", "weighted", "per_time_point"])
@pytest.mark.parametrize("second", [False, True])
def test_layer_fit_matches_public_contrast_variance(mode, second):
    x, meta = fixture()
    if second:
        meta = pd.concat([meta.assign(level="L1"), meta.assign(level="L2")], ignore_index=True)
        meta.index = [f"s{i}" for i in range(len(meta))]
        x = pd.DataFrame(np.tile(x.to_numpy(), (1, 2)), columns=meta.index)
    days = sorted(meta.day.unique())
    groups = meta.group.eq("A").to_numpy(int)
    if second:
        groups += 2 * meta.level.eq("L2").to_numpy(int)
    cells = groups * len(days) + pd.Index(days).get_indexer(meta.day)
    columns = np.arange((4 if second else 2) * len(days)).reshape(-1, 2, len(days))
    f = layerorder._fit_layer(x, cells, groups, columns, days, second, pool_variance=mode)
    if second:
        from kudirect.second_order import _interaction
        _, _, info = _interaction(x, meta.assign(__t=meta.day), days, "group", "level", ("C", "A"),
                                     ("L1", "L2"), pool_variance=mode, details=True)
        expected = info["se"]
    else:
        r = kd.test_intervention(x, meta, "group", "C", "A", pool_variance=mode,
                                 n_boot=20, warn_first_time_point=False)
        expected = r.attrs["difference_stats"]["se"]
    np.testing.assert_allclose(f["se"], expected, rtol=1e-12)
    out = kd.test_order_between_layers(x, x, meta, pd.DataFrame({"a": x.index[:2], "b": x.index[:2]}),
                                      "group", "C", "A", pool_variance=mode, n_boot=20,
                                      **(dict(second_col="level", second_control="L1", second_intervention="L2")
                                         if second else {}))
    assert out.attrs["pool_variance"] == mode


@pytest.mark.parametrize("mode", ["weighted", "per_time_point"])
def test_join_layers_keeps_sample_context_and_variance(mode):
    x, meta = fixture()
    joined, md = kd.join_layers({"rna": (x, meta.assign(id=meta.index)),
                                 "protein": (x.rename(index=lambda i: f"p{i}"), meta.assign(id=meta.index))}, id_col="id")
    r = kd.test_intervention(joined, md, "group", "C", "A", pool_variance=mode, n_boot=20, warn_first_time_point=False)
    out = kd.test_lag_between_layers(r, "rna", min_features=2, n_boot=10)
    assert out.attrs["pool_variance"] == mode
    assert out.attrs["resampling"] == "samples"


@pytest.mark.parametrize("column", ["batch_col", "subject_col"])
def test_unset_variance_uses_all_for_covariates(column):
    x, meta = fixture()
    meta["id"] = np.tile(np.arange(4), len(meta) // 4)
    kw = {column: "id"}
    r = kd.test_intervention(x, meta, "group", "C", "A", n_boot=20, warn_first_time_point=False, **kw)
    assert r.attrs["pool_variance"] == "all"
    pairs = pd.DataFrame({"a": x.index[:2], "b": x.index[:2]})
    r = kd.test_order_between_layers(x, x, meta, pairs, "group", "C", "A", n_boot=20, **kw)
    assert r.attrs["pool_variance"] == "all"
    with pytest.raises(ValueError, match="pool_variance='all' only"):
        kd.test_order_between_layers(x, x, meta, pairs, "group", "C", "A", pool_variance="weighted", **kw)


@pytest.mark.parametrize("column", [None, "batch_col", "subject_col"])
def test_second_intervention_resolves_and_records_default(column):
    x, meta = fixture()
    meta = pd.concat([meta.assign(level="L1"), meta.assign(level="L2")], ignore_index=True)
    meta.index = [f"s{i}" for i in range(len(meta))]
    meta["id"] = np.tile(np.arange(4), len(meta) // 4)
    x = pd.DataFrame(np.tile(x.to_numpy(), (1, 2)), columns=meta.index)
    kw = dict(profile=False, warn_first_time_point=False, n_boot=20)
    if column:
        kw[column] = "id"
    args = (x, meta, "group", "level", "C", "A", "L1", "L2")
    r = kd.test_second_intervention(*args, **kw)
    assert r.attrs["pool_variance"] == "all"
    explicit = kd.test_second_intervention(*args, pool_variance="all", **kw)
    pd.testing.assert_frame_equal(r, explicit, check_exact=True)
    if column:
        with pytest.raises(ValueError, match="pool_variance='all' only"):
            kd.test_second_intervention(*args, pool_variance="per_time_point", **kw)


@pytest.mark.parametrize("mode", ["weighted", "per_time_point"])
@pytest.mark.parametrize("missing_day", [1, 3])
def test_layer_screen_and_se_match_with_an_absent_cell(mode, missing_day):
    x, meta = fixture()
    x.loc[0, (meta.group.eq("A") & meta.day.eq(missing_day)).to_numpy()] = np.nan
    days = sorted(meta.day.unique())
    groups = meta.group.eq("A").to_numpy(int)
    cells = groups * len(days) + pd.Index(days).get_indexer(meta.day)
    columns = np.arange(2 * len(days)).reshape(1, 2, len(days))
    f = layerorder._fit_layer(x, cells, groups, columns, days, False, pool_variance=mode)
    r = kd.test_intervention(x, meta, "group", "C", "A", pool_variance=mode, n_boot=20, warn_first_time_point=False)
    np.testing.assert_allclose(f["se"], r.attrs["difference_stats"]["se"], rtol=1e-12)
    np.testing.assert_allclose(f["q"], r.divergence_screen_q, rtol=1e-12)
