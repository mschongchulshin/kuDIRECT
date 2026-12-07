"""Independent-cell variance models and their covariance propagation."""
import numpy as np
import pandas as pd
import pytest

from kudirect import test_intervention as intervention
from kudirect import test_second_intervention as second_intervention
from kudirect import core, timevariance
from kudirect.ebayes import fit_prior, moderated_t


def fixture():
    meta = pd.DataFrame([(g, d) for g in ("C", "A") for d in range(1, 6) for _ in range(4)],
                        columns=["group", "day"])
    meta.index = [f"s{i}" for i in meta.index]
    rng = np.random.default_rng(71)
    x = rng.normal(size=(120, len(meta))) * np.where(meta.day >= 4, 2, 1)
    x[:30, (meta.group == "A") & (meta.day >= 3)] += 8
    return pd.DataFrame(x, columns=meta.index), meta


@pytest.mark.parametrize("mode", ["weighted", "per_time_point"])
@pytest.mark.parametrize("baseline", ["own", "pooled"])
def test_covariance_and_draws(mode, baseline):
    x, meta = fixture()
    r = intervention(x, meta, "group", "C", "A", pool_variance=mode,
                     baseline_variance=baseline, n_boot=20, warn_first_time_point=False)
    assert r.attrs["pool_variance"] == mode
    assert r.divergence_call.iloc[:30].eq("divergence").all()
    assert np.isfinite(r.divergence_change_point.iloc[:30]).all()
    assert r.onset_time_call.iloc[:30].ne("not tested").all()


def test_per_time_point_contrast_matches_separate_moderation():
    x, meta = fixture()
    cells = (meta.group + "@" + meta.day.astype(str)).to_numpy()
    _, scale, cov, dfs, _ = timevariance.fit(x.to_numpy(), cells, meta.day.to_numpy(),
                                             list(range(1, 6)), "per_time_point")
    m, n, s2_all, df_all, col = core._cell_stats(x.to_numpy(), cells)
    limit = fit_prior(s2_all, df_all)[1]      # the prior df of the pooled variances limits that of a day
    for day in range(1, 6):
        use = meta.day.to_numpy() == day
        _, _, v, d, _ = core._cell_stats(x.to_numpy()[:, use], cells[use])
        a, b = col[f"A@{day}"], col[f"C@{day}"]
        effect = m[:, a] - m[:, b]
        _, p, dt, _, se = moderated_t(effect, np.sqrt(1/n[:, a] + 1/n[:, b]), v, d,
                                      *fit_prior(v, d, df_prior_max=limit))
        pp, ss, dd = timevariance.contrast(effect, cov, dfs, a, b)
        np.testing.assert_allclose(pp, p)
        np.testing.assert_allclose(ss, se)
        np.testing.assert_array_equal(dd, dt)
    assert np.isfinite(scale).all()


def test_weighted_variance_and_shared_baseline_covariance():
    x, meta = fixture()
    cells = (meta.group + "@" + meta.day.astype(str)).to_numpy()
    weights = np.array([1., 2., 3., .5, .25])
    var, scale, cov, dfs, _ = timevariance.fit(x.to_numpy(), cells, meta.day.to_numpy(),
                                              list(range(1, 6)), "weighted", weights)
    m, n, _, _, col = core._cell_stats(x.to_numpy(), cells)
    for k, day in enumerate(range(1, 6)):
        j = col[f"A@{day}"]
        np.testing.assert_allclose(cov[:, j, j], scale / weights[k] / n[:, j])
    js = [col[f"A@{d}"] for d in range(2, 6)]
    base = col["A@1"]
    v = core._batch.unit_cov(cov, js, base)
    np.testing.assert_allclose(v[:, 0, 1], cov[:, base, base])


@pytest.mark.parametrize("mode", ["weighted", "per_time_point"])
def test_api_uses_fitted_covariance_for_differences_and_bootstrap(mode, monkeypatch):
    x, meta = fixture()
    cells = (meta.group + "@" + meta.day.astype(str)).to_numpy()
    _, _, _, _, col = core._cell_stats(x.to_numpy(), cells)
    _, scale, cov, dfs, weights = timevariance.fit(x.to_numpy(), cells, meta.day.to_numpy(),
                                                  list(range(1, 6)), mode)
    draw = core._change_point_timing

    def capture(*args, **kwargs):
        u = kwargs["U"]
        group_var = args[7]
        for group in ("A", "C"):
            sel = meta.group.eq(group).to_numpy()
            _, sg, cg, _, _ = timevariance.fit(x.to_numpy()[:, sel], cells[sel],
                                               meta.day.to_numpy()[sel], list(range(1, 6)), mode, weights)
            js = [col[f"{group}@{d}"] for d in range(1, 6)]
            np.testing.assert_allclose(u[np.ix_(np.arange(len(x)), js, js)] * sg[:, None, None], cg)
            av, ad, ap = group_var[group]
            np.testing.assert_allclose(moderated_t(np.zeros(len(x)), np.ones(len(x)), av, ad, *ap)[3], sg)
        return draw(*args, **kwargs)

    monkeypatch.setattr(core, "_change_point_timing", capture)
    r = intervention(x, meta, "group", "C", "A", pool_variance=mode, n_boot=20, warn_first_time_point=False)
    gs = r.attrs["difference_stats"]
    if mode == "per_time_point":
        assert r.attrs["screen"] == "simes"
        expected = core._stagewise(gs["p"], .05, "stagewise")[0]
        np.testing.assert_array_equal(r.divergence_screen_q, expected)
    for k, day in enumerate(range(1, 6)):
        a, b = col[f"A@{day}"], col[f"C@{day}"]
        np.testing.assert_allclose(gs["se"][:, k]**2, cov[:, a, a] + cov[:, b, b])


@pytest.mark.parametrize("mode", ["weighted", "per_time_point"])
@pytest.mark.parametrize("column", ["batch_col", "subject_col"])
def test_covariates_refused(mode, column):
    x, meta = fixture()
    with pytest.raises(ValueError, match="pool_variance='all' only"):
        intervention(x, meta, "group", "C", "A", pool_variance=mode, **{column: "id"})


def test_default_exact_and_invalid_option():
    x, meta = fixture()
    a = intervention(x, meta, "group", "C", "A", n_boot=20, warn_first_time_point=False)
    b = intervention(x, meta, "group", "C", "A", n_boot=20, warn_first_time_point=False, pool_variance="all")
    pd.testing.assert_frame_equal(a, b, check_exact=True)
    with pytest.raises(ValueError, match="pool_variance must"):
        intervention(x, meta, "group", "C", "A", pool_variance="invalid")


@pytest.mark.parametrize("mode", ["weighted", "per_time_point"])
def test_missing_cells_and_numeric_groups(mode):
    x, meta = fixture()
    x.iloc[0, :4] = np.nan
    meta.group = meta.group.map({"C": 0, "A": 1})
    r = intervention(x, meta, "group", 0, 1, pool_variance=mode, n_boot=20, warn_first_time_point=False)
    assert len(r) == len(x)
    assert r.divergence_time_call.iloc[0] in ("not tested", "not significant")


@pytest.mark.parametrize("mode", ["all", "weighted", "per_time_point"])
def test_difference_test_independent_of_profile(mode):
    x, meta = fixture()
    m2 = pd.concat([meta.assign(geno="WT"), meta.assign(geno="KO")])
    m2.index = [f"s{i}" for i in range(len(m2))]
    xx = pd.DataFrame(np.concatenate([x.to_numpy(), x.to_numpy() + .1], axis=1), columns=m2.index)
    kw = dict(group_col="group", second_col="geno", control="C", intervention="A",
              second_control="WT", second_intervention="KO", pool_variance=mode, warn_first_time_point=False)
    a = second_intervention(xx, m2, profile=True, **kw)
    b = second_intervention(xx, m2, profile=False, **kw)
    for col in ("difference_changed_call", "changed_difference_time_call", "first_changed_difference_time",
                "changed_difference_change_point", "changed_difference_change_point_lo",
                "changed_difference_change_point_hi"):
        pd.testing.assert_series_equal(a[col], b[col], check_exact=True)
