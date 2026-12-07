"""the joint sample draws of the lag tests scale each cell-mean shift by sqrt(n/(n - 1)), so that its
variance over the draws is s^2/n (the variance of a cell mean) and not the (n - 1)/n times smaller bootstrap variance."""
import numpy as np
import pandas as pd
import pytest

from kudirect._lag_samples import SampleData, sample_times


def shifts(monkeypatch, x, groups, times, subjects=None, n_boot=4000, seed=5):
    """the shift of the intervention cell at the first time point in every draw (estimate 0, se 1)"""
    import kudirect.core as core
    nf = x.shape[0]
    res = pd.DataFrame({"half_peak_time": np.full(nf, 1.0)}, index=[f"f{i}" for i in range(nf)])
    res.attrs["lag_sample_data"] = SampleData(x, res.index, groups, times, subjects, "C", "A")
    res.attrs["difference_stats"] = dict(estimate=np.zeros((nf, 2)), se=np.ones((nf, 2)), time_points=[1, 2])
    seen = []

    def record(z, times):
        seen.append(z[:, 0].copy())
        return np.full(len(z), 1.0)
    monkeypatch.setattr(core, "half_peak_time", record)
    sample_times(res, "half_peak_time", n_boot, seed)
    return np.stack(seen)                      # draws x features


@pytest.mark.parametrize("n_c, missing", [(2, 0), (3, 0), (6, 0), (6, 1)])
def test_scaled_shift_has_the_variance_of_a_cell_mean(monkeypatch, n_c, missing):
    rng = np.random.default_rng(n_c + 10 * missing)
    size = n_c + missing                       # samples of the varying cell; `missing` of them NaN in every feature
    groups = np.array(["C"] * 4 + ["A"] * (size + 2))
    times = np.array([1, 1, 2, 2] + [1] * size + [2, 2])
    nf = 400
    x = np.zeros((nf, len(groups)))            # constant cells: no shift
    x[:, 4:4 + size] = rng.normal(0, 1.5, (nf, size))
    if missing:
        x[:, 4:4 + missing] = np.nan
    z = shifts(monkeypatch, x, groups, times)
    vals = x[:, 4:4 + size]
    target = np.nanvar(vals, axis=1, ddof=1) / n_c          # s^2 / n_c per feature
    ratio = z.var(axis=0) / target
    # the raw bootstrap gives (n_c - 1) / n_c; with a missing sample the number of non-missing draws varies, so the
    # scaled variance is close to s^2 / n_c but not exact
    assert abs(ratio.mean() - 1) < (0.03 if not missing else 0.06), ratio.mean()
    assert abs(z.mean()) < 0.05


def test_whole_subject_draws_scale_by_the_subjects_of_the_group(monkeypatch):
    rng = np.random.default_rng(3)
    m = 3
    meta = pd.DataFrame([(g, t, f"{g}{r}") for g in ("C", "A") for t in (1, 2) for r in range(m)], columns=["g", "t", "s"])
    nf = 400
    x = np.zeros((nf, len(meta)))
    cell = ((meta.g == "A") & (meta.t == 1)).to_numpy()
    x[:, cell] = rng.normal(0, 1, (nf, m))
    z = shifts(monkeypatch, x, meta.g.to_numpy(), meta.t.to_numpy(), meta.s.to_numpy())
    target = x[:, cell].var(axis=1, ddof=1) / m
    assert abs((z.var(axis=0) / target).mean() - 1) < 0.03


def test_single_sample_cells_are_not_shifted_without_a_residual_sd_column(monkeypatch):
    groups = np.array(["C", "C", "C", "C", "A", "A", "A"])
    times = np.array([1, 1, 2, 2, 1, 2, 2])
    x = np.random.default_rng(1).normal(0, 1, (5, 7))
    z = shifts(monkeypatch, x, groups, times, n_boot=50)
    # the intervention cell at time point 1 holds one sample; the control cell at time point 1 two samples
    x[:, [0, 1]] = 0.0
    z0 = shifts(monkeypatch, x, groups, times, n_boot=50)
    assert np.isfinite(z).all() and np.all(z0 == 0)


def test_single_sample_cells_get_the_residual_sd(monkeypatch):
    """a cell with one observed sample is shifted by a normal draw with the feature's residual SD"""
    import kudirect.core as core
    groups = np.array(["C", "C", "C", "C", "A", "A", "A"])
    times = np.array([1, 1, 2, 2, 1, 2, 2])
    nf = 300
    x = np.zeros((nf, 7))
    res = pd.DataFrame({"half_peak_time": np.full(nf, 1.0), "residual_sd": np.full(nf, 0.7)}, index=[f"f{i}" for i in range(nf)])
    res.attrs["lag_sample_data"] = SampleData(x, res.index, groups, times, None, "C", "A")
    res.attrs["difference_stats"] = dict(estimate=np.zeros((nf, 2)), se=np.ones((nf, 2)), time_points=[1, 2])
    seen = []

    def record(z, times):
        seen.append(z[:, 0].copy())
        return np.full(len(z), 1.0)
    monkeypatch.setattr(core, "half_peak_time", record)
    sample_times(res, "half_peak_time", 400, 5)
    z = np.stack(seen)
    assert abs(z.var() / 0.49 - 1) < 0.05


def test_batch_resampling_keeps_the_strata_and_gives_an_interval():
    """with batch_col retained the draws resample within group x time x batch; the lag has a finite interval"""
    import kudirect
    rng = np.random.default_rng(4)
    meta = pd.DataFrame([(g, t, r) for g in ("C", "A") for t in range(1, 6) for r in range(4)],
                        columns=["group", "day", "rep"])
    meta["batch"] = np.where(meta.rep < 2, "b1", "b2")
    meta.index = [f"s{i}" for i in range(len(meta))]
    rows = []
    for layer in ("r", "l"):
        x = rng.normal(0, 1, (40, len(meta)))
        a = (meta.group == "A").to_numpy()
        x[:15, a & (meta.day >= 3).to_numpy()] += 3
        x += rng.normal(0, 1, (40, 1)) * (meta.batch == "b2").to_numpy()[None, :]
        rows.append(pd.DataFrame(x, index=[f"{layer}:f{i}" for i in range(40)], columns=meta.index))
    X = pd.concat(rows)
    res = kudirect.test_intervention(X, meta, "group", "C", "A", warn_first_time_point=False, n_boot=20, order_refine=False,
                                     persistence_margin=None, batch_col="batch")
    assert res.attrs["lag_sample_data"].batches is not None
    L = kudirect.test_lag_between_layers(res, "r", n_boot=100, min_features=5)
    assert np.isfinite(L.lag_lo.iloc[0]) and np.isfinite(L.lag_hi.iloc[0]) and L.lag_lo.iloc[0] <= L.lag_hi.iloc[0]
