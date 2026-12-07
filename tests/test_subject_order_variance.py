"""Subject order draws use the variance model of the fitted contrast."""
import numpy as np
import pandas as pd
import pytest

from kudirect import layerorder as lo, test_order_between_layers as order_layers
from kudirect import batch
from test_design_and_input_validation import sim_subjects


def fit(X, meta, second=False, mode="matched", model="robust"):
    times = sorted(meta.day.unique())
    groups = (meta.group == "alt").to_numpy(int)
    if second:
        groups += 2 * (meta.level == "L2").to_numpy(int)
    cells = groups * len(times) + pd.Index(times).get_indexer(meta.day)
    columns = np.arange((4 if second else 2) * len(times)).reshape(-1, 2, len(times))
    return lo._fit_layer(X, cells, groups, columns, times, second,
                         subject=meta.subject.to_numpy(), _subject_model=model, subject_draw_variance=mode)


def covariance(f):
    sd = np.sqrt(f["post"])
    return f["U"] * sd[:, :, None] * sd[:, None, :]


def contrast_covariance(f):
    C = np.zeros((f["idx"].shape[1], f["M"].shape[1]))
    for t in range(len(C)):
        C[t, f["idx"][:, t]] = f["weights"]
    return C @ covariance(f) @ C.T


@pytest.mark.parametrize("second", [False, True])
@pytest.mark.parametrize("model", ["robust", "strata"])
@pytest.mark.parametrize("crossed", [False, True])
def test_draw_variance_matches_fitted_se_and_retains_correlations(second, model, crossed):
    X, meta = sim_subjects(levels=("L1", "L2") if second else ("L1",))
    if crossed:
        meta.subject = meta.subject.str.replace("ref", "", regex=False).str.replace("alt", "", regex=False)
    pooled = fit(X, meta, second, "pooled", model)
    matched = fit(X, meta, second, "matched", model)
    V = contrast_covariance(matched)
    np.testing.assert_allclose(np.diagonal(V, axis1=1, axis2=2), matched["se"] ** 2, rtol=1e-12)
    for f in (pooled, matched):
        L = batch.draw_factor(f["U"])
        np.testing.assert_allclose(L @ L.transpose(0, 2, 1), f["U"], rtol=1e-10, atol=1e-12)
    def correlation(V):
        sd = np.sqrt(np.diagonal(V, axis1=1, axis2=2))
        return V / sd[:, :, None] / sd[:, None, :]
    np.testing.assert_allclose(correlation(covariance(pooled)), correlation(covariance(matched)), atol=1e-12)
    for key in ("M", "se", "q", "pre_q", "change_point", "fit", "threshold"):
        np.testing.assert_array_equal(pooled[key], matched[key])


def test_covariance_adapter_reads_the_supplied_variance_model():
    X, meta = sim_subjects()
    f = fit(X, meta, mode="pooled")
    target = f["se"] * np.linspace(.5, 2, f["se"].shape[1])
    f["U"] = lo._draw_covariance(f["U"], f["post"], f["idx"], f["weights"], target)
    np.testing.assert_allclose(np.diagonal(contrast_covariance(f), axis1=1, axis2=2), target ** 2, rtol=1e-12)


def test_missing_samples_keep_finite_draw_variances():
    X, meta = sim_subjects()
    X.iloc[0, 0] = np.nan
    f = fit(X, meta)
    np.testing.assert_allclose(np.diagonal(contrast_covariance(f), axis1=1, axis2=2), f["se"] ** 2, rtol=1e-12)


def test_public_option_is_forwarded_and_plain_layers_are_identical():
    X, meta = sim_subjects(G=40)
    pairs = pd.DataFrame({"a": X.index[:20], "b": X.index[:20]})
    args = (X, X, meta, pairs, "group", "ref", "alt")
    for subject_col in (None, "subject"):
        matched = order_layers(*args, n_boot=50, subject_col=subject_col)
        pooled = order_layers(*args, n_boot=50, subject_col=subject_col, subject_draw_variance="pooled")
        if subject_col is None:
            pd.testing.assert_frame_equal(matched, pooled, check_exact=True)
        else:
            internal = lo._test_order_between_layers(*args, n_boot=50, subject_col=subject_col, subject_draw_variance="pooled")
            pd.testing.assert_frame_equal(pooled, internal, check_exact=True)
    with pytest.raises(ValueError, match="subject_draw_variance"):
        order_layers(*args, subject_draw_variance="bad")


def test_time_varying_subjects_retain_delayed_order_power():
    X, meta = sim_subjects(seed=31617, days=range(1, 8))
    treated = (meta.group == "alt").to_numpy()
    X.iloc[:20, treated & (meta.day >= 3).to_numpy()] += 4
    B = X.copy()
    B.iloc[:20, treated & meta.day.isin([3, 4]).to_numpy()] -= 6
    pairs = pd.DataFrame({"a": X.index, "b": B.index})
    args = (X, B, meta, pairs, "group", "ref", "alt")
    pooled = order_layers(*args, subject_col="subject", n_boot=2000, subject_draw_variance="pooled")
    matched = order_layers(*args, subject_col="subject", n_boot=2000)
    assert (matched.layer_order_call.iloc[:20] == "B later").sum() >= 15
    assert (pooled.layer_order_call.iloc[:20] == "B later").sum() == 0
    assert not matched.layer_order_call.iloc[20:].isin(["B later", "B earlier", "same sampling interval"]).any()
