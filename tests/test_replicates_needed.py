"""Replicate projections on a small fit and on the paper's archived contrasts."""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import optimize, stats

import kudirect
from kudirect import batch, core
from kudirect._replicates import _DifferenceProjection, design_counts


archive_path = os.environ.get("KUDIRECT_REPLICATES_ARCHIVE")
ARCHIVE = Path(archive_path) if archive_path else None
requires_archive = pytest.mark.skipif(ARCHIVE is None, reason="KUDIRECT_REPLICATES_ARCHIVE is unset")


def test_first_intervention_replicate_columns_and_unreachable():
    meta = pd.DataFrame([(g, t) for g in ("C", "A") for t in (1, 2, 3) for _ in range(3)],
                        columns=["group", "day"])
    meta.index = [f"s{i}" for i in range(len(meta))]
    effects = np.array([[0, 0, 0], [-0.4, -0.4, -0.4], [0.4, 0.4, 0.4],
                        [0.8, 0.8, 1.2], [0, 0, 8]])
    x = np.tile([-0.75, 0, 0.75], (len(effects), 6)).astype(float)
    x[:, 9:] += np.repeat(effects, 3, axis=1)
    matrix = pd.DataFrame(x, columns=meta.index)
    kw = dict(n_boot=8, warn_first_time_point=False, timing_margin=0.5, persistence_margin=0.5, persistence_tail="last")
    before = kudirect.test_intervention(matrix, meta, "group", "C", "A", **kw)
    after = kudirect.test_intervention(matrix, meta, "group", "C", "A", n_needed="up", **kw)
    pd.testing.assert_frame_equal(before, after[before.columns], check_exact=True)
    for i in (0, 1):
        assert np.isnan(after.loc[i, "difference_time_n_needed@2"])
        assert after.loc[i, "difference_time_n_needed_reason@2"] == "zero effect or opposite direction"
    assert after.loc[3, "divergence_time_n_needed_reason@2"] == "observed difference at or beyond the equivalence margin"
    assert after.loc[4, "difference_time_n_needed_reason@3"] == ""
    assert np.isnan(after.loc[4, "difference_time_n_needed@3"])
    needed = after.loc[2, "difference_time_n_needed@2"]
    assert needed == int(needed) and needed > 3
    assert np.isfinite(after.loc[2, "difference_time_n_needed_normal@2"])
    assert np.isfinite(after.loc[2, "difference_persistence_n_needed"])
    difference = before.attrs["difference_stats"]
    alpha = before.attrs["confirm_level"]["difference"]
    k = difference["t"].shape[1]
    df = difference["df"][:, 0]

    def screen_p(t):
        f = np.mean(t ** 2, axis=1)
        return np.where(np.isfinite(df), stats.f.sf(f, k, df), stats.chi2.sf(f * k, k))

    cutoff = screen_p(difference["t"])[before["divergence_screen_q"] < before.attrs["fdr"]].max()
    for n, expected in ((needed - 1, False), (needed, True)):
        t = abs(difference["t"]) * np.sqrt(n / 3)
        p = 2 * core._t_sf(t, difference["df"])
        passed = bool(screen_p(t)[2] <= cutoff and core._holm(p, alpha)[2, 1])
        assert passed is expected


def test_lag_crossing_and_resolution(monkeypatch):
    from kudirect import _lag_samples

    fit = pd.DataFrame({"half_peak_time": [1., 3.], "divergence_screen_q": [0., 0.], "layer": ["rna", "protein"]},
                       index=["rna:x", "protein:x"])
    fit.attrs.update(fdr=0.05, time_points=[1, 2, 3], difference_stats={"time_points": [1, 2, 3]})
    groups = np.repeat(["C", "A"], 6)
    times = np.tile(np.repeat([1, 2, 3], 2), 2)
    fit.attrs["lag_sample_data"] = _lag_samples.SampleData(
        np.zeros((2, len(groups))), fit.index, groups, times, None, "C", "A")
    monkeypatch.setattr(_lag_samples, "sample_times", lambda *args: object())
    draws = np.r_[np.zeros(4), np.full(96, 2.)]
    monkeypatch.setattr(_lag_samples, "lag_draws", lambda *args: draws)

    kwargs = dict(min_features=1, matched=False, times=[1, 2, 3], alpha=0.04)
    before = kudirect.test_lag_between_layers(fit, "rna", **kwargs)
    projected = kudirect.test_lag_between_layers(fit, "rna", n_needed=True, **kwargs)
    pd.testing.assert_frame_equal(before, projected[before.columns], check_exact=True)
    assert projected.loc[0, "lag_call"] == "not significant"
    assert projected.loc[0, "lag_n_needed"] == 9
    opposite = kudirect.test_lag_between_layers(fit, "rna", n_needed="down", **kwargs)
    assert np.isnan(opposite.loc[0, "lag_n_needed"])
    assert "opposite direction" in opposite.loc[0, "lag_n_needed_reason"]
    kwargs["alpha"] = 0.005
    resolution = kudirect.test_lag_between_layers(fit, "rna", n_needed=True, **kwargs)
    assert np.isnan(resolution.loc[0, "lag_n_needed"])
    assert "resampling resolution" in resolution.loc[0, "lag_n_needed_reason"]


def claim_projection(name):
    """Reconstruct projection inputs from the archived estimates, P values and design."""
    source = ARCHIVE / "claims/runs" / name
    out = pd.read_csv(source.with_suffix(".tsv"), sep="\t", index_col=0)
    out.index = out.index.astype(str)
    record = json.loads(source.with_suffix(".attrs.json").read_text(encoding="utf-8"))
    out.attrs.update(record["attrs"])
    times = out.attrs["time_points"]
    meta = pd.DataFrame(record["meta"])
    counts = design_counts(meta.group.to_numpy(), meta.time.to_numpy(), times, "control", "intervention")

    def columns(name):
        return out[[f"{name}@{time:g}" for time in times]].to_numpy()

    e, se, p = map(columns, ("difference_estimate", "difference_se", "difference_p"))
    out.attrs["confirmed_time_points"] = columns("difference_confirmed")
    out.attrs["screened"] = out["screened"].to_numpy()
    t = np.abs(e / se)
    good = np.argwhere((t > 1) & (t < 3) & np.isfinite(p))
    i, j = good[0]
    df0 = optimize.brentq(lambda df: 2 * stats.t.sf(t[i, j], df) - p[i, j], 1, 1e7)
    df = np.full_like(e, df0)
    vu = None
    if "batch" in meta:
        cells = (meta.group + "@" + meta.time.astype(str)).to_numpy()
        _, _, _, _, col, u = batch.cell_fit(np.ones((1, len(meta))), cells, meta.batch.to_numpy())
        vu = batch.unit_cov(u, [col[f"intervention@{t}"] for t in times], [col[f"control@{t}"] for t in times])
        vu = np.broadcast_to(vu, (len(out), len(times), len(times)))
        unit_var = np.diagonal(vu, axis1=1, axis2=2)
        sd = np.nanmedian(se / np.sqrt(unit_var), axis=1)
        f, k = batch.quad_form(e, vu, sd ** 2)
    else:
        sd = np.nanmedian(se * np.sqrt(1 / (1 / counts).sum(axis=0)), axis=1)
        k = np.isfinite(t).sum(axis=1)
        f = np.nansum(t ** 2, axis=1) / np.maximum(k, 1)
    screen = stats.f.sf(f, k, df0)
    return _DifferenceProjection(out, e, se, df, p, screen, sd, vu, counts, "f")


CLAIMS = [
    ("Sh3md2", "GSE4514__MEHP_vs_cornoil", "1397620_at", (1, 2), 1, False, 20),
    ("Tnf", "GSE4514__MEHP_vs_cornoil", "1391384_at", (3,), 1, False, 21),
    ("gria2a", "GSE34716__DA_vs_PBS", "40441", (336,), -1, False, 22),
    ("Thbs1", "GSE4514__MEHP_vs_cornoil", "1374529_at", (2,), 1, True, 87),
    ("Dexi", "GSE10032__MAA_vs_saline", "18958", (4,), 1, False, 674),
]


@pytest.fixture(scope="module")
def archived_claims():
    return {}


def claim_value(projection, probe, times, sign, date):
    out = projection.out
    i = out.index.get_loc(probe)
    eligible = np.zeros_like(projection.e, dtype=bool)
    eligible[i] = np.isin(out.attrs["time_points"], times) & (sign * projection.e[i] > 0)
    n = projection.difference(eligible)
    if date:
        why = np.full_like(projection.e, "", dtype=object)
        k = out.attrs["time_points"].index(times[0])
        difference_n = np.full_like(projection.e, np.nan)
        difference_n[i, k] = n[i]
        projection.timing(eligible, why, difference_n)
        return out.iloc[i][f"divergence_time_n_needed@{times[0]:g}"], out.iloc[i][f"divergence_time_n_needed_normal@{times[0]:g}"]
    normal = projection.difference(eligible, normal=True, exact=n)
    return n[i], normal[i]


@pytest.mark.slow
@requires_archive
@pytest.mark.parametrize("gene,contrast,probe,times,sign,date,expected", CLAIMS, ids=[row[0] for row in CLAIMS])
def test_archived_claim_replicates_needed(gene, contrast, probe, times, sign, date, expected, archived_claims):
    if not (ARCHIVE / "claims/runs" / f"{contrast}.tsv").is_file():
        pytest.skip("archived claim fit unavailable")
    if contrast not in archived_claims:
        archived_claims[contrast] = claim_projection(contrast)
    projection = archived_claims[contrast]
    n, approximate = claim_value(projection, probe, times, sign, date)
    print(f"{gene}: {n:g}, normal {approximate:.8f}")
    assert n == expected
    assert np.isfinite(approximate)
    if gene == "Thbs1":
        assert approximate == pytest.approx(41.74677150, abs=1e-6)


@pytest.mark.slow
@requires_archive
def test_archived_influenza_lag_replicates_needed():
    lag_fit = ARCHIVE / "influenza/layers/joint_first_IFNAR_KO.pkl"
    if not lag_fit.is_file():
        pytest.skip("archived IFNAR-KO fit unavailable")
    fit = pd.read_pickle(lag_fit)
    after = kudirect.test_lag_between_layers(fit, "lung_rna", layer=fit.layer, times=np.arange(1, 8), n_needed=True)
    row = after.set_index("layer").loc["lung_protein"]
    print(f"IFNAR-KO lung protein: {row.lag_n_needed:g}, normal {row.lag_n_needed_normal:.8f}")
    assert row.lag_n_needed == 6
    assert row.lag_n_needed_normal == pytest.approx(7.175970, abs=1e-6)
    archived = pd.read_csv(ARCHIVE / "influenza/atlas/layer_lag_IFNAR_KO.tsv", sep="\t")
    # Use tolerances for the resampled intervals and P values, including for cells with a single observation.
    drawn = ["lag_lo", "lag_hi", "lag_p", "lag_equivalence_p", "lag_q"]
    rest = [c for c in archived.columns if c not in drawn]
    pd.testing.assert_frame_equal(archived[rest], after[rest], rtol=0, atol=1e-12)
    pd.testing.assert_frame_equal(archived[drawn], after[drawn], rtol=0.05, atol=0.01)

