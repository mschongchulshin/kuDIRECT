# -*- coding: utf-8 -*-
"""The divergence test and the effect modification test on planted designs: the combination rules, the screens,
labels, missing values, variance pooling, the null floor, the first time point and the exploratory functions."""
import numpy as np
import pandas as pd
import pytest

from kudirect import test_intervention as intervention_test, test_second_intervention as second_intervention_test
from kudirect.core import _simes, _holm


def design(T=7, R=3, groups=("Low", "High"), second_levels=("WT", "KO")):
    recs, i = [], 0
    for d in range(1, T + 1):
        for q in groups:
            for g in second_levels:
                for r in range(R):
                    recs.append(dict(sample_id=f"s{i}", day=d, dose_str=q,
                                     genotype=g, replicate=f"R{r}"))
                    i += 1
    return pd.DataFrame(recs).set_index("sample_id")


def noise(meta, F=400, seed=0, label=False):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(F, len(meta))), columns=meta.index,
                     index=[f"f{i}" for i in range(F)])
    if label:
        X.insert(0, "geneSymbol", [f"Gene{i}" for i in range(F)])
    return X


# --------------------------------------------------------------- the combination primitives
def test_simes_is_uniform_under_the_null():
    """Simes on independent uniforms must itself be ~uniform, or the screen is miscalibrated."""
    rng = np.random.default_rng(1)
    P = rng.uniform(size=(20000, 7))
    s = _simes(P)
    assert 0.03 < (s < 0.05).mean() < 0.07, (s < 0.05).mean()
    assert 0.08 < (s < 0.10).mean() < 0.12, (s < 0.10).mean()


def test_simes_never_exceeds_the_bonferroni_of_the_minimum():
    rng = np.random.default_rng(2)
    P = rng.uniform(size=(500, 5))
    assert np.all(_simes(P) <= 5 * P.min(axis=1) + 1e-12)


def test_stepdown_controls_fwer_and_is_monotone():
    rng = np.random.default_rng(3)
    P = rng.uniform(size=(20000, 6))
    H = _holm(P, 0.05)
    # family-wise: the chance of ANY rejection in a row of nulls must be at most alpha
    assert H.any(axis=1).mean() <= 0.055, H.any(axis=1).mean()
    # a rejected column must have a p at least as small as every non-rejected one in its row
    for i in range(200):
        if H[i].any():
            assert P[i][H[i]].max() <= P[i][~H[i]].min() + 1e-12


def test_stepdown_stops_at_the_first_failure():
    """The step-down rule does not resume after a column fails."""
    P = np.array([[0.001, 0.9, 0.0001]])          # sorted: 0.0001, 0.001, 0.9
    H = _holm(P, 0.05)                            # 0.0001<=0.05/3, 0.001<=0.05/2, 0.9 fails
    assert H.tolist() == [[True, False, True]]
    P2 = np.array([[0.4, 0.0001, 0.001]])         # 0.0001 passes, 0.001<=0.025 passes, 0.4 fails
    assert _holm(P2, 0.05).tolist() == [[False, True, True]]


# --------------------------------------------------------------- the screen
def test_screen_is_not_anticonservative_on_pure_noise():
    """On pure noise the share of features with the call divergence stays below the level."""
    meta = design()
    wt = meta[meta.genotype == "WT"]
    rates = []
    for seed in range(12):
        r = intervention_test(noise(wt, F=600, seed=seed), wt, "dose_str", control="Low", intervention="High")
        rates.append(float((r.divergence_call == "divergence").mean()))
    assert max(rates) < 0.05, rates
    assert np.mean(rates) < 0.01, np.mean(rates)


def test_union_screen_is_available_and_is_looser():
    """screen="union" is available and never gives fewer divergence calls than screen="simes"."""
    meta = design()
    wt = meta[meta.genotype == "WT"]
    X = noise(wt, F=800, seed=11)
    u = intervention_test(X, wt, "dose_str", control="Low", intervention="High", screen="union")
    s = intervention_test(X, wt, "dose_str", control="Low", intervention="High", screen="simes")
    assert ((u.divergence_call == "divergence").sum() >= (s.divergence_call == "divergence").sum())
    assert s.attrs["screen_requested"] == "simes" and u.attrs["screen_requested"] == "union"


def test_planted_sustained_effect_is_called_divergence():
    meta = design()
    wt = meta[meta.genotype == "WT"].copy()
    X = noise(wt, F=300, seed=5)
    hit = X.index[:40]
    on = wt.index[(wt.day >= 3) & (wt.dose_str == "High")]
    X.loc[hit, on] += 4.0
    r = intervention_test(X, wt, "dose_str", control="Low", intervention="High")
    assert (r.loc[hit, "divergence_call"] == "divergence").mean() > 0.9
    assert (r.drop(index=hit).divergence_call == "divergence").mean() < 0.05


def test_planted_transient_effect_is_called_divergence():
    meta = design()
    wt = meta[meta.genotype == "WT"].copy()
    X = noise(wt, F=300, seed=6)
    hit = X.index[:40]
    on = wt.index[(wt.day.between(3, 4)) & (wt.dose_str == "High")]
    X.loc[hit, on] += 4.0
    r = intervention_test(X, wt, "dose_str", control="Low", intervention="High")
    assert (r.loc[hit, "divergence_call"] == "divergence").mean() > 0.8


# --------------------------------------------------------------- labels, pre-existing differences, design checks
def test_label_column_survives_sample_subsetting():
    """The label column of the matrix is returned as `label` for every feature."""
    meta = design()
    wt = meta[meta.genotype == "WT"]
    X = noise(wt, F=100, seed=8, label=True)
    r = intervention_test(X, wt, "dose_str", control="Low", intervention="High", label_col="geneSymbol")
    assert "label" in r.columns
    assert r["label"].iloc[0] == "Gene0"
    assert r["label"].notna().all()


def test_pre_existing_flags_a_constant_offset_and_not_a_divergence():
    """A constant offset between the groups is called pre-existing; a divergence that begins later is not."""
    meta = design()
    wt = meta[meta.genotype == "WT"].copy()
    rng = np.random.default_rng(9)

    X = noise(wt, F=500, seed=9)
    hi = wt.index[wt.dose_str == "High"]
    X.loc[:, hi] = X[hi].add(pd.Series(rng.normal(0, 3.0, len(X)), index=X.index), axis=0)
    off = intervention_test(X, wt, "dose_str", control="Low", intervention="High")
    assert (off.pre_existing_call == "pre-existing").mean() > 0.30

    Y = noise(wt, F=500, seed=10)
    on = wt.index[(wt.day >= 4) & (wt.dose_str == "High")]
    Y.loc[Y.index[:150], on] += 4.0
    div = intervention_test(Y, wt, "dose_str", control="Low", intervention="High")
    assert (div.pre_existing_call == "pre-existing").mean() < 0.10


def test_too_few_time_points_raises_rather_than_returning_nonsense():
    meta = design(T=2)
    wt = meta[meta.genotype == "WT"]
    with pytest.raises(ValueError, match="not enough"):
        intervention_test(noise(wt, F=50), wt, "dose_str", control="Low", intervention="High")


# --------------------------------------------------------------- the effect modification test
def test_second_intervention_ignores_an_offset_that_is_constant_within_a_second_level():
    """An offset shared by every sample of one level of the second intervention cancels in the changed difference."""
    meta = design()
    X = noise(meta, F=400, seed=13)
    rng = np.random.default_rng(14)
    ko = meta.index[meta.genotype == "KO"]
    offset = pd.Series(rng.normal(0, 5.0, len(X)), index=X.index)   # large, in every KO sample
    X.loc[:, ko] = X[ko].add(offset, axis=0)
    r2 = second_intervention_test(X, meta, "dose_str", "genotype", "Low", "High", "WT", "KO")
    changed = r2.difference_changed_call == "difference changed"
    assert changed.mean() < 0.05, changed.mean()


def test_second_intervention_recovers_a_difference_present_at_one_second_level():
    meta = design()
    X = noise(meta, F=400, seed=15)
    hit = X.index[:40]
    on = meta.index[(meta.day >= 4) & (meta.dose_str == "High") & (meta.genotype == "KO")]
    X.loc[hit, on] += 4.0
    r2 = second_intervention_test(X, meta, "dose_str", "genotype", "Low", "High", "WT", "KO")
    assert (r2.loc[hit, "difference_changed_call"] == "difference changed").mean() > 0.5
    assert (r2.drop(index=hit).difference_changed_call == "difference changed").mean() < 0.05
    # and the divergence test within WT must see nothing, since the effect is KO-only
    wt = meta[meta.genotype == "WT"]
    within_wt = intervention_test(X[wt.index], wt, "dose_str", control="Low", intervention="High")
    assert (within_wt.divergence_call == "divergence").mean() < 0.05


def test_label_swap_floor_has_one_key_for_each_swapped_column():
    meta = design()
    X = noise(meta, F=300, seed=16)
    # the label-swap null permutes the labels of one column at a time; the default null (additive projection) is
    # tested below
    r2 = second_intervention_test(X, meta, "dose_str", "genotype", "Low", "High", "WT", "KO", n_perm=8,
               null="label_swap")
    fl = r2.attrs["floor"]
    # the keys are named after the columns, so a reader can tell which column was swapped
    assert set(fl) == {"genotype_swap_p95", "dose_str_swap_p95", "floor"}
    assert fl["floor"] == max(fl["genotype_swap_p95"], fl["dose_str_swap_p95"])
    assert 0.0 <= fl["floor"] < 0.2


# Missing values, variance pooling and null distributions
import inspect
import warnings

from kudirect import FirstTimePointWarning
from kudirect.extra import null_floor, persistence_contrast, plateau, plateau_flags
from kudirect.second_order import _interaction


# ---- one residual variance over all second level x group x time point cells, one prior
def _seconds(meta, X, pool):
    md = meta.copy()
    md["__t"] = md["day"]
    days = sorted(md["day"].unique())
    return _interaction(X[md.index], md, days, "dose_str", "genotype", ("Low", "High"),
                        ("WT", "KO"), pool_variance=pool, details=True), days


def test_pooled_second_intervention_variance_is_the_cell_means_residual_variance():
    meta = design(T=5, R=3)
    X = noise(meta, F=60, seed=22)
    (E, P, info), days = _seconds(meta, X, "all")
    n_cells = 5 * 2 * 2
    assert np.all(info["df_resid"] == n_cells * (3 - 1))            # 40, not 4(n-1) = 8
    # the pooled s2 is exactly the residual variance of the cell-means model over ALL cells
    key = (meta["genotype"] + meta["dose_str"] + meta["day"].astype(str)).to_numpy()
    A = X[meta.index].to_numpy(float)
    R = A.copy()
    for k in set(key):
        j = key == k
        R[:, j] = A[:, j] - A[:, j].mean(axis=1, keepdims=True)
    s2_ols = (R ** 2).sum(axis=1) / (len(meta) - n_cells)
    assert np.allclose(info["s2"], s2_ols)
    (E1, P1, info1), _ = _seconds(meta, X, "per_time_point")
    assert np.all(info1["df_resid"] == 4 * (3 - 1))
    assert np.allclose(E, E1)                                       # same point estimates


def test_pooled_second_intervention_variance_keeps_its_power_at_two_replicates():
    """With two replicates the variance pooled over all cells confirms more of the planted changed differences than
    the variance of each time point."""
    meta = design(R=2)
    X = noise(meta, F=400, seed=23)
    hit = X.index[:40]
    on = meta.index[(meta.day >= 3) & (meta.dose_str == "High") & (meta.genotype == "KO")]
    X.loc[hit, on] += 3.0
    # Use the same confirmation level for both variance models.
    a = second_intervention_test(X, meta, "dose_str", "genotype", "Low", "High", "WT", "KO", confirm="full", pool_variance="all")
    b = second_intervention_test(X, meta, "dose_str", "genotype", "Low", "High", "WT", "KO",
              pool_variance="per_time_point", confirm="full")
    assert a.attrs["pool_variance"] == "all"
    changed_a, changed_b = (x.difference_changed_call == "difference changed" for x in (a, b))
    assert changed_a[hit].mean() > changed_b[hit].mean() + 0.2
    assert changed_a.drop(index=hit).mean() < 0.05


# ---- the additive-projection null is the default floor, at 200 draws
def test_default_floor_is_the_additive_projection_null_at_200_draws():
    assert inspect.signature(null_floor).parameters["n_perm"].default == 200
    assert inspect.signature(null_floor).parameters["null"].default == "additive"
    meta = design()
    X = noise(meta, F=300, seed=24)
    # large main effects of both factors and their interactions with time, no group x second level term:
    # the additive null keeps all of them, so it must not manufacture changed differences
    rng = np.random.default_rng(25)
    ko = meta.index[meta.genotype == "KO"]
    X.loc[:, ko] = X[ko].add(pd.Series(rng.normal(0, 4, len(X)), index=X.index), axis=0)
    hi = meta.index[(meta.dose_str == "High") & (meta.day >= 3)]
    X.loc[X.index[:100], hi] += 3.0
    r2 = second_intervention_test(X, meta, "dose_str", "genotype", "Low", "High", "WT", "KO", n_perm=20)
    fl = r2.attrs["floor"]
    assert set(fl) == {"additive_p95", "floor"} and r2.attrs["floor_null"] == "additive"
    assert fl["floor"] < 0.02
    assert (r2.difference_changed_call == "difference changed").mean() < 0.05


def test_additive_floor_sits_below_a_real_interaction():
    meta = design()
    X = noise(meta, F=300, seed=26)
    hit = X.index[:40]
    X.loc[hit, meta.index[(meta.day >= 4) & (meta.dose_str == "High")
                          & (meta.genotype == "KO")]] += 4.0
    r2 = second_intervention_test(X, meta, "dose_str", "genotype", "Low", "High", "WT", "KO", n_perm=20)
    changed = r2.difference_changed_call == "difference changed"
    assert changed.mean() > 0.08
    assert r2.attrs["floor"]["floor"] < changed.mean() / 4


# ---- a row with no finite effect has no peak
def test_peak_is_nan_for_a_row_with_no_finite_effect():
    meta = design()
    wt = meta[meta.genotype == "WT"]
    X = noise(wt, F=50, seed=27)
    # the cell of the High group at the first time point is missing for f0, so every High own-baseline effect is NaN
    X.loc["f0", wt.index[(wt.day == 1) & (wt.dose_str == "High")]] = np.nan
    r = intervention_test(X, wt, "dose_str", control="Low", intervention="High")
    peak = ["max_abs_response_time", "response_direction", "max_abs_response"]
    assert np.isnan(r.loc["f0", peak].astype(float)).all()
    assert np.isfinite(r.drop(index="f0")["max_abs_response_time"]).all()
    zero = intervention_test(X, wt, "dose_str", control="Low", intervention="High", peak_nan=False)
    assert zero.loc["f0", "max_abs_response_time"] == 2 and zero.loc["f0", "max_abs_response"] == 0


# ---- a moved first time point gives a warning and is recorded in attrs
def test_first_time_point_warns_when_the_first_sampled_time_point_is_dropped():
    meta = design()
    wt = meta[meta.genotype == "WT"]
    drop = wt.index[(wt.day == 1) & (wt.dose_str == "High")][:2]     # 1 replicate left on day 1
    wt2 = wt.drop(index=drop)
    X = noise(wt, F=50, seed=28)
    with pytest.warns(FirstTimePointWarning, match="first_time_point = 2"):
        r = intervention_test(X, wt2, "dose_str", control="Low", intervention="High")
    assert r.attrs["first_time_point"] == 2 and r.attrs["first_sampled_time_point"] == 1
    assert 1 in r.attrs["dropped_time_points"]
    with warnings.catch_warnings():
        warnings.simplefilter("error", FirstTimePointWarning)
        ok = intervention_test(X, wt, "dose_str", control="Low", intervention="High")              # no warning here
        intervention_test(X, wt2, "dose_str", control="Low", intervention="High",
                          warn_first_time_point=False)                                             # silenced on request
    assert ok.attrs["first_time_point"] == 1


# ---- a group's own-baseline call uses the group's own variance
def test_own_baseline_call_does_not_depend_on_the_other_group():
    meta = design()
    wt = meta[meta.genotype == "WT"].copy()
    X = noise(wt, F=300, seed=29) * 0.5                                 # a quiet Low group...
    lo = wt.index[(wt.dose_str == "Low") & (wt.day >= 4)]
    X.loc[X.index[:40], lo] += 1.5                                      # ...that moves
    hi = wt.index[wt.dose_str == "High"]
    Y = X.copy()
    Y[hi] = Y[hi] * 6.0                                                 # the other group made noisy
    a = intervention_test(X, wt, "dose_str", control="Low", intervention="High")
    b = intervention_test(Y, wt, "dose_str", control="Low", intervention="High")
    assert np.array_equal(a.control_first_response_time.to_numpy(), b.control_first_response_time.to_numpy(),
                          equal_nan=True)
    pa = intervention_test(X, wt, "dose_str", control="Low", intervention="High", baseline_variance="pooled")
    pb = intervention_test(Y, wt, "dose_str", control="Low", intervention="High", baseline_variance="pooled")
    assert np.isfinite(pb.control_first_response_time).sum() < 0.5 * np.isfinite(pa.control_first_response_time).sum()
    assert np.isfinite(b.control_first_response_time.iloc[:40]).mean() > 0.8
    assert a.attrs["baseline_variance"] == "own"


# ---- the persistence ratio of the difference and its module contrast
def test_difference_persistence_ratio_distinguishes_transient_from_sustained_differences():
    meta = design()
    wt = meta[meta.genotype == "WT"].copy()
    X = noise(wt, F=300, seed=30)
    sus, tra = X.index[:30], X.index[30:60]
    X.loc[sus, wt.index[(wt.day >= 3) & (wt.dose_str == "High")]] += 4.0
    X.loc[tra, wt.index[wt.day.between(3, 4) & (wt.dose_str == "High")]] += 4.0
    r = intervention_test(X, wt, "dose_str", control="Low", intervention="High")
    ratio = r["difference_persistence_ratio"]
    divergence = r["divergence_call"] == "divergence"
    assert ratio[sus][divergence[sus]].median() > 0.7
    assert ratio[tra][divergence[tra]].abs().median() < 0.3
    assert ratio[~divergence].isna().all()
    assert (ratio.dropna().abs() <= 1 + 1e-12).all()
    # module contrast: modules M0-M2 hold the sustained features, M3-M5 the transient ones
    module_of = {f: f"M{i // 10}" for i, f in enumerate(X.index[:60])}
    side_of = {f"M{k}": ("A" if k < 3 else "B") for k in range(6)}
    cc = persistence_contrast(r, module_of, side_of, ("A", "B"), key="index")
    assert cc["exact"] and cc["n_relabellings"] == 20                  # C(6, 3)
    assert cc["delta"] < -0.8 and np.isclose(cc["p"], 2 / 20)          # attainable minimum


# ---- an interior plateau can pass
def test_interior_plateau_passes_the_settled_definition_only():
    t = np.arange(7)
    rise_then_settle = np.array([0, 2.0, 3.0, 2.2, 2.0, 2.0, 2.0])   # peak day 2, holds at 2/3
    back_at_zero = np.array([0, 2.0, 3.0, 0.4, 0.0, 0.1, 0.0])       # settles at zero
    still_rising = 0.5 * t                                           # never settles
    noise_only = np.array([0, 0.05, -0.04, 0.03, 0.0, 0.02, 0.01])
    G = np.vstack([rise_then_settle, back_at_zero, still_rising, noise_only])
    sd = np.full(4, 0.2)
    referenced = plateau_flags(G, sd, definition="max_referenced")
    settled = plateau_flags(G, sd)
    assert referenced.plateau.tolist() == [False, False, False, False]   # interior peak fails by construction
    assert settled.plateau.tolist() == [True, True, False, False]
    assert np.isclose(settled.settled_ratio[0], 2 / 3) and abs(settled.settled_ratio[1]) < 0.05


def test_plateau_wrapper_uses_the_contrast_time_points():
    meta = design()
    wt = meta[meta.genotype == "WT"].copy()
    X = noise(wt, F=100, seed=31) * 0.1
    hi = wt.index[wt.dose_str == "High"]
    shape = {1: 0, 2: 2.0, 3: 3.0, 4: 2.0, 5: 2.0, 6: 2.0, 7: 2.0}
    for s in hi:
        X.loc[X.index[:20], s] += shape[wt.loc[s, "day"]]
    f = plateau(X, wt, "dose_str", "Low", "High")
    assert f.attrs["time_points"] == list(range(1, 8))
    assert f.plateau.iloc[:20].mean() > 0.9 and f.plateau.iloc[20:].mean() < 0.1
    g = plateau(X, wt, "dose_str", "Low", "High", definition="max_referenced")
    assert g.plateau.iloc[:20].mean() < 0.1
