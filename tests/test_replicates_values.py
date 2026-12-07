"""Replicates needed and the result statistics they depend on."""
import numpy as np
import pandas as pd
import pytest

import kudirect
from kudirect import _replicates as R


TIMES = (0, 1, 2, 3, 4)


def first_design(effects, n=3, seed=0, sd=0.5, null=40, onset=None, times=TIMES):
    """Features x samples for test_intervention: `effects` (rows x times) added to the intervention group,
    `onset` (rows x times, optional) added to both groups (a response of the control group too)."""
    rng = np.random.default_rng(seed)
    meta = pd.DataFrame([(g, t) for g in ("C", "A") for t in times for _ in range(n)], columns=["group", "day"])
    meta.index = [f"s{i}" for i in range(len(meta))]
    effects = np.vstack([np.asarray(effects, float), np.zeros((null, len(times)))])
    x = rng.normal(0, sd, (len(effects), len(meta)))
    a = (meta.group == "A").to_numpy()
    k = meta.day.map({t: i for i, t in enumerate(times)}).to_numpy()
    x[:, a] += effects[:, k[a]]
    if onset is not None:
        o = np.vstack([np.asarray(onset, float), np.zeros((null, len(times)))])
        x += o[:, k]
    return pd.DataFrame(x, index=[f"f{i}" for i in range(len(x))], columns=meta.index), meta


def run_first(effects, n=3, seed=0, **kw):
    X, meta = first_design(effects, n=n, seed=seed, null=kw.pop("null", 40))
    kw.setdefault("n_boot", 20)
    kw.setdefault("order_refine", False)
    return kudirect.test_intervention(X, meta, "group", "C", "A", warn_first_time_point=False, n_needed=kw.pop("n_needed", True),
                                      **kw)


def second_design(changed_difference, n=3, seed=0, sd=0.5, null=40, times=TIMES, base=None):
    rng = np.random.default_rng(seed)
    meta = pd.DataFrame([(p, g, t) for p in ("WT", "KO") for g in ("Low", "High") for t in times for _ in range(n)],
                        columns=["geno", "group", "day"])
    meta.index = [f"s{i}" for i in range(len(meta))]
    changed_difference = np.vstack([np.asarray(changed_difference, float), np.zeros((null, len(times)))])
    x = rng.normal(0, sd, (len(changed_difference), len(meta)))
    hit = ((meta.geno == "KO") & (meta.group == "High")).to_numpy()
    k = meta.day.map({t: i for i, t in enumerate(times)}).to_numpy()
    x[:, hit] += changed_difference[:, k[hit]]
    if base is not None:                      # a difference in both levels (the difference at the second control)
        high = (meta.group == "High").to_numpy()
        b_ = np.vstack([np.asarray(base, float), np.zeros((null, len(times)))])
        x[:, high] += b_[:, k[high]]
    return pd.DataFrame(x, index=[f"f{i}" for i in range(len(x))], columns=meta.index), meta


def run_second(changed_difference, n=3, seed=0, **kw):
    X, meta = second_design(changed_difference, n=n, seed=seed, null=kw.pop("null", 40))
    return kudirect.test_second_intervention(X, meta, group_col="group", second_col="geno", control="Low",
                                             intervention="High", second_control="WT", second_intervention="KO",
                                             warn_first_time_point=False, n_needed=kw.pop("n_needed", True), **kw)


# ------------------------------------------------------------------------------------------- n_needed adds columns only

def test_n_needed_changes_no_other_column():
    X, meta = first_design([[0, 0, 1.5, 1.5, 1.5]])
    plain = kudirect.test_intervention(X, meta, "group", "C", "A", warn_first_time_point=False, n_boot=20)
    nn = kudirect.test_intervention(X, meta, "group", "C", "A", warn_first_time_point=False, n_boot=20, n_needed=True)
    pd.testing.assert_frame_equal(plain, nn[plain.columns], check_exact=True)
    assert not any("n_needed" in c for c in plain.columns)
    assert not any("n_needed" in c for c in kudirect.calls(nn).columns)


# ------------------------------------------------------------------------------------------- (a) resolved calls

def test_resolved_calls_have_no_replicates_needed():
    r = run_first([[0, 0, 4, 4, 4], [3, 3, 3, 3, 3]], n=10)
    for value, call in (("pre_existing", "pre_existing_call"), ("onset_time", "onset_time_call"),
                        ("response_persistence", "response_persistence_call"),
                        ("onset_divergence_order", "onset_divergence_order_call")):
        resolved = ~r[call].isin(["not significant", "not tested", "undetermined", "onset not significant"])
        assert resolved.any(), value
        assert r.loc[resolved, f"{value}_n_needed"].isna().all()
        assert (r.loc[resolved, f"{value}_n_needed_reason"] == "").all()
    s = run_second([[0, 0, 4, 4, 4]])
    for value, call in (("difference_changed", "difference_changed_call"), ("size_changed", "size_changed_call"),
                        ("peak_time", "peak_time_call")):
        resolved = ~s[call].isin(["not significant", "not tested"])
        assert r is not None
        assert s.loc[resolved, f"{value}_n_needed"].isna().all()


# ------------------------------------------------------------------------------------------- (b) monotonicity

@pytest.mark.parametrize("value", ["pre_existing", "onset_time", "response_persistence"])
def test_larger_effect_never_needs_more_replicates_first(value):
    base = np.array([[0.4, 0.4, 0.4, 0.4, 0.4]]) if value == "pre_existing" else np.array([[0, 0, .5, .5, 0]])
    X, meta = first_design(base * 0, seed=3)
    rows = []
    for scale in (1.0, 1.5, 2.0):
        Xs = X.copy()
        a = (meta.group == "A").to_numpy()
        k = meta.day.to_numpy()
        Xs.iloc[0, a] += scale * base[0][k[a]]
        if value != "pre_existing":
            Xs.iloc[0, a] += 0          # the intervention group responds against its first time point
        r = kudirect.test_intervention(Xs, meta, "group", "C", "A", warn_first_time_point=False, n_boot=20, order_refine=False,
                                       n_needed=True)
        rows.append(r[f"{value}_n_needed"].iloc[0])
    finite = [x for x in rows if np.isfinite(x)]
    assert finite, rows
    assert all(b <= a for a, b in zip(finite, finite[1:])), rows


def test_larger_effect_never_needs_more_replicates_second():
    X, meta = second_design([[0, 0, 0, 0, 0]], seed=5)
    hit = ((meta.geno == "KO") & (meta.group == "High")).to_numpy()
    k = meta.day.to_numpy()
    shape = np.array([0, .3, .6, .3, 0])
    out = {"difference_changed": [], "size_changed": []}
    for scale in (1.0, 1.5, 2.0):
        Xs = X.copy()
        Xs.iloc[0, hit] += scale * shape[k[hit]]
        r = kudirect.test_second_intervention(Xs, meta, group_col="group", second_col="geno", control="Low",
                                              intervention="High", second_control="WT", second_intervention="KO",
                                              warn_first_time_point=False, n_needed=True)
        for v in out:
            out[v].append(r[f"{v}_n_needed"].iloc[0])
    for v, xs in out.items():
        finite = [x for x in xs if np.isfinite(x)]
        assert all(b <= a for a, b in zip(finite, finite[1:])), (v, xs)
    assert np.isfinite(out["difference_changed"]).all()


def test_order_draws_monotone_in_n():
    """The paired order P of fixed draws falls as the centres grow (the step of a series exceeds its noise)."""
    rng = np.random.default_rng(0)
    centre_a, centre_b = np.array([0, 0, 3., 3.]), np.array([0, 3., 3., 3.])
    za = centre_a + rng.standard_normal((4000, 4))
    zb = centre_b + rng.standard_normal((4000, 4))
    draws = R._OrderDraws([za, zb], [centre_a, centre_b], [np.full(4, 3.), np.full(4, 3.)],
                          [(3., 2), (3., 1)], [2.576, 2.576], np.r_[np.arange(4.), np.inf])
    p = [(1 + draws.counts(n))[1] / 4001 for n in (3, 6, 12, 48)]
    assert all(b <= a for a, b in zip(p, p[1:])), p


# ------------------------------------------------------------------------------------------- (c) simulation

def _share(make, check, runs=30):
    hits = [check(make(seed)) for seed in range(100, 100 + runs)]
    return float(np.mean(hits))


def test_simulation_onset_time_at_projected_n():
    effects = [[0, 0, .9, .9, .9]]
    r = run_first(effects, n=3, seed=1, null=30)
    n_star = r["onset_time_n_needed"].iloc[0]
    assert np.isfinite(n_star) and n_star > 3
    # the truth of the simulation: the observed cell means of the feature and its residual SD
    X, meta = first_design(effects, n=3, seed=1, null=30)
    obs = X.iloc[0].groupby([meta.group, meta.day]).mean()
    # each group's own posterior residual SD, which the calculation for the own-baseline series holds fixed
    from kudirect import core
    from kudirect.ebayes import fit_prior, moderated_t
    sd = {}
    for g in ("A", "C"):
        cols = meta.index[meta.group == g]
        _, _, s2, df, _ = core._cell_stats(X[cols].to_numpy(float), (meta.loc[cols, "day"].astype(str)).to_numpy())
        sd[g] = float(np.sqrt(moderated_t(np.zeros(len(s2)), np.ones(len(s2)), s2, df, *fit_prior(s2, df))[3][0]))

    def make(seed):
        rng = np.random.default_rng(seed)
        Xs, ms = first_design(np.zeros((1, len(TIMES))), n=int(n_star), seed=seed, null=30)
        Xs.iloc[0] = [obs[(g, t)] + rng.normal(0, sd[g]) for g, t in zip(ms.group, ms.day)]
        return kudirect.test_intervention(Xs, ms, "group", "C", "A", warn_first_time_point=False, n_boot=20, order_refine=False)

    # the interval of the replicates needed: the time point whose @t column is n_needed
    k = int(np.nanargmin([r[f"onset_time_n_needed@{t}"].iloc[0] for t in TIMES[1:]]))
    label = f"began in ({TIMES[k]}, {TIMES[k + 1]}]"
    runs = [make(seed)["onset_time_call"].iloc[0] for seed in range(100, 130)]
    share = float(np.mean([c == label for c in runs]))
    print(f"onset time: n_needed {n_star:g} for {label}; share of runs with that call {share:.2f}, with any onset "
          f"call {np.mean([c.startswith('began') for c in runs]):.2f}")
    # the observed statistics sit on the cutoff at n_needed, so the realised ones pass about half of the time; the
    # certificate also needs the screen, the confirmed time point and the equivalence of the earlier time points (a
    # realised earlier value can instead date the onset earlier), so the share of the interval can lie below one half
    assert 0.15 <= share <= 0.85, share


def test_simulation_effect_modification_at_projected_n():
    changed_difference = [[0, .5, 1.0, .5, 0]]
    r = run_second(changed_difference, n=3, seed=2, null=30)
    X, meta = second_design(changed_difference, n=3, seed=2, null=30)
    obs = X.iloc[0].groupby([meta.geno, meta.group, meta.day]).mean()
    # the posterior residual SD that the calculation holds fixed (SE of the changed difference from 4 cells of 3: sd sqrt(4 / 3))
    from kudirect.second_order import _interaction
    md = meta.copy()
    md["__t"] = md["day"]
    _, _, info = _interaction(X, md, list(TIMES), "group", "geno", ("Low", "High"), ("WT", "KO"), details=True)
    sd = float(info["se"][0, 0] / np.sqrt(4 / 3))
    for value, call, hit in (("difference_changed", "difference_changed_call", "difference changed"),
                             ("size_changed", "size_changed_call", "size changed")):
        n_star = r[f"{value}_n_needed"].iloc[0]
        if not np.isfinite(n_star):
            assert r[f"{value}_n_needed_reason"].iloc[0] != ""
            continue

        def make(seed, n_star=n_star):
            rng = np.random.default_rng(seed)
            Xs, ms = second_design(np.zeros((1, len(TIMES))), n=int(n_star), seed=seed, null=30)
            Xs.iloc[0] = [obs[(p, g, t)] + rng.normal(0, sd) for p, g, t in zip(ms.geno, ms.group, ms.day)]
            return kudirect.test_second_intervention(Xs, ms, group_col="group", second_col="geno", control="Low",
                                                     intervention="High", second_control="WT",
                                                     second_intervention="KO", warn_first_time_point=False)

        share = _share(make, lambda res, call=call, hit=hit: res[call].iloc[0] == hit, runs=25)
        print(f"{value}: n_needed {n_star:g}, share of runs with the call {share:.2f}")
        assert 0.15 <= share <= 0.95, (value, share)


# ------------------------------------------------------------------------------------------- (d) unreachable

def test_unreachable_cases_have_reasons():
    r = run_first([[0, 0, 0, 0, 0], [0, 0, 6, 6, 6]], n_needed="down")
    g0 = r["difference@0"].to_numpy()
    up = (g0 > 0) & (r["pre_existing_call"] == "not significant").to_numpy()
    assert up.any()
    assert r.loc[up, "pre_existing_n_needed"].isna().all()
    assert (r.loc[up, "pre_existing_n_needed_reason"] == "zero effect or opposite direction").all()
    down = (g0 < 0) & (r["pre_existing_call"] == "not significant").to_numpy()
    assert np.isfinite(r.loc[down, "pre_existing_n_needed"]).all()
    # an upward response asked for "down": its onset time is not reachable
    assert np.isnan(r["onset_time_n_needed"].iloc[1]) or r["onset_time_call"].iloc[1].startswith("began")
    s = run_second([[0, 0, 0, 0, 0]])
    assert s["peak_time_n_needed_reason"].iloc[0] != "" or s["peak_time_call"].iloc[0] != "not significant"


def test_peak_time_not_reachable_when_the_sampled_peaks_lie_within_the_margin():
    # the difference peaks at the same time point at both levels of the second intervention, twice as large at one
    X, meta = second_design([[0, 2, 4, 2, 0]], base=[[0, 2, 4, 2, 0]])
    r = kudirect.test_second_intervention(X, meta, group_col="group", second_col="geno", control="Low",
                                          intervention="High", second_control="WT", second_intervention="KO",
                                          warn_first_time_point=False, n_needed=True)
    assert r["difference_changed_call"].iloc[0] == "difference changed"
    assert r["peak_time_call"].iloc[0] == "not significant" and np.isnan(r["peak_time_n_needed"].iloc[0])
    assert r["peak_time_n_needed_reason"].iloc[0] == "sampled peak time points within the margin"


def test_order_unreachable_without_change():
    r = run_first([[0, 0, 0, 0, 0]], n_boot=20)
    c = "onset_divergence_order"
    undecided = r[f"{c}_call"].isin(["not significant", "not tested"])
    n = r[f"{c}_n_needed"]
    # every undecided row has either a value of n_needed with its basis (draws or their normal approximation) or a reason
    assert ((np.isfinite(n) & (r[f"{c}_n_needed_basis"] != "")) | (~np.isfinite(n) & (r[f"{c}_n_needed_reason"] != ""))
            )[undecided].all()
    assert (r.loc[~undecided, f"{c}_n_needed_basis"] == "").all()
    # a series that never leaves zero in its fitted centre is not reachable
    assert (r[f"{c}_n_needed_reason"] == "neither fitted centre leaves zero").any()


def test_size_with_missing_cell_is_not_tested():
    X, meta = second_design([[0, .5, 1, .5, 0]])
    cell = ((meta.geno == "KO") & (meta.group == "High") & (meta.day == 2)).to_numpy()
    X.iloc[1, cell] = np.nan
    r = kudirect.test_second_intervention(X, meta, group_col="group", second_col="geno", control="Low",
                                          intervention="High", second_control="WT", second_intervention="KO",
                                          warn_first_time_point=False)
    assert r["size_changed_call"].iloc[1] == "not tested"
    assert r["size_changed_reason"].iloc[1] == "missing values at a sampled time"
    assert r["size_changed_call"].iloc[0] in ("size changed", "not significant")


# ------------------------------------------------------------------------------------------- result columns

def test_p_q_level_estimate_and_reason_columns_first():
    r = run_first([[0, 0, 2, 2, 2], [1.5, 1.5, 1.5, 1.5, 1.5]], n_needed=False)
    g = r.attrs["difference_stats"]
    point = r.attrs.get("anchored_variance") or g          # the variance of the single-time-point tests
    for k, t in enumerate(TIMES):
        np.testing.assert_array_equal(r[f"difference_p@{t}"], point["p"][:, k])
        np.testing.assert_array_equal(r[f"difference@{t}"], g["estimate"][:, k])
        assert (r[f"difference_lo@{t}"] <= r[f"difference@{t}"]).all() and (r[f"difference@{t}"] <= r[f"difference_hi@{t}"]).all()
    level = r["difference_time_level"].iloc[0]
    diverged = r["divergence_call"] == "divergence"
    stepdown = r[[f"difference_p_stepdown@{t}" for t in TIMES]].to_numpy() <= level
    np.testing.assert_array_equal(stepdown & diverged.to_numpy()[:, None], r.attrs["confirmed_time_points"])
    assert ((r["pre_existing_q"] < 0.05) == (r["pre_existing_call"] == "pre-existing")).all()
    assert ((r["divergence_screen_p"] <= 1) & (r["divergence_screen_p"] >= 0)).all()
    assert (r["max_abs_difference_lo"] <= r["max_abs_difference"]).all() and (r["max_abs_difference"] <= r["max_abs_difference_hi"]).all()
    lv = r["difference_persistence_level"].iloc[0]
    assert ((r["difference_transient_p"] < lv) | (r["difference_persistence_call"] != "difference transient")).all()
    assert (r.loc[r["difference_time_call"] == "not tested", "difference_time_reason"] != "").all()
    assert (r.loc[r["difference_time_call"] != "not tested", "difference_time_reason"] == "").all()
    for c in ("onset_minus_divergence", "tail_difference", "tail_difference_margin", "tail_response", "control_tail_response"):
        assert c in r


def test_p_q_estimate_and_reason_columns_second():
    s = run_second([[0, 1.5, 3, 1.5, 0]], n_needed=False)
    changed = s["difference_changed_call"] == "difference changed"
    assert ((s["difference_changed_screen_q"] < 0.05) | ~changed).all()
    for t in TIMES:
        assert (s[f"changed_difference_lo@{t}"] <= s[f"changed_difference@{t}"]).all()
    assert (s.loc[~changed, "changed_difference_time_reason"] == "interaction screen not passed").all()
    ok = s["size_ratio"].notna()
    assert (s.loc[ok, "size_ratio_lo"] <= s.loc[ok, "size_ratio"]).all()
    assert (s.loc[ok, "size_ratio"] <= s.loc[ok, "size_ratio_hi"]).all()


def test_second_min_reps_and_condition_alpha():
    X, meta = second_design([[0, 1, 2, 1, 0]], n=3)
    two = kudirect.test_second_intervention(X, meta, group_col="group", second_col="geno", control="Low",
                                            intervention="High", second_control="WT", second_intervention="KO",
                                            warn_first_time_point=False)
    three = kudirect.test_second_intervention(X, meta, group_col="group", second_col="geno", control="Low",
                                              intervention="High", second_control="WT", second_intervention="KO",
                                              warn_first_time_point=False, min_reps=3)
    pd.testing.assert_frame_equal(two, three)
    with pytest.raises(ValueError):
        kudirect.test_second_intervention(X, meta, group_col="group", second_col="geno", control="Low",
                                          intervention="High", second_control="WT", second_intervention="KO",
                                          warn_first_time_point=False, min_reps=4)


def test_replicates_needed_options_run():
    """Replicates needed with subject effects, wider intervals and the point certificate."""
    X, meta = first_design([[0, 0, 1.2, 1.2, 1.2], [0, .8, .8, .8, .8]], null=15)
    meta["subj"] = [f"{g}{i % 3}" for i, g in enumerate(meta.group)]
    for kw in (dict(timing_width=2), dict(timing_width=None), dict(timing_certificate="point"),
               dict(subject_col="subj")):
        r = kudirect.test_intervention(X, meta, "group", "C", "A", warn_first_time_point=False, n_boot=20, order_refine=False,
                                       n_needed=True, **kw)
        why = r["divergence_time_n_needed_reason"]
        assert not why.str.contains("unavailable").any(), kw
        assert not r["divergence_screen_n_needed_reason"].str.contains("unavailable").any(), kw


def test_simulation_size_changed_at_projected_n():
    changed_difference, base = [[0, .4, .8, .4, 0]], [[0, 1, 2, 1, 0]]
    X, meta = second_design(changed_difference, n=3, seed=4, null=30, base=base)
    r = kudirect.test_second_intervention(X, meta, group_col="group", second_col="geno", control="Low",
                                          intervention="High", second_control="WT", second_intervention="KO",
                                          warn_first_time_point=False, n_needed=True)
    n_star = r["size_changed_n_needed"].iloc[0]
    assert np.isfinite(n_star), r["size_changed_n_needed_reason"].iloc[0]
    obs = X.iloc[0].groupby([meta.geno, meta.group, meta.day]).mean()
    from kudirect.second_order import _interaction
    md = meta.copy()
    md["__t"] = md["day"]
    _, _, info = _interaction(X, md, list(TIMES), "group", "geno", ("Low", "High"), ("WT", "KO"), details=True)
    sd = float(np.sqrt(info["s2_post"][0, 0]))

    def make(seed):
        rng = np.random.default_rng(seed)
        Xs, ms = second_design(np.zeros((1, len(TIMES))), n=int(n_star), seed=seed, null=30)
        Xs.iloc[0] = [obs[(p, g, t)] + rng.normal(0, sd) for p, g, t in zip(ms.geno, ms.group, ms.day)]
        return kudirect.test_second_intervention(Xs, ms, group_col="group", second_col="geno", control="Low",
                                                 intervention="High", second_control="WT", second_intervention="KO",
                                                 warn_first_time_point=False)

    share = _share(make, lambda res: res["size_changed_call"].iloc[0] == "size changed", runs=25)
    print(f"size_changed: n_needed {n_star:g}, share of runs with the call {share:.2f}")
    # the noise-corrected sizes and their log ratio are held fixed; one Wald statistic on its cutoff: about one half
    assert 0.15 <= share <= 0.9, share


# ------------------------------------------------------------------------------------------- layer values

def order_design(eff=0.6, n_reps=3, start_a=2, start_b=5, seed=37, nfeat=40):
    rng = np.random.default_rng(seed)
    rows = [(g, d, r) for g in ("control", "intervention") for d in range(9) for r in range(n_reps)]
    meta = pd.DataFrame(rows, columns=["group", "day", "rep"])
    meta.index = [f"s{i}" for i in range(len(meta))]
    shared = rng.normal(0, .15, (nfeat, len(meta)))
    A = pd.DataFrame(shared + rng.normal(0, .2, shared.shape), index=[f"a{i}" for i in range(nfeat)], columns=meta.index)
    B = pd.DataFrame(shared + rng.normal(0, .2, shared.shape), index=[f"b{i}" for i in range(nfeat)], columns=meta.index)
    for V, st in ((A, start_a), (B, start_b)):
        hit = ((meta.group == "intervention") & (meta.day >= st)).to_numpy()
        V.iloc[:6, hit] += eff * np.linspace(1, 2, 6)[:, None]
    pairs = pd.DataFrame({"a": [f"a{i}" for i in range(8)], "b": [f"b{i}" for i in range(8)]},
                         index=[f"p{i}" for i in range(8)])
    return A, B, meta, pairs


def test_layer_order_replicates_needed_and_columns():
    A, B, meta, pairs = order_design()
    plain = kudirect.test_order_between_layers(A, B, meta, pairs, "group", "control", "intervention")
    r = kudirect.test_order_between_layers(A, B, meta, pairs, "group", "control", "intervention", n_needed=True)
    pd.testing.assert_frame_equal(plain, r[plain.columns], check_exact=True)
    undecided = r["layer_order_call"].isin(["not significant", "not tested"])
    assert undecided.any()
    assert (r.loc[~undecided, "layer_order_n_needed_reason"] == "").all()
    assert (np.isfinite(r.loc[undecided, "layer_order_n_needed"]) | (r.loc[undecided, "layer_order_n_needed_reason"]
                                                                     != "")).all()
    nt = r["layer_order_call"] == "not tested"
    assert (r.loc[nt, "layer_order_reason"] != "").all()
    reached = np.isfinite(r["layer_order_n_needed"])
    assert reached.any() and (r.loc[reached, "layer_order_n_needed"] >= 3).all()
    # a larger effect never needs more replicates (the same pairs, effects doubled)
    A2, B2, meta2, _ = order_design(eff=1.2)
    r2 = kudirect.test_order_between_layers(A2, B2, meta2, pairs, "group", "control", "intervention", n_needed=True)
    both = reached & np.isfinite(r2["layer_order_n_needed"]) & (r2["layer_order_call"] == r["layer_order_call"])
    assert (r2.loc[both, "layer_order_n_needed"] <= r.loc[both, "layer_order_n_needed"]).all()


def test_lag_change_replicates_needed(monkeypatch):
    from kudirect import _lag_samples

    def fit(times_b):
        f = pd.DataFrame({"half_peak_time": [1., times_b], "divergence_screen_q": [0., 0.], "layer": ["rna", "protein"]},
                         index=["rna:x", "protein:x"])
        f.attrs.update(fdr=0.05, time_points=[1, 2, 3], difference_stats={"time_points": [1, 2, 3]})
        groups = np.repeat(["C", "A"], 6)
        times = np.tile(np.repeat([1, 2, 3], 2), 2)
        f.attrs["lag_sample_data"] = _lag_samples.SampleData(np.zeros((2, len(groups))), f.index, groups, times,
                                                             None, "C", "A")
        return f

    a, b = fit(1.), fit(3.)
    calls = iter([0, 1])
    draws = {0: np.r_[np.zeros(1990), np.full(10, 2.)], 1: np.r_[np.full(1700, 2.), np.zeros(300)]}
    monkeypatch.setattr(_lag_samples, "sample_times", lambda *args: next(calls))
    monkeypatch.setattr(_lag_samples, "lag_draws", lambda draw_times, *args: draws[draw_times])
    kw = dict(min_features=1, matched=False, times=[1, 2, 3], alpha=0.05)
    r = kudirect.test_lag_change(a, b, "rna", n_needed=True, **kw)
    assert r.loc[0, "lag_changed_call"] == "not significant"
    n = r.loc[0, "lag_changed_n_needed"]
    assert np.isfinite(n) and n > 2
    assert np.isnan(r.loc[0, "lag_unchanged_n_needed"])
    assert r.loc[0, "lag_unchanged_n_needed_reason"] == "observed difference at or beyond the equivalence margin"
    calls = iter([0, 1])
    monkeypatch.setattr(_lag_samples, "sample_times", lambda *args: next(calls))
    features = kudirect.test_lag_change(a, b, "rna", n_needed=True, resampling="features", **kw)
    assert features.loc[0, "lag_changed_n_needed_reason"].startswith("feature resampling") or \
        features.loc[0, "lag_changed_call"] != "not significant"


def test_cli_order_and_second_n_needed(tmp_path):
    from kudirect import cli
    A, B, meta, pairs = order_design()
    for name, frame in (("a", A), ("b", B)):
        frame.to_csv(tmp_path / f"{name}.tsv", sep="\t")
    meta.rename_axis("sample_id").to_csv(tmp_path / "meta.tsv", sep="\t")
    pairs.to_csv(tmp_path / "pairs.tsv", sep="\t", index=False)
    assert cli.main(["order", "--matrix-a", str(tmp_path / "a.tsv"), "--matrix-b", str(tmp_path / "b.tsv"),
                     "--pairs", str(tmp_path / "pairs.tsv"), "--meta", str(tmp_path / "meta.tsv"),
                     "--group-col", "group", "--control", "control", "--intervention", "intervention", "--n-needed",
                     "-o", str(tmp_path / "order.tsv")]) == 0
    out = pd.read_csv(tmp_path / "order.tsv", sep="\t")
    assert "layer_order_n_needed" in out and "layer_order_call" in out


@pytest.mark.parametrize("time_variance", ["anchored", "pooled"])
def test_single_time_point_replicates_needed_read_the_variance_of_its_test(time_variance):
    """Pre-existing difference: the replicates needed solve 2 t_sf(t sqrt(n / n_obs), df) <= cutoff with the standard error and
    df of the test that decides the call (anchored or pooled, attrs), and the P and interval columns use them too."""
    from kudirect import core
    X, meta = first_design([[.5, .5, .5, .5, .5], [.3, 0, 0, 0, 0]], null=40)
    r = kudirect.test_intervention(X, meta, "group", "C", "A", warn_first_time_point=False, n_boot=20, order_refine=False,
                                   n_needed=True, time_variance=time_variance)
    # the prior df stay fixed and the residual df grow as those of n replicates per cell (3 here)
    if time_variance == "anchored":
        se, df = r.attrs["anchored_variance"]["se"], r.attrs["anchored_variance"]["df_total"]
        prior = r.attrs["anchored_variance"]["nu_used"]
    else:
        se, df = r.attrs["difference_stats"]["se"], r.attrs["difference_stats"]["df"]
        prior = df - 2 * len(TIMES) * (3 - 1)            # the pooled residual df: 2 K cells of 3
    p0, q0 = r["pre_existing_p"].to_numpy(), r["pre_existing_q"].to_numpy()
    cutoff = R._cutoff(p0, q0, 0.05, len(r), strict_first=True)
    t = np.abs(r["difference@0"].to_numpy() / se[:, 0])
    np.testing.assert_allclose(p0, 2 * core._t_sf(t, df[:, 0]), rtol=1e-10)
    for i in range(3):
        n = r["pre_existing_n_needed"].iloc[i]
        if not np.isfinite(n):
            continue
        df_m = lambda m: prior[i, 0] + (df[i, 0] - prior[i, 0]) * (m - 1) / (3 - 1)
        ok = lambda m: 2 * core._t_sf(t[i] * np.sqrt(m / 3), df_m(m)) <= cutoff
        assert ok(n) and (n == 3 or not ok(n - 1))
    half = r["difference_hi@0"] - r["difference@0"]
    from scipy import stats
    np.testing.assert_allclose(half, stats.t.isf(0.025, df[:, 0]) * se[:, 0], rtol=1e-10)
