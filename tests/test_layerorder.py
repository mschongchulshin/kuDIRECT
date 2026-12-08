"""Paired layer order, including factorial differences and stable pair streams."""
import numpy as np
import pandas as pd
import pytest

from kudirect import test_intervention as intervention_test, test_order_between_layers as order_test
from kudirect.layerorder import _fit_layer, _draw_times
from kudirect.second_order import _interaction
from kudirect.core import CHANGE_POINT_PENALTY, _change_point


def _design(start_a=2, start_b=5, factorial=False, n_reps=6):
    rng = np.random.default_rng(37)
    rows = [(level, group, day, rep)
            for level in ([0, 1] if factorial else [0])
            for group in ("ref", "alt") for day in range(9) for rep in range(n_reps)]
    meta = pd.DataFrame(rows, columns=["level", "group", "day", "rep"])
    meta.index = [f"s{i}" for i in range(len(meta))]
    shared = rng.normal(0, .15, (40, len(meta)))
    A = pd.DataFrame(shared + rng.normal(0, .2, shared.shape), index=[f"a{i}" for i in range(40)], columns=meta.index)
    B = pd.DataFrame(shared + rng.normal(0, .2, shared.shape), index=[f"b{i}" for i in range(40)], columns=meta.index)
    for V, start in ((A, start_a), (B, start_b)):
        effect = (meta.group == "alt") & (meta.day >= start)
        if factorial:
            # A response shared by both levels and a level offset cancel in the changed difference.
            V += (2 * meta.level + 3 * (meta.group == "alt")).to_numpy()[None, :]
            effect &= meta.level == 1
        V.iloc[:3, effect.to_numpy()] += 5
    pairs = pd.DataFrame({"a": ["a0", "a1", "a2", "a39"],
                          "b": ["b0", "b1", "b2", "b39"]}, index=["p0", "p1", "p2", "null"])
    return A, B, meta, pairs


def _run(A, B, meta, pairs, **kwargs):
    return order_test(A, B, meta, pairs, "group", "ref", "alt", **kwargs)


def test_b_starts_three_days_later():
    result = _run(*_design())
    assert (result.loc[["p0", "p1", "p2"], "layer_order_call"] == "B later").all()
    assert result.loc["p0", "change_point_a"] == 2
    assert result.loc["p0", "change_point_b"] == 5
    assert result.loc["p0", "layer_order_q"] < .05
    assert 0 < result.loc["p0", "residual_correlation"] < .95
    assert result.attrs == dict(fdr=.05, n_boot=2000, seed=0,
                                second_col=None, second_control=None, second_intervention=None,
                                draw_rule="threshold", draw_threshold=2.576, change_point_penalty=CHANGE_POINT_PENALTY,
                                pool_variance="all")


def test_swapped_layers_are_earlier():
    A, B, meta, pairs = _design()
    swapped = pairs.rename(columns={"a": "b", "b": "a"})
    result = _run(B, A, meta, swapped)
    assert (result.loc[["p0", "p1", "p2"], "layer_order_call"] == "B earlier").all()


def test_identical_starts_have_no_directional_call():
    result = _run(*_design(start_b=2))
    assert not result.layer_order_call.isin(["B later", "B earlier"]).any()
    assert (result.loc[["p0", "p1", "p2"], "layer_order_call"] == "same sampling interval").all()
    assert result.loc["p0", "same_sampling_interval_q"] < .05


def test_null_is_not_tested():
    result = _run(*_design())
    assert result.loc["null", "layer_order_call"] == "not tested"
    assert result.loc["null", ["b_later_p", "b_earlier_p", "layer_order_q", "same_sampling_interval_q"]].isna().all()


def test_seed_and_pair_order_are_deterministic():
    A, B, meta, pairs = _design()
    a = _run(A, B, meta, pairs, seed=45)
    pd.testing.assert_frame_equal(a, _run(A, B, meta, pairs, seed=45))
    b = _run(A, B, meta, pairs.iloc[::-1], seed=45).loc[a.index]
    pd.testing.assert_frame_equal(a, b)
    # Directional P values saturate at strong effects; use a weaker pair to
    # check that a seed actually changes the draws.
    A.iloc[:3] *= .12
    B.iloc[:3] *= .12
    B.iloc[:3] += np.random.default_rng(7).normal(0, .3, B.iloc[:3].shape)
    a = _run(A, B, meta, pairs, seed=45)
    b = _run(A, B, meta, pairs, seed=46)
    assert not a.b_later_p.equals(b.b_later_p)
    reordered = _run(A, B, meta, pairs.iloc[::-1], seed=45).loc[a.index]
    pd.testing.assert_frame_equal(a, reordered)


def test_second_intervention_order():
    result = _run(*_design(factorial=True), second_col="level", second_control=0, second_intervention=1)
    assert (result.loc[["p0", "p1", "p2"], "layer_order_call"] == "B later").all()
    assert result.loc["null", "layer_order_call"] == "not tested"
    assert (result.attrs["second_col"], result.attrs["second_control"],
            result.attrs["second_intervention"]) == ("level", 0, 1)


def test_shared_sample_intersection_and_column_alignment():
    A, B, meta, pairs = _design()
    expected = _run(A, B, meta, pairs)
    A["only_a"] = 100
    B["only_b"] = -100
    result = _run(A, B.loc[:, B.columns[::-1]], meta, pairs)
    pd.testing.assert_frame_equal(expected, result)


def test_screen_and_point_estimates_match_intervention_fit():
    A, _, meta, _ = _design()
    times = list(range(9))
    groups = (meta.group == "alt").to_numpy(int)
    cells = groups * 9 + meta.day.to_numpy()
    f = _fit_layer(A, cells, groups, np.arange(18).reshape(1, 2, 9), times, False, pool_variance="all")
    expected = intervention_test(A, meta, "group", "ref", "alt", n_boot=20)
    np.testing.assert_allclose(f["q"], expected.divergence_screen_q)
    selected = f["q"] < .05
    np.testing.assert_equal(f["change_point"][selected], expected.divergence_change_point[selected])


def test_missing_draw_time_point_is_ambiguous_and_no_crossing_is_infinite():
    lo, hi = _draw_times(np.array([[0., np.nan, 9.], [0., 0., 0.]]), 2.5, [0, 1, 2])
    np.testing.assert_equal(lo, [1, np.inf])
    np.testing.assert_equal(hi, [2, np.inf])


def test_layer_screen_matches_the_second_intervention_fit():
    A, _, meta, _ = _design(factorial=True)
    times = list(range(9))
    groups = meta.level.to_numpy() * 2 + (meta.group == "alt").to_numpy(int)
    cells = groups * 9 + meta.day.to_numpy()
    f = _fit_layer(A, cells, groups, np.arange(36).reshape(2, 2, 9), times, True)
    md = meta.assign(__t=meta.day)
    E, _, info = _interaction(A, md, times, "group", "level", ["ref", "alt"], [0, 1], details=True)
    effect = np.sum(f["M"][:, f["idx"]] * f["weights"][None, :, None], axis=1)
    np.testing.assert_allclose(effect, E, atol=1e-14)
    np.testing.assert_allclose(f["se"], info["se"], rtol=1e-14)


def test_ambiguous_draws_count_against_both_orders(monkeypatch):
    ends = iter([(1., 4.), (2., 5.)])

    def ambiguous(Z, threshold, times):
        if len(Z) == 1:                     # the point estimate of a feature, not a draw
            return _draw_times(Z, threshold, times)
        lo, hi = next(ends)
        return np.full(len(Z), lo), np.full(len(Z), hi)

    monkeypatch.setattr("kudirect.layerorder._draw_times", ambiguous)
    A, B, meta, pairs = _design()
    result = _run(A, B, meta, pairs.iloc[:1])
    assert result.loc["p0", "b_later_p"] == 1
    assert result.loc["p0", "b_earlier_p"] == 1
    assert result.loc["p0", "same_sampling_interval_p"] == 1
    assert result.loc["p0", "layer_order_call"] == "not significant"


def test_penalty_draw_rule(monkeypatch):
    seen = []
    draws = []

    def cp(Z, times, penalty):
        found = _change_point(Z, times, penalty)
        if Z.shape[0] == 2000:
            seen.append((list(times), penalty))
            draws.append(np.where(np.isfinite(found), found, np.inf))
        return found

    monkeypatch.setattr("kudirect.layerorder._change_point", cp)
    result = _run(*_design(), draw_rule="penalty", change_point_penalty=2.)
    assert seen == [(list(range(9)), 2.)] * 6
    for i, pair in enumerate(["p0", "p1", "p2"]):
        a, b = draws[2*i:2*i+2]
        assert result.loc[pair, "b_later_p"] == (1 + np.sum(b <= a)) / 2001
        assert result.loc[pair, "b_earlier_p"] == (1 + np.sum(a <= b)) / 2001
    assert result.loc["null", "layer_order_call"] == "not tested"
    assert result.attrs["draw_rule"] == "penalty"
    assert result.attrs["change_point_penalty"] == 2.


def _uneven_design():
    # Unequal spacing as in a stress time course: A steps at 1 h, B rises slowly from 0.5 h. The change point of B at
    # the fixed penalty falls at 1 h, before the time at which its difference exceeds the threshold of the draws.
    rng = np.random.default_rng(3)
    times = [0.5, 1, 3, 6, 12, 24]
    meta = pd.DataFrame([(g, t, r) for g in ("ref", "alt") for t in times for r in range(3)],
                        columns=["group", "day", "rep"])
    meta.index = [f"s{i}" for i in range(len(meta))]
    A = pd.DataFrame(rng.normal(0, .3, (40, len(meta))), index=[f"a{i}" for i in range(40)], columns=meta.index)
    B = pd.DataFrame(rng.normal(0, .3, (40, len(meta))), index=[f"b{i}" for i in range(40)], columns=meta.index)
    alt, t = (meta.group == "alt").to_numpy(), meta.day.to_numpy()
    for k in range(6):
        A.iloc[k] += 4 * alt * (t >= 1)
        B.iloc[k] += alt * np.clip((t - .5) * .35, 0, 8)
    pairs = pd.DataFrame({"a": [f"a{k}" for k in range(6)], "b": [f"b{k}" for k in range(6)]},
                         index=[f"p{k}" for k in range(6)])
    return A, B, meta, pairs


def test_point_estimates_follow_the_rule_of_the_call_on_an_uneven_grid():
    result = _run(*_uneven_design(), n_boot=500)
    assert (result.layer_order_call == "B later").all()
    np.testing.assert_equal(result.b_minus_a.to_numpy(), (result.change_point_b - result.change_point_a).to_numpy())
    assert (result.b_minus_a > 0).all()


def test_no_point_estimate_without_the_admitting_change_point(monkeypatch):
    def cp(Z, times, penalty):
        found = _change_point(Z, times, penalty)
        if Z.shape[0] == 40:                # the fit of a layer: feature 0 of each layer has no change point
            found = found.copy()
            found[0] = np.nan
        return found

    monkeypatch.setattr("kudirect.layerorder._change_point", cp)
    result = _run(*_design())
    assert result.loc["p0", "layer_order_call"] == "not tested"
    assert "no change point in layer A" in result.loc["p0", "layer_order_reason"]
    assert np.isnan(result.loc["p0", ["change_point_a", "change_point_b", "b_minus_a"]].astype(float)).all()
    assert result.loc["p1", ["change_point_a", "change_point_b"]].notna().all()


def test_penalty_point_estimate_uses_the_given_penalty(monkeypatch):
    points = []

    def cp(Z, times, penalty):
        found = _change_point(Z, times, penalty)
        if Z.shape[0] == 1:
            points.append((penalty, found[0]))
        return found

    monkeypatch.setattr("kudirect.layerorder._change_point", cp)
    result = _run(*_design(), draw_rule="penalty", change_point_penalty=2.)
    assert points and {penalty for penalty, _ in points} == {2.}
    tested = result.change_point_a.notna() | result.change_point_b.notna()
    found = [value for _, value in points]
    np.testing.assert_equal(result.loc[tested, ["change_point_a", "change_point_b"]].to_numpy().ravel(), found)


@pytest.mark.parametrize("penalty", [3.84, 2.])
def test_penalty_clear_pair_at_thirty_replicates(penalty):
    # A starts on the first sampled time point; B has a long zero segment. This
    # establishes that fixed-penalty draws can resolve a clear order at n=30.
    A, B, meta, pairs = _design(start_a=0, start_b=8, n_reps=30)
    result = _run(A, B, meta, pairs.iloc[:1], draw_rule="penalty", change_point_penalty=penalty)
    assert result.loc["p0", "change_point_a"] == 0
    assert result.loc["p0", "change_point_b"] == 8
    assert result.loc["p0", "layer_order_call"] == "B later"
    assert result.loc["p0", "layer_order_q"] < .05


def test_penalty_draws_without_change_count_against_order(monkeypatch):
    def cp(Z, times, penalty):
        return np.full(len(Z), np.nan) if len(Z) == 2000 else _change_point(Z, times, penalty)

    monkeypatch.setattr("kudirect.layerorder._change_point", cp)
    A, B, meta, pairs = _design()
    result = _run(A, B, meta, pairs.iloc[:1], draw_rule="penalty")
    assert np.isinf(result.loc["p0", "change_point_a_hi"])
    assert result.loc["p0", ["b_later_p", "b_earlier_p", "same_sampling_interval_p"]].eq(1).all()


@pytest.mark.parametrize("kwargs", [{"n_boot": 0}, {"fdr": 1}, {"min_reps": 1},
                                    {"draw_rule": "unknown"}, {"draw_threshold": 0},
                                    {"change_point_penalty": np.nan}, {"change_point_penalty": -1},
                                    {"second_col": "level", "second_control": 0, "second_intervention": 0}])
def test_invalid_arguments(kwargs):
    with pytest.raises(ValueError):
        _run(*_design(), **kwargs)
