"""The mock comparisons of Fig. 3c on two scales, with the concentration
of the false calls, for the Source Data and Supplementary Method 2.

Input: out/mock/score_mock_draws.tsv (score_values.py: per control group cid, repetition, value and method the
number of features called, `calls`, and whether any was called, `any`; the 5 scored control groups, 20 repetitions each,
100 comparisons; the three vaccine placebo groups are not scored, scope.py) and the kuDIRECT files out/mock/<cid>/kudirect_d<d>_test.tsv (the
features of a comparison, every method is scored on these features, and its time points, the decl_ columns).
Every call between two halves of one control group is false.
  share of comparisons with a call   the statistic drawn in Fig. 3c (pct, as score_mock_summary.tsv, checked).
  per-feature rate                    false calls / units, units = features (features x time points for the time points
                                      with a difference). rate_pooled = all calls / all units; rate_groupmean = the mean over
                                      the control groups of each group's calls / units over its 20 comparisons.
  intervals                           Bayesian cluster bootstrap over the control groups as mock_intervals.py: 5,000 draws,
                                      numpy default_rng(0) started afresh for every (value, method), 2.5th and 97.5th
                                      percentile of the Dirichlet-weighted mean of the group values.
  paired differences                  kuDIRECT minus method on both scales, the same group weights (default_rng(0)
                                      afresh per value).
  lowest                              kuDIRECT against the lowest other method of the value on each scale: lowest, tied
                                      (equal to 1e-9) or not lowest.
  concentration                       per value and method: all false calls, comparisons with a call, the largest
                                      comparison, the share of the calls in the 3 and the 10 comparisons with most
                                      calls, the median calls of a comparison with a call, the control group with most
                                      calls and its share; per control group the comparisons with a call (of 20) and the
                                      calls.
Writes out/mock/score_mock_per_feature.tsv, score_mock_paired.tsv, score_mock_lowest.tsv,
score_mock_concentration.tsv and score_mock_by_group.tsv. Run after score_values.py and mock_intervals.py."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.environ["HELDOUT_LIB"])
import scope as SC  # noqa: E402
import table_order as TO  # noqa: E402

MOCK = os.path.join(os.environ["HELDOUT_OUT"], "mock")
BOOT, SEED = 5000, 0
TP = "Time points with a difference"

M = pd.read_csv(os.path.join(MOCK, "score_mock_draws.tsv"), sep="\t")
S = pd.read_csv(os.path.join(MOCK, "score_mock_summary.tsv"), sep="\t")
CI = pd.read_csv(os.path.join(MOCK, "score_mock_ci.tsv"), sep="\t")
groups = sorted(M.cid.unique())
assert len(groups) == SC.N_MOCK_GROUPS and all(SC.is_scored_mock(g) for g in groups)
U = {}
for g in groups:
    for d in range(20):
        R = pd.read_csv(os.path.join(MOCK, g, f"kudirect_d{d}_test.tsv"), sep="\t", index_col=0)
        U[(g, d)] = (len(R), sum(c.startswith("decl_") for c in R.columns))
M["features"] = [U[(c, d)][0] for c, d in zip(M.cid, M.draw)]
M["time_points"] = [U[(c, d)][1] for c, d in zip(M.cid, M.draw)]
M["units"] = np.where(M.call == TP, M.features * M.time_points, M.features)


def boot_mean(x, seed=SEED):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    w = rng.dirichlet(np.ones(len(x)), size=BOOT)
    s = w @ x
    return float(x.mean()), float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))


rows = []
for (call, m), g in TO.groups(M, ["call", "method"]):
    per = g.groupby("cid").agg(n=("any", "size"), any=("any", "mean"), calls=("calls", "sum"), units=("units", "sum"))
    per = per.reindex(groups)
    assert (per.n == 20).all(), (call, m)
    pct, plo, phi = (100 * v for v in boot_mean(per["any"].to_numpy()))
    rg, rlo, rhi = (100 * v for v in boot_mean((per.calls / per.units).to_numpy()))
    rows.append(dict(call=call, method=m, groups=len(groups), comparisons=len(g), with_call=int(g["any"].sum()), pct=pct,
                     pct_lo=plo, pct_hi=phi, calls_total=int(g.calls.sum()), units_total=int(g.units.sum()),
                     features_per_comparison=float(g.features.mean()),
                     rate_pooled=100 * g.calls.sum() / g.units.sum(), rate_groupmean=rg, rate_lo=rlo, rate_hi=rhi,
                     calls_per_comparison=float(g.calls.mean()),
                     calls_per_positive_comparison=float(g.calls.sum() / max(1, g["any"].sum())), boot=BOOT, seed=SEED))
P = pd.DataFrame(rows)
# the share and its interval equal the summary and mock_intervals.py (same rows, same bootstrap)
chk = P.merge(S[["call", "method", "with_call", "pct_with_call", "calls_per_comparison"]], on=["call", "method"],
              suffixes=("", "_summary")).merge(CI[["call", "method", "lo", "hi", "groups"]], on=["call", "method"],
                                               suffixes=("", "_ci"))
assert len(chk) == len(P) == len(S) == len(CI)
assert np.allclose(chk.pct.round(1), chk.pct_with_call) and np.allclose(chk.pct_lo, chk.lo) and np.allclose(chk.pct_hi, chk.hi)
assert (chk.with_call == chk.with_call_summary).all() and (chk.groups == chk.groups_ci).all()
assert np.allclose(chk.calls_per_comparison, chk.calls_per_comparison_summary)
P.to_csv(os.path.join(MOCK, "score_mock_per_feature.tsv"), sep="\t", index=False)

prow, lrow = [], []
for call, g in M.groupby("call"):
    per = {m: gg.groupby("cid").agg(any=("any", "mean"), calls=("calls", "sum"), units=("units", "sum")).reindex(groups)
           for m, gg in TO.groups(g, "method")}
    if "kuDIRECT" not in per:
        continue
    rng = np.random.default_rng(SEED)
    w = rng.dirichlet(np.ones(len(groups)), size=BOOT)
    dA, dR = per["kuDIRECT"]["any"].to_numpy(), (per["kuDIRECT"].calls / per["kuDIRECT"].units).to_numpy()
    for m, p in per.items():
        if m == "kuDIRECT":
            continue
        mA, mR = p["any"].to_numpy(), (p.calls / p.units).to_numpy()
        da, dr = 100 * ((w @ dA) - (w @ mA)), 100 * ((w @ dR) - (w @ mR))
        prow.append(dict(call=call, method=m, diff_share=100 * (dA.mean() - mA.mean()), diff_share_lo=np.percentile(da, 2.5),
                         diff_share_hi=np.percentile(da, 97.5), diff_rate=100 * (dR.mean() - mR.mean()),
                         diff_rate_lo=np.percentile(dr, 2.5), diff_rate_hi=np.percentile(dr, 97.5),
                         groups_kudirect_higher_rate=int((dR > mR + 1e-12).sum()),
                         groups_kudirect_lower_rate=int((dR < mR - 1e-12).sum())))
    gp = P[P.call == call].set_index("method")
    for scale, col in (("share of comparisons with a call", "pct"), ("per-feature rate, pooled", "rate_pooled"),
                       ("per-feature rate, mean over control groups", "rate_groupmean")):
        d = gp.loc["kuDIRECT", col]
        o = gp.drop(index="kuDIRECT")[col]
        lo_ = o.min()
        status = "lowest" if d < lo_ - 1e-9 else ("tied" if abs(d - lo_) <= 1e-9 else "not lowest")
        lrow.append(dict(call=call, scale=scale, kuDIRECT=d, lowest_other=lo_,
                         lowest_other_method=",".join(o.index[np.isclose(o, lo_, rtol=0, atol=1e-9)]), status=status))
pd.DataFrame(prow).to_csv(os.path.join(MOCK, "score_mock_paired.tsv"), sep="\t", index=False)
L = pd.DataFrame(lrow)
L.to_csv(os.path.join(MOCK, "score_mock_lowest.tsv"), sep="\t", index=False)

crow, grow = [], []
for (call, m), g in TO.groups(M, ["call", "method"]):
    c = np.sort(g.calls.to_numpy())[::-1]
    tot = int(c.sum())
    byg = g.groupby("cid").agg(with_call=("any", "sum"), calls=("calls", "sum"))
    crow.append(dict(call=call, method=m, calls_total=tot, comparisons_with_call=int((c > 0).sum()),
                     largest_comparison=int(c[0]), top3_calls=int(c[:3].sum()), top10_calls=int(c[:10].sum()),
                     top3_share=100 * c[:3].sum() / tot if tot else np.nan,
                     top10_share=100 * c[:10].sum() / tot if tot else np.nan,
                     median_calls_positive=float(np.median(c[c > 0])) if tot else np.nan,
                     groups_with_call=int((byg.with_call > 0).sum()),
                     largest_group=byg.calls.idxmax() if tot else "",
                     largest_group_share=100 * byg.calls.max() / tot if tot else np.nan))
    for cid, r in byg.iterrows():
        grow.append(dict(call=call, method=m, cid=cid, comparisons=20, with_call=int(r.with_call), calls=int(r.calls),
                         share_of_method_calls=100 * r.calls / tot if tot else np.nan))
pd.DataFrame(crow).to_csv(os.path.join(MOCK, "score_mock_concentration.tsv"), sep="\t", index=False)
pd.DataFrame(grow).to_csv(os.path.join(MOCK, "score_mock_by_group.tsv"), sep="\t", index=False)
pd.set_option("display.width", 250)
print(P[["call", "method", "with_call", "pct", "pct_lo", "pct_hi", "rate_pooled", "rate_groupmean", "rate_lo", "rate_hi",
         "calls_per_positive_comparison"]].round(3).to_string(index=False))
print(L.round(4).to_string(index=False))
print(pd.DataFrame(crow).round(1).to_string(index=False))
