"""Fig. 3c with and without the three vaccine placebo groups (GSE124533 CRC305A and CRC305C, GSE124689).

Input: <out>/mock/score_mock_draws_all_groups.tsv (score_values.py; per control group, repetition, value and
method: number of false calls `calls`, any call `any`; for the order also the directional calls), the rows of
score_mock_summary.tsv (the drawn bars), and the kuDIRECT files of each comparison for the units (features, time points).
For the 8 control groups (160 comparisons), for the 5 scored groups without the vaccine placebo groups (100 comparisons,
Fig. 3c) and for the 3 vaccine placebo groups alone (60 comparisons):
  share of comparisons with a false call, with the Bayesian cluster bootstrap interval of mock_intervals.py (Dirichlet
  weights of the control groups, 5,000 draws, default_rng(0) afresh per value and method, 2.5th and 97.5th percentile);
  per-feature false-call rate, pooled (all calls / all units) and as the mean over the control groups;
  kuDIRECT against the smallest other method of each value: smallest, tied (to 1e-9) or not smallest.
The 5-group shares and intervals are checked against score_mock_ci.tsv and score_mock_per_feature.tsv.
Writes <out>/additional/tables/mock_shares.tsv, mock_lowest.tsv, mock_by_group.tsv.
Usage: python -B mock_by_control_group.py"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from additional_common import *  # noqa: F401,F403
import table_order as TO  # noqa: E402

TP = "Time points with a difference"
M = pd.read_csv(os.path.join(MOCK, "score_mock_draws_all_groups.tsv"), sep="\t")
S = pd.read_csv(os.path.join(MOCK, "score_mock_summary.tsv"), sep="\t")
CI = pd.read_csv(os.path.join(MOCK, "score_mock_ci.tsv"), sep="\t")
PF = pd.read_csv(os.path.join(MOCK, "score_mock_per_feature.tsv"), sep="\t")
assert sorted(M.cid.unique()) == sorted(MOCK8)
drawn = set(map(tuple, S[["call", "method"]].to_numpy()))
U = {}
for g in MOCK8:
    for d in range(20):
        R = pd.read_csv(os.path.join(MOCK, g, f"kudirect_d{d}_test.tsv"), sep="\t", index_col=0, low_memory=False)
        U[(g, d)] = (len(R), sum(c.startswith("decl_") for c in R.columns))
M["features"] = [U[(c, d)][0] for c, d in zip(M.cid, M.draw)]
M["time_points"] = [U[(c, d)][1] for c, d in zip(M.cid, M.draw)]
M["units"] = np.where(M.call == TP, M.features * M.time_points, M.features)
SETS = {"8 control groups (with the vaccine placebo groups)": sorted(MOCK8), "5 control groups (without the vaccine placebo groups)": sorted(MOCK5),
        "3 vaccine placebo groups": sorted(VACCINE_GROUPS)}

rows, grow = [], []
for (call, m), g in TO.groups(M, ["call", "method"]):
    if (call, m) not in drawn:
        continue
    per = g.groupby("cid").agg(n=("any", "size"), k=("any", "sum"), calls=("calls", "sum"), units=("units", "sum"),
                               k_dir=("any_dir", lambda s: s.sum(min_count=1)),
                               calls_dir=("calls_dir", lambda s: s.sum(min_count=1)))
    assert (per.n == 20).all()
    for cid, r in per.iterrows():
        grow.append(dict(call=call, method=m, cid=cid, group=GROUP_LABEL[cid], vaccine_placebo=cid in VACCINE_GROUPS,
                         comparisons=int(r.n), with_call=int(r.k), share_pct=100 * r.k / r.n, false_calls=int(r.calls),
                         units=int(r.units), rate_pct=100 * r.calls / r.units,
                         with_directional_call=r.k_dir, directional_calls=r.calls_dir))
    for label, gs in SETS.items():
        p = per.loc[gs]
        pct, lo, hi = cluster_bootstrap((p.k / p.n).to_numpy())
        rg, rlo, rhi = cluster_bootstrap((p.calls / p.units).to_numpy())
        rows.append(dict(set=label, groups=len(gs), call=call, method=m, comparisons=int(p.n.sum()), with_call=int(p.k.sum()),
                         share_pct=pct, share_lo=lo, share_hi=hi, false_calls=int(p.calls.sum()), units=int(p.units.sum()),
                         rate_pooled_pct=100 * p.calls.sum() / p.units.sum(), rate_groupmean_pct=rg, rate_groupmean_lo=rlo,
                         rate_groupmean_hi=rhi, with_directional_call=p.k_dir.sum(min_count=1),
                         directional_calls=p.calls_dir.sum(min_count=1), boot=5000, seed=0))
P = pd.DataFrame(rows)
G = pd.DataFrame(grow)
# checks against the tables of the scored groups (Fig. 3c)
p8 = P[P.groups == 5].merge(CI, on=["call", "method"], validate="one_to_one").merge(
    PF[["call", "method", "rate_pooled", "rate_groupmean", "calls_total", "units_total"]], on=["call", "method"], validate="one_to_one")
assert len(p8) == len(S) == len(CI)
assert np.allclose(p8.share_pct, p8.pct) and np.allclose(p8.share_lo, p8.lo) and np.allclose(p8.share_hi, p8.hi)
assert np.allclose(p8.rate_pooled_pct, p8.rate_pooled) and np.allclose(p8.rate_groupmean_pct, p8.rate_groupmean)
assert (p8.false_calls == p8.calls_total).all() and (p8.units == p8.units_total).all()
print(f"5-group shares, intervals and per-feature rates equal the score tables in {len(p8)} of {len(S)} drawn bars")

lrow = []
for (label, call), g in P.groupby(["set", "call"], sort=False):
    g = g.set_index("method")
    if "kuDIRECT" not in g.index:
        continue
    for scale, col in (("share of comparisons with a false call", "share_pct"), ("per-feature rate, pooled", "rate_pooled_pct"),
                       ("per-feature rate, mean over control groups", "rate_groupmean_pct")):
        d = g.loc["kuDIRECT", col]
        o = g.drop(index="kuDIRECT")[col]
        lo_ = o.min()
        status = "smallest" if d < lo_ - 1e-9 else ("tied with the smallest" if abs(d - lo_) <= 1e-9 else "not smallest")
        lrow.append(dict(set=label, call=call, scale=scale, kuDIRECT=d, smallest_other=lo_,
                         smallest_other_method=",".join(o.index[np.isclose(o, lo_, rtol=0, atol=1e-9)]), status=status,
                         methods_below_kuDIRECT=",".join(f"{k} ({v:.4g})" for k, v in o[o < d - 1e-9].sort_values().items())))
L = pd.DataFrame(lrow)
write_tsv(P, "mock_shares.tsv")
write_tsv(L, "mock_lowest.tsv")
write_tsv(G, "mock_by_group.tsv")
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30); pd.set_option("display.max_rows", 500)
k = P[P.method == "kuDIRECT"]
print(k[["set", "call", "comparisons", "with_call", "share_pct", "share_lo", "share_hi", "rate_pooled_pct", "rate_groupmean_pct"]].round(3).to_string(index=False))
print(L[L.scale.str.startswith("share")].round(3).to_string(index=False))
print(L[~L.scale.str.startswith("share") & L.set.str.startswith("5")].round(4).to_string(index=False))
print(G[(G.method == "kuDIRECT") & (G.call == "Divergence at any time point")][["group", "with_call", "false_calls"]].to_string(index=False))
print(P[(P.groups == 5)][["call", "method", "with_call", "share_pct", "share_lo", "share_hi"]].round(2).to_string(index=False))
print(P[(P.groups == 3)][["call", "method", "with_call", "false_calls"]].to_string(index=False))
