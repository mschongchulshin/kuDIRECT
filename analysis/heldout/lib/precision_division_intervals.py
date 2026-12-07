"""Supplementary Fig. 3 and Fig. 3a: the absolute precision of every cell, with an interval over the 20 divisions.

Input: <out>/heldout/values_draws.tsv (per contrast, division, value and method: values returned
n, reproduced `right`, contradicted `wrong`), precision_per_dataset.tsv, precision_highest_or_tied.tsv, base_rate_draws.tsv
and precision_pooled_ci.tsv (the rows of Fig. 3a; checked here, not copied).
Per value, method and data set (the cells of Supplementary Fig. 3; a data set sums its contrasts):
  the sums over the 20 divisions, checked calls per repetition, precision, mark (dot from 10 checked calls per repetition),
  as precision_per_dataset.py (checked against its table);
  interval over the divisions: Bayesian bootstrap, the 20 divisions weighted 2,000 times by Dirichlet(1, ..., 1) draws (numpy
  default_rng(1), started afresh for every cell; a division carries all contrasts of the data set), the precision of a draw is
  the weighted sum of reproduced over the weighted sum of checked calls, the interval is the 2.5th and 97.5th percentile of the resamples with a
  checked call; the number of resamples without a checked call is given;
  the division with most checked calls and its share of the checked calls, the divisions with a checked call.
Pooled over the 12 contrasts (the values of Fig. 3a): sums, precision, the same interval over divisions, the
base rate, and which methods have the highest precision of each value.
Writes <out>/additional/tables/precision_cells.tsv (all methods), precision_kudirect.tsv, precision_summary.tsv, pooled.tsv.
Usage: python -B precision_division_intervals.py"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from additional_common import *  # noqa: F401,F403
import table_order as TO  # noqa: E402

MIN_CHECKED, REPS, BOOT, SEED = 10.0, 20, 2000, 1
CALLS = ["Divergence at any time point", "Time points with a difference", "Pre-existing difference", "Divergence time",
         "Onset time", "Order of onset and divergence", "Difference transient or persistent",
         "Response back to baseline or sustained"]
LABEL = {"Divergence at any time point": "Divergence", "Time points with a difference": "Time points with a difference",
         "Pre-existing difference": "Pre-existing difference", "Divergence time": "Divergence time", "Onset time": "Onset time",
         "Order of onset and divergence": "Order of onset and divergence",
         "Difference transient or persistent": "Difference transient or persistent",
         "Response back to baseline or sustained": "Response back to baseline or sustained"}

D = pd.read_csv(os.path.join(HELDOUT, "values_draws.tsv"), sep="\t")
assert sorted(D.cid.unique()) == sorted(CIDS12)
assert D.groupby(["cid", "call", "method"]).draw.nunique().eq(REPS).all()
D["gse"] = D.cid.map(gse)


def division_interval(g):
    """g: rows of one cell (all contrasts and divisions). Sums per division, then the bootstrap over divisions."""
    per = g.groupby("draw")[["right", "wrong"]].sum().reindex(range(REPS), fill_value=0)
    r, w = per.right.to_numpy(float), per.wrong.to_numpy(float)
    chk = r + w
    rng = np.random.default_rng(SEED)
    w = rng.dirichlet(np.ones(REPS), size=BOOT)          # Bayesian bootstrap: Dirichlet(1, ..., 1) weights of the divisions
    R, C = w @ r, w @ chk
    ok = C > 0
    lo, hi = (np.percentile(100 * R[ok] / C[ok], [2.5, 97.5]) if ok.any() else (np.nan, np.nan))
    top = int(np.argmax(chk))
    return dict(division_lo=lo, division_hi=hi, resamples_without_checked_call=int((~ok).sum()),
                divisions_with_checked_call=int((chk > 0).sum()), largest_division=top,
                largest_division_checked=int(chk[top]),
                largest_division_share_pct=100 * chk[top] / chk.sum() if chk.sum() else np.nan,
                precision_without_largest_division=(100 * (r.sum() - r[top]) / (chk.sum() - chk[top])
                                                    if chk.sum() - chk[top] > 0 else np.nan))


rows = []
for (call, m, g_), g in TO.groups(D, ["call", "method", "gse"]):
    n, r, w = int(g.n.sum()), int(g.right.sum()), int(g.wrong.sum())
    cpr = (r + w) / REPS
    rec = dict(call=call, value=LABEL[call], method=m, gse=g_, contrasts=g.cid.nunique(), divisions=REPS, returned=n,
               reproduced=r, contradicted=w, checked=r + w, checked_per_repetition=cpr,
               precision=100 * r / (r + w) if r + w else np.nan,
               mark="dot" if cpr >= MIN_CHECKED else ("below minimum" if r + w > 0 else ("no checked call" if n > 0 else "no value")))
    rec.update(division_interval(g))
    rows.append(rec)
F = pd.DataFrame(rows)
F["call"] = pd.Categorical(F.call, CALLS, ordered=True)
F = TO.sort(F, ["call", "gse", "method"]).reset_index(drop=True)
F["call"] = F.call.astype(str)
# check against the per-data-set table of the figure
P = pd.read_csv(os.path.join(HELDOUT, "precision_per_dataset.tsv"), sep="\t")
ck = F.merge(P, on=["call", "method", "gse"], suffixes=("", "_scored"), validate="one_to_one")
assert len(ck) == len(F) == len(P)
assert (ck.returned == ck.n).all() and (ck.reproduced == ck.right).all() and (ck.contradicted == ck.wrong).all()
assert (ck["mark"] == ck["mark_scored"]).all() and np.allclose(ck.precision, ck.precision_scored, equal_nan=True)
print(f"{len(F)} cells equal the precision_per_dataset.tsv (counts, precision, mark)")

# highest or tied among the dots of a cell (precision_per_dataset.py rule), every method
best = F[F["mark"] == "dot"].groupby(["call", "gse"]).precision.max().rename("best_dot_precision")
F = F.merge(best, on=["call", "gse"], how="left")
oth = (F[(F["mark"] == "dot") & (F.method != "kuDIRECT")].sort_values("precision", ascending=False)
       .groupby(["call", "gse"]).agg(best_other_precision=("precision", "first"), best_other_method=("method", "first"),
                                     other_dots=("method", "size")))
F = F.merge(oth, on=["call", "gse"], how="left")
F["highest_or_tied"] = np.where(F["mark"] == "dot", F.precision >= F.best_dot_precision - 1e-9, np.nan)
K = F[F.method == "kuDIRECT"].copy()
H = pd.read_csv(os.path.join(HELDOUT, "precision_highest_or_tied.tsv"), sep="\t")
hk = K.merge(H, on=["call", "gse"], validate="one_to_one")
dots = hk[hk["mark"] == "dot"]
assert (dots.highest_or_tied_x.astype(bool) == dots.highest_or_tied_y.astype(bool)).all() and len(dots) == int((H.kudirect_mark == "dot").sum())
write_tsv(F, "precision_cells.tsv")
write_tsv(K, "precision_kudirect.tsv")

kd = K[K["mark"] == "dot"]
srow = [dict(item="kuDIRECT cells with a dot", value=len(kd)),
        dict(item="kuDIRECT cells without a dot (below minimum / no checked call / no value)",
             value="{} / {} / {}".format(*(int((K["mark"] == x).sum()) for x in ("below minimum", "no checked call", "no value")))),
        dict(item="lowest precision of a kuDIRECT dot", value=kd.precision.min()),
        dict(item="highest precision of a kuDIRECT dot", value=kd.precision.max()),
        dict(item="kuDIRECT dots below 60%", value=int((kd.precision < 60).sum())),
        dict(item="kuDIRECT dots highest or tied", value=int(kd.highest_or_tied.sum())),
        dict(item="kuDIRECT dots highest or tied and below 60%", value=int(((kd.precision < 60) & (kd.highest_or_tied == 1)).sum())),
        dict(item="kuDIRECT dots highest or tied: lowest precision at or above 60%",
             value=kd[(kd.precision >= 60) & (kd.highest_or_tied == 1)].precision.min()),
        dict(item="other methods: dots", value=int(((F.method != "kuDIRECT") & (F["mark"] == "dot")).sum())),
        dict(item="other methods: crosses (below minimum)", value=int(((F.method != "kuDIRECT") & (F["mark"] == "below minimum")).sum())),
        dict(item="other methods: crosses (no checked call)", value=int(((F.method != "kuDIRECT") & (F["mark"] == "no checked call")).sum())),
        dict(item="other methods: no value returned", value=int(((F.method != "kuDIRECT") & (F["mark"] == "no value")).sum()))]
for _, r in kd.sort_values("precision").iterrows():
    srow.append(dict(item=f"kuDIRECT dot: {r.value}, {r.gse}",
                     value=f"{r.precision:.2f}% ({r.reproduced}/{r.checked}; divisions {r.division_lo:.1f}-{r.division_hi:.1f}%; "
                           f"{'highest or tied' if r.highest_or_tied == 1 else 'not highest: ' + str(r.best_other_method) + ' ' + format(r.best_other_precision, '.2f')}; "
                           f"largest division {r.largest_division_share_pct:.0f}% of checked)"))
write_tsv(pd.DataFrame(srow), "precision_summary.tsv")

# pooled over the 12 contrasts
PC = pd.read_csv(os.path.join(HELDOUT, "precision_pooled_ci.tsv"), sep="\t")
BR = pd.read_csv(os.path.join(HELDOUT, "base_rate_draws.tsv"), sep="\t")
BR = BR[BR.cid.isin(CIDS12)]
prow = []
for (call, m), g in TO.groups(D, ["call", "method"]):
    f = PC[(PC.call == call) & (PC.method == m)]
    if f.empty:                      # the cell is not complete (a method without all runs) and is not drawn
        continue
    r, w = int(g.right.sum()), int(g.wrong.sum())
    rec = dict(call=call, value=LABEL[call], method=m, returned=int(g.n.sum()), reproduced=r, contradicted=w, checked=r + w,
               precision=100 * r / (r + w) if r + w else np.nan, contrast_lo=float(f.lo.iloc[0]), contrast_hi=float(f.hi.iloc[0]))
    assert abs(round(rec["precision"], 2) - float(f.precision.iloc[0])) < 0.011 and r == int(f.right.iloc[0]) and w == int(f.wrong.iloc[0]), (call, m)
    rec.update(division_interval(g))
    b = BR[BR.call == call]
    rec["base_rate"] = 100 * b.right.sum() / (b.right.sum() + b.wrong.sum()) if len(b) else np.nan
    prow.append(rec)
PP = pd.DataFrame(prow)
PP["best_precision"] = PP.groupby("call").precision.transform("max")
PP["highest_or_tied"] = PP.precision >= PP.best_precision - 1e-9
PP["tied_with"] = [",".join(sorted(PP[(PP.call == c) & (PP.method != m) & np.isclose(PP.precision, p, rtol=0, atol=1e-9)].method))
                   for c, m, p in zip(PP.call, PP.method, PP.precision)]
PP["call"] = pd.Categorical(PP.call, CALLS, ordered=True)
PP = TO.sort(PP, ["call", "method"])
PP["call"] = PP.call.astype(str)
write_tsv(PP, "pooled.tsv")
pd.set_option("display.width", 280); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 400)
print(pd.DataFrame(srow).to_string(index=False))
print(K[["value", "gse", "mark", "checked_per_repetition", "precision", "division_lo", "division_hi",
         "resamples_without_checked_call", "largest_division", "largest_division_share_pct", "highest_or_tied"]].round(2).to_string(index=False))
print(PP[PP.method == "kuDIRECT"][["value", "reproduced", "contradicted", "precision", "contrast_lo", "contrast_hi", "division_lo",
                                   "division_hi", "base_rate", "highest_or_tied", "tied_with"]].round(2).to_string(index=False))
print(PP[PP.highest_or_tied][["value", "method", "precision"]].round(2).to_string(index=False))
