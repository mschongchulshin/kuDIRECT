"""Smaller items of the held-out analysis.

A  Held-out test of effect modification (Fig. 3b): per data set, contrast, value and method the calls returned, the calls
   the held-out half checked (reproduced + contradicted), the share not checked and the precision, summed over the 20
   divisions of <out>/effect_modification/results_by_split.tsv (checked against results.tsv). GSE26600: checked calls of
   every value and method.
B  Mock comparisons: per-feature false-call rate of kuDIRECT, pooled against the mean over the control groups, per
   control group (from <out>/additional/tables/mock_by_group.tsv and mock_shares.tsv; run mock_by_control_group.py first).
C  Sensitivity without the log-ratio arrays: pooled precision of kuDIRECT
   per value without GSE42641 (GSE26400, the other log-ratio data set, is not analysed), from values_draws.tsv.
Writes <out>/additional/tables/effect_modification_checked.tsv, mock_rates_by_group.tsv, without_gse42641.tsv.
Usage: python -B smaller_items.py"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from additional_common import *  # noqa: F401,F403

VAL = {"difference_changed_call": "Difference changed by a second intervention",
       "changed_difference_time_call": "Time points of the changed difference",
       "peak_time_call": "Peak time of the difference changed", "size_changed_call": "Size of the difference changed"}
CON = {"GSE71766_flu_by_rv": "influenza first (influenza with against without RV16)",
       "GSE71766_rv_by_flu": "RV16 first (RV16 with against without influenza)", "GSE26600_mam_by_mgmt": "MAM by Mgmt genotype"}
# ---- A
B = pd.read_csv(os.path.join(EFFECT_MODIFICATION, "results_by_split.tsv"), sep="\t")
R = pd.read_csv(os.path.join(EFFECT_MODIFICATION, "results.tsv"), sep="\t")
assert B.groupby(["contrast", "method", "value"]).draw.nunique().eq(20).all()
A = B.groupby(["series", "contrast", "value", "method"], sort=False)[["returned", "reproduced", "contradicted"]].sum().reset_index()
A["checked"] = A.reproduced + A.contradicted
A["not_checked"] = A.returned - A.checked
A["not_checked_pct"] = 100 * A.not_checked / A.returned.where(A.returned > 0)
A["checked_per_repetition"] = A.checked / 20
A["returned_per_repetition"] = A.returned / 20
A["precision"] = 100 * A.reproduced / A.checked.where(A.checked > 0)
ck = A.merge(R, on=["series", "contrast", "value", "method"], suffixes=("", "_scored"), validate="one_to_one")
assert len(ck) == len(A) == len(R)
assert (ck.reproduced == ck.reproduced_scored).all() and (ck.contradicted == ck.contradicted_scored).all()
assert np.allclose(ck.returned_per_repetition, ck.returned_per_split) and np.allclose(ck.checked_per_repetition, ck.checked_per_split)
A.insert(2, "contrast_label", A.contrast.map(CON))
A["value"] = A.value.map(VAL)
A["mark"] = np.where(A.checked_per_repetition >= 10, "dot", np.where(A.checked > 0, "below minimum", np.where(A.returned > 0, "no checked call", "no value")))
write_tsv(A, "effect_modification_checked.tsv")
# design of GSE71766 (arrays per cell, analysed and held out)
sp = pd.read_csv(os.path.join(EFFECT_MODIFICATION, "GSE71766_flu_by_rv", "splits.tsv"), sep="\t")
me = pd.read_csv(os.path.join(EFFECT_MODIFICATION, "GSE71766_flu_by_rv", "meta.tsv"), sep="\t")
print("GSE71766 meta columns", list(me.columns), "arrays", len(me), "; split columns", list(sp.columns))
print(sp[sp.draw == 0].half.value_counts().to_dict() if "half" in sp.columns else sp.head().to_string())

# ---- B
G = pd.read_csv(os.path.join(TAB, "mock_by_group.tsv"), sep="\t")
g = G[G.method == "kuDIRECT"][["call", "group", "vaccine_placebo", "comparisons", "with_call", "false_calls", "units", "rate_pct"]]
write_tsv(g, "mock_rates_by_group.tsv")

# ---- C
D = pd.read_csv(os.path.join(HELDOUT, "values_draws.tsv"), sep="\t")
D = D[D.method == "kuDIRECT"]
rows = []
for call, x in D.groupby("call", sort=False):
    for label, y in (("all 12 contrasts", x), ("without GSE42641 (11 contrasts)", x[x.cid != "GSE42641_h1n1"])):
        r, w = int(y.right.sum()), int(y.wrong.sum())
        rows.append(dict(call=call, set=label, reproduced=r, contradicted=w, precision=100 * r / (r + w) if r + w else np.nan))
Cc = pd.DataFrame(rows)
write_tsv(Cc, "without_gse42641.tsv")
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(A[["series", "contrast_label", "value", "method", "returned", "checked", "not_checked_pct", "precision", "mark"]].round(2).to_string(index=False))
print(g[g.call == "Time points with a difference"].round(4).to_string(index=False))
print(Cc.round(2).to_string(index=False))
