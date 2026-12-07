"""Supplementary Fig. 3 (per data set), aggregated by sums over the 20 repetitions,
with the minimum of checked calls per repetition for a dot.

Input: out/heldout/values_draws.tsv (score_values.py; per contrast, split, value and method: n returned, right
(reproduced), wrong (contradicted)) of the 12 analysed contrasts (scope.py). Per value, method and data set (GSE):
  n, right, wrong          sums over the 20 splits and over the contrasts of the data set
  checked                  right + wrong (the calls the held-out half decided)
  checked_per_repetition   checked / 20 (the calls of all contrasts of the data set checked in one repetition, averaged
                           over the 20 repetitions)
  precision                100 x right / checked (NaN without a checked call); the precision of all checked calls of
                           the 20 repetitions, the aggregation of Fig. 3a and of the definition of precision
  mark                     dot              checked_per_repetition >= MIN_CHECKED (10): a dot at the precision
                           below minimum    0 < checked_per_repetition < 10: no dot
                           no checked call  values returned (n > 0) but none checked
                           no value         no value returned in any split (n = 0)
The same sums from values_by_contrast.tsv (the per-contrast table the per-series recipe reads) are checked against these.
Highest or tied: in every (value, data set) cell in which kuDIRECT has a dot, kuDIRECT is highest or tied
when its precision is at least the precision of every other method with a dot in the cell (no other dot: highest).
Writes out/heldout/precision_per_dataset.tsv and out/heldout/precision_highest_or_tied.tsv. Run after score_values.py."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.environ["HELDOUT_LIB"])
import scope as SC  # noqa: E402
import table_order as TO  # noqa: E402

ROOT = os.path.join(os.environ["HELDOUT_OUT"], "heldout")
MIN_CHECKED = 10.0
REPS = 20
CALLS = ["Divergence at any time point", "Time points with a difference", "Pre-existing difference", "Divergence time",
         "Onset time", "Order of onset and divergence", "Difference transient or persistent",
         "Response back to baseline or sustained"]

D = pd.read_csv(os.path.join(ROOT, "values_draws.tsv"), sep="\t")
assert set(D.cid) == {c for c in D.cid.unique() if SC.is_analysed(c)} and D.cid.nunique() == SC.N_ANALYSED
assert D.groupby(["cid", "call", "method"]).draw.nunique().eq(REPS).all()
D["gse"] = D.cid.str.split("_").str[0]
assert D.gse.nunique() == SC.N_DATASETS
F = TO.groups(D, ["call", "method", "gse"]).agg(contrasts=("cid", "nunique"), n=("n", "sum"), right=("right", "sum"),
                                             wrong=("wrong", "sum")).reset_index()
# the recipe's source: values_by_contrast.tsv summed over the contrasts of a data set gives the same counts
B = pd.read_csv(os.path.join(ROOT, "values_by_contrast.tsv"), sep="\t")
B["gse"] = B.cid.str.split("_").str[0]
BB = TO.groups(B, ["call", "method", "gse"])[["n", "right", "wrong"]].sum().reset_index()
chk = F.merge(BB, on=["call", "method", "gse"], suffixes=("", "_bycid"), validate="one_to_one")
assert len(chk) == len(F) == len(BB)
for c in ("n", "right", "wrong"):
    assert np.array_equal(chk[c].to_numpy(float), chk[c + "_bycid"].to_numpy(float)), c
F["splits"] = REPS
F["checked"] = F.right + F.wrong
F["checked_per_repetition"] = F.checked / REPS
F["precision"] = np.where(F.checked > 0, 100 * F.right / F.checked.where(F.checked > 0), np.nan)
F["min_checked_per_repetition"] = MIN_CHECKED
F["mark"] = np.select([F.checked_per_repetition >= MIN_CHECKED, F.checked > 0, F.n > 0],
                      ["dot", "below minimum", "no checked call"], "no value")
F["call"] = pd.Categorical(F.call, CALLS, ordered=True)
F = TO.sort(F, ["call", "gse", "method"]).reset_index(drop=True)
F["call"] = F.call.astype(str)
cols = ["call", "method", "gse", "contrasts", "splits", "n", "right", "wrong", "checked", "checked_per_repetition",
        "precision", "min_checked_per_repetition", "mark"]
F[cols].to_csv(os.path.join(ROOT, "precision_per_dataset.tsv"), sep="\t", index=False)

rows = []
for (call, gse), g in F.groupby(["call", "gse"], sort=False):
    g = g.set_index("method")
    if "kuDIRECT" not in g.index:
        continue
    d = g.loc["kuDIRECT"]
    oth = g.drop(index="kuDIRECT")
    od = oth[oth["mark"] == "dot"]
    best = od.precision.max() if len(od) else np.nan
    bm = ",".join(od.index[np.isclose(od.precision, best)]) if len(od) else ""
    rows.append(dict(call=call, gse=gse, kudirect_mark=d["mark"], kudirect_precision=d.precision,
                     kudirect_checked_per_repetition=d.checked_per_repetition, other_dots=len(od),
                     best_other_precision=best, best_other_method=bm,
                     highest_or_tied=(bool(not np.isfinite(best) or d.precision >= best - 1e-9)
                                      if d["mark"] == "dot" else np.nan)))
H = pd.DataFrame(rows)
H.to_csv(os.path.join(ROOT, "precision_highest_or_tied.tsv"), sep="\t", index=False)
dots = H[H.kudirect_mark == "dot"]
pd.set_option("display.width", 250)
print(F.groupby("mark").size().to_string())
print(H.to_string(index=False))
print(f"kuDIRECT highest or tied in {int(dots.highest_or_tied.sum())} of {len(dots)} cells with a kuDIRECT dot "
      f"({len(H)} value x data set cells, {SC.N_DATASETS} data sets)")
