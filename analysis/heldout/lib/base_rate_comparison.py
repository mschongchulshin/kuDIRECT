"""Every value and method of Fig. 3a against the base rate,
for the Source Data and the text.

Input: out/heldout/values_draws.tsv and out/heldout/base_rate_draws.tsv (rows of the 12 analysed contrasts of scope.py) and
out/heldout/precision_pooled_ci.tsv (score_values.py: pooled precision with its 95% interval). Per value and method:
precision, 95% interval, checked and reproduced calls per repetition, the base rate of the value with its interval,
whether the method's 95% interval lies above the base rate (lower bound > base rate), and the paired difference
precision minus base rate with its 95% interval on the same 2,000 Dirichlet weightings of the contrasts as score_values.py
(numpy default_rng(20261026)), with the share of resamples at or below 0.
Writes out/heldout/precision_vs_base_rate.tsv. Run after score_values.py."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.environ["HELDOUT_LIB"])
import scope as SC  # noqa: E402

ROOT = os.path.join(os.environ["HELDOUT_OUT"], "heldout")
D = pd.read_csv(os.path.join(ROOT, "values_draws.tsv"), sep="\t")
BR = pd.read_csv(os.path.join(ROOT, "base_rate_draws.tsv"), sep="\t")
PC = pd.read_csv(os.path.join(ROOT, "precision_pooled_ci.tsv"), sep="\t").set_index(["call", "method"])
assert D.cid.nunique() == SC.N_ANALYSED
BR = BR[BR.cid.isin(set(D.cid))]
cols = ["cid", "draw", "call", "method", "right", "wrong"]
C = pd.concat([D[cols], BR[cols]]).groupby(["call", "method", "cid"])[["right", "wrong"]].sum()
cids = sorted(D.cid.unique())
IDX = np.random.default_rng(20261026).dirichlet(np.ones(len(cids)), size=2000)


def arr(call, m):
    g = C.loc[(call, m)].reindex(cids).fillna(0)
    return g.right.to_numpy(float), g.wrong.to_numpy(float)


rows = []
for call in PC.index.get_level_values(0).unique():
    Rb, Wb = arr(call, "base rate")
    rb, wb = (IDX @ Rb), (IDX @ Wb)
    base = 100 * Rb.sum() / (Rb.sum() + Wb.sum())
    for m in [x for (c, x) in PC.index if c == call and x != "base rate"]:
        R1, W1 = arr(call, m)
        r1, w1 = (IDX @ R1), (IDX @ W1)
        ok = (r1 + w1 > 0) & (rb + wb > 0)
        diff = 100 * r1[ok] / (r1[ok] + w1[ok]) - 100 * rb[ok] / (rb[ok] + wb[ok])
        prec = 100 * R1.sum() / (R1.sum() + W1.sum())
        assert abs(round(prec, 2) - PC.loc[(call, m), "precision"]) < 0.0051, (call, m)
        rows.append(dict(call=call, method=m, precision=prec, lo=PC.loc[(call, m), "lo"], hi=PC.loc[(call, m), "hi"],
                         checked_per_repetition=(R1.sum() + W1.sum()) / 20, reproduced_per_repetition=R1.sum() / 20,
                         base_rate=base, base_lo=PC.loc[(call, "base rate"), "lo"], base_hi=PC.loc[(call, "base rate"), "hi"],
                         interval_above_base_rate=bool(PC.loc[(call, m), "lo"] > base), diff_vs_base=prec - base,
                         diff_lo=np.percentile(diff, 2.5), diff_hi=np.percentile(diff, 97.5),
                         share_resamples_diff_le0=float(np.mean(diff <= 0)), contrasts=len(cids), resamples=int(ok.sum())))
T = pd.DataFrame(rows)
T.round(4).to_csv(os.path.join(ROOT, "precision_vs_base_rate.tsv"), sep="\t", index=False)
pd.set_option("display.width", 250)
print(T[T.method == "kuDIRECT"].round(2).to_string(index=False))
