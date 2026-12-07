"""A sensitivity truth for the two persistence rows of Fig. 3a (difference transient or persistent, response back to baseline or
sustained) that does not use kuDIRECT's own test: a Welch test of the last time point alone on the held-out half."""
import glob
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.environ["HELDOUT_LIB"])
import values as VL  # noqa: E402
sys.path.insert(0, os.environ["HELDOUT_LIB"])
import scope as SC  # noqa: E402
import table_order as TO  # noqa: E402

T0 = time.perf_counter()
ROOT, SRC = os.path.join(os.environ["HELDOUT_OUT"], "heldout"), os.environ["HELDOUT_LIB"]
ROWS = ["Difference transient or persistent", "Response back to baseline or sustained"]
MARKED = {r: [m for (rr, m), v in VL.MARKS.items() if rr == r and v > 0] for r in ROWS}


def defs(path, stop):
    s = open(path, encoding="utf-8").read()
    s = s[:s.index(stop)] if stop else s
    ns = {"__name__": "persistence_welch_last_definitions"}
    exec(s, ns)
    return ns


S26 = defs(os.path.join(SRC, "base_rates.py"), "\nrows = []")      # S11 welch_reading, S15 truth (as score_values.py)
S11, S15 = S26["S11"], S26["S15"]
assert S11["ALPHA"] == VL.ALPHA
cdirs = [c for c in sorted(glob.glob(os.path.join(ROOT, "*"))) if os.path.isdir(c)]
cdirs = SC.analysed(cdirs)                                          # the 12 contrasts of the analysis
assert len(cdirs) == SC.N_ANALYSED

OUT = []
for cdir in cdirs:
    cid = os.path.basename(cdir)
    Xall = pd.read_csv(os.path.join(cdir, "X.tsv.gz"), sep="\t", index_col=0)
    XI = Xall.index.astype(str)
    meta = pd.read_csv(os.path.join(cdir, "meta.tsv"), sep="\t")
    sp = pd.read_csv(os.path.join(cdir, "splits.tsv"), sep="\t")
    for d in range(20):
        fdf = os.path.join(cdir, f"kudirect_d{d}_test.tsv")
        if not os.path.exists(fdf):
            continue
        times = VL.heldout_times(meta, sp, d, "test")
        V = VL.feature_values(VL.raw_heldout(cdir, d, XI), times)
        Dt = pd.read_csv(fdf, sep="\t", index_col=0)
        pos = XI.get_indexer(Dt.index.astype(str))
        assert (pos >= 0).all()
        W = S11["welch_reading"](Xall, meta, sp, d, Dt.index)         # T: difference, Town: response, at the last time point
        TGp, TOp = S15["truth"](Xall, meta, sp, d, Dt.index)           # the main truth (score_heldout_persistence.py), for comparison
        for row, tw, tm in ((ROWS[0], np.asarray(W["T"], float), TGp), (ROWS[1], np.asarray(W["Town"], float), TOp)):
            for m in MARKED[row]:
                if (row, m) not in V:
                    continue
                s = V[(row, m)][pos]
                a, b = s == 1, s == -1                                 # +1 transient / back, -1 persistent / sustained
                for truth, tv in (("welch_last", tw), ("main", np.asarray(tm, float))):
                    OUT.append(dict(cid=cid, draw=d, call=row, method=m, truth=truth, n=int((a | b).sum()),
                                    right=int(((a & (tv == 1)) | (b & (tv == -1))).sum()),
                                    wrong=int(((a & (tv == -1)) | (b & (tv == 1))).sum())))
    print(cid, f"{time.perf_counter() - T0:.0f} s", flush=True)

D = pd.DataFrame(OUT)
D.to_csv(os.path.join(ROOT, "persistence_welch_last_draws.tsv"), sep="\t", index=False)
C = TO.groups(D, ["truth", "call", "method", "cid"])[["right", "wrong"]].sum()
cids = sorted(D.cid.unique())
assert len(cids) == SC.N_ANALYSED
rng = np.random.default_rng(20261026)                                 # the seed and resamples of score_values.py
IDX = rng.dirichlet(np.ones(len(cids)), size=2000)
rows = []
for (truth, call, m), g in C.groupby(level=[0, 1, 2], sort=False):
    g = g.droplevel([0, 1, 2]).reindex(cids).fillna(0)
    R, Wr = g.right.to_numpy(float), g.wrong.to_numpy(float)
    if R.sum() + Wr.sum() == 0:
        continue
    rb, wb = (IDX @ R), (IDX @ Wr)
    ok = (rb + wb) > 0
    pb = 100 * rb[ok] / (rb[ok] + wb[ok])
    r = dict(truth=truth, call=call, method=m, precision=100 * R.sum() / (R.sum() + Wr.sum()), lo=np.percentile(pb, 2.5),
             hi=np.percentile(pb, 97.5), checked=(R.sum() + Wr.sum()) / 20, right=R.sum(), wrong=Wr.sum(),
             diff_vs_kudirect=np.nan, diff_lo=np.nan, diff_hi=np.nan)
    if m != "kuDIRECT" and (truth, call, "kuDIRECT") in C.index.droplevel(3):
        dd = C.loc[(truth, call, "kuDIRECT")].reindex(cids).fillna(0)
        R1, W1 = dd.right.to_numpy(float), dd.wrong.to_numpy(float)
        if R1.sum() + W1.sum() > 0:                                   # kuDIRECT has checked values in this row
            r1, w1 = (IDX @ R1), (IDX @ W1)
            ok2 = (r1 + w1 > 0) & (rb + wb > 0)
            diff = 100 * r1[ok2] / (r1[ok2] + w1[ok2]) - 100 * rb[ok2] / (rb[ok2] + wb[ok2])
            r.update(diff_vs_kudirect=100 * R1.sum() / (R1.sum() + W1.sum()) - r["precision"],
                     diff_lo=np.percentile(diff, 2.5) if ok2.any() else np.nan,
                     diff_hi=np.percentile(diff, 97.5) if ok2.any() else np.nan)
    rows.append(r)
P = pd.DataFrame(rows).round(2)
P.to_csv(os.path.join(ROOT, "persistence_welch_last.tsv"), sep="\t", index=False)
pd.set_option("display.width", 250)
print(P.to_string(index=False))
print(f"runtime {time.perf_counter() - T0:.0f} s")
