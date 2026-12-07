"""Design facts for Supplementary Method 2 and the text, on the 12 analysed contrasts and the 8 mock control groups
(tables contrast_design.tsv, mock_groups.tsv, mock_shared_arrays.tsv, mock_positive_overlap.tsv,
without_gse42641.tsv)."""
import glob
import gzip
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ["HELDOUT_LIB"])
import scope as SC  # noqa: E402
import table_order as TO  # noqa: E402

H, M = os.path.join(os.environ["HELDOUT_OUT"], "heldout"), os.path.join(os.environ["HELDOUT_OUT"], "mock")
OUT = os.path.join(os.environ["HELDOUT_OUT"], "text")
CIDS = sorted(os.path.basename(c) for c in glob.glob(os.path.join(H, "*")) if os.path.isdir(c) and SC.is_analysed(c))
pd.set_option("display.width", 250)

# ------------------------------------------------------------------ held-out design
rows = []
for cid in CIDS:
    meta = pd.read_csv(os.path.join(H, cid, "meta.tsv"), sep="\t").set_index("sample")
    sp = pd.read_csv(os.path.join(H, cid, "splits.tsv"), sep="\t")
    info = pd.read_csv(os.path.join(H, cid, "info.tsv"), sep="\t", header=None, index_col=0)[1].to_dict()
    X = pd.read_csv(os.path.join(H, cid, "X.tsv.gz"), sep="\t", index_col=0, usecols=[0])
    times = sorted(set(meta[meta.group == "control"].time) & set(meta[meta.group == "case"].time))
    cnt = {}
    for d in range(20):
        for half in ("test", "truth"):
            ids = list(sp[(sp.draw == d) & (sp.half == half)]["sample"])
            m = meta.loc[ids]
            for group in ("control", "case"):
                c = m[m.group == group].groupby("time").size().reindex(times, fill_value=0)
                cnt.setdefault((half, group), []).extend(c.tolist())
    rows.append(dict(cid=cid, gse=cid.split("_")[0], split_by=info.get("source", ""), time_points=len(times),
                     times=",".join(f"{t:g}" for t in times), features=len(X),
                     control_all=f"{meta[meta.group == 'control'].groupby('time').size().min()}-{meta[meta.group == 'control'].groupby('time').size().max()}",
                     case_all=f"{meta[meta.group == 'case'].groupby('time').size().min()}-{meta[meta.group == 'case'].groupby('time').size().max()}",
                     **{f"{h}_{a}": f"{min(v)}-{max(v)}" for (h, a), v in cnt.items()}))
CD = pd.DataFrame(rows)
CD.to_csv(os.path.join(OUT, "contrast_design.tsv"), sep="\t", index=False)
print(CD.to_string(index=False))


# ------------------------------------------------------------------ mock groups
def participants(g):
    """GSM -> participant from the header of the series matrix (lines before the data table)"""
    p = next(q for q in (os.path.join(os.environ["HELDOUT_GEO"], f"{g}_series_matrix.txt.gz"),
                         os.path.join(os.environ["HELDOUT_GEO"], g, f"{g}_series_matrix.txt.gz"),
                         os.path.join(os.environ["HELDOUT_GEO"], "_field", g, f"{g}_series_matrix.txt.gz"))
             if os.path.exists(q))                       # the series matrix in --geo-dir
    acc, part = None, None
    with gzip.open(p, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("!series_matrix_table_begin"):
                break
            if line.startswith("!Sample_geo_accession"):
                acc = [x.strip().strip('"') for x in line.rstrip("\n").split("\t")[1:]]
            if line.startswith("!Sample_characteristics_ch1") and '"participant:' in line:
                part = [x.strip().strip('"').replace("participant: ", "") for x in line.rstrip("\n").split("\t")[1:]]
    assert acc and part and len(acc) == len(part), g
    return dict(zip(acc, part))


MD = pd.read_csv(os.path.join(M, "score_mock_draws_all_groups.tsv"), sep="\t")     # all 8 control groups, the 3 not scored included
groups = sorted(MD.cid.unique())
assert len(groups) == SC.N_MOCK_GROUPS + len(SC.MOCK_NOT_SCORED)
PART = {g: participants(g) for g in ("GSE124533", "GSE124689")}
mrows, ctl_sets = [], {}
for g in groups:
    m0 = pd.read_csv(os.path.join(H, g, "meta.tsv"), sep="\t")
    ctl = m0[m0.group == "control"]
    share = [c for c in CIDS if set(pd.read_csv(os.path.join(H, c, "meta.tsv"), sep="\t").query("group == 'control'")["sample"]) == set(ctl["sample"])]
    ctl_sets[g] = set(ctl["sample"])
    per_t = ctl.groupby("time").size()
    mm = pd.read_csv(os.path.join(M, g, "meta.tsv"), sep="\t")
    mm["orig"] = mm["sample"].str.split("__d").str[0]
    mm["d"] = mm["sample"].str.split("__d").str[1].astype(int)
    both = []
    gse = g.split("_")[0]
    if gse in PART:
        for d, gg in mm.groupby("d"):
            pa = set(gg[gg.group == "control"].orig.map(PART[gse]))
            pb = set(gg[gg.group == "case"].orig.map(PART[gse]))
            both.append(len(pa & pb))
    tp = sorted(mm.time.unique())
    mrows.append(dict(control_group=g, contrasts_sharing_it=",".join(share), time_points=len(tp),
                      control_replicates_per_time_point=",".join(f"{t:g}:{per_t.get(t, 0)}" for t in tp),
                      time_points_with_more_than_6=int((per_t.reindex(tp) > 6).sum()),
                      participants=(len(set(ctl["sample"].map(PART[gse]))) if gse in PART else np.nan),
                      participants_in_both_mock_groups_mean=(np.mean(both) if both else np.nan),
                      participants_in_both_mock_groups_range=(f"{min(both)}-{max(both)}" if both else "")))
MG = pd.DataFrame(mrows)
MG.to_csv(os.path.join(OUT, "mock_groups.tsv"), sep="\t", index=False)
print(MG.to_string(index=False))
srows = []
for i, a in enumerate(groups):
    for b in groups[i + 1:]:
        s = ctl_sets[a] & ctl_sets[b]
        if s:
            m0 = pd.read_csv(os.path.join(H, a, "meta.tsv"), sep="\t").set_index("sample")
            srows.append(dict(group_a=a, group_b=b, shared_control_arrays=len(s),
                              at_times=",".join(f"{t:g}" for t in sorted(m0.loc[sorted(s), "time"].unique()))))
SA = pd.DataFrame(srows)
SA.to_csv(os.path.join(OUT, "mock_shared_arrays.tsv"), sep="\t", index=False)
print(SA.to_string(index=False))

# ------------------------------------------------------------------ mock: the same comparisons fail
dv = MD[MD.call == "Divergence at any time point"].pivot_table(index=["cid", "draw"], columns="method", values="any")
k = dv.kuDIRECT == 1
orow = []
for m in ("limma", "splineTimeR", "maSigPro"):
    orow.append(dict(method=m, kuDIRECT_positive=int(k.sum()), method_positive=int((dv[m] == 1).sum()),
                     both=int((k & (dv[m] == 1)).sum()), kuDIRECT_only=int((k & (dv[m] == 0)).sum()),
                     method_only=int((~k & (dv[m] == 1)).sum())))
OV = pd.DataFrame(orow)
OV.to_csv(os.path.join(OUT, "mock_positive_overlap.tsv"), sep="\t", index=False)
print(OV.to_string(index=False))

# ------------------------------------------------------------------ pooled precision without GSE42641
D = pd.read_csv(os.path.join(H, "values_draws.tsv"), sep="\t")
BR = pd.read_csv(os.path.join(H, "base_rate_draws.tsv"), sep="\t")
keep = [c for c in CIDS if not c.startswith("GSE42641")]
cols = ["cid", "draw", "call", "method", "right", "wrong"]
AL = pd.concat([D[cols], BR[cols]])
AL = AL[AL.cid.isin(keep)]
C = TO.groups(AL, ["call", "method", "cid"])[["right", "wrong"]].sum()
IDX = np.random.default_rng(20261026).dirichlet(np.ones(len(keep)), size=2000)
prow = []
for (call, m), g in C.groupby(level=[0, 1], sort=False):
    g = g.droplevel([0, 1]).reindex(keep).fillna(0)
    R_, W_ = g.right.to_numpy(float), g.wrong.to_numpy(float)
    if R_.sum() + W_.sum() == 0:
        continue
    rb, wb = (IDX @ R_), (IDX @ W_)
    ok = rb + wb > 0
    pb = 100 * rb[ok] / (rb[ok] + wb[ok])
    prow.append(dict(call=call, method=m, contrasts=len(keep), precision=100 * R_.sum() / (R_.sum() + W_.sum()),
                     lo=np.percentile(pb, 2.5), hi=np.percentile(pb, 97.5), checked_per_repetition=(R_.sum() + W_.sum()) / 20))
WG = pd.DataFrame(prow)
WG.to_csv(os.path.join(OUT, "without_gse42641.tsv"), sep="\t", index=False)
best = WG[WG.method != "base rate"].sort_values("precision", ascending=False).groupby("call").head(1)
print(WG[WG.method == "kuDIRECT"].round(2).to_string(index=False))
print(best.round(2).to_string(index=False))
