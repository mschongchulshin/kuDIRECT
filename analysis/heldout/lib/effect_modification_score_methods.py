"""Scores edgeR, DESeq2 and cpam on the GSE71766 held-out comparison, for the values Fig. 2a scores them for (peak time:
edgeR, DESeq2, cpam; size: edgeR, DESeq2). Claims come from values.sec2_values (the Fig. 2 construction, one code path
for every method), the truths are those of effect_modification_score.py (same held-out files, undirected for these methods). Also
recomputes limma through sec2_values and asserts it equals the limma rows of results.tsv. Appends rows to
effect_modification/results.tsv and results_by_split.tsv."""
import os, sys, glob, shutil, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
sys.path.insert(0, os.environ["HELDOUT_LIB"])
import values as VL
ROOT = os.path.join(os.environ["HELDOUT_OUT"], "effect_modification")
ALPHA = 0.05
LOGR = np.log(1.25 ** 2)
RT, RS_ = "Peak time of the difference changed", "Size of the difference changed"
ROW2VAL = {RT: "peak_time_call", RS_: "size_changed_call"}
rows = []
for cdir in sorted(glob.glob(os.path.join(ROOT, "GSE71766*"))):
    cid = os.path.basename(cdir)
    meta = pd.read_csv(os.path.join(cdir, "meta.tsv"), sep="\t")
    days = np.array(sorted(meta.time.unique()), float)
    for d in range(20):
        ho = pd.read_csv(os.path.join(cdir, f"heldout_d{d}.tsv"), sep="\t", index_col=0)
        pk_p = ho.pk_p.to_numpy(float); m = ho.pk_margin.to_numpy(float)
        pk_sig = np.isfinite(pk_p) & (pk_p < ALPHA)
        pk_none = np.isfinite(pk_p) & (ho.pk_lo90.to_numpy(float) > -m) & (ho.pk_hi90.to_numpy(float) < m)
        sz_p = ho.sz_p.to_numpy(float); sz_lr = ho.sz_lr.to_numpy(float)
        sz_sig = np.isfinite(sz_lr) & (sz_p < ALPHA)
        sz_none = np.isfinite(sz_lr) & (ho.sz_lo90.to_numpy(float) > -LOGR) & (ho.sz_hi90.to_numpy(float) < LOGR)
        truth = {RT: np.where(pk_sig, 1, np.where(pk_none, -1, 0)), RS_: np.where(sz_sig, 1, np.where(sz_none, -1, 0))}
        raws = {"limma": {"limma": pd.read_csv(os.path.join(cdir, f"limma_d{d}.tsv"), sep="\t", index_col=0)}}
        for tool, name in (("edger", "edgeR"), ("deseq2", "DESeq2")):
            f = os.path.join(cdir, f"{tool}_d{d}.tsv")
            raws[name] = {name: pd.read_csv(f, sep="\t", index_col=0)} if os.path.exists(f) else None
        f = os.path.join(cdir, f"cpam_d{d}.tsv")
        raws["cpam"] = {"cpam_lvl": pd.read_csv(f, sep="\t", index_col=0)} if os.path.exists(f) else None
        for meth, raw in raws.items():
            if raw is None:
                rows.append(dict(contrast=cid, series="GSE71766", draw=d, method=meth, value="MISSING", returned=0, reproduced=0, contradicted=0))
                continue
            V = VL.sec2_values(raw, days)
            for row, val in ROW2VAL.items():
                if (row, meth) not in V:
                    assert not VL.marked(row, meth), (row, meth)
                    continue
                call = np.isfinite(V[(row, meth)])
                t = truth[row][call]
                rows.append(dict(contrast=cid, series="GSE71766", draw=d, method=meth, value=val, returned=int(call.sum()),
                                 reproduced=int((t == 1).sum()), contradicted=int((t == -1).sum())))
S = pd.DataFrame(rows)
assert not (S.value == "MISSING").any(), S[S.value == "MISSING"].groupby(["contrast", "method"]).size()
scored = pd.read_csv(os.path.join(ROOT, "results_by_split.tsv"), sep="\t")
# limma check against effect_modification_score.py
lim = S[S.method == "limma"].merge(scored[scored.method == "limma"], on=["contrast", "draw", "value"], suffixes=("", "_scored"))
assert len(lim) == len(S[S.method == "limma"]) and (lim.returned == lim.returned_scored).all() and \
    (lim.reproduced == lim.reproduced_scored).all() and (lim.contradicted == lim.contradicted_scored).all()
print("limma recomputed through values.sec2_values equals effect_modification_score.py rows:", len(lim), "split rows")
# the tables of effect_modification_score.py (kuDIRECT and limma) are kept as copies; the rows of this script are appended to them
kept = os.path.join(ROOT, "results_kudirect_limma.tsv")
kept_by_split = os.path.join(ROOT, "results_by_split_kudirect_limma.tsv")
if not os.path.exists(kept):
    shutil.copy(os.path.join(ROOT, "results.tsv"), kept); shutil.copy(os.path.join(ROOT, "results_by_split.tsv"), kept_by_split)
S = S[S.method != "limma"]
g = S.groupby(["series", "contrast", "value", "method"], sort=False)
R = g.agg(returned_per_split=("returned", "mean"), reproduced=("reproduced", "sum"), contradicted=("contradicted", "sum"),
          splits=("draw", "nunique")).reset_index()
R["checked_per_split"] = (R.reproduced + R.contradicted) / R.splits
R["precision"] = R.reproduced / (R.reproduced + R.contradicted)
first = pd.read_csv(kept, sep="\t")
R = R[list(first.columns)]
assert not first.method.isin(["edgeR", "DESeq2", "cpam"]).any()
pd.concat([first, R], ignore_index=True).to_csv(os.path.join(ROOT, "results.tsv"), sep="\t", index=False)
pd.concat([pd.read_csv(kept_by_split, sep="\t"), S], ignore_index=True).to_csv(
    os.path.join(ROOT, "results_by_split.tsv"), sep="\t", index=False)
pd.set_option("display.width", 250)
print(R.to_string())
