"""Scores the four effect modification values of kuDIRECT (on the analysed half) and limma against the held-out reading.
Writes effect_modification/results.tsv and results_by_split.tsv."""
import os, sys, glob, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
sys.path.insert(0, os.environ["HELDOUT_LIB"])
import values as VL                       # peak_day, peak_moved: the limma timing / size constructions of Fig. 2a
ROOT = os.path.join(os.environ["HELDOUT_OUT"], "effect_modification")
ALPHA = 0.05
LOGR = np.log(1.25 ** 2)
VALUES = ["difference_changed_call", "changed_difference_time_call", "peak_time_call", "size_changed_call"]
rows = []


def tally(call, truth):
    """call: bool array of claims; truth: +1 reproduced, -1 contradicted, 0 undecided (same shape)"""
    t = truth[call]
    return int((t == 1).sum()), int((t == -1).sum())


for cdir in sorted(glob.glob(os.path.join(ROOT, "GSE*"))):
    cid = os.path.basename(cdir)
    for d in range(20):
        kd = pd.read_csv(os.path.join(cdir, f"kudirect_d{d}.tsv"), sep="\t", index_col=0)
        ho = pd.read_csv(os.path.join(cdir, f"heldout_d{d}.tsv"), sep="\t", index_col=0)
        lm = pd.read_csv(os.path.join(cdir, f"limma_d{d}.tsv"), sep="\t", index_col=0)
        assert (kd.index == ho.index).all() and (lm.index == ho.index).all()
        K = sum(c.startswith("decl_") for c in kd.columns)
        meta = pd.read_csv(os.path.join(cdir, "meta.tsv"), sep="\t")
        days = np.array(sorted(meta.time.unique()), float)
        assert len(days) == K
        # ---- held-out truths
        pres = np.column_stack([(ho[f"wq_{k}"] < ALPHA).to_numpy() for k in range(1, K + 1)])
        absn = np.column_stack([ho[f"wabs_{k}"].to_numpy(bool) for k in range(1, K + 1)]) & ~pres
        t_time = np.where(pres, 1, np.where(absn, -1, 0))
        t_difference = np.where(pres.any(1), 1, np.where(absn.all(1), -1, 0))
        pk_p = ho.pk_p.to_numpy(float); later = (ho.pk_p_later <= ho.pk_p_earlier).to_numpy()
        m = ho.pk_margin.to_numpy(float)
        pk_sig = np.isfinite(pk_p) & (pk_p < ALPHA)
        pk_none = np.isfinite(pk_p) & (ho.pk_lo90.to_numpy(float) > -m) & (ho.pk_hi90.to_numpy(float) < m)
        sz_p = ho.sz_p.to_numpy(float); sz_lr = ho.sz_lr.to_numpy(float)
        sz_sig = np.isfinite(sz_lr) & (sz_p < ALPHA)
        sz_none = np.isfinite(sz_lr) & (ho.sz_lo90.to_numpy(float) > -LOGR) & (ho.sz_hi90.to_numpy(float) < LOGR)
        # ---- kuDIRECT claims
        c_difference = (kd.difference_changed_call == "difference changed").to_numpy()
        c_time = np.column_stack([kd[f"decl_{k}"].to_numpy(bool) for k in range(1, K + 1)])
        c_later = (kd.peak_time_call == "peak later").to_numpy(); c_earlier = (kd.peak_time_call == "peak earlier").to_numpy()
        c_size = (kd.size_changed_call == "size changed").to_numpy()
        c_sdir = np.sign(np.log(kd.size_ratio.to_numpy(float)))
        # consistency of the call strings with the arrays used
        assert (c_time.any(1) == kd.changed_difference_time_call.astype(str).str.startswith("changed difference at").to_numpy()).all()
        t_tim = np.where(pk_sig, np.where(later == c_later, 1, -1), np.where(pk_none, -1, 0))
        t_tim = np.where(pk_sig & (later != c_later) & c_later, -1, t_tim)
        t_tim = np.where(pk_sig & (later == c_later), 1, np.where(pk_sig, -1, np.where(pk_none, -1, 0)))
        t_siz = np.where(sz_sig, np.where(np.sign(sz_lr) == c_sdir, 1, -1), np.where(sz_none, -1, 0))
        # ---- limma claims (values.py constructions; difference changed = any per-time-point interaction q < ALPHA)
        iq = np.column_stack([lm[f"iq_{k}"].to_numpy(float) < ALPHA for k in range(1, K + 1)])
        Sw = np.column_stack([lm[f"wt_{k}"].to_numpy(float) < ALPHA for k in range(1, K + 1)])
        Sk = np.column_stack([lm[f"ko_{k}"].to_numpy(float) < ALPHA for k in range(1, K + 1)])
        pw = VL.peak_day(Sw, np.column_stack([lm[f"lfc_wt_{k}"].to_numpy(float) for k in range(1, K + 1)]), days)
        pkk = VL.peak_day(Sk, np.column_stack([lm[f"lfc_ko_{k}"].to_numpy(float) for k in range(1, K + 1)]), days)
        moved = VL.peak_moved(pw, pkk, days)
        both = np.isfinite(pw) & np.isfinite(pkk)
        l_difference, l_time, l_tim, l_siz = iq.any(1), iq, moved, both & ~moved & iq.any(1)
        t_tim_u = np.where(pk_sig, 1, np.where(pk_none, -1, 0))          # limma claims carry no direction
        t_siz_u = np.where(sz_sig, 1, np.where(sz_none, -1, 0))
        items = [
            ("kuDIRECT", "difference_changed_call", *tally(c_difference, t_difference)),
            ("kuDIRECT", "changed_difference_time_call", *tally(c_time, t_time)),
            ("kuDIRECT", "peak_time_call", *tally(c_later | c_earlier, t_tim)),
            ("kuDIRECT", "size_changed_call", *tally(c_size, t_siz)),
            ("limma", "difference_changed_call", *tally(l_difference, t_difference)),
            ("limma", "changed_difference_time_call", *tally(l_time, t_time)),
            ("limma", "peak_time_call", *tally(l_tim, t_tim_u)),
            ("limma", "size_changed_call", *tally(l_siz, t_siz_u)),
        ]
        for meth, val, rep, con in items:
            ncl = {("kuDIRECT", "difference_changed_call"): c_difference.sum(), ("kuDIRECT", "changed_difference_time_call"): c_time.sum(),
                   ("kuDIRECT", "peak_time_call"): (c_later | c_earlier).sum(), ("kuDIRECT", "size_changed_call"): c_size.sum(),
                   ("limma", "difference_changed_call"): l_difference.sum(), ("limma", "changed_difference_time_call"): l_time.sum(),
                   ("limma", "peak_time_call"): l_tim.sum(), ("limma", "size_changed_call"): l_siz.sum()}[(meth, val)]
            rows.append(dict(contrast=cid, series=cid.split("_")[0], draw=d, method=meth, value=val, returned=int(ncl),
                             reproduced=rep, contradicted=con))
S = pd.DataFrame(rows)
S.to_csv(os.path.join(ROOT, "results_by_split.tsv"), sep="\t", index=False)
g = S.groupby(["series", "contrast", "value", "method"], sort=False)
R = g.agg(returned_per_split=("returned", "mean"), reproduced=("reproduced", "sum"), contradicted=("contradicted", "sum"),
          splits=("draw", "nunique")).reset_index()
R["checked_per_split"] = (R.reproduced + R.contradicted) / R.splits
R["precision"] = R.reproduced / (R.reproduced + R.contradicted)
R = R[["series", "contrast", "value", "method", "checked_per_split", "reproduced", "contradicted", "precision",
       "returned_per_split", "splits"]]
R.to_csv(os.path.join(ROOT, "results.tsv"), sep="\t", index=False)
pd.set_option("display.width", 250)
print(R.to_string())
