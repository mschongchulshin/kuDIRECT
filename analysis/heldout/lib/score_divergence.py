"""Claim on the test half: kuDIRECT divergence_call "divergence"; limma moderated F, maSigPro, splineTimeR, edgeR QL F, DESeq2 LRT,
ImpulseDE2 (case-control) at q < 0.05; cpam significant in its case-control model.
Truth on the truth half (reading R2, limma): diverging when any per-time-point group difference has q < 0.05; not
diverging when every per-time-point difference lies within two residual standard deviations (|b| + t0.95 se < 2 sd);
otherwise undecided. Per contrast the median over the 20 draws, summed over contrasts.
Writes out/heldout/divergence_score_draws.tsv and divergence_score_summary.tsv."""
import glob
import os

import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.join(os.environ["HELDOUT_OUT"], "heldout")
ALPHA = 0.05


def truth(cid, d):
    L = pd.read_csv(os.path.join(ROOT, cid, f"limma_d{d}_truth.tsv"), sep="\t").set_index("feature")
    differences = sorted({c[:-2] for c in L.columns if c.startswith("gap_") and c.endswith("_q")})
    q = np.column_stack([L[f"{g}_q"] for g in differences])
    b = np.column_stack([L[f"{g}_coef"] for g in differences])
    se = np.column_stack([L[f"{g}_se"] for g in differences])
    sd = np.sqrt(L.s2_post.to_numpy(float))[:, None]
    tq = stats.t.ppf(0.95, L.df_total.to_numpy(float))[:, None]
    div = (q < ALPHA).any(1)
    flat = ((np.abs(b) + tq * se) < 2 * sd).all(1)
    return pd.Series(np.where(div, 1, np.where(flat, -1, 0)), index=L.index)


def truth_welch(cid, d, X, meta, sp):
    """reading W, no tool's model: Welch t per time point on the truth half, BH across features within each time point;
    not diverging when every time point's difference lies within two pooled SD (|b| + t0.95 se < 2 sd)"""
    ids = list(sp[(sp.draw == d) & (sp.half == "truth")]["sample"])
    m = meta.set_index("sample").loc[ids]
    common = sorted(set(m[m.group == "control"].time) & set(m[m.group == "case"].time))
    Q, CL = [], []
    for t in common:
        a = X[m.index[(m.group == "case").to_numpy() & (m.time == t).to_numpy()]].to_numpy(float)
        b = X[m.index[(m.group == "control").to_numpy() & (m.time == t).to_numpy()]].to_numpy(float)
        va, vb = a.var(1, ddof=1) / a.shape[1], b.var(1, ddof=1) / b.shape[1]
        se = np.sqrt(va + vb)
        dfw = (va + vb) ** 2 / (va ** 2 / (a.shape[1] - 1) + vb ** 2 / (b.shape[1] - 1))
        diff = a.mean(1) - b.mean(1)
        p = 2 * stats.t.sf(np.abs(diff / se), dfw)
        Q.append(stats.false_discovery_control(np.nan_to_num(p, nan=1.0)))
        sd = np.sqrt((a.var(1, ddof=1) * (a.shape[1] - 1) + b.var(1, ddof=1) * (b.shape[1] - 1)) / (a.shape[1] + b.shape[1] - 2))
        CL.append((np.abs(diff) + stats.t.ppf(0.95, dfw) * se) < 2 * sd)
    div = (np.column_stack(Q) < ALPHA).any(1)
    flat = np.column_stack(CL).all(1)
    return pd.Series(np.where(div, 1, np.where(flat, -1, 0)), index=X.index)


def claims(cid, d):
    out = {}
    f = os.path.join(ROOT, cid, f"kudirect_d{d}_test.tsv")
    if os.path.exists(f):
        r = pd.read_csv(f, sep="\t", index_col=0)
        out["kuDIRECT"] = r.divergence_call.astype(str) == "divergence"
    for t in ("limmaF", "masigpro", "splinetimer", "edger", "deseq2"):
        f = os.path.join(ROOT, cid, f"{t}_d{d}_test.tsv")
        if os.path.exists(f):
            r = pd.read_csv(f, sep="\t").set_index("feature")
            out[t] = r.q.fillna(1) < ALPHA
    f = os.path.join(ROOT, cid, f"impulse_d{d}_test.tsv")
    if os.path.exists(f):
        r = pd.read_csv(f, sep="\t").set_index("feature")
        out["ImpulseDE2"] = r.padj.fillna(1) < ALPHA
    f = os.path.join(ROOT, cid, f"cpam_d{d}_test.tsv")
    if os.path.exists(f):
        r = pd.read_csv(f, sep="\t").set_index("feature")
        out["cpam"] = r.cc_sig.astype(bool)
    return out


rows = []
for cdir in sorted(glob.glob(os.path.join(ROOT, "*"))):
    if not os.path.isdir(cdir):
        continue
    cid = os.path.basename(cdir)
    X = pd.read_csv(os.path.join(cdir, "X.tsv.gz"), sep="	", index_col=0)
    meta = pd.read_csv(os.path.join(cdir, "meta.tsv"), sep="	")
    sp = pd.read_csv(os.path.join(cdir, "splits.tsv"), sep="	")
    for d in range(20):
        if not os.path.exists(os.path.join(cdir, f"limma_d{d}_truth.tsv")):
            continue
        TR = {"limma": truth(cid, d), "Welch": truth_welch(cid, d, X, meta, sp)}
        for (reading, T), (tool, c) in ((r, t) for r in TR.items() for t in claims(cid, d).items()):
            c = c.reindex(T.index).fillna(False).to_numpy(bool)
            tv = T.to_numpy()
            rows.append(dict(cid=cid, draw=d, reading=reading, tool=tool, n=int(c.sum()), right=int((c & (tv == 1)).sum()),
                             wrong=int((c & (tv == -1)).sum()), truth_div=int((tv == 1).sum()),
                             missed=int((~c & (tv == 1)).sum())))
D = pd.DataFrame(rows)
D.to_csv(os.path.join(ROOT, "divergence_score_draws.tsv"), sep="\t", index=False)
MED = D.groupby(["reading", "tool", "cid"])[["n", "right", "wrong", "truth_div", "missed"]].median().reset_index()
S = MED.groupby(["reading", "tool"])[["n", "right", "wrong", "truth_div", "missed"]].sum()
S["contrasts"] = MED.groupby(["reading", "tool"]).cid.nunique()
S["precision_pct"] = (100 * S.right / (S.right + S.wrong)).round(1)
S["recall_pct"] = (100 * S.right / S.truth_div).round(1)
S.to_csv(os.path.join(ROOT, "divergence_score_summary.tsv"), sep="\t")
print(S.sort_values(["reading", "precision_pct"], ascending=[True, False]).to_string())
