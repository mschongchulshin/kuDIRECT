"""Held-out score of four more calls on real data (limma on the held-out half): time points of divergence, pre-existing
difference, difference persistent and response sustained."""
import glob
import os

import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.join(os.environ["HELDOUT_OUT"], "heldout")
A = 0.05
import sys
READING = sys.argv[1] if len(sys.argv) > 1 else "limma"     # "limma" (R2) or "Welch" (no tool's model)


def welch_truth(Xall, meta, sp, d):
    """per-day Welch t on the held-out half, BH within each day; returns difference truth (features x days) and onset truth
    at the last day (intervention group, last day against its first day); absent = within two pooled SD"""
    ids = list(sp[(sp.draw == d) & (sp.half == "truth")]["sample"])
    m = meta.set_index("sample").loc[ids]
    days = sorted(set(m[m.group == "control"].time) & set(m[m.group == "case"].time))

    def tt(a, b):
        va, vb = a.var(1, ddof=1) / a.shape[1], b.var(1, ddof=1) / b.shape[1]
        se = np.sqrt(va + vb)
        dfw = (va + vb) ** 2 / (va ** 2 / (a.shape[1] - 1) + vb ** 2 / (b.shape[1] - 1))
        diff = a.mean(1) - b.mean(1)
        q = stats.false_discovery_control(np.nan_to_num(2 * stats.t.sf(np.abs(diff / se), dfw), nan=1.0))
        sd = np.sqrt((a.var(1, ddof=1) * (a.shape[1] - 1) + b.var(1, ddof=1) * (b.shape[1] - 1)) / (a.shape[1] + b.shape[1] - 2))
        absent = (np.abs(diff) + stats.t.ppf(0.95, dfw) * se) < 2 * sd
        return np.where(q < A, 1, np.where(absent, -1, 0))

    cell = lambda group, t: Xall[m.index[(m.group == group).to_numpy() & (m.time == t).to_numpy()]].to_numpy(float)  # noqa: E731
    TG = np.column_stack([tt(cell("case", t), cell("control", t)) for t in days])
    T_on = tt(cell("case", days[-1]), cell("case", days[0]))
    return TG, T_on


rows = []
for cdir in sorted(glob.glob(os.path.join(ROOT, "*"))):
    if not os.path.isdir(cdir):
        continue
    cid = os.path.basename(cdir)
    if READING == "Welch":
        Xall = pd.read_csv(os.path.join(cdir, "X.tsv.gz"), sep="	", index_col=0)
        meta = pd.read_csv(os.path.join(cdir, "meta.tsv"), sep="	")
        sp = pd.read_csv(os.path.join(cdir, "splits.tsv"), sep="	")
    for d in range(20):
        ft = os.path.join(cdir, f"limma_d{d}_truth.tsv")
        fx = os.path.join(cdir, f"kudirect_d{d}_test.tsv")
        if not (os.path.exists(ft) and os.path.exists(fx)):
            continue
        L = pd.read_csv(ft, sep="\t").set_index("feature")
        K = len([c for c in L.columns if c.startswith("gap_") and c.endswith("_q")])
        sd = np.sqrt(L.s2_post.to_numpy(float))
        tq = stats.t.ppf(0.95, L.df_total.to_numpy(float))

        def truth(prefix):
            q = L[f"{prefix}_q"].to_numpy(float)
            absent = (np.abs(L[f"{prefix}_coef"].to_numpy(float)) + tq * L[f"{prefix}_se"].to_numpy(float)) < 2 * sd
            return np.where(q < A, 1, np.where(absent, -1, 0))

        TG = np.column_stack([truth(f"gap_{k}") for k in range(1, K + 1)])
        T_on = truth(f"onset_{K}")
        idx = L.index
        if READING == "Welch":
            TGw, T_onw = welch_truth(Xall.reindex(idx), meta, sp, d)
            if TGw.shape[1] == K:
                TG, T_on = TGw, T_onw
        T_pre, T_last = TG[:, 0], TG[:, -1]

        def put(call, method, claim, tv):
            claim = np.asarray(claim, bool)
            rows.append(dict(cid=cid, draw=d, call=call, method=method, n=int(claim.sum()),
                             right=int((claim & (tv == 1)).sum()), wrong=int((claim & (tv == -1)).sum())))

        X = pd.read_csv(fx, sep="\t", index_col=0).reindex(idx)
        dec = [c for c in X.columns if c.startswith("decl_")]
        if len(dec) == K:
            Dd = X[dec].fillna(False).astype(bool).to_numpy()
            put("Time points with a difference", "kuDIRECT", Dd.ravel(), TG.ravel())
        Xf = pd.read_csv(os.path.join(cdir, f"kudirect_d{d}_test.tsv"), sep="\t", index_col=0).reindex(idx)
        put("Pre-existing difference", "kuDIRECT", (Xf.pre_existing_call == "pre-existing"), T_pre)
        put("Difference persistent", "kuDIRECT", (X.difference_persistence_call == "difference persistent"), T_last)
        put("Response sustained", "kuDIRECT", (X.response_persistence_call == "response sustained"), T_on)
        for tool, name in (("limmadays", "limma"), ("edgerdays", "edgeR"), ("deseq2days", "DESeq2")):
            f = os.path.join(cdir, f"{tool}_d{d}_test.tsv")
            if not os.path.exists(f):
                continue
            Q = pd.read_csv(f, sep="\t").set_index("feature").reindex(idx)
            G = np.column_stack([Q[f"gap_{k}_q"].fillna(1).to_numpy() < A for k in range(1, K + 1)])
            O = np.column_stack([Q[f"onset_{k}_q"].fillna(1).to_numpy() < A for k in range(2, K + 1)])
            put("Time points with a difference", name, G.ravel(), TG.ravel())
            put("Pre-existing difference", name, G[:, 0], T_pre)
            put("Difference persistent", name, G.any(1) & G[:, -1], T_last)
            put("Response sustained", name, O.any(1) & O[:, -1], T_on)
        # pre-existing constructions of Fig. 2a: maSigPro group term, splineTimeR group coefficient, cpam change point at
        # the first day
        f = os.path.join(cdir, f"masigpro_pre_d{d}_test.tsv")
        if os.path.exists(f):
            put("Pre-existing difference", "maSigPro",
                (pd.read_csv(f, sep="\t").set_index("feature").pre_p.reindex(idx) < A).to_numpy(), T_pre)
        f = os.path.join(cdir, f"splinetimer_pre_d{d}_test.tsv")
        if os.path.exists(f):
            put("Pre-existing difference", "splineTimeR",
                (pd.read_csv(f, sep="\t").set_index("feature").pre_q.reindex(idx) < A).to_numpy(), T_pre)
        f = os.path.join(cdir, f"cpam_d{d}_test.tsv")
        if os.path.exists(f):
            Cp = pd.read_csv(f, sep="\t").set_index("feature").reindex(idx)
            t1 = float(pd.read_csv(os.path.join(cdir, "meta.tsv"), sep="\t").time.min())
            put("Pre-existing difference", "cpam",
                (Cp.cc_sig.fillna(False).astype(bool) & (Cp.cc_cp == t1)).to_numpy(), T_pre)
        f = os.path.join(cdir, f"impulse_d{d}_test.tsv")
        if os.path.exists(f):
            I = pd.read_csv(f, sep="\t").set_index("feature").reindex(idx)
            sig = (I.padj.fillna(1) < A).to_numpy() & ~I.isTransient.fillna(False).astype(bool).to_numpy()
            put("Difference persistent", "ImpulseDE2", sig, T_last)
            put("Response sustained", "ImpulseDE2", sig, T_on)
        f = os.path.join(cdir, f"cpam_d{d}_test.tsv")
        if os.path.exists(f):
            C = pd.read_csv(f, sep="\t").set_index("feature").reindex(idx)
            cc = C.cc_sig.fillna(False).astype(bool).to_numpy()
            mono = ~C.cc_shape.astype(str).isin(["cv", "cx"]).to_numpy()
            put("Difference persistent", "cpam", cc & mono, T_last)
            put("Response sustained", "cpam", cc & mono, T_on)
        f = os.path.join(cdir, f"trendy_d{d}_test.tsv")
        if os.path.exists(f):
            Tr = pd.read_csv(f, sep="\t").set_index("feature").reindex(idx)
            okB, okA = (Tr.dif_r2 >= 0.5).to_numpy(), (Tr.intervention_r2 >= 0.5).to_numpy()
            put("Difference persistent", "Trendy", okB & ~((Tr.dif_first != 0) & (Tr.dif_first == -Tr.dif_last)).to_numpy(), T_last)
            put("Response sustained", "Trendy", okA & (Tr.intervention_dep.notna()).to_numpy(), T_on)
D = pd.DataFrame(rows)
D.to_csv(os.path.join(ROOT, f"extra_calls_draws_{READING}.tsv"), sep="	", index=False)   # every split, for the s.d. across splits (Fig. 3a)
MED = D.groupby(["call", "method", "cid"])[["n", "right", "wrong"]].median().reset_index()
S = MED.groupby(["call", "method"])[["n", "right", "wrong"]].sum()
S["precision"] = (100 * S.right / (S.right + S.wrong)).round(1)
S.to_csv(os.path.join(ROOT, f"extra_calls_summary_{READING}.tsv"), sep="	")
MED.to_csv(os.path.join(ROOT, f"extra_calls_by_cid_{READING}.tsv"), sep="	", index=False)   # Fig. 3c per series
print(S.to_string())
