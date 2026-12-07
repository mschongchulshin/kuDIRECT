"""Persistence calls of Fig. 3a on held-out real data. Truth on the held-out half (Welch t on the tail, the last two time
points pooled by precision as in the package): the margin is the smaller of two pooled SD and half of the series' own
peak before the tail. Transient / back to baseline: equivalence within the margin (two one-sided t tests at 0.05). Persistent / sustained:
the difference exceeds the margin (one-sided t at 0.05). Otherwise undecided. The same reading for every method."""
import glob
import os

import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.join(os.environ["HELDOUT_OUT"], "heldout")
A = 0.05


def truth(Xall, meta, sp, d, idx):
    ids = list(sp[(sp.draw == d) & (sp.half == "truth")]["sample"])
    m = meta.set_index("sample").loc[ids]
    days = sorted(set(m[m.group == "control"].time) & set(m[m.group == "case"].time))
    V = Xall.reindex(idx)
    cell = lambda group, t: V[m.index[(m.group == group).to_numpy() & (m.time == t).to_numpy()]].to_numpy(float)  # noqa: E731

    def series(kind):
        diffs, ses, dfs, sds = [], [], [], []
        for t in days:
            a = cell("case", t)
            b = cell("control", t) if kind == "difference" else cell("case", days[0])
            va, vb = a.var(1, ddof=1) / a.shape[1], b.var(1, ddof=1) / b.shape[1]
            diffs.append(a.mean(1) - b.mean(1))
            ses.append(np.sqrt(va + vb))
            dfs.append((va + vb) ** 2 / (va ** 2 / (a.shape[1] - 1) + vb ** 2 / (b.shape[1] - 1)))
            sds.append(np.sqrt((a.var(1, ddof=1) * (a.shape[1] - 1) + b.var(1, ddof=1) * (b.shape[1] - 1))
                               / (a.shape[1] + b.shape[1] - 2)))
        D, S, F, SD = (np.column_stack(x) for x in (diffs, ses, dfs, sds))
        tail = max(1, min(2, D.shape[1] - 1))           # Pool the last two time points.
        peak = np.nanmax(np.abs(D[:, :-tail]), axis=1)
        w = 1.0 / S[:, -tail:] ** 2
        b = np.nansum(w * D[:, -tail:], axis=1) / np.nansum(w, axis=1)
        se, df = 1.0 / np.sqrt(np.nansum(w, axis=1)), np.nanmin(F[:, -tail:], axis=1)
        marg = np.minimum(2 * np.sqrt(np.nanmean(SD ** 2, axis=1)), 0.5 * peak)
        with np.errstate(invalid="ignore", divide="ignore"):
            p_eq = np.maximum(stats.t.sf((b + marg) / se, df), stats.t.sf((marg - b) / se, df))
            p_ap = stats.t.sf((np.abs(b) - marg) / se, df)
        return np.where(p_eq < A, 1, np.where(p_ap < A, -1, 0))   # +1 transient / back to baseline, -1 persistent / sustained

    return series("difference"), series("onset")


rows = []
for cdir in sorted(glob.glob(os.path.join(ROOT, "*"))):
    if not os.path.isdir(cdir):
        continue
    cid = os.path.basename(cdir)
    Xall = pd.read_csv(os.path.join(cdir, "X.tsv.gz"), sep="\t", index_col=0)
    meta = pd.read_csv(os.path.join(cdir, "meta.tsv"), sep="\t")
    sp = pd.read_csv(os.path.join(cdir, "splits.tsv"), sep="\t")
    for d in range(20):
        fx = os.path.join(cdir, f"kudirect_d{d}_test.tsv")
        if not os.path.exists(fx):
            continue
        X3 = pd.read_csv(fx, sep="\t", index_col=0)
        idx = X3.index
        TG, TO = truth(Xall, meta, sp, d, idx)
        C = {}
        c3, r3 = X3.difference_persistence_call.astype(str).to_numpy(), X3.response_persistence_call.astype(str).to_numpy()
        C["kuDIRECT"] = dict(gt=c3 == "difference transient", gp=c3 == "difference persistent", bb=r3 == "response back to baseline",
                           rs=r3 == "response sustained")
        # other methods: only the cells Fig. 2a marks as returned, with the constructions of score_time_points.py
        for tool, name in (("limmadays", "limma"), ("edgerdays", "edgeR"), ("deseq2days", "DESeq2")):
            f = os.path.join(cdir, f"{tool}_d{d}_test.tsv")
            if not os.path.exists(f):
                continue
            Q = pd.read_csv(f, sep="	").set_index("feature").reindex(idx)
            K = len([c for c in Q.columns if c.startswith("gap_") and c.endswith("_q")])
            G = np.column_stack([Q[f"gap_{k}_q"].fillna(1).to_numpy() < A for k in range(1, K + 1)])
            O = np.column_stack([Q[f"onset_{k}_q"].fillna(1).to_numpy() < A for k in range(2, K + 1)])
            C[name] = dict(gp=G.any(1) & G[:, -1], rs=O.any(1) & O[:, -1])
        f = os.path.join(cdir, f"impulse_d{d}_test.tsv")
        if os.path.exists(f):
            I = pd.read_csv(f, sep="	").set_index("feature").reindex(idx)
            sig = (I.padj.fillna(1) < A).to_numpy() & ~I.isTransient.fillna(False).astype(bool).to_numpy()
            C["ImpulseDE2"] = dict(gp=sig, rs=sig)
        f = os.path.join(cdir, f"cpam_d{d}_test.tsv")
        if os.path.exists(f):
            Cp = pd.read_csv(f, sep="	").set_index("feature").reindex(idx)
            cc = Cp.cc_sig.fillna(False).astype(bool).to_numpy()
            mono = ~Cp.cc_shape.astype(str).isin(["cv", "cx"]).to_numpy()
            C["cpam"] = dict(gp=cc & mono, rs=cc & mono)
        f = os.path.join(cdir, f"trendy_d{d}_test.tsv")
        if os.path.exists(f):
            Tr = pd.read_csv(f, sep="	").set_index("feature").reindex(idx)
            okB, okA = (Tr.dif_r2 >= 0.5).to_numpy(), (Tr.intervention_r2 >= 0.5).to_numpy()
            C["Trendy"] = dict(gp=okB & ~((Tr.dif_first != 0) & (Tr.dif_first == -Tr.dif_last)).to_numpy(),
                               rs=okA & Tr.intervention_dep.notna().to_numpy())
        for m, c in C.items():
            for key, call, tv, want in (("gt", "Difference transient", TG, 1), ("gp", "Difference persistent", TG, -1),
                                        ("bb", "Back to baseline", TO, 1), ("rs", "Response sustained", TO, -1)):
                if key not in c:
                    continue
                cl = np.asarray(c[key], bool)
                rows.append(dict(cid=cid, draw=d, call=call, method=m, n=int(cl.sum()),
                                 right=int((cl & (tv == want)).sum()), wrong=int((cl & (tv == -want)).sum())))
    print(cid, flush=True)
D = pd.DataFrame(rows)
S = D.groupby(["call", "method", "cid"])[["n", "right", "wrong"]].median().groupby(["call", "method"]).sum()
S["precision"] = (100 * S.right / (S.right + S.wrong)).round(1)
S.to_csv(os.path.join(ROOT, "score_persistence.tsv"), sep="\t")
print(S.to_string())
