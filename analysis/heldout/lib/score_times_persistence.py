"""Fig. 3a rows aligned to Fig. 2a: the calls of Fig. 2a that held-out real data can check.
The held-out contrasts have one omics layer and no second factor, so the lag and interaction calls cannot be checked.
Against the held-out half read with Welch t (BH within each time point):
  Divergence time / Onset time  the test-half estimate is confirmed when it lies within one sampling step of the held-out
      start (held_out_start: the first time point at which the held-out difference (divergence) or the intervention group's
      change from its first time (onset) is present and every earlier time point is absent), contradicted when it lies
      further away, undecided when the held-out half has no start.
      kuDIRECT change points (kudirect_d*_test.tsv); limma, edgeR, DESeq2 first significant time points of their per-day
      contrasts; cpam change points (cc_cp, co_cp); Trendy breakpoints (dif_dep, intervention_dep); DEtime MAP (divergence).
  Difference transient or persistent / Response back to baseline or sustained  one row each, both directions, read as in
      score_heldout_persistence.py (last two time points pooled, margin min(2 SD, half the peak)); the other tools
      with the constructions of Fig. 2a (limma, edgeR, DESeq2 per-day: transient when significant at some time point
      but not at the last; cpam: shape cv or cx; ImpulseDE2: isTransient; Trendy: first and last segment of opposite
      sign on the difference series). Trendy returns no response call here (the first and last segment of the intervention-group series are not read).
  Order of onset and divergence  four answers: the order built from the two held-out starts is +1 onset first, -1 divergence first, 0 same time point; right when it equals the held-out order (0 =
      same day), wrong on every other feature the held-out half decides; *_dir is the score of the directional calls alone.
Per contrast the median over the 20 splits, summed over contrasts. Writes out/heldout/score_2a_rows.tsv."""
import glob
import os

import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.join(os.environ["HELDOUT_OUT"], "heldout")
A = 0.05
_s = open(os.path.join(os.environ["HELDOUT_LIB"], "score_heldout_persistence.py"), encoding="utf-8").read()
exec(_s[_s.index("def truth("):_s.index("rows = []")])          # persistence truth: +1 transient / back to baseline, -1 persistent / sustained


def held_out_start(Xall, meta, sp, d, idx):
    """Reference of the held-out divergence time and onset time (Fig. 3a). Per time point the Welch reading of the
    held-out half is present (BH q < A), absent (|difference| + t0.95 se < 2 pooled SD) or undecided; the reference is
    the first present time point at which every earlier time point is absent, -1 (not scored) when there is none.
    Divergence: intervention against control group; onset: the intervention group at t against itself at the first
    time point. Returns days, the divergence and onset indices into days, and the reading at the first time point
    (+1 present, -1 absent, 0 undecided)."""
    ids = list(sp[(sp.draw == d) & (sp.half == "truth")]["sample"])
    m = meta.set_index("sample").loc[ids]
    days = sorted(set(m[m.group == "control"].time) & set(m[m.group == "case"].time))
    V = Xall.reindex(idx)
    cell = lambda group, t: V[m.index[(m.group == group).to_numpy() & (m.time == t).to_numpy()]].to_numpy(float)  # noqa: E731

    def reading(a, b):
        va, vb = a.var(1, ddof=1) / a.shape[1], b.var(1, ddof=1) / b.shape[1]
        se = np.sqrt(va + vb)
        df = (va + vb) ** 2 / (va ** 2 / (a.shape[1] - 1) + vb ** 2 / (b.shape[1] - 1))
        diff = a.mean(1) - b.mean(1)
        q = stats.false_discovery_control(np.nan_to_num(2 * stats.t.sf(np.abs(diff / se), df), nan=1.0))
        sd = np.sqrt((a.var(1, ddof=1) * (a.shape[1] - 1) + b.var(1, ddof=1) * (b.shape[1] - 1)) / (a.shape[1] + b.shape[1] - 2))
        absent = (np.abs(diff) + stats.t.ppf(0.95, df) * se) < 2 * sd
        return np.where(q < A, 1, np.where(absent, -1, 0))

    def start(R, offset):
        out = np.full(R.shape[0], -1)
        for i, r in enumerate(R):
            j = np.flatnonzero(r == 1)
            if len(j) and (r[:j[0]] == -1).all():
                out[i] = j[0] + offset
        return out

    G = np.column_stack([reading(cell("case", t), cell("control", t)) for t in days])
    O = np.column_stack([reading(cell("case", t), cell("case", days[0])) for t in days[1:]])
    return np.array(days, float), start(G, 0), start(O, 1), G[:, 0].astype(float)


def to_idx(days, v):
    v = np.asarray(v, float)
    out = np.full(len(v), -1)
    ok = np.isfinite(v)
    out[ok] = np.abs(days[None, :] - v[ok, None]).argmin(1)
    return out


def score_time(est_idx, truth_idx):
    has = est_idx >= 0
    dec = has & (truth_idx >= 0)
    right = dec & (np.abs(est_idx - truth_idx) <= 1)
    return int(has.sum()), int(right.sum()), int((dec & ~right).sum())


rows = []
for cdir in sorted(glob.glob(os.path.join(ROOT, "*"))):
    if not os.path.isdir(cdir):
        continue
    cid = os.path.basename(cdir)
    Xall = pd.read_csv(os.path.join(cdir, "X.tsv.gz"), sep="\t", index_col=0)
    meta = pd.read_csv(os.path.join(cdir, "meta.tsv"), sep="\t")
    sp = pd.read_csv(os.path.join(cdir, "splits.tsv"), sep="\t")
    for d in range(20):
        fd_ = os.path.join(cdir, f"kudirect_d{d}_test.tsv")
        fx = os.path.join(cdir, f"kudirect_d{d}_test.tsv")
        if not (os.path.exists(fd_) and os.path.exists(fx)):
            continue
        Dt = pd.read_csv(fd_, sep="\t", index_col=0)
        idx = Dt.index
        X3 = pd.read_csv(fx, sep="\t", index_col=0).reindex(idx)
        days, tdiv, ton, _ = held_out_start(Xall, meta, sp, d, idx)
        TG, TO = truth(Xall, meta, sp, d, idx)

        def put(call, m, tup, dirs=None):
            rows.append(dict(cid=cid, draw=d, call=call, method=m, n=tup[0], right=tup[1], wrong=tup[2],
                             **({} if dirs is None else dict(n_dir=dirs[0], right_dir=dirs[1], wrong_dir=dirs[2]))))

        def put_cls(call, m, tr_mask, ap_mask, tv):
            tr_mask, ap_mask = np.asarray(tr_mask, bool), np.asarray(ap_mask, bool)
            right = (tr_mask & (tv == 1)) | (ap_mask & (tv == -1))
            wrong = (tr_mask & (tv == -1)) | (ap_mask & (tv == 1))
            put(call, m, (int((tr_mask | ap_mask).sum()), int(right.sum()), int(wrong.sum())))

        diverging = (Dt.divergence_call.astype(str) == "divergence").to_numpy()
        put("Divergence time", "kuDIRECT", score_time(to_idx(days, np.where(diverging, Dt.divergence_change_point, np.nan)), tdiv))
        put("Onset time", "kuDIRECT", score_time(to_idx(days, np.where(diverging, Dt.onset_change_point, np.nan)), ton))
        c3, r3 = X3.difference_persistence_call.astype(str).to_numpy(), X3.response_persistence_call.astype(str).to_numpy()
        put_cls("Difference transient or persistent", "kuDIRECT", c3 == "difference transient", c3 == "difference persistent", TG)
        put_cls("Response back to baseline or sustained", "kuDIRECT", r3 == "response back to baseline",
                r3 == "response sustained", TO)
        for tool, name in (("limmadays", "limma"), ("edgerdays", "edgeR"), ("deseq2days", "DESeq2")):
            f = os.path.join(cdir, f"{tool}_d{d}_test.tsv")
            if not os.path.exists(f):
                continue
            Q = pd.read_csv(f, sep="\t").set_index("feature").reindex(idx)
            K = len([c for c in Q.columns if c.startswith("gap_") and c.endswith("_q")])
            G = np.column_stack([Q[f"gap_{k}_q"].fillna(1).to_numpy() < A for k in range(1, K + 1)])
            O = np.column_stack([Q[f"onset_{k}_q"].fillna(1).to_numpy() < A for k in range(2, K + 1)])
            put("Divergence time", name, score_time(np.where(G.any(1), G.argmax(1), -1), tdiv))
            fdi, foi = np.where(G.any(1), G.argmax(1), -1), np.where(O.any(1), O.argmax(1) + 1, -1)
            claim = (fdi >= 0) & (foi >= 0)
            csign = np.sign(fdi - foi)
            tdec = (tdiv >= 0) & (ton >= 0)
            tsign = np.sign(tdiv - ton)
            cd_, td_ = claim & (csign != 0), tdec & (tsign != 0)
            put("Order of onset and divergence", name, (int(claim.sum()), int((claim & tdec & (csign == tsign)).sum()),
                                                          int((claim & tdec & (csign != tsign)).sum())),
                dirs=(int(cd_.sum()), int((cd_ & td_ & (csign == tsign)).sum()), int((cd_ & td_ & (csign != tsign)).sum())))
            put("Onset time", name, score_time(np.where(O.any(1), O.argmax(1) + 1, -1), ton))
            put_cls("Difference transient or persistent", name, G.any(1) & ~G[:, -1], G.any(1) & G[:, -1], TG)
            put_cls("Response back to baseline or sustained", name, O.any(1) & ~O[:, -1], O.any(1) & O[:, -1], TO)
        f = os.path.join(cdir, f"cpam_d{d}_test.tsv")
        if os.path.exists(f):
            Cp = pd.read_csv(f, sep="\t").set_index("feature").reindex(idx)
            cc = Cp.cc_sig.fillna(False).astype(bool).to_numpy()
            co = Cp.co_sig.fillna(False).astype(bool).to_numpy()
            put("Divergence time", "cpam", score_time(to_idx(days, np.where(cc, Cp.cc_cp, np.nan)), tdiv))
            put("Onset time", "cpam", score_time(to_idx(days, np.where(co, Cp.co_cp, np.nan)), ton))
            nm = Cp.cc_shape.astype(str).isin(["cv", "cx"]).to_numpy()
            put_cls("Difference transient or persistent", "cpam", cc & nm, cc & ~nm, TG)
            put_cls("Response back to baseline or sustained", "cpam", cc & nm, cc & ~nm, TO)
        f = os.path.join(cdir, f"trendy_d{d}_test.tsv")
        if os.path.exists(f):
            Tr = pd.read_csv(f, sep="\t").set_index("feature").reindex(idx)
            okB, okA = (Tr.dif_r2 >= 0.5).to_numpy(), (Tr.intervention_r2 >= 0.5).to_numpy()
            put("Divergence time", "Trendy", score_time(to_idx(days, np.where(okB, Tr.dif_dep, np.nan)), tdiv))
            put("Onset time", "Trendy", score_time(to_idx(days, np.where(okA, Tr.intervention_dep, np.nan)), ton))
            rev = ((Tr.dif_first != 0) & (Tr.dif_first == -Tr.dif_last)).to_numpy()
            put_cls("Difference transient or persistent", "Trendy", okB & rev, okB & ~rev, TG)
        f = os.path.join(cdir, f"impulse_d{d}_test.tsv")
        if os.path.exists(f):
            I = pd.read_csv(f, sep="\t").set_index("feature").reindex(idx)
            sig = (I.padj.fillna(1) < A).to_numpy()
            tr = I.isTransient.fillna(False).astype(bool).to_numpy()
            put_cls("Difference transient or persistent", "ImpulseDE2", sig & tr, sig & ~tr, TG)
            put_cls("Response back to baseline or sustained", "ImpulseDE2", sig & tr, sig & ~tr, TO)
        f = os.path.join(cdir, f"detime_d{d}_test.tsv")
        if os.path.exists(f):
            De = pd.read_csv(f, sep="\t").set_index("feature").reindex(idx)
            put("Divergence time", "DEtime", score_time(to_idx(days, De.MAP), tdiv))
    print(cid, flush=True)
D = pd.DataFrame(rows)
D.to_csv(os.path.join(ROOT, "score_2a_rows_draws.tsv"), sep="	", index=False)   # every split, for the s.d. across splits (Fig. 3a)
NRW = ["n", "right", "wrong", "n_dir", "right_dir", "wrong_dir"]          # *_dir: the order only
S = D.groupby(["call", "method", "cid"])[NRW].median().groupby(["call", "method"]).sum(min_count=1)
S["precision"] = (100 * S.right / (S.right + S.wrong)).round(1)
S["precision_dir"] = (100 * S.right_dir / (S.right_dir + S.wrong_dir)).round(1)
S.to_csv(os.path.join(ROOT, "score_2a_rows.tsv"), sep="\t")
D.groupby(["call", "method", "cid"])[NRW].median().to_csv(
    os.path.join(ROOT, "score_2a_rows_by_cid.tsv"), sep="\t")                     # Fig. 3c per series
print(S.to_string())
