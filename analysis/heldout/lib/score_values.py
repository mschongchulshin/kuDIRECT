"""Held-out replicates (Fig. 3a, Supplementary Fig. 3) and mock comparisons (Fig. 3c) scored with one construction of
every value, values.py, the module the simulation scorer reads too. Only the methods that Fig. 2a marks are scored."""
import glob
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.environ["HELDOUT_LIB"])
import values as VL  # noqa: E402
sys.path.insert(0, os.environ["HELDOUT_LIB"])
import scope as SC
import table_order as TO

T0 = time.perf_counter()
ROOT, MOCK, SRC, MARKDOWN = os.path.join(os.environ["HELDOUT_OUT"], "heldout"), os.path.join(os.environ["HELDOUT_OUT"], "mock"), os.environ["HELDOUT_LIB"], os.path.join(os.environ["HELDOUT_OUT"], "markdown")
A = VL.ALPHA


def defs(path, stop, subs=()):
    s = open(path, encoding="utf-8").read()
    s = s[:s.index(stop)] if stop else s
    for a_, b_ in subs:
        assert a_ in s, (path, a_)
        s = s.replace(a_, b_)
    ns = {"__name__": "score_values_definitions"}
    exec(s, ns)
    return ns


S26 = defs(os.path.join(SRC, "base_rates.py"), "\nrows = []")
S07, S11, S15, truth_10 = S26["S07"], S26["S11"], S26["S15"], S26["truth_10"]
S04 = defs(os.path.join(SRC, "score_order_transient.py"), "rows, fails = [], []")
assert S07["ALPHA"] == A and S15["A"] == A and S04["ALPHA"] == A
ROWS3 = ["Divergence at any time point", "Time points with a difference", "Pre-existing difference", "Divergence time",
         "Onset time", "Order of onset and divergence", "Difference transient or persistent",
         "Response back to baseline or sustained"]
MARKED = {r: [m for (rr, m), v in VL.MARKS.items() if rr == r and v > 0] for r in ROWS3}
cdirs = [c for c in sorted(glob.glob(os.path.join(ROOT, "*"))) if os.path.isdir(c)]
cdirs = SC.analysed(cdirs)                                         # without the three excluded contrasts
assert len(cdirs) == SC.N_ANALYSED, [os.path.basename(c) for c in cdirs]
ANALYSED = {os.path.basename(c) for c in cdirs}

ROWS, UNITS, PEND, SPL = [], [], [], {}
TU = {}               # (cid, draw, time row) -> method -> per-feature outcome of the time rule


def at(V, row, m, pos):
    v = V[(row, m)]
    return v[pos] if v.ndim == 1 else v[pos, :]


for cdir in cdirs:
    cid = os.path.basename(cdir)
    Xall = pd.read_csv(os.path.join(cdir, "X.tsv.gz"), sep="\t", index_col=0)
    XI = Xall.index.astype(str)              # string ids for the value arrays; Xall keeps its own ids for the truths
    meta = pd.read_csv(os.path.join(cdir, "meta.tsv"), sep="\t")
    sp = pd.read_csv(os.path.join(cdir, "splits.tsv"), sep="\t")
    for d in range(20):
        fdf = os.path.join(cdir, f"kudirect_d{d}_test.tsv")
        if not os.path.exists(fdf):
            continue
        times = VL.heldout_times(meta, sp, d, "test")
        raw = VL.raw_heldout(cdir, d, XI)
        V = VL.feature_values(raw, times)
        PEND += [(cid, d, *p) for p in VL.pending(raw)]

        def put(row, m, n, right, wrong, dirs=None):
            ROWS.append(dict(cid=cid, draw=d, call=row, method=m, n=int(n), right=int(right),
                             wrong=int(wrong), **(dict(n_dir=dirs[0], right_dir=dirs[1], wrong_dir=dirs[2])
                                                  if dirs else {})))

        def unit(row, m, value, truth):          # per-unit value and truth, for the extra values
            UNITS.append((cid, d, row, m, value, truth))

        for row in ROWS3:
            for m in MARKED[row]:
                SPL.setdefault((row, m), [0, 0])[1] += 1
                SPL[(row, m)][0] += (row, m) in V
        # ---------------------------------------------------------------------------------- divergence (score_divergence.py)
        if os.path.exists(os.path.join(cdir, f"limma_d{d}_truth.tsv")):
            T = S07["truth_welch"](cid, d, Xall, meta, sp)
            pos = XI.get_indexer(T.index.astype(str))
            assert (pos >= 0).all()
            tv = T.to_numpy()
            for m in MARKED["Divergence at any time point"]:
                if ("Divergence at any time point", m) not in V:
                    continue
                c = np.isfinite(at(V, "Divergence at any time point", m, pos))
                put("Divergence at any time point", m, c.sum(), (c & (tv == 1)).sum(), (c & (tv == -1)).sum())
                unit("Divergence at any time point", m, np.where(c, 1.0, np.nan), np.where(np.isin(tv, [1, -1]), tv, np.nan))
        # ---------------------------------------------------------------------------------- time points, pre-existing (score_time_points.py)
        ft = os.path.join(cdir, f"limma_d{d}_truth.tsv")
        T1 = None                              # the t_1 reading of the held-out half
        if os.path.exists(ft):
            L = pd.read_csv(ft, sep="\t").set_index("feature")
            pos = XI.get_indexer(L.index.astype(str))
            assert (pos >= 0).all()
            TG = truth_10(cdir, d, Xall, meta, sp)
            T1 = pd.Series(TG[:, 0], index=L.index.astype(str))
            for m in MARKED["Time points with a difference"]:
                if ("Time points with a difference", m) not in V:
                    continue
                G = at(V, "Time points with a difference", m, pos)
                assert G.shape[1] == TG.shape[1], (cid, d, m, "test and truth halves keep different time points")
                g, tvv = G.ravel(), TG.ravel()
                put("Time points with a difference", m, g.sum(), (g & (tvv == 1)).sum(), (g & (tvv == -1)).sum())
                unit("Time points with a difference", m, np.where(g, 1.0, np.nan), np.where(np.isin(tvv, [1, -1]), tvv, np.nan))
            tp = TG[:, 0]
            for m in MARKED["Pre-existing difference"]:
                if ("Pre-existing difference", m) not in V:
                    continue
                c = np.isfinite(at(V, "Pre-existing difference", m, pos))
                put("Pre-existing difference", m, c.sum(), (c & (tp == 1)).sum(), (c & (tp == -1)).sum())
                unit("Pre-existing difference", m, np.where(c, 1.0, np.nan), np.where(np.isin(tp, [1, -1]), tp, np.nan))
        # ---------------------------------------------------------------------------------- times, order, difference, response
        Dt = pd.read_csv(fdf, sep="\t", index_col=0)
        idx = Dt.index.astype(str)
        pos = XI.get_indexer(idx)
        assert (pos >= 0).all()
        days, tdiv, ton, _ = S15["held_out_start"](Xall, meta, sp, d, Dt.index)      # the held-out starts (reference A)
        t1r = T1.reindex(idx).fillna(0).to_numpy(float) if T1 is not None else np.zeros(len(idx))
        for row, tt in (("Divergence time", tdiv), ("Onset time", ton)):
            for m in MARKED[row]:
                if (row, m) in V:
                    # the absolute time rule of the simulation, values.py
                    # score_time_abs (the value is not snapped onto the grid);
                    # a divergence time at or before t_1 by the t_1 reading
                    v = at(V, row, m, pos)
                    rules = dict(t1_claim=VL.t1_claim(m, v, days), t1_truth=t1r) if row == "Divergence time" else {}
                    o = VL.time_outcome(days, v, tt, **rules)
                    put(row, m, np.isfinite(o).sum(), (o == 1).sum(), (o == -1).sum())
                    TU.setdefault((cid, d, row), {})[m] = o          # per feature, for the same-feature comparison
        tO = np.asarray(S11["welch_reading"](Xall, meta, sp, d, Dt.index)["O"], float)
        for m in MARKED["Order of onset and divergence"]:
            if ("Order of onset and divergence", m) not in V:
                continue
            s = at(V, "Order of onset and divergence", m, pos)
            mk = np.isfinite(s)
            r = S04["score_O"]((mk, np.nan_to_num(s)), tO)
            put("Order of onset and divergence", m, r["n"], r["right"], r["wrong"], (r["n_dir"], r["right_dir"], r["wrong_dir"]))
            unit("Order of onset and divergence", m, s, tO)
        TGp, TOp = S15["truth"](Xall, meta, sp, d, Dt.index)
        for row, tv in (("Difference transient or persistent", TGp), ("Response back to baseline or sustained", TOp)):
            for m in MARKED[row]:
                if (row, m) not in V:
                    continue
                s = at(V, row, m, pos)
                tr_, ap_ = s == 1, s == -1
                put(row, m, (tr_ | ap_).sum(), ((tr_ & (tv == 1)) | (ap_ & (tv == -1))).sum(),
                    ((tr_ & (tv == -1)) | (ap_ & (tv == 1))).sum())
                unit(row, m, s, np.where(np.isin(tv, [1, -1]), tv, np.nan).astype(float))
    print(cid, f"{time.perf_counter() - T0:.0f} s", flush=True)

D = pd.DataFrame(ROWS)
D.to_csv(os.path.join(ROOT, "values_draws.tsv"), sep="\t", index=False)
NRW = ["n", "right", "wrong", "n_dir", "right_dir", "wrong_dir"]
# the sum over the 20 splits of each contrast; splits = splits summed
_g = TO.groups(D, ["call", "method", "cid"])
BYC = _g[["n", "right", "wrong"]].sum()
for _c in ("n_dir", "right_dir", "wrong_dir"):
    BYC[_c] = _g[_c].sum(min_count=1) if _c in D else np.nan
BYC["splits"] = _g.draw.nunique()
assert (BYC.splits == 20).all(), BYC[BYC.splits != 20]
BYC[NRW + ["splits"]].to_csv(os.path.join(ROOT, "values_by_contrast.tsv"), sep="\t")
pd.DataFrame([dict(call=c, method=m, splits_run=v[0], splits_total=v[1]) for (c, m), v in SPL.items()]).to_csv(
    os.path.join(ROOT, "values_splits.tsv"), sep="\t", index=False)
P = pd.DataFrame(PEND, columns=["cid", "draw", "row", "method", "missing"])
P.groupby(["row", "method", "missing"]).size().rename("splits").reset_index().to_csv(
    os.path.join(ROOT, "values_pending.tsv"), sep="\t", index=False)

# ============================================================================================ pooled over the contrasts
BR = pd.read_csv(os.path.join(ROOT, "base_rate_draws.tsv"), sep="\t")
assert set(BR.cid) >= ANALYSED
BR = BR[BR.cid.isin(ANALYSED)].reset_index(drop=True)             # the base rates of the 12 contrasts
cols = ["cid", "draw", "call", "method", "right", "wrong"]
DIR = ["right_dir", "wrong_dir"]
for c in DIR:
    if c not in D:
        D[c] = np.nan
COMPLETE = {k for k, v in SPL.items() if v[0] == v[1]}
INCOMPLETE = sorted(k for k, v in SPL.items() if 0 < v[0] < v[1])
Dc = D[[(c, m) in COMPLETE for c, m in zip(D.call, D.method)]]
AL = pd.concat([Dc[cols + DIR], BR[cols + DIR]])
C = TO.groups(AL, ["call", "method", "cid"])[["right", "wrong"]].sum()
CD = TO.groups(AL, ["call", "method"])[DIR].sum(min_count=1)
rng = np.random.default_rng(20261026)
cids = sorted(AL.cid.unique())
assert len(cids) == SC.N_ANALYSED and set(cids) == ANALYSED
IDX = rng.dirichlet(np.ones(len(cids)), size=2000)              # Bayesian bootstrap: Dirichlet(1, ..., 1) weights of the contrasts
SPLD = {k: v for k, v in SPL.items()}
prow = []
for (call, m), g in C.groupby(level=[0, 1], sort=False):
    g = g.droplevel([0, 1]).reindex(cids).fillna(0)
    R_, W_ = g.right.to_numpy(float), g.wrong.to_numpy(float)
    if R_.sum() + W_.sum() == 0:
        continue
    rb, wb = (IDX @ R_), (IDX @ W_)
    ok = (rb + wb) > 0
    pb = 100 * rb[ok] / (rb[ok] + wb[ok])
    rd_, wd_ = CD.loc[(call, m)]
    sr, st = SPLD.get((call, m), [300, 300]) if m != "base rate" else [np.nan, np.nan]
    prow.append(dict(call=call, method=m, precision=100 * R_.sum() / (R_.sum() + W_.sum()),
                     lo=np.percentile(pb, 2.5), hi=np.percentile(pb, 97.5), checked=(R_.sum() + W_.sum()) / 20,
                     right=R_.sum(), wrong=W_.sum(),
                     precision_dir=100 * rd_ / (rd_ + wd_) if rd_ + wd_ > 0 else np.nan,
                     checked_dir=(rd_ + wd_) / 20, right_dir=rd_, wrong_dir=wd_, splits_run=sr, splits_total=st))
PC = pd.DataFrame(prow).round(2)
PC.to_csv(os.path.join(ROOT, "precision_pooled_ci.tsv"), sep="\t", index=False)
drows = []
for call in C.index.get_level_values(0).unique():
    g = C.loc[call]
    if "kuDIRECT" not in g.index.get_level_values(0):
        continue
    dd = g.loc["kuDIRECT"].reindex(cids).fillna(0)
    R1, W1 = dd.right.to_numpy(float), dd.wrong.to_numpy(float)
    r1, w1 = (IDX @ R1), (IDX @ W1)
    for m in g.index.get_level_values(0).unique():
        if m in ("kuDIRECT", "base rate"):
            continue
        e = g.loc[m].reindex(cids).fillna(0)
        R2, W2 = e.right.to_numpy(float), e.wrong.to_numpy(float)
        if R2.sum() + W2.sum() == 0:
            continue
        r2, w2 = (IDX @ R2), (IDX @ W2)
        ok = (r1 + w1 > 0) & (r2 + w2 > 0)
        diff = 100 * r1[ok] / (r1[ok] + w1[ok]) - 100 * r2[ok] / (r2[ok] + w2[ok])
        drows.append(dict(call=call, method=m,
                          difference=100 * R1.sum() / (R1.sum() + W1.sum()) - 100 * R2.sum() / (R2.sum() + W2.sum()),
                          lo=np.percentile(diff, 2.5), hi=np.percentile(diff, 97.5), p_le0=float(np.mean(diff <= 0)),
                          resamples=int(ok.sum())))
PD = pd.DataFrame(drows).round(3)
PD.to_csv(os.path.join(ROOT, "precision_paired_difference.tsv"), sep="\t", index=False)

SF, SFN = {}, {}
for (cid, d, row), M in TU.items():
    if "kuDIRECT" not in M or (row, "kuDIRECT") not in COMPLETE:
        continue
    od = M["kuDIRECT"]
    for m, om in M.items():
        if m == "kuDIRECT" or (row, m) not in COMPLETE:
            continue
        both = np.isfinite(od) & np.isfinite(om)
        a = SF.setdefault((row, m), {c: np.zeros(4) for c in cids})
        a[cid] += [(both & (od == 1)).sum(), (both & (od == -1)).sum(), (both & (om == 1)).sum(), (both & (om == -1)).sum()]
        SFN[(row, m)] = SFN.get((row, m), 0) + int(both.sum())
srows = []
for (row, m), per in SF.items():
    Mx = np.array([per[c] for c in cids], float)               # contrasts x (kuDIRECT right, wrong, method right, wrong)
    r1, w1, r2, w2 = (IDX @ (Mx[:, k]) for k in range(4))
    ok = (r1 + w1 > 0) & (r2 + w2 > 0)
    diff = 100 * r1[ok] / (r1[ok] + w1[ok]) - 100 * r2[ok] / (r2[ok] + w2[ok])
    R1, W1, R2, W2 = Mx.sum(0)
    srows.append(dict(call=row, method=m, same_per_split=SFN[(row, m)] / 20, kudirect_right=R1, kudirect_wrong=W1,
                      method_right=R2, method_wrong=W2,
                      kudirect_precision=100 * R1 / (R1 + W1) if R1 + W1 else np.nan,
                      method_precision=100 * R2 / (R2 + W2) if R2 + W2 else np.nan,
                      difference=(100 * R1 / (R1 + W1) - 100 * R2 / (R2 + W2)) if (R1 + W1) and (R2 + W2) else np.nan,
                      lo=np.percentile(diff, 2.5) if ok.any() else np.nan,
                      hi=np.percentile(diff, 97.5) if ok.any() else np.nan, resamples=int(ok.sum())))
SAME = pd.DataFrame(srows, columns=["call", "method", "same_per_split", "kudirect_right", "kudirect_wrong", "method_right",
                                    "method_wrong", "kudirect_precision", "method_precision", "difference", "lo", "hi",
                                    "resamples"]).round(3)
SAME.to_csv(os.path.join(ROOT, "times_same_features.tsv"), sep="\t", index=False)

# ============================================================================================ table of the held-out times, heldout_times_table.py
defs(os.path.join(SRC, "heldout_times_table.py"), None, subs=(
    # the number of analysed contrasts in the legend (scope.py)
    ("the 15 public contrasts", f"the {SC.N_ANALYSED} public contrasts"),
    ("of the 15 contrasts", f"of the {SC.N_ANALYSED} contrasts"),
    ("15개 ", f"{SC.N_ANALYSED}개 "),
    ("ImpulseDE2 for the onset time is marked in Fig. 2a but was not run on the held-out splits.", "IMPULSE_EN"),
    ("시작 시간에 대한 ImpulseDE2는 그림 2a에 표시되어 있으나 보류 분할에서 실행되지 않았다.", "IMPULSE_KO"),
    ("print(T.to_string())", "pass"),
    # the same-feature comparison and the time rules of this script in the legend
    ('SAME = None', 'SAME = "times_same_features.tsv"'),
    # the two sentences as heldout_times_table.py writes them (string literals split over two source lines)
    ('"A time value is confirmed when its nearest sampled time point lies within one sampling interval of the first "\n'
     '     "significant time point of the held-out half and contradicted when it lies further away."', '"RULE_EN"'),
    ('"시간 값은 그것에 가장 가까운 샘플링 시점이 보류 반쪽의 첫 유의 시점의 한 샘플링 간격 안에 놓일 때 확인되고 더 "\n'
     '     "멀리 놓일 때 반박된다."', '"RULE_KO"')))
_md = os.path.join(MARKDOWN, "heldout_times.md")
_t = open(_md, encoding="utf-8").read()
# the ImpulseDE2 sentence of heldout_times_table.py holds only while the ImpulseDE2 onset rows are not complete (methods_worker_segments.R runs impulse2);
# once they are, the sentence and its translation leave the legend
if ("Onset time", "ImpulseDE2") in COMPLETE:
    _t = _t.replace("IMPULSE_EN\n\n> [직역] IMPULSE_KO\n\n", "")
else:
    _t = _t.replace("IMPULSE_EN", "ImpulseDE2 for the onset time is marked in Fig. 2a, and its held-out runs were not "
                                  "complete when this table was written.")
    _t = _t.replace("IMPULSE_KO", "시작 시간에 대한 ImpulseDE2는 그림 2a에 표시되어 있으며, 이 표를 쓸 때 그것의 보류 실행은 "
                                  "끝나지 않았다.")
assert "IMPULSE_" not in _t
# the absolute time rule of values.score_time_abs (no snapping) and the t_1 reading
_t = _t.replace("RULE_EN", "A time value is confirmed when it lies within one sampling interval of the first significant "
                           "time point of the held-out half and contradicted when it lies further away. A divergence time "
                           "at or before the first sampled time point is confirmed when the held-out half shows a "
                           "significant difference at that time point and contradicted when the difference there lies within two "
                           "pooled standard deviations.")
_t = _t.replace("RULE_KO", "시간 값은 그것이 보류 반쪽의 첫 유의 시점의 한 샘플링 간격 안에 놓일 때 확인되고 더 멀리 놓일 때 "
                           "반박된다. 첫 샘플링 시점에 또는 그 전에 놓인 분기 시간은 보류 반쪽이 그 시점에서 유의한 간격을 "
                           "보일 때 확인되고 그곳의 간격이 두 합동 표준편차 안에 놓일 때 반박된다.")
assert "RULE_" not in _t
open(_md, "w", encoding="utf-8").write(_t)

# ============================================================================================ extra values
MULTI = {"Order of onset and divergence": (1.0, -1.0, 0.0), "Difference transient or persistent": (1.0, -1.0),
         "Response back to baseline or sustained": (1.0, -1.0)}
UD = {}
for cid, d, call, m, v, t in UNITS:
    if (call, m) in COMPLETE:
        UD.setdefault((cid, d, call), {})[m] = (np.asarray(v, float), np.asarray(t, float))
ER = []
CALLM = {}
for (cid, d, call), M in UD.items():
    CALLM.setdefault(call, set()).update(M)
for (cid, d, call), M in UD.items():
    if "kuDIRECT" not in M:
        continue
    dv, t = M["kuDIRECT"]
    dchk = np.isfinite(dv) & np.isfinite(t)
    dright = dchk & (dv == t)
    for m in sorted(CALLM[call] - {"kuDIRECT"}):
        # a method with no output in this split returns no value here
        mv, t2 = M.get(m, (np.full(len(t), np.nan), t))
        assert np.array_equal(np.isnan(t), np.isnan(t2)) and np.array_equal(t[~np.isnan(t)], t2[~np.isnan(t2)])
        mchk = np.isfinite(mv) & np.isfinite(t)
        mright = mchk & (mv == t)
        extra, both = mchk & ~dchk, mchk & dchk
        same, dis, donly = both & (mv == dv), both & (mv != dv), dchk & ~mchk
        r = dict(cid=cid, draw=d, call=call, method=m, checked=int(mchk.sum()), checked_kudirect=int(dchk.sum()),
                 extra_n=int(extra.sum()), extra_right=int((extra & mright).sum()),
                 extra_wrong=int((extra & ~mright).sum()), same_n=int(same.sum()), same_right=int((same & mright).sum()),
                 disagree_n=int(dis.sum()), disagree_kudirect_right=int((dis & dright).sum()),
                 disagree_method_right=int((dis & mright).sum()),
                 disagree_neither_right=int((dis & ~dright & ~mright).sum()),
                 kudirect_only_n=int(donly.sum()), kudirect_only_right=int((donly & dright).sum()))
        te = t[extra]
        rc = max(int((te == v_).sum()) for v_ in MULTI[call]) if call in MULTI else 0
        r.update(extra_const_right=rc, extra_const_wrong=int(extra.sum()) - rc if call in MULTI else 0)
        ER.append(r)
ER = pd.DataFrame(ER)
NUM = [c for c in ER.columns if c not in ("cid", "draw", "call", "method")]
BRp = BR.assign(p_base=BR.right / (BR.right + BR.wrong))[["cid", "draw", "call", "p_base"]]
PCi = PC.set_index(["call", "method"])


def boot(Rc, Wc):
    rb, wb = (IDX @ Rc), (IDX @ Wc)
    ok = (rb + wb) > 0
    pb = 100 * rb[ok] / (rb[ok] + wb[ok])
    return (np.percentile(pb, 2.5), np.percentile(pb, 97.5)) if ok.any() else (np.nan, np.nan)


def prec(r, w):
    return 100 * r / (r + w) if r + w > 0 else np.nan


out = []
for (call, m), g in ER.groupby(["call", "method"]):
    s = g[NUM].sum()
    pc = g.groupby("cid")[NUM].sum().reindex(cids).fillna(0)
    elo, ehi = boot(pc.extra_right.to_numpy(float), pc.extra_wrong.to_numpy(float))
    slo, shi = boot(pc.same_right.to_numpy(float), (pc.same_n - pc.same_right).to_numpy(float))
    gb = g.merge(BRp, on=["cid", "draw", "call"], how="left")
    brm = 100 * float((gb.extra_n * gb.p_base.fillna(0)).sum()) / s.extra_n if s.extra_n else np.nan
    out.append(dict(call=call, method=m, checked_per_split=s.checked / 20, checked_kudirect_per_split=s.checked_kudirect / 20,
                    precision=PCi.precision.get((call, m), np.nan), base_rate=PCi.precision.get((call, "base rate"), np.nan),
                    extra_n=s.extra_n, extra_right=s.extra_right, extra_wrong=s.extra_wrong, extra_per_split=s.extra_n / 20,
                    extra_share=100 * s.extra_n / s.checked if s.checked else np.nan,
                    extra_precision=prec(s.extra_right, s.extra_wrong), extra_lo=elo, extra_hi=ehi,
                    base_rate_matched=brm,
                    extra_const_precision=prec(s.extra_const_right, s.extra_const_wrong) if call in MULTI else np.nan,
                    same_n=s.same_n, same_right=s.same_right, same_per_split=s.same_n / 20,
                    same_precision=prec(s.same_right, s.same_n - s.same_right), same_lo=slo, same_hi=shi,
                    disagree_n=s.disagree_n, disagree_per_split=s.disagree_n / 20,
                    disagree_kudirect_right=s.disagree_kudirect_right, disagree_method_right=s.disagree_method_right,
                    disagree_neither_right=s.disagree_neither_right, kudirect_only_n=s.kudirect_only_n,
                    kudirect_only_right=s.kudirect_only_right, kudirect_only_per_split=s.kudirect_only_n / 20,
                    kudirect_only_precision=prec(s.kudirect_only_right, s.kudirect_only_n - s.kudirect_only_right)))
EV = pd.DataFrame(out)
# check: extra + same + disagree = the method's right + wrong of precision_pooled_ci.tsv, and the same for kuDIRECT
EV["_m"] = [PCi.right.get((c, m), np.nan) + PCi.wrong.get((c, m), np.nan) for c, m in zip(EV.call, EV.method)]
EV["_d"] = [PCi.right.get((c, "kuDIRECT"), np.nan) + PCi.wrong.get((c, "kuDIRECT"), np.nan) for c in EV.call]
assert ((EV.extra_n + EV.same_n + EV.disagree_n) == EV._m).all(), "extra values do not add up (method)"
assert ((EV.kudirect_only_n + EV.same_n + EV.disagree_n) == EV._d).all(), "extra values do not add up (kuDIRECT)"
EV.drop(columns=["_m", "_d"]).round(4).to_csv(os.path.join(ROOT, "extra_values.tsv"), sep="\t", index=False)

# ============================================================================================ mock comparisons
MROWS = ["Divergence at any time point", "Time points with a difference", "Pre-existing difference", "Divergence time",
         "Order of onset and divergence", "Difference transient or persistent"]        # between-group values only
CO_MISMATCH_HELDOUT = list(VL.CPAM_CO_MISMATCH)          # held-out splits only (the mock adds none)
MK, seen, MSPL = [], set(), {}
for cdir in sorted(glob.glob(os.path.join(MOCK, "*"))):
    if not os.path.isdir(cdir):
        continue
    cid = os.path.basename(cdir)
    if not SC.is_analysed(cid):                                    # the control groups of the 12 contrasts
        continue
    m0 = pd.read_csv(os.path.join(ROOT, cid, "meta.tsv"), sep="\t")
    group = tuple(sorted(m0[m0.group == "control"]["sample"]))
    if group in seen:
        continue
    seen.add(group)
    scored = int(SC.is_scored_mock(cid))                           # the vaccine placebo groups are kept in the
    for d in range(20):                                            # table of all groups and left out of the summary
        fdf = os.path.join(cdir, f"kudirect_d{d}_test.tsv")
        if not os.path.exists(fdf):
            continue
        idx = pd.read_csv(fdf, sep="\t", index_col=0).index.astype(str)
        raw = VL.raw_mock(cdir, d, idx)
        K = len([c for c in raw["kuDIRECT"].columns if c.startswith("decl_")])
        # the sampled times of this mock comparison (its own meta and splits), so that the cpam rule on the last
        # sampled time reads the real grid
        mtimes = VL.heldout_times(pd.read_csv(os.path.join(cdir, "meta.tsv"), sep="\t"),
                                  pd.read_csv(os.path.join(cdir, "splits.tsv"), sep="\t"), d, "test")
        assert len(mtimes) == K, (cid, d)
        lt = raw.get("limma")
        if lt is not None:
            assert len([c for c in lt.columns if c.startswith("gap_") and c.endswith("_q")]) == K
        V = VL.feature_values(raw, mtimes)
        for row in MROWS:
            for m in MARKED[row]:
                MSPL.setdefault((row, m), [0, 0])[1] += scored
                if (row, m) not in V:
                    continue
                MSPL[(row, m)][0] += scored
                v = V[(row, m)]
                mask = v.ravel() if v.dtype == bool else np.isfinite(v)
                r = dict(cid=cid, draw=d, call=row, method=m, calls=int(mask.sum()), any=int(mask.any()))
                if row == "Order of onset and divergence":
                    dm = np.isfinite(v) & (v != 0)
                    r.update(calls_dir=int(dm.sum()), any_dir=int(dm.any()))
                MK.append(r)
MKA = pd.DataFrame(MK)                                             # every distinct control group of the 12 contrasts
MKA.to_csv(os.path.join(MOCK, "score_mock_draws_all_groups.tsv"), sep="\t", index=False)
MKD = MKA[MKA.cid.map(SC.is_scored_mock)].reset_index(drop=True)   # the scored control groups (Fig. 3c)
assert len(seen) == SC.N_MOCK_GROUPS + len(SC.MOCK_NOT_SCORED) and MKD.cid.nunique() == SC.N_MOCK_GROUPS, (len(seen), sorted(MKD.cid.unique()))
MINC = sorted(k for k, v in MSPL.items() if 0 < v[0] < v[1])
MKD.to_csv(os.path.join(MOCK, "score_mock_draws.tsv"), sep="\t", index=False)
SM = TO.groups(MKD, ["call", "method"]).agg(comparisons=("any", "size"), with_call=("any", "sum"),
                                         calls_per_comparison=("calls", "mean"))
SM["pct_with_call"] = (100 * SM.with_call / SM.comparisons).round(1)
SM["pct_with_call_dir"] = (100 * TO.groups(MKD, ["call", "method"]).any_dir.sum(min_count=1) / SM.comparisons).round(1)
SM["calls_per_comparison_dir"] = TO.groups(MKD, ["call", "method"]).calls_dir.mean()
SM["comparisons_total"] = [MSPL[k][1] for k in SM.index]
SM = SM[SM.comparisons == SM.comparisons_total]                     # complete cells only, as the held-out tables
SM.to_csv(os.path.join(MOCK, "score_mock_summary.tsv"), sep="\t")
pd.set_option("display.width", 250)
print(PC.to_string())
print(SM.to_string())
print("incomplete held-out cells (left out of the pooled tables):", [(k, SPL[k]) for k in INCOMPLETE])
print("incomplete mock cells (left out of the summary):", [(k, MSPL[k]) for k in MINC])
print("pending:", P.groupby(["row", "method", "missing"]).size().to_string() if len(P) else "none")
print("cpam_co: features the cpam_co run calls and the cpam run does not:", sum(x[2] for x in CO_MISMATCH_HELDOUT), "over", len(CO_MISMATCH_HELDOUT), "held-out splits with cpam_co")
print(f"runtime {time.perf_counter() - T0:.0f} s")
