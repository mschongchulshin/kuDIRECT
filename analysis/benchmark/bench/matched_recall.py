"""Matched recall (Supplementary Fig. 2 and the comparison of Results 2): kuDIRECT at other FDR levels, the thresholds of
the other methods swept, and the tables matched_recall_curves.tsv, matched_recall_compact.tsv and matched_recall_statement.tsv."""
import glob
import os
import time
import warnings

import numpy as np
import pandas as pd

from . import common as C

VL, T = C.VL, C.DAYS
FDRS_ONE_INTERVENTION = [0.001, 0.01, 0.05, 0.1, 0.2]
FDRS_OTHER_VALUES = [0.001, 0.01, 0.1, 0.2]
FDR_SWEEP_ROWS = ["Divergence at any time point", "Pre-existing difference", "Divergence time", "Onset time",
           "Order of onset and divergence", "Difference transient or persistent", "Response back to baseline or sustained"]
CMP = ["divergence_call", "pre_existing_call", "divergence_time_call", "onset_time_call", "onset_divergence_order_call",
       "difference_persistence_call", "response_persistence_call"]
METHOD_OUTPUTS = "method outputs in the output folder"          # the text of the column `source` of the curves


# ======================================================================================== kuDIRECT at five FDR levels, one intervention
def fdr_sweep_job(kd, n, d):
    """one data set: test_intervention at the five FDR levels (the settings of the kudirect stage), scored"""
    from .runs import SINGLE_KW
    warnings.filterwarnings("ignore")
    Tt, TR, ex = C.single_truth(d)
    X = pd.read_csv(os.path.join(d, "X.tsv"), sep="\t", index_col=0)
    meta = pd.read_csv(os.path.join(d, "meta.tsv"), sep="\t").set_index("sample")
    saved = pd.read_csv(os.path.join(d, "kudirect.tsv"), sep="\t", index_col=0)
    saved.index = saved.index.astype(str)
    out = []
    for fdr in FDRS_ONE_INTERVENTION:
        r = kd.test_intervention(X[meta.index], meta, "arm", "control", "case", fdr=fdr, **SINGLE_KW)
        r.index = r.index.astype(str)
        R = r.reindex(Tt.index)
        same = None
        if fdr == 0.05:
            S_ = saved.reindex(Tt.index)
            same = {c: int((R[c].astype(str).to_numpy() == S_[c].astype(str).to_numpy()).sum()) for c in CMP}
        V = VL.feature_values({"kuDIRECT": R}, C.DAYS)
        for row in FDR_SWEEP_ROWS:
            v = V[(row, "kuDIRECT")]
            kw = dict(t1=VL.t1_claim("kuDIRECT", v, C.DAYS), t1_truth=ex["differencecells"][:, 0]) if row == "Divergence time" else {}
            has, right, tdef = C.outcome(row, v, TR[row], **kw)
            out.append(dict(replicates=n, data_set=os.path.basename(d), fdr=fdr, value=row, made=int(has.sum()),
                            right=int(right.sum()), targets=int(tdef.sum()),
                            **({f"same_{c}": k for c, k in same.items()} if same else {})))
    return out


def fdr_sweep_table(rows, mr):
    """kudirect_fdr_per_dataset.tsv and the pooled kudirect_fdr_sweep.tsv"""
    R = pd.DataFrame(rows)
    R = R.sort_values(["replicates", "data_set", "fdr"], key=lambda s: s.map(lambda x: int(str(x)[3:])) if s.name == "data_set" else s,
                      kind="stable")
    R.to_csv(os.path.join(mr, "kudirect_fdr_per_dataset.tsv"), sep="\t", index=False)
    G = R.groupby(["replicates", "fdr", "value"], as_index=False)[["made", "right", "targets"]].sum()
    G["precision"] = 100 * G.right / G.made.where(G.made > 0)
    G["recall"] = 100 * G.right / G.targets
    G.to_csv(os.path.join(mr, "kudirect_fdr_sweep.tsv"), sep="\t", index=False)
    return R


# ======================================================================================== kuDIRECT at other FDR levels, other values
def fdr_run_job(kd, mr, kind, d, fdr):
    """one data set at one FDR level: test_order_between_layers or test_second_intervention, the calls saved"""
    warnings.filterwarnings("ignore")
    t0 = time.time()
    if kind == "layer_order":
        nf, rep = os.path.basename(os.path.dirname(d)), os.path.basename(d)
        out = os.path.join(mr, "kudirect_fdr_runs", "layer_order", nf, f"{rep}_fdr{fdr}.tsv")
        if os.path.exists(out):
            return f"skip {out}"
        A = pd.read_csv(os.path.join(d, "A.tsv.gz"), sep="\t", index_col=0)
        B = pd.read_csv(os.path.join(d, "B.tsv.gz"), sep="\t", index_col=0)
        meta = pd.read_csv(os.path.join(d, "meta.tsv"), sep="\t").set_index("sample")
        pairs = pd.read_csv(os.path.join(d, "pairs.tsv"), sep="\t", index_col=0)
        r = kd.test_order_between_layers(A, B, meta, pairs, group_col="group", control="ref", intervention="alt", fdr=fdr,
                                         n_boot=2000, seed=0, draw_rule="threshold", draw_threshold=2.576)
        res = r[["layer_order_call"]]
    else:
        from .runs import SEC2_KW
        sim, rep = os.path.basename(os.path.dirname(d)), os.path.basename(d)
        nf = {"sim_sec2": "n3", "sim_sec2_n6": "n6", "sim_sec2_n30": "n30"}[sim]
        out = os.path.join(mr, "kudirect_fdr_runs", "sec2", nf, f"{rep}_fdr{fdr}.tsv")
        if os.path.exists(out):
            return f"skip {out}"
        X = pd.read_csv(os.path.join(d, "X.tsv"), sep="\t", index_col=0)
        meta = pd.read_csv(os.path.join(d, "meta.tsv"), sep="\t").set_index("sample")
        r = kd.test_second_intervention(X[meta.index], meta, fdr=fdr, **SEC2_KW)
        res = r[["difference_changed_call", "peak_time_call", "size_changed_call"]].copy()
        dd = r.attrs["confirmed_time_points"]
        for j, t in enumerate(r.attrs["time_points"]):
            res[f"decl_{int(t)}"] = dd[:, j]
    os.makedirs(os.path.dirname(out), exist_ok=True)
    res.to_csv(out + ".part", sep="\t")
    os.replace(out + ".part", out)
    return f"done {out} {time.time() - t0:.0f}s"


# ======================================================================================== curves of the five single-contrast values
LOGA_A = np.unique(np.round(np.r_[np.arange(-150, -20, 0.5), np.arange(-20, np.log10(0.2) + 1e-9, 0.02),
                                  np.log10([0.05, 0.01, 0.001, 1e-4, 0.1, 0.2])], 6))
LLR_A = np.unique(np.r_[1.0, np.round(10 ** np.arange(0, 3.51, 0.02), 4)])
R2 = np.round(np.arange(-0.2, 1.0001, 0.01), 2)
DIFFERENCEROWS = ["Divergence time", "Difference transient or persistent"]
ONROWS = ["Onset time", "Response back to baseline or sustained"]


def _q(s):
    return np.nan_to_num(pd.to_numeric(pd.Series(s), errors="coerce").to_numpy(float), nan=1.0)


def _f(s):
    return pd.to_numeric(pd.Series(s), errors="coerce").to_numpy(float)


def limma_values(GQ, OQ, a):
    G, O = GQ < a, OQ < a
    fd = np.where(G.any(1), T[G.argmax(1)], np.nan)
    fo = np.where(O.any(1), T[1:][O.argmax(1)], np.nan)
    return {"Divergence time": fd, "Onset time": fo,
            "Order of onset and divergence": np.where(np.isfinite(fd) & np.isfinite(fo), np.sign(fd - fo), np.nan),
            "Difference transient or persistent": np.where(G.any(1) & ~G[:, -1], 1.0, np.where(G[:, -1], -1.0, np.nan)),
            "Response back to baseline or sustained": np.where(O.any(1) & ~O[:, -1], 1.0, np.where(O[:, -1], -1.0, np.nan))}


def impulse_resp(I, a):
    s = _q(I.padj) < a
    tr, mo = VL._b(I.isTransient), VL._b(I.isMonotonous)
    return VL.two(s & tr, s & mo & ~tr)


def trendy_resp(Tr, thr):
    with np.errstate(invalid="ignore"):
        okA = _f(Tr.intervention_r2) >= thr
    f1, fl = _f(Tr.intervention_first), _f(Tr.intervention_last)
    moved = okA & (f1 != 0)
    return VL.two(moved & (f1 == -fl), moved & (f1 != -fl))


def curves_one_intervention(out, mr):
    SC = C.score_table(out)
    curves, same, errs, checks = [], [], [], []
    SWEEP = pd.read_csv(os.path.join(mr, "kudirect_fdr_per_dataset.tsv"), sep="\t")
    q, f = _q, _f
    for n in C.SET:
        D = []
        for d in C.rep_dirs(out, C.SET[n][0]):
            Tt, TR, ex = C.single_truth(d)
            raw = VL.raw_sim_single(d, Tt.index)
            V = VL.feature_values(raw, T)
            dd = dict(rep=os.path.basename(d), TR=TR, ex=ex, V=V, raw=raw)
            for m in VL.LIMMA_FAMILY:
                L = raw[m]
                GQ = np.column_stack([q(L[f"gap_{k}_q"]) for k in range(1, 8)])
                OQ = np.column_stack([q(L[f"onset_{k}_q"]) for k in range(2, 8)])
                chk = limma_values(GQ, OQ, VL.ALPHA)
                for row in C.ROWS5:
                    assert np.array_equal(chk[row], np.asarray(V[(row, m)], float), equal_nan=True), (n, d, m, row)
                dd[m] = dict(GQ=GQ, OQ=OQ, vals=chk, gmin=GQ.min(1), omin=OQ.min(1))
            E = raw["DEtime"]
            dd["DEtime"] = (f(E.llr), VL.on_sampled_times(f(E.MAP), T))
            assert np.array_equal(np.where(dd["DEtime"][0] > 1.0, dd["DEtime"][1], np.nan),
                                  np.asarray(V[("Divergence time", "DEtime")], float), equal_nan=True)
            I = raw["ImpulseDE2"]
            dd["ImpulseDE2"] = I
            assert np.array_equal(np.where(q(I.padj) < 0.05, f(I.t1_case), np.nan),
                                  np.asarray(V[("Onset time", "ImpulseDE2")], float), equal_nan=True)
            assert np.array_equal(impulse_resp(I, 0.05), np.asarray(V[("Response back to baseline or sustained",
                                                                       "ImpulseDE2")], float), equal_nan=True)
            Tr = raw["Trendy"]
            dd["Trendy"] = Tr
            assert np.array_equal(trendy_resp(Tr, 0.5), np.asarray(V[("Response back to baseline or sustained", "Trendy")],
                                                                     float), equal_nan=True)
            D.append(dd)
        if not D:
            continue

        def pooled(fun):
            return np.sum([fun(dd) for dd in D], axis=0)

        OP = {}
        for row in C.ROWS5:
            for m in [m for (r, m), mk in VL.MARKS.items() if r == row and mk > 0]:
                OP[(row, m)] = pooled(lambda dd, row=row, m=m: C.counts(row, m, dd["V"][(row, m)], dd["TR"], dd["ex"]))
                s = SC[(SC.replicates == n) & (SC.call == row) & (SC.method == m)]
                ok = len(s) == 1 and [int(s.made.iloc[0]), int(s.made.iloc[0] - s.wrong.iloc[0]), int(s.targets.iloc[0])] \
                    == OP[(row, m)].astype(int).tolist()
                checks.append(dict(replicates=n, value=row, method=m, check="operating point = score table", ok=ok))
                assert ok, (n, row, m, OP[(row, m)], s)
        for row in C.ROWS5:
            b = SWEEP[(SWEEP.replicates == n) & (SWEEP.value == row)]
            for dd in D:
                mine = C.counts(row, "kuDIRECT", dd["V"][(row, "kuDIRECT")], dd["TR"], dd["ex"]).astype(int).tolist()
                s = b[(b.data_set == dd["rep"]) & np.isclose(b.fdr, 0.05)]
                ok = len(s) == 1 and [int(s.made.iloc[0]), int(s.right.iloc[0]), int(s.targets.iloc[0])] == mine
                checks.append(dict(replicates=n, value=row, method="kuDIRECT", data_set=dd["rep"],
                                   check="FDR 0.05 run = saved kudirect.tsv", ok=ok))
                assert ok, (n, row, dd["rep"], mine, s)
            for fdr, g in b.groupby("fdr"):
                made, right, targets = g.made.sum(), g.right.sum(), g.targets.sum()
                curves.append(dict(replicates=n, value=row, method="kuDIRECT", curve="FDR swept", threshold_name="FDR",
                                   threshold=fdr, operating_point=bool(np.isclose(fdr, 0.05)), made=int(made),
                                   right=int(right), targets=int(targets),
                                   source="matched_recall/kudirect_fdr_per_dataset.tsv"))

        def sweep(method, row, curve, name, grid, fun, default):
            for thr in grid:
                made, right, targets = pooled(lambda dd: fun(dd, thr))
                curves.append(dict(replicates=n, value=row, method=method, curve=curve, threshold_name=name,
                                   threshold=float(10.0 ** thr) if name in ("alpha", "theta", "padj") else float(thr),
                                   operating_point=bool(np.isclose(thr, default)), made=int(made), right=int(right),
                                   targets=int(targets), source=METHOD_OUTPUTS))

        for m in VL.LIMMA_FAMILY:
            for row in C.ROWS5:
                sweep(m, row, "threshold swept", "alpha", LOGA_A,
                      lambda dd, la, m=m, row=row: C.counts(row, m, limma_values(dd[m]["GQ"], dd[m]["OQ"], 10.0 ** la)[row],
                                                            dd["TR"], dd["ex"]), np.log10(0.05))

                def strongest_kept(dd, la, m=m, row=row):
                    st = dd[m]["gmin"] if row in DIFFERENCEROWS else dd[m]["omin"] if row in ONROWS else \
                        np.maximum(dd[m]["gmin"], dd[m]["omin"])
                    return C.counts(row, m, np.where(st < 10.0 ** la, dd[m]["vals"][row], np.nan), dd["TR"], dd["ex"])
                sweep(m, row, "strongest features kept", "theta", LOGA_A[LOGA_A <= np.log10(0.05) + 1e-9],
                      strongest_kept, np.log10(0.05))
        sweep("DEtime", "Divergence time", "threshold swept", "LLR", LLR_A[::-1],
              lambda dd, thr: C.counts("Divergence time", "DEtime", np.where(dd["DEtime"][0] > thr, dd["DEtime"][1], np.nan),
                                       dd["TR"], dd["ex"]), 1.0)
        sweep("ImpulseDE2", "Onset time", "threshold swept", "padj", LOGA_A,
              lambda dd, la: C.counts("Onset time", "ImpulseDE2", np.where(q(dd["ImpulseDE2"].padj) < 10.0 ** la,
                                                                           f(dd["ImpulseDE2"].t1_case), np.nan),
                                      dd["TR"], dd["ex"]), np.log10(0.05))
        sweep("ImpulseDE2", "Response back to baseline or sustained", "threshold swept", "padj", LOGA_A,
              lambda dd, la: C.counts("Response back to baseline or sustained", "ImpulseDE2",
                                      impulse_resp(dd["ImpulseDE2"], 10.0 ** la), dd["TR"], dd["ex"]), np.log10(0.05))
        with np.errstate(invalid="ignore"):
            sweep("Trendy", "Onset time", "threshold swept", "adjusted R2", R2[::-1],
                  lambda dd, thr: C.counts("Onset time", "Trendy", np.where(f(dd["Trendy"].intervention_r2) >= thr,
                                                                            f(dd["Trendy"].intervention_dep), np.nan),
                                           dd["TR"], dd["ex"]), 0.5)
            sweep("Trendy", "Response back to baseline or sustained", "threshold swept", "adjusted R2", R2[::-1],
                  lambda dd, thr: C.counts("Response back to baseline or sustained", "Trendy", trendy_resp(dd["Trendy"], thr),
                                           dd["TR"], dd["ex"]), 0.5)
        for row in C.ROWS5:
            if (row, "cpam") in OP:
                made, right, targets = OP[(row, "cpam")]
                curves.append(dict(replicates=n, value=row, method="cpam", curve="operating point",
                                   threshold_name="adjusted P", threshold=0.05, operating_point=True, made=int(made),
                                   right=int(right), targets=int(targets),
                                   source=METHOD_OUTPUTS + " (calls at 0.05 only)"))
        for row in C.ROWS5:
            for m in [m for (r, m), mk in VL.MARKS.items() if r == row and mk > 0 and m != "kuDIRECT"]:
                acc = np.zeros(6)
                for dd in D:
                    vk, vm = dd["V"][(row, "kuDIRECT")], dd["V"][(row, m)]
                    kw = lambda mm, v: dict(t1=VL.t1_claim(mm, v, T), t1_truth=dd["ex"]["differencecells"][:, 0]) \
                        if row == "Divergence time" else {}  # noqa: E731
                    hk, rk, _ = C.outcome(row, vk, dd["TR"][row], **kw("kuDIRECT", vk))
                    hm, rm, tdef = C.outcome(row, vm, dd["TR"][row], **kw(m, vm))
                    both = hk & hm
                    acc += [both.sum(), (rk & both).sum(), (rm & both).sum(), hk.sum(), (hm & ~rm).sum(),
                            (hm & ~rm & ~tdef).sum()]
                same.append(dict(replicates=n, value=row, comparator=m, kudirect_calls=int(OP[(row, "kuDIRECT")][0]),
                                 features_both_call=int(acc[0]), kudirect_right_there=int(acc[1]),
                                 comparator_right_there=int(acc[2]),
                                 kudirect_precision_there=100 * acc[1] / acc[0] if acc[0] else np.nan,
                                 comparator_precision_there=100 * acc[2] / acc[0] if acc[0] else np.nan))
                errs.append(dict(replicates=n, value=row, method=m, calls=int(OP[(row, m)][0]),
                                 wrong=int(acc[4]), wrong_false_events=int(acc[5]),
                                 share_false_events=100 * acc[5] / acc[4] if acc[4] else np.nan))
        print("curves_one_intervention done", n, flush=True)
    CU = pd.DataFrame(curves)
    CU["precision"] = np.where(CU.made > 0, 100 * CU.right / CU.made.where(CU.made > 0), np.nan)
    CU["recall"] = 100 * CU.right / CU.targets
    CU.to_csv(os.path.join(mr, "curves_one_intervention.tsv"), sep="\t", index=False)
    pd.DataFrame(same).to_csv(os.path.join(mr, "same_features_one_intervention.tsv"), sep="\t", index=False)
    pd.DataFrame(errs).to_csv(os.path.join(mr, "wrong_calls_one_intervention.tsv"), sep="\t", index=False)
    pd.DataFrame(checks).to_csv(os.path.join(mr, "checks_one_intervention.tsv"), sep="\t", index=False)
    return len(CU), sum(c["ok"] for c in checks), len(checks)


# ======================================================================================== curves of the other time values
LOGA_B = np.unique(np.round(np.r_[np.arange(-150, -20, 1.0), np.arange(-20, np.log10(0.2) + 1e-9, 0.05),
                                  np.log10([0.05, 0.01, 0.001, 1e-4, 0.1, 0.2])], 6))
LOGA_LAG = np.unique(np.round(np.r_[np.arange(-40, -10, 0.5), np.arange(-10, np.log10(0.2) + 1e-9, 0.05),
                                    np.log10([0.05, 0.01, 0.001, 1e-4, 0.1, 0.2])], 6))
LLR_B = np.unique(np.r_[1.0, np.round(10 ** np.arange(0, 3.51, 0.05), 4)])
ANSWERS = ("B later", "B earlier", "same sampling interval")


def curves_other_values(out, mr):
    SC = C.score_table(out)
    FDR_RUNS = os.path.join(mr, "kudirect_fdr_runs")
    curves, checks = [], []
    q, f = _q, _f
    LOGA = LOGA_B

    def add(n, value, method, curve, name, thr, op, cnt, source):
        made, right, targets = (int(x) for x in cnt)
        curves.append(dict(replicates=n, value=value, method=method, curve=curve, threshold_name=name, threshold=thr,
                           operating_point=op, made=made, right=right, targets=targets, source=source))

    def check(n, row, m, cnt, what="operating point = score table"):
        s = SC[(SC.replicates == n) & (SC.call == row) & (SC.method == m)]
        ok = len(s) == 1 and [int(s.made.iloc[0]), int(s.made.iloc[0] - s.wrong.iloc[0]), int(s.targets.iloc[0])] == \
            [int(x) for x in cnt]
        checks.append(dict(replicates=n, value=row, method=m, check=what, ok=ok,
                           mine=",".join(str(int(x)) for x in cnt),
                           table=",".join(str(int(x)) for x in (s.made.iloc[0], s.made.iloc[0] - s.wrong.iloc[0],
                                                                 s.targets.iloc[0])) if len(s) else ""))
        return ok

    # ------------------------------------------------------------------------------------ peak time of the difference changed
    ROW = "Peak time of the difference changed"

    def peak_arrays(L):
        return (np.column_stack([q(L[f"wt_{k}"]) for k in range(1, 8)]), np.column_stack([q(L[f"ko_{k}"]) for k in range(1, 8)]),
                np.column_stack([f(L[f"lfc_wt_{k}"]) for k in range(1, 8)]),
                np.column_stack([f(L[f"lfc_ko_{k}"]) for k in range(1, 8)]))

    def limma_peak(arr, a):
        Wq, Kq, Wl, Kl = arr
        pw = VL.peak_day(Wq < a, Wl, T)
        pk = VL.peak_day(Kq < a, Kl, T)
        return VL.yes(VL.peak_moved(pw, pk, T))

    def yesno(v, tr):
        has, tdef = np.isfinite(np.asarray(v, float)), np.isfinite(np.asarray(tr, float))
        return np.array([has.sum(), (has & tdef).sum(), tdef.sum()], float)

    for n in C.SET:
        D = []
        for d in C.rep_dirs(out, C.SET[n][1], "B_rep*"):
            Tt, TR, cls = C.sec2_truth(d)
            raw = VL.raw_sec2(d, Tt.index)
            V = VL.sec2_values(raw, T)
            dd = dict(rep=os.path.basename(d), TR=TR, V=V, raw=raw, idx=Tt.index)
            for m in VL.LIMMA_FAMILY:
                arr = peak_arrays(raw[m])
                assert np.array_equal(limma_peak(arr, 0.05), V[(ROW, m)], equal_nan=True)
                dd[m + "_arr"] = arr
                dd[m] = np.minimum(arr[0].min(1), arr[1].min(1))
            D.append(dd)
        if not D:
            continue
        tot = lambda fun: np.sum([fun(dd) for dd in D], axis=0)  # noqa: E731
        for m in ["kuDIRECT"] + list(VL.LIMMA_FAMILY) + ["cpam"]:
            cnt = tot(lambda dd, m=m: yesno(dd["V"][(ROW, m)], dd["TR"][ROW]))
            assert check(n, ROW, m, cnt), (n, m)
            add(n, ROW, m, "FDR swept" if m == "kuDIRECT" else ("operating point" if m == "cpam" else "threshold swept"),
                "FDR" if m == "kuDIRECT" else "alpha" if m != "cpam" else "adjusted P", 0.05, True, cnt,
                METHOD_OUTPUTS)
        for fdr in FDRS_OTHER_VALUES:
            acc, missing = np.zeros(3), 0
            for dd in D:
                p = os.path.join(FDR_RUNS, "sec2", f"n{n}", f"{dd['rep']}_fdr{fdr}.tsv")
                if not os.path.exists(p):
                    missing += 1
                    continue
                R = pd.read_csv(p, sep="\t", index_col=0)
                R.index = R.index.astype(str)
                R = R.reindex(dd["idx"])
                acc += yesno(VL.yes(np.isin(R.peak_time_call.astype(str).to_numpy(), ["peak later", "peak earlier"])), dd["TR"][ROW])
            if missing == 0:
                add(n, ROW, "kuDIRECT", "FDR swept", "FDR", fdr, False, acc,
                    "matched_recall/kudirect_fdr_runs (test_second_intervention, n_boot 50)")
            else:
                checks.append(dict(replicates=n, value=ROW, method="kuDIRECT", check=f"FDR {fdr} runs missing", ok=False,
                                   mine=str(missing)))
        for m in VL.LIMMA_FAMILY:
            for la in LOGA:
                if np.isclose(la, np.log10(0.05)):
                    continue
                add(n, ROW, m, "threshold swept", "alpha", float(10 ** la), False,
                    tot(lambda dd, m=m, la=la: yesno(limma_peak(dd[m + "_arr"], 10 ** la), dd["TR"][ROW])),
                    METHOD_OUTPUTS)
            for la in LOGA[LOGA <= np.log10(0.05) + 1e-9]:
                add(n, ROW, m, "strongest features kept", "theta", float(10 ** la), bool(np.isclose(la, np.log10(0.05))),
                    tot(lambda dd, m=m, la=la: yesno(np.where(dd[m] < 10 ** la, dd["V"][(ROW, m)], np.nan), dd["TR"][ROW])),
                    METHOD_OUTPUTS)
        print("curves_other_values peak time done", n, flush=True)

    # ------------------------------------------------------------------------------------ order between layers
    ROW = "Order of one feature between layers"
    LO = os.path.join(out, "sim_layer_order")

    def gq(L):
        return np.column_stack([q(L[f"gap_{k}_q"]) for k in range(1, 8)])

    def first_sig(GQ, a):
        G = GQ < a
        return np.where(G.any(1), T[G.argmax(1)], np.nan)

    def answer(ta, tb):
        d = tb - ta
        ok = np.isfinite(d)
        return np.where(ok & (d >= 1), ANSWERS[0], np.where(ok & (d <= -1), ANSWERS[1], np.where(ok & (d == 0), ANSWERS[2], "")))

    def lo_counts(ans, truth):
        ret = np.isin(ans, ANSWERS)
        tgt = np.isin(truth, ANSWERS)
        return np.array([ret.sum(), (ret & tgt & (ans == truth)).sum(), tgt.sum()], float)

    TOOLF = {"limma": "limma", "edgeR": "edger", "DESeq2": "deseq2"}
    for n in (3, 6, 30):
        reps = sorted(glob.glob(os.path.join(LO, f"n{n}", "rep*")), key=lambda p: int(os.path.basename(p)[3:]))
        D = []
        for d in reps:
            tr = pd.read_csv(os.path.join(d, "truth.tsv"), sep="\t", index_col=0).fillna({"true_answer": ""})
            pairs = pd.read_csv(os.path.join(d, "pairs.tsv"), sep="\t", index_col=0)
            der = pd.read_csv(os.path.join(d, "paired_feature_times.tsv"), sep="\t", index_col=0).reindex(pairs.index).fillna("")
            lo = pd.read_csv(os.path.join(d, "layer_order_thr2576.tsv"), sep="\t", index_col=0).reindex(pairs.index)
            dd = dict(rep=os.path.basename(d), truth=tr.true_answer.reindex(pairs.index).astype(str).to_numpy(),
                      kudirect=lo.layer_order_call.where(lo.layer_order_call.isin(ANSWERS), "").fillna("").astype(str).to_numpy())
            for m, tf in TOOLF.items():
                A = pd.read_csv(VL.RESOLVE(os.path.join(d, f"{tf}_A.tsv")), sep="\t", index_col=0)
                B = pd.read_csv(VL.RESOLVE(os.path.join(d, f"{tf}_B.tsv")), sep="\t", index_col=0)
                A.index, B.index = A.index.astype(str), B.index.astype(str)
                dd[m] = (gq(A.reindex(pairs.a.astype(str))), gq(B.reindex(pairs.b.astype(str))))
                mine = answer(first_sig(dd[m][0], 0.05), first_sig(dd[m][1], 0.05))
                saved = der[f"{tf}_first_significant_answer"].astype(str).to_numpy()
                ok = bool((mine == saved).all())
                checks.append(dict(replicates=n, value=ROW, method=m, data_set=dd["rep"],
                                   check="first-significant answer at 0.05 = paired_feature_times.tsv", ok=ok,
                                   mine=str(int((mine != saved).sum()))))
            D.append(dd)
        if not D:
            continue
        tot = lambda fun: np.sum([fun(dd) for dd in D], axis=0)  # noqa: E731
        cnt = tot(lambda dd: lo_counts(dd["kudirect"], dd["truth"]))
        assert check(n, ROW, "kuDIRECT", cnt), n
        add(n, ROW, "kuDIRECT", "FDR swept", "FDR", 0.05, True, cnt, "layer_order_thr2576.tsv")
        for fdr in FDRS_OTHER_VALUES:
            acc, missing = np.zeros(3), 0
            for dd in D:
                p = os.path.join(FDR_RUNS, "layer_order", f"n{n}", f"{dd['rep']}_fdr{fdr}.tsv")
                if not os.path.exists(p):
                    missing += 1
                    continue
                R = pd.read_csv(p, sep="\t", index_col=0)
                a = R.layer_order_call.where(R.layer_order_call.isin(ANSWERS), "").fillna("").astype(str).to_numpy()
                acc += lo_counts(a, dd["truth"])
            if missing == 0:
                add(n, ROW, "kuDIRECT", "FDR swept", "FDR", fdr, False, acc,
                    "matched_recall/kudirect_fdr_runs (test_order_between_layers, n_boot 2,000, seed 0, threshold 2.576)")
            else:
                checks.append(dict(replicates=n, value=ROW, method="kuDIRECT", check=f"FDR {fdr} runs missing", ok=False,
                                   mine=str(missing)))
        for m in TOOLF:
            cnt = tot(lambda dd, m=m: lo_counts(answer(first_sig(dd[m][0], 0.05), first_sig(dd[m][1], 0.05)), dd["truth"]))
            check(n, ROW, m, cnt)
            for la in LOGA:
                add(n, ROW, m, "threshold swept", "alpha", float(10 ** la), bool(np.isclose(la, np.log10(0.05))),
                    tot(lambda dd, m=m, la=la: lo_counts(answer(first_sig(dd[m][0], 10 ** la), first_sig(dd[m][1], 10 ** la)),
                                                         dd["truth"])), METHOD_OUTPUTS)
        print("curves_other_values layer order done", n, flush=True)

    # ------------------------------------------------------------------------------------ lag and lag changed
    MARGIN = VL.grid_margin(T)
    for n in C.SET:
        lagd = C.SET[n][2]
        DS = []
        for p in sorted(glob.glob(os.path.join(out, lagd, "r*_d*_*"))):
            if not os.path.isdir(p):
                continue
            rep, dd_, g = os.path.basename(p).split("_")
            dval = int(dd_[1:])
            Tt = pd.read_csv(os.path.join(p, "truth.tsv"), sep="\t").set_index("feature")
            Tt.index = Tt.index.astype(str)
            lay = Tt.layer.to_numpy()
            raw = VL.raw_lag(p, Tt.index)
            e = dict(rep=rep, d=dval, g=g, lay=lay, true_lag=0 if g == "a" else dval)
            for m in VL.LIMMA_FAMILY:
                if m in raw:
                    e[m] = np.column_stack([q(raw[m][f"gap_{k}_q"]) for k in range(1, 8)])
            if "DEtime" in raw:
                e["DEtime"] = (f(raw["DEtime"].llr), VL.on_sampled_times(f(raw["DEtime"].MAP), T))
            DS.append(e)
        if not DS:
            continue

        def lag_of(e, m, thr):
            if m in VL.LIMMA_FAMILY:
                if m not in e:
                    return None
                G = e[m] < thr
                tt = np.where(G.any(1), T[G.argmax(1)], np.nan)
            else:
                if "DEtime" not in e:
                    return None
                tt = np.where(e["DEtime"][0] > thr, e["DEtime"][1], np.nan)
            return VL.lag_value(m, tt[e["lay"] == "ref"], tt[e["lay"] == "other"])

        def lag_counts(m, thr):
            acc_l, acc_c = np.zeros(3), np.zeros(3)
            lags = {}
            for e in DS:
                lg = lag_of(e, m, thr)
                lags[(e["rep"], e["d"], e["g"])] = lg
                if lg is None:
                    continue
                sc = VL.score_lag_claim(lg, e["true_lag"], MARGIN)
                acc_l += [sc["decided"], sc["right"], sc["answerable"]]
            for (rep, dval, g), la in lags.items():
                if g != "a" or dval == 1:
                    continue
                lb = lags.get((rep, dval, "b"))
                if la is None or lb is None:
                    continue
                call = VL.lag_changed_value(m, la, lb, times=T)
                sc = VL.score_lag_changed_claim(call, "unchanged" if dval == 0 else "changed")
                acc_c += [sc["made"], sc["right"], sc["target"]]
            return acc_l, acc_c

        for m in list(VL.LIMMA_FAMILY) + ["DEtime"]:
            grid = [10 ** la for la in LOGA_LAG] if m != "DEtime" else list(LLR_B[::-1])
            default = 0.05 if m != "DEtime" else 1.0
            for thr in grid:
                op = bool(np.isclose(thr, default))
                cl, cc = lag_counts(m, thr)
                name = "alpha" if m != "DEtime" else "LLR"
                add(n, "Lag between omics layers", m, "threshold swept", name, float(thr), op, cl, METHOD_OUTPUTS)
                add(n, "Lag changed by a second intervention", m, "threshold swept", name, float(thr), op, cc,
                    METHOD_OUTPUTS)
                if op:
                    check(n, "Lag between omics layers", m, cl)
                    check(n, "Lag changed by a second intervention", m, cc)
        for m in ("kuDIRECT", "cpam"):
            for row in ("Lag between omics layers", "Lag changed by a second intervention"):
                s = SC[(SC.replicates == n) & (SC.call == row) & (SC.method == m)]
                if len(s):
                    add(n, row, m, "operating point" if m == "cpam" else "operating point (no FDR sweep run)",
                        "FDR" if m == "kuDIRECT" else "adjusted P", 0.05, True,
                        (s.made.iloc[0], s.made.iloc[0] - s.wrong.iloc[0], s.targets.iloc[0]),
                        "value_scores.tsv")
        print("curves_other_values lag done", n, flush=True)
    CU = pd.DataFrame(curves)
    CU["precision"] = np.where(CU.made > 0, 100 * CU.right / CU.made.where(CU.made > 0), np.nan)
    CU["recall"] = np.where(CU.targets > 0, 100 * CU.right / CU.targets.where(CU.targets > 0), np.nan)
    CU.to_csv(os.path.join(mr, "curves_other_values.tsv"), sep="\t", index=False)
    CH = pd.DataFrame(checks)
    CH.to_csv(os.path.join(mr, "checks_other_values.tsv"), sep="\t", index=False)
    return len(CU), int(CH.ok.sum()), len(CH)


# ======================================================================================== the tables of the curves
ORDER = ["Divergence time", "Onset time", "Order of onset and divergence", "Difference transient or persistent",
         "Response back to baseline or sustained", "Peak time of the difference changed", "Order of one feature between layers",
         "Lag between omics layers", "Lag changed by a second intervention"]


def matched_recall_tables(mr, dest):
    """matched_recall_curves.tsv, matched_recall_compact.tsv and matched_recall_statement.tsv in `dest`"""
    CU = pd.concat([pd.read_csv(os.path.join(mr, "curves_one_intervention.tsv"), sep="\t"),
                    pd.read_csv(os.path.join(mr, "curves_other_values.tsv"), sep="\t")], ignore_index=True)
    CU["precision"] = np.where(CU.made > 0, 100 * CU.right / CU.made.where(CU.made > 0), np.nan)
    CU["recall"] = np.where(CU.targets > 0, 100 * CU.right / CU.targets.where(CU.targets > 0), np.nan)
    CU = CU.drop_duplicates(["value", "replicates", "method", "curve", "threshold"])
    CU["value_order"] = CU.value.map({v: i for i, v in enumerate(ORDER)})
    CU = CU.sort_values(["value_order", "replicates", "method", "curve", "threshold"]).drop(columns="value_order")

    def thin(g):
        key = g[["made", "right", "targets"]].astype(int).astype(str).agg(",".join, axis=1)
        keep = key.ne(key.shift()) | key.ne(key.shift(-1)) | g.operating_point.astype(bool)
        keep.iloc[[0, -1]] = True
        return g[keep]

    TH = CU.groupby(["value", "replicates", "method", "curve"], group_keys=False, sort=False).apply(thin)
    TH.to_csv(os.path.join(dest, "matched_recall_curves.tsv"), sep="\t", index=False)
    SAME = pd.read_csv(os.path.join(mr, "same_features_one_intervention.tsv"), sep="\t")
    ERR = pd.read_csv(os.path.join(mr, "wrong_calls_one_intervention.tsv"), sep="\t")

    def along(g):
        name = g.threshold_name.iloc[0]
        return g.sort_values("threshold", ascending=name not in ("LLR", "adjusted R2"))

    rows, stmt = [], []
    for (value, n), g in CU.groupby(["value", "replicates"]):
        k = g[(g.method == "kuDIRECT") & g.operating_point]
        assert len(k) == 1, (value, n, len(k))
        k = k.iloc[0]
        kp, kr = (100 * k.right / k.made if k.made else np.nan), 100 * k.right / k.targets if k.targets else np.nan
        best_thr, best_strongest = (np.nan, ""), (np.nan, "")
        for m, gm in g[g.method != "kuDIRECT"].groupby("method"):
            op = gm[gm.operating_point & gm.curve.isin(["threshold swept", "operating point"])]
            rec = dict(value=value, replicates=n, comparator=m, kudirect_calls=int(k.made), kudirect_wrong=int(k.made - k.right),
                       kudirect_precision=kp, kudirect_correct_calls_returned=kr, targets=int(k.targets))
            if len(op):
                o = op.iloc[0]
                rec.update(comparator_threshold=o.threshold, comparator_threshold_name=o.threshold_name,
                           comparator_calls=int(o.made), comparator_wrong=int(o.made - o.right),
                           comparator_precision=100 * o.right / o.made if o.made else np.nan,
                           comparator_correct_calls_returned=100 * o.right / o.targets if o.targets else np.nan)
            s = SAME[(SAME.replicates == n) & (SAME.value == value) & (SAME.comparator == m)]
            if len(s):
                rec.update(features_both_call=int(s.features_both_call.iloc[0]),
                           kudirect_precision_on_both=s.kudirect_precision_there.iloc[0],
                           comparator_precision_on_both=s.comparator_precision_there.iloc[0])
            e = ERR[(ERR.replicates == n) & (ERR.value == value) & (ERR.method == m)]
            if len(e):
                rec.update(comparator_share_of_wrong_calls_that_are_false_events=e.share_false_events.iloc[0])
            for curve, tag in (("threshold swept", "tightened"), ("strongest features kept", "strongest_kept")):
                c = gm[gm.curve == curve]
                if not len(c):
                    continue
                if k.right == 0:
                    rec[f"{tag}_note"] = "kuDIRECT made no correct call"
                    continue
                c = along(c)
                reach = c[c.right >= k.right]
                if not len(reach):
                    rec[f"{tag}_note"] = (f"never reaches kuDIRECT's correct calls (most: {int(c.right.max())} of "
                                          f"{int(k.right)})")
                    continue
                first = reach.iloc[0]
                best = reach.loc[(reach.right / reach.made).idxmax()]
                rec.update({f"{tag}_threshold": first.threshold, f"{tag}_calls": int(first.made),
                            f"{tag}_wrong": int(first.made - first.right),
                            f"{tag}_precision": 100 * first.right / first.made,
                            f"{tag}_correct_calls_returned": 100 * first.right / first.targets,
                            f"{tag}_best_precision_at_or_above_kudirect_correct_calls": 100 * best.right / best.made,
                            f"{tag}_best_threshold": best.threshold})
                bp = 100 * best.right / best.made
                if tag == "tightened" and not (bp <= best_thr[0]):
                    best_thr = (bp, f"{m} {first.threshold_name} {best.threshold:.3g}")
                if tag == "strongest_kept" and not (bp <= best_strongest[0]):
                    best_strongest = (bp, f"{m} theta {best.threshold:.3g}")
            rows.append(rec)
        for m, gm in g[(g.method != "kuDIRECT") & (g.curve == "operating point")].groupby("method"):
            o = gm.iloc[0]
            if k.right > 0 and o.right >= k.right and o.made and not (100 * o.right / o.made <= best_thr[0]):
                best_thr = (100 * o.right / o.made, f"{m} operating point")
        stmt.append(dict(value=value, replicates=n, kudirect_calls=int(k.made), kudirect_precision=kp,
                         kudirect_correct_calls=int(k.right), kudirect_correct_calls_returned=kr,
                         best_comparator_precision_any_threshold_at_or_above_kudirect_correct_calls=best_thr[0],
                         reached_by=best_thr[1],
                         threshold_reaches_kudirect_precision=bool(best_thr[0] >= kp - 1e-9) if np.isfinite(best_thr[0]) else False,
                         best_strongest_features_kept_precision=best_strongest[0], strongest_kept_by=best_strongest[1],
                         strongest_kept_reaches_kudirect_precision=bool(best_strongest[0] >= kp - 1e-9) if np.isfinite(best_strongest[0]) else False))
    R = pd.DataFrame(rows)
    R["value_order"] = R.value.map({v: i for i, v in enumerate(ORDER)})
    R = R.sort_values(["value_order", "replicates", "comparator"]).drop(columns="value_order")
    R.to_csv(os.path.join(dest, "matched_recall_compact.tsv"), sep="\t", index=False)
    ST = pd.DataFrame(stmt)
    ST["value_order"] = ST.value.map({v: i for i, v in enumerate(ORDER)})
    ST = ST.sort_values(["value_order", "replicates"]).drop(columns="value_order")
    ST.to_csv(os.path.join(dest, "matched_recall_statement.tsv"), sep="\t", index=False)
    return len(CU), len(TH)
