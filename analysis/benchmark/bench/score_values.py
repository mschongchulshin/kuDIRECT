"""Score the benchmark values and write the tables used in Fig. 2."""
import glob
import os
import sys

import numpy as np
import pandas as pd

from . import values as VL
from . import bootstrap_ci as BS  # noqa: E402
DAYS = np.arange(1, 8).astype(float)
RESP = ["step", "bump", "shared-split", "div-first", "catch-up"]
SET = {3: ("sim_cascade", "sim_sec2", "sim_layer_lag"), 6: ("sim_cascade_n6", "sim_sec2_n6", "sim_layer_lag_n6"),
       30: ("sim_cascade_n30", "sim_sec2_n30", "sim_layer_lag_n30")}
CLASS_ROWS = {"Order of onset and divergence", "Difference transient or persistent", "Response back to baseline or sustained"}
TIME_ROWS = {"Divergence time", "Onset time"}
CELL_ROWS = {"Time points with a difference", "Time points of the changed difference"}


def score_values(OUT, PRE="difference"):
    """Score the benchmark calls. OUT = the output folder of the driver (the folders sim_cascade*, sim_sec2*,
    sim_layer_lag* and sim_layer_order/scores.tsv); returns the score table"""
    VL.DETIME_ON_SAMPLED_TIMES = True
    assert PRE in ("none", "difference"), PRE
    SFX = "" if PRE == "difference" else "_prenone"
    acc, run_on, pend = {}, {}, []


    def add(n, row, m, made, right, targets, unit, uid):
        """uid: the data set (single series, second intervention) or the repetition (lag rows) the counts belong to; the
        per-unit counts feed the bootstrap intervals"""
        a = acc.setdefault((n, row, m), dict(made=0, right=0, targets=0, unit=unit, units={}))
        a["made"] += int(made); a["right"] += int(right); a["targets"] += int(targets)
        u = a["units"].setdefault(uid, [0, 0, 0])
        u[0] += int(made); u[1] += int(right); u[2] += int(targets)


    def score(n, row, m, v, truth, uid, t1=None, t1_truth=None):
        if row in CELL_ROWS:
            v, tr = np.asarray(v, bool), np.asarray(truth, bool)
            add(n, row, m, v.sum(), (v & tr).sum(), tr.sum(), "cell", uid)
            return
        v, tr = np.asarray(v, float), np.asarray(truth, float)
        has, tdef = np.isfinite(v), np.isfinite(tr)
        if row in TIME_ROWS:
            right = has & tdef & (np.abs(v - tr) <= 1)
            if t1 is not None:                  # at or before t_1: scored by the difference at t_1
                c = has & np.asarray(t1, bool)
                right = np.where(c, np.asarray(t1_truth, bool), right)
        elif row in CLASS_ROWS:
            right = has & tdef & (v == tr)
        else:                                                    # yes/no rows: truth 1 = yes, nan = none
            right = has & tdef
        add(n, row, m, has.sum(), right.sum(), tdef.sum(), "feature", uid)


    def runs(n, row, m, ran, total):
        r = run_on.setdefault((n, row, m), [0, 0])
        r[0] += int(ran); r[1] += int(total)


    for n, (single, sec2, lagd) in SET.items():
        # ------------------------------------------------------------------------------------------------ single series
        reps = sorted(glob.glob(os.path.join(OUT, single, "rep*")))
        for d in reps:
            T = pd.read_csv(os.path.join(d, "truth.tsv"), sep="\t", index_col=0, keep_default_na=False,
                            na_values=[""])                     # the class name "null" stays a string
            T.index = T.index.astype(str)
            raw = VL.raw_sim_single(d, T.index)
            V = VL.feature_values(raw, DAYS)
            resp = T.cls.isin(RESP).to_numpy()
            pre = (T.cls == "pre-existing").to_numpy()
            tdiv, ton = T.tdiv.to_numpy(float), T.ton.to_numpy(float)
            ordm = {"onset first": 1.0, "divergence first": -1.0, "neither": 0.0}
            differencecells = T[[f"gapday_{int(t)}" for t in DAYS]].astype(str).apply(lambda s: s.str.upper() == "TRUE").to_numpy(bool)
            if PRE == "none":
                differencecells = differencecells & ~pre[:, None]
            else:
                assert differencecells[pre].all()
                tdiv = np.where(pre, DAYS[0], tdiv)                    # the difference is there from the first sampled day
            TR = {"Divergence at any time point": np.where(resp | (pre & (PRE == "difference")), 1.0, np.nan),
                  "Time points with a difference": differencecells,
                  "Pre-existing difference": np.where(T.cls == "pre-existing", 1.0, np.nan),
                  "Divergence time": tdiv, "Onset time": ton,
                  "Order of onset and divergence": np.array([ordm.get(o, np.nan) for o in T.order.astype(str)]),
                  "Difference transient or persistent": np.where(np.isfinite(tdiv), np.where(
                      T.gap_transient.astype(str).str.upper() == "TRUE", 1.0, -1.0), np.nan),
                  "Response back to baseline or sustained": np.where(np.isfinite(ton), np.where(
                      T.back.astype(str).str.upper() == "TRUE", 1.0, -1.0), np.nan)}
            assert np.array_equal(np.isfinite(TR["Order of onset and divergence"]), np.isfinite(T.tdiv.to_numpy(float)) & np.isfinite(ton))
            for row, tv in TR.items():
                for m in [m for (r, m), v in VL.MARKS.items() if r == row and v > 0]:
                    runs(n, row, m, (row, m) in V, 1)
                    if (row, m) in V:
                        t1 = dict(t1=VL.t1_claim(m, V[(row, m)], DAYS), t1_truth=differencecells[:, 0]) \
                            if row == "Divergence time" else {}
                        score(n, row, m, V[(row, m)], tv, os.path.basename(d), **t1)
            pend += [(n, os.path.basename(d), *p) for p in VL.pending(raw)]
        # ------------------------------------------------------------------------------------------------ second intervention
        for d in sorted(glob.glob(os.path.join(OUT, sec2, "B_rep*"))):
            T = pd.read_csv(os.path.join(d, "truth_days.tsv"), sep="\t", index_col=0)
            T.index = T.index.astype(str)
            raw = VL.raw_sec2(d, T.index)
            V = VL.sec2_values(raw, DAYS)
            cls = T.cls.astype(str).to_numpy()
            TR = {"Difference changed by a second intervention": np.where(np.isin(cls, ["timing", "size", "timing and size"]), 1.0, np.nan),
                  "Time points of the changed difference": T[[f"changed_{int(t)}" for t in DAYS]].astype(str).apply(
                      lambda s: s.str.upper() == "TRUE").to_numpy(bool),
                  "Peak time of the difference changed": np.where(np.isin(cls, ["timing", "timing and size"]), 1.0, np.nan),
                  "Size of the difference changed": np.where(np.isin(cls, ["size", "timing and size"]), 1.0, np.nan)}
            for row, tv in TR.items():
                for m in [m for (r, m), v in VL.MARKS.items() if r == row and v > 0]:
                    runs(n, row, m, (row, m) in V, 1)
                    if (row, m) in V:
                        score(n, row, m, V[(row, m)], tv, os.path.basename(d))
                    else:
                        pend.append((n, os.path.basename(d), row, m, "per-genotype run not done yet"))
        # ------------------------------------------------------------------------------------------------ lag
        LAGM = [m for (r, m), v in VL.MARKS.items() if r == "Lag between omics layers" and v > 0]
        lags, frames = {}, {}
        for p in sorted(glob.glob(os.path.join(OUT, lagd, "r*_d*_*"))):
            rep, dd, g = os.path.basename(p).split("_")
            dd = int(dd[1:])
            T = pd.read_csv(os.path.join(p, "truth.tsv"), sep="\t").set_index("feature")
            T.index = T.index.astype(str)
            lay = T.layer.to_numpy()
            raw = VL.raw_lag(p, T.index)
            TT = VL.divergence_times(raw, DAYS)
            true_lag = 0 if g == "a" else dd
            for m in LAGM:
                have = m in TT or (m == "kuDIRECT" and "kuDIRECT" in raw)
                runs(n, "Lag between omics layers", m, have, 1)
                if not have:
                    lags[(rep, dd, g, m)] = None
                    continue
                if m == "kuDIRECT":                                   # the significant lag of test_lag_between_layers
                    lg, _ = VL.kudirect_lag(raw["kuDIRECT"], lay, DAYS)
                else:
                    tt = TT[m]
                    lg = VL.lag_value(m, tt[lay == "ref"], tt[lay == "other"], DAYS)
                lags[(rep, dd, g, m)] = lg
                # the claim rule: made = decided claims, targets = answerable data sets
                sc = VL.score_lag_claim(lg, true_lag, VL.grid_margin(DAYS))
                add(n, "Lag between omics layers", m, sc["decided"], sc["right"], sc["answerable"], "data set", rep)
            if "kuDIRECT" in raw:
                frames[(rep, dd, g)] = raw["kuDIRECT"].assign(layer=lay)
        for (rep, dd, g, m), la in list(lags.items()):
            if g != "a" or dd == 1:                                 # d = 1: the margin, not scored
                continue
            truth = "unchanged" if dd == 0 else "changed"
            lb = lags.get((rep, dd, "b", m))
            ran = (la is not None and lb is not None) or m == "kuDIRECT"
            runs(n, "Lag changed by a second intervention", m, ran, 1)
            if not ran:
                continue
            if m == "kuDIRECT":
                if (rep, dd, "a") not in frames or (rep, dd, "b") not in frames:
                    continue
                call = VL.lag_changed_value("kuDIRECT", None, None, (frames[(rep, dd, "a")], frames[(rep, dd, "b")]), DAYS)
            else:
                call = VL.lag_changed_value(m, la, lb, times=DAYS)     # one-interval margin
            # one state for every method: a "changed" claim is the call; "unchanged"
            # is no call; targets = the pairs whose lag changed
            sc = VL.score_lag_changed_claim(call, truth)
            add(n, "Lag changed by a second intervention", m, sc["made"], sc["right"], sc["target"], "pair", rep)
        print("done", n, flush=True)

    rows, unit_rows = [], []
    for (n, row, m), a in acc.items():
        ran, tot = run_on.get((n, row, m), [0, 0])
        unit_rows += [dict(replicates=n, call=row, method=m, unit=a["unit"], unit_id=uid, made=u[0], correct=u[1], targets=u[2])
                      for uid, u in a["units"].items()]
        made, right = a["made"], a["right"]
        _, cnt = BS.unit_matrix(a["units"])
        # the pooled counts are the sum of the per-data-set counts, exactly
        assert cnt.sum(axis=0).tolist() == [made, right, a["targets"]], (n, row, m)
        pl, ph, cl, ch = BS.pooled_ci(cnt)
        rows.append(dict(replicates=n, call=row, method=m, made=made, wrong=made - right, targets=a["targets"],
                         precision=100 * right / made if made else np.nan,
                         calls_made=100 * right / a["targets"] if a["targets"] else np.nan, unit=a["unit"],
                         units_run=ran, units_total=tot, partial=ran < tot, mark=VL.MARKS[(row, m)],
                         precision_ci_lo=pl, precision_ci_hi=ph, calls_made_ci_lo=cl, calls_made_ci_hi=ch))
    R = pd.DataFrame(rows)
    pd.DataFrame(unit_rows).to_csv(os.path.join(OUT, "value_unit_counts" + SFX + ".tsv"), sep="\t", index=False)   # per data set (or pair, repetition) counts
    from .layerorder_scores import append_layerorder_scores
    R = append_layerorder_scores(R, VL.MARKS, OUT)
    R["_r"] = R.call.map({r: i for i, r in enumerate(VL.ROWS)})
    R = R.sort_values(["replicates", "_r", "method"],
                      key=lambda s: VL.method_rank(s) if s.name == "method" else s).drop(columns="_r")
    R["kudirect_package"] = R["kudirect_package"].fillna(VL.kudirect_version()) if "kudirect_package" in R else VL.kudirect_version()
    R["kudirect_inputs"] = "kudirect.tsv"
    R.to_csv(os.path.join(OUT, "value_scores" + SFX + ".tsv"), sep="\t", index=False)
    B = R[R.replicates == 3][["call", "method", "precision", "partial", "units_run", "units_total"]].rename(
        columns={"call": "row", "precision": "value"})
    B.to_csv(os.path.join(OUT, "precision_at_3_replicates" + SFX + ".tsv"), sep="\t", index=False)
    P = pd.DataFrame(pend, columns=["replicates", "data_set", "row", "method", "missing"])
    P = P.groupby(["replicates", "row", "method", "missing"]).size().rename("data_sets").reset_index()
    P = P.sort_values(["replicates", "row", "method", "missing"],
                      key=lambda s: VL.row_rank(s) if s.name == "row" else VL.method_rank(s) if s.name == "method" else s)
    P.to_csv(os.path.join(OUT, "values_pending" + SFX + ".tsv"), sep="\t", index=False)
    # a marked cell with no score at all
    MISS = [(n, r, m) for n in SET for (r, m), v in VL.MARKS.items() if v > 0 and (n, r, m) not in acc]
    pd.set_option("display.width", 250)
    print(R.pivot_table(index=["call", "method"], columns="replicates", values="precision").round(2).to_string())
    print("marked cells with no score:", MISS)
    return R
