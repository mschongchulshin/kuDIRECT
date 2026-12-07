"""Tables of the score stage beside the Fig. 2 score table: the comparators' answers of the layer order simulation, the
mark table (Supplementary Table 2), the tables behind Fig. 2b and its text, and the DEtime readings."""
import os

import numpy as np
import pandas as pd
from scipy import stats

from . import common as C
from .simulate import ANSWERS

VL, T = C.VL, C.DAYS
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ======================================================================================== layer order, comparator answers
def _first_sig_series(tsv_path, feature_ids):
    df = pd.read_csv(tsv_path, sep="\t").set_index("feature").reindex(feature_ids)
    gcols = [f"gap_{k}_q" for k in range(1, len(T) + 1)]
    G = np.column_stack([VL._q(df[c]) < VL.ALPHA for c in gcols])
    return VL.first_time(G, T)


def _derive(delta, both):
    answer = np.full(len(delta), "", dtype=object)
    answer[both & (delta >= 1)] = ANSWERS[0]
    answer[both & (delta <= -1)] = ANSWERS[1]
    answer[both & (delta == 0)] = ANSWERS[2]
    return answer


def add_comparator_times(folder, tools=("limma", "edger", "deseq2")):
    """for each tool, the first significant time point (per-time-point difference q < 0.05) of feature a in
    layer A and feature b in layer B, their difference and the answer, added to paired_feature_times.tsv (columns
    <tool>_first_sig_a, <tool>_first_sig_b, <tool>_first_significant_difference, <tool>_first_significant_answer).
    The tool tables are read through values.RESOLVE (the output folder, or --methods-from). Returns the tools added."""
    pairs = pd.read_csv(os.path.join(folder, "pairs.tsv"), sep="\t", index_col=0)
    derived_path = os.path.join(folder, "paired_feature_times.tsv")
    derived = pd.read_csv(derived_path, sep="\t", index_col=0)
    if not pairs.index.equals(derived.index):
        raise ValueError(f"Index mismatch in {derived_path}")
    done = []
    for tool in tools:
        pa, pb = VL.RESOLVE(os.path.join(folder, f"{tool}_A.tsv")), VL.RESOLVE(os.path.join(folder, f"{tool}_B.tsv"))
        if pa is None or pb is None or not os.path.exists(pa) or not os.path.exists(pb):
            continue
        fs_a = _first_sig_series(pa, pairs["a"].to_numpy())
        fs_b = _first_sig_series(pb, pairs["b"].to_numpy())
        both = np.isfinite(fs_a) & np.isfinite(fs_b)
        delta = fs_b - fs_a
        derived[f"{tool}_first_sig_a"] = fs_a
        derived[f"{tool}_first_sig_b"] = fs_b
        derived[f"{tool}_first_significant_difference"] = delta
        derived[f"{tool}_first_significant_answer"] = _derive(delta, both)
        done.append(tool)
    derived.index.name = "pair"
    derived.to_csv(derived_path + ".part", sep="\t")
    os.replace(derived_path + ".part", derived_path)
    return done


# ======================================================================================== Supplementary Table 2 (marks)
def marks_table(out, dest):
    """one row per value and method (15 x 10), the mark, the function and output each value is read
    from, the rule of the mark, and the calls, wrong calls and precision at 3, 6 and 30 replicates from the score table"""
    MK = pd.read_csv(os.path.join(HERE, "inputs", "marks.tsv"), sep="\t")
    assert len(MK) == 150
    assert {(r.row_key, r.method_key): int(r.cap_code) for r in MK.itertuples()} == {k: v for k, v in VL.MARKS.items()}
    S = C.score_table(out)
    rows = []
    for r in MK.itertuples():
        rec = dict(value=r.value, row_key=r.row_key, method=r.method, method_key=r.method_key, mark=int(r.mark),
                   mark_name=r.mark_name, cap_code=int(r.cap_code), function_and_output_read=r.function_and_output_read,
                   rule=r.rule)
        for n in (3, 6, 30):
            s = S[(S.replicates == n) & (S.call == r.row_key) & (S.method == r.method_key)]
            rec[f"made_{n}"] = int(s.made.iloc[0]) if len(s) else None
            rec[f"wrong_{n}"] = int(s.wrong.iloc[0]) if len(s) else None
            rec[f"precision_{n}"] = float(s.precision.iloc[0]) if len(s) else None
        rec["score_source"] = "value_scores.tsv" if r.mark else ""
        rows.append(rec)
    Tb = pd.DataFrame(rows)
    assert len(Tb) == 150 and not Tb[(Tb.mark > 0) & (Tb.function_and_output_read == "not returned")].shape[0]
    assert Tb[Tb.mark == 0].made_3.isna().all() and Tb[Tb.mark == 0].made_30.isna().all(), "a mark-0 cell was scored"
    Tb.to_csv(dest, sep="\t", index=False)
    return Tb


# ======================================================================================== Fig. 2b tables
def _cp(k, n):
    """Clopper-Pearson 95% limits (%)"""
    if n == 0:
        return np.nan, np.nan
    lo = stats.beta.ppf(0.025, k, n - k + 1) if k > 0 else 0.0
    hi = stats.beta.ppf(0.975, k + 1, n - k) if k < n else 1.0
    return 100 * lo, 100 * hi


def score_tables(out, dest):
    """the tables of counts behind Fig. 2b and score_summary.tsv, in `dest`"""
    SC = C.score_table(out)
    MK = pd.read_csv(os.path.join(dest, "marks_with_scores.tsv"), sep="\t")
    summary = []

    def S(name, value, source, note=""):
        summary.append(dict(name=name, value=value, source=source, note=note))

    rows = []
    for r in SC.itertuples():
        rec = dict(value=r.call, row_key=r.call, method=r.method,
                   method_key=r.method, replicates=r.replicates)
        right = r.made - r.wrong
        pl, ph = C.wilson(right, r.made) if r.made > 0 else (np.nan, np.nan)
        cl, ch = C.wilson(right, r.targets) if r.targets > 0 else (np.nan, np.nan)
        rec.update(made=int(r.made), wrong=int(r.wrong), correct=int(right), targets=int(r.targets), unit=r.unit,
                   units_run=r.units_run, units_total=r.units_total, partial=r.partial, mark_cap_code=r.mark,
                   precision=r.precision, precision_boot_lo=r.precision_ci_lo, precision_boot_hi=r.precision_ci_hi,
                   precision_wilson_lo=pl, precision_wilson_hi=ph, calls_returned=r.calls_made,
                   calls_returned_boot_lo=r.calls_made_ci_lo, calls_returned_boot_hi=r.calls_made_ci_hi,
                   calls_returned_wilson_lo=cl, calls_returned_wilson_hi=ch,
                   no_wrong_call_in_any_unit=bool(r.made > 0 and r.wrong == 0))
        rows.append(rec)
    P = pd.DataFrame(rows).sort_values(["replicates", "row_key", "method"],
                                       key=lambda s: VL.row_rank(s) if s.name == "row_key" else s)
    P.to_csv(os.path.join(dest, "point_counts.tsv"), sep="\t", index=False)
    Z = P[P.no_wrong_call_in_any_unit == True].copy()  # noqa: E712
    Z[["clopper_pearson_lo", "clopper_pearson_hi"]] = [_cp(k, n) for k, n in zip(Z.correct, Z.made)]
    Z = Z[["value", "method", "replicates", "unit", "made", "wrong", "precision", "precision_boot_lo", "precision_boot_hi",
           "precision_wilson_lo", "precision_wilson_hi", "clopper_pearson_lo", "clopper_pearson_hi", "units_run",
           "units_total", "partial"]]
    Z.to_csv(os.path.join(dest, "points_without_wrong_call.tsv"), sep="\t", index=False)
    S("Fig. 2b points with no wrong call in any data set or repetition (kuDIRECT)", int((Z.method == "kuDIRECT").sum()),
      "points_without_wrong_call.tsv")
    S("Fig. 2b points with no wrong call in any data set or repetition (other methods)",
      int((Z.method != "kuDIRECT").sum()), "points_without_wrong_call.tsv")
    # ---------------------------------------------------------------------------------------- kinds of time calls
    kinds, bytarget = [], []
    for n in C.SET:
        for d in C.rep_dirs(out, C.SET[n][0]):
            Tt, TR, ex = C.single_truth(d)
            raw = VL.raw_sim_single(d, Tt.index)
            V = VL.feature_values(raw, T)
            R = raw["kuDIRECT"]
            cls = ex["cls"]
            grp = np.where(ex["pre"], "difference present at t1 (pre-existing)",
                           np.where(ex["resp"], "change after t1 (responding)", "no true divergence (null, shared)"))
            for kind in ("divergence", "onset"):
                row = "Divergence time" if kind == "divergence" else "Onset time"
                lab = R[f"{kind}_time_call"].astype(str).to_numpy()
                v = V[(row, "kuDIRECT")]
                kw = dict(t1=VL.t1_claim("kuDIRECT", v, T), t1_truth=ex["differencecells"][:, 0]) if kind == "divergence" else {}
                has, right, tdef = C.outcome(row, v, TR[row], **kw)
                for i in np.where(has)[0]:
                    kinds.append(dict(replicates=n, data_set=os.path.basename(d), value=row, label=lab[i],
                                      kind="at or before t1" if lab[i].startswith("at or before") else "began in",
                                      right=bool(right[i]), cls=cls[i], target_group=grp[i]))
            for m in [m for (r, m), mk in VL.MARKS.items() if r == "Divergence time" and mk > 0]:
                v = V[("Divergence time", m)]
                has, right, tdef = C.outcome("Divergence time", v, TR["Divergence time"],
                                             t1=VL.t1_claim(m, v, T), t1_truth=ex["differencecells"][:, 0])
                for g in np.unique(grp):
                    s = grp == g
                    bytarget.append(dict(replicates=n, method=m, target_group=g,
                                         calls=int((has & s).sum()), right=int((right & s).sum()),
                                         targets=int((tdef & s).sum())))
    K = pd.DataFrame(kinds)
    KS = K.groupby(["replicates", "value", "kind", "label"]).agg(calls=("right", "size"), right=("right", "sum")).reset_index()
    KS["wrong"] = KS.calls - KS.right
    KS.to_csv(os.path.join(dest, "time_call_kinds.tsv"), sep="\t", index=False)
    KC = K.groupby(["replicates", "value", "kind", "cls"]).agg(calls=("right", "size"), right=("right", "sum")).reset_index()
    KC["wrong"] = KC.calls - KC.right
    KC.to_csv(os.path.join(dest, "time_call_kinds_by_class.tsv"), sep="\t", index=False)
    BT = pd.DataFrame(bytarget).groupby(["replicates", "method", "target_group"]).sum(numeric_only=True).reset_index()
    BT["precision"] = 100 * BT.right / BT.calls.where(BT.calls > 0)
    BT["recall"] = 100 * BT.right / BT.targets.where(BT.targets > 0)
    BT.to_csv(os.path.join(dest, "divergence_time_by_target.tsv"), sep="\t", index=False)
    for n in sorted(K.replicates.unique()):
        k = K[(K.replicates == n) & (K.value == "Divergence time")]
        S(f"kuDIRECT divergence time calls, n = {n}", len(k), "time_call_kinds.tsv")
        S(f"kuDIRECT divergence time calls at or before t1, n = {n}", int((k.kind == "at or before t1").sum()),
          "time_call_kinds.tsv")
        S(f"kuDIRECT divergence time calls at or before t1 that are right, n = {n}",
          int(((k.kind == "at or before t1") & k.right).sum()), "time_call_kinds.tsv")
        S(f"kuDIRECT divergence time calls began in (t_k-1, t_k], n = {n}", int((k.kind == "began in").sum()),
          "time_call_kinds.tsv")
        S(f"kuDIRECT divergence time calls began in (t_k-1, t_k] that are right, n = {n}",
          int(((k.kind == "began in") & k.right).sum()), "time_call_kinds.tsv")
        S(f"responding features (of 12,000) with a kuDIRECT divergence time after t1, n = {n}",
          int(((k.kind == "began in") & (k.target_group == "change after t1 (responding)")).sum()), "time_call_kinds.tsv")
        S(f"of these, right, n = {n}",
          int(((k.kind == "began in") & (k.target_group == "change after t1 (responding)") & k.right).sum()),
          "time_call_kinds.tsv")
        o = K[(K.replicates == n) & (K.value == "Onset time")]
        S(f"kuDIRECT onset time calls, n = {n}", len(o), "time_call_kinds.tsv")
        S(f"kuDIRECT onset time calls in (1, 2], n = {n}", int((o.label == "began in (1, 2]").sum()),
          "time_call_kinds.tsv", "the label string of the package")
    # ---------------------------------------------------------------------------------------- legend combinations
    comb = []
    for (n, row), g in SC.groupby(["replicates", "call"]):
        k = g[g.method == "kuDIRECT"]
        if not len(k) or not (k.made.iloc[0] > 0):
            continue
        kp = float(k.precision.iloc[0])
        oth = g[(g.method != "kuDIRECT") & (g.made > 0)]
        better = oth[oth.precision > kp + 1e-9].sort_values("precision", ascending=False)
        best = oth.sort_values("precision", ascending=False).head(1)
        comb.append(dict(replicates=n, value=row, kudirect_precision=kp,
                         best_other=best.method.iloc[0] if len(best) else "",
                         best_other_precision=float(best.precision.iloc[0]) if len(best) else np.nan,
                         kudirect_at_least_as_precise=len(better) == 0,
                         more_precise=", ".join(f"{m} {p:.3f} (+{p - kp:.2f})" for m, p in zip(better.method, better.precision))))
    CB = pd.DataFrame(comb).sort_values(["value", "replicates"])
    CB.to_csv(os.path.join(dest, "value_replicate_combinations.tsv"), sep="\t", index=False)
    S("combinations of value and replicate setting with significant kuDIRECT calls", len(CB), "value_replicate_combinations.tsv")
    S("of these, kuDIRECT at least as precise as every other method", int(CB.kudirect_at_least_as_precise.sum()),
      "value_replicate_combinations.tsv")
    ex_ = CB[~CB.kudirect_at_least_as_precise]
    S("combinations where another method was more precise", "; ".join(f"{r.value}, n = {r.replicates}: {r.more_precise}"
                                                                      for r in ex_.itertuples()), "value_replicate_combinations.tsv")
    # ---------------------------------------------------------------------------------------- nine values at n = 30
    only = [r for r in VL.ROW_TABLE_ORDER
            if ((MK.row_key == r) & (MK.method_key != "kuDIRECT") & (MK.mark == 1)).sum() == 0]
    S("values that only kuDIRECT returns with error control (marks_with_scores)", len(only), "marks_with_scores.tsv",
      "; ".join(only))
    nine = []
    if (SC.replicates == 30).any():
        for row in only:
            g = SC[(SC.replicates == 30) & (SC.call == row)]
            k = g[g.method == "kuDIRECT"]
            o = g[(g.method != "kuDIRECT") & (g.made > 0)].sort_values("precision", ascending=False)
            nine.append(dict(table="value_scores", value=row, kudirect=float(k.precision.iloc[0]),
                             best_other=o.method.iloc[0],
                             best_other_precision=float(o.precision.iloc[0]),
                             difference=float(k.precision.iloc[0] - o.precision.iloc[0]),
                             tied_methods=", ".join(o[np.isclose(o.precision, o.precision.iloc[0])].method)))
        NV = pd.DataFrame(nine).sort_values(["table", "difference"], ascending=[True, False])
        NV.to_csv(os.path.join(dest, "kudirect_only_values_n30.tsv"), sep="\t", index=False)
        S("n = 30: values among the nine where kuDIRECT is at least as precise as the best other method",
          int((NV.difference >= -1e-9).sum()), "kudirect_only_values_n30.tsv")
        for r in NV.itertuples():
            S(f"n = 30, {r.value}: kuDIRECT against {r.best_other}", f"{r.kudirect:.4f} against "
              f"{r.best_other_precision:.4f}", "kudirect_only_values_n30.tsv")
    if (SC.replicates == 3).any():
        k3 = SC[(SC.replicates == 3) & (SC.method == "kuDIRECT") & (SC.made > 0)].sort_values("precision")
        S("n = 3: values with kuDIRECT calls", len(k3), "value_scores.tsv")
        S("n = 3: lowest kuDIRECT precision", f"{k3.precision.iloc[0]:.4f} ({k3.call.iloc[0]})",
          "value_scores.tsv")
        S("n = 3: values without kuDIRECT calls", ", ".join(SC[(SC.replicates == 3) & (SC.method == "kuDIRECT") &
                                                                (SC.made == 0)].call), "value_scores.tsv")
    pd.DataFrame(summary).to_csv(os.path.join(dest, "score_summary.tsv"), sep="\t", index=False)
    return P


# ======================================================================================== DEtime readings and intervals
def _nearest(v, later=True):
    t = np.sort(T)
    out_ = np.full(v.shape, np.nan)
    ok = np.isfinite(v)
    j = np.clip(np.searchsorted(t, v[ok], side="left"), 1, len(t) - 1)
    lo, hi = t[j - 1], t[j]
    dl, dh = v[ok] - lo, hi - v[ok]
    out_[ok] = np.where(np.abs(dl - dh) <= 1e-9, hi if later else lo, np.where(dl < dh, lo, hi))
    return out_


def detime_tables(out, dest):
    """detime_readings.tsv (the divergence time of DEtime under four readings of its MAP) and interval_scores.tsv
    in `dest`"""
    rows, iv = [], []
    for n in C.SET:
        dirs = C.rep_dirs(out, C.SET[n][0])
        if not dirs:
            continue
        acc = {k: np.zeros(3) for k in ("MAP as returned", "nearest sampled day, ties to the later day",
                                        "nearest sampled day, ties to the earlier day", "numpy round (ties to even)")}
        ties = 0
        I = dict(det_dated=0, det_overlap=0, det_contains=0, det_width=[], ku_dated=0, ku_holds=0, both=0, both_det=0,
                 both_ku=0, targets=0)
        for d in dirs:
            Tt, TR, ex = C.single_truth(d)
            raw = VL.raw_sim_single(d, Tt.index)
            E = raw["DEtime"]
            llr, MAP = pd.to_numeric(E.llr, errors="coerce").to_numpy(float), pd.to_numeric(E.MAP, errors="coerce").to_numpy(float)
            p5, p95 = pd.to_numeric(E.ptl5, errors="coerce").to_numpy(float), pd.to_numeric(E.ptl95, errors="coerce").to_numpy(float)
            has = (llr > 1) & np.isfinite(MAP)
            v0 = np.where(has, MAP, np.nan)
            ties += int((has & (np.abs((MAP - np.floor(MAP)) - 0.5) < 1e-9)).sum())
            for k, v in (("MAP as returned", v0),
                         ("nearest sampled day, ties to the later day", _nearest(v0, True)),
                         ("nearest sampled day, ties to the earlier day", _nearest(v0, False)),
                         ("numpy round (ties to even)", np.clip(np.round(v0), 1, 7))):
                acc[k] += C.counts("Divergence time", "DEtime", v, TR, ex)
            V = VL.feature_values(raw, T)
            assert np.array_equal(_nearest(v0, True), V[("Divergence time", "DEtime")], equal_nan=True)
            tdiv = TR["Divergence time"]
            tdef = np.isfinite(tdiv)
            I["targets"] += int(tdef.sum())
            okI = has & np.isfinite(p5) & np.isfinite(p95)
            ov = okI & tdef & (p5 <= tdiv + 1e-9) & (p95 > tdiv - 1 + 1e-9)
            ct = okI & tdef & (p5 <= tdiv + 1e-9) & (p95 >= tdiv - 1e-9)
            I["det_dated"] += int(okI.sum()); I["det_overlap"] += int(ov.sum()); I["det_contains"] += int(ct.sum())
            I["det_width"] += list((p95 - p5)[okI])
            lo, hi = VL.kudirect_interval(raw["kuDIRECT"], "divergence")
            kh = np.isfinite(hi)
            kok = kh & tdef & (tdiv > lo + 1e-9) & (tdiv <= hi + 1e-9)
            I["ku_dated"] += int(kh.sum()); I["ku_holds"] += int(kok.sum())
            b = kh & okI
            I["both"] += int(b.sum()); I["both_det"] += int((b & ov).sum()); I["both_ku"] += int((b & kok).sum())
        for k, a in acc.items():
            rows.append(dict(replicates=n, reading=k, made=int(a[0]), wrong=int(a[0] - a[1]), targets=int(a[2]),
                             precision=100 * a[1] / a[0], correct_calls_returned=100 * a[1] / a[2],
                             maps_exactly_halfway=ties))
        iv.append(dict(replicates=n, targets=I["targets"], detime_dated=I["det_dated"],
                       detime_interval_overlaps_true_change_interval=I["det_overlap"],
                       detime_overlap_share_of_dated=100 * I["det_overlap"] / I["det_dated"],
                       detime_interval_contains_first_changed_day=I["det_contains"],
                       detime_contains_share_of_dated=100 * I["det_contains"] / I["det_dated"],
                       detime_mean_interval_width_days=float(np.mean(I["det_width"])),
                       kudirect_dated=I["ku_dated"], kudirect_interval_holds_truth=I["ku_holds"],
                       kudirect_share_of_dated=100 * I["ku_holds"] / I["ku_dated"],
                       kudirect_share_of_targets=100 * I["ku_holds"] / I["targets"],
                       detime_overlap_share_of_targets=100 * I["det_overlap"] / I["targets"],
                       features_both_date=I["both"], detime_overlap_on_both=100 * I["both_det"] / I["both"],
                       kudirect_holds_on_both=100 * I["both_ku"] / I["both"]))
    pd.DataFrame(rows).to_csv(os.path.join(dest, "detime_readings.tsv"), sep="\t", index=False)
    pd.DataFrame(iv).to_csv(os.path.join(dest, "interval_scores.tsv"), sep="\t", index=False)
