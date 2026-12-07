"""One construction for every value of Fig. 2a.

For each (row of Fig. 2a, method) this module builds the value from the method's raw output, with one definition of the
value, one filter and one error-control threshold. The scorer of the simulation benchmark reads every value from here
(Fig. 2a and 2b; single series, second intervention, two-layer lag); analysis/heldout/lib/values.py holds the same
constructions for the held-out data sets, where only the truth and the rule for right and wrong differ.

Encoding of a value, one per feature (numpy arrays aligned to the feature index, nan = no value returned):
  yes/no rows (divergence, pre-existing, difference changed, timing changed, size changed)  1.0 = the value is returned
  time points (time points with a difference, time points of the changed difference)  bool matrix features x sampled times
  times (divergence time, onset time)  the time on the scale of the data
  order  +1 onset first, -1 divergence first, 0 same sampling interval
  difference transient or persistent  +1 transient, -1 persistent;  response  +1 back to baseline, -1 sustained
  lag between omics layers  one number per data set;  lag changed  "changed" / "unchanged" per pair

One error-control threshold: ALPHA = 0.05 for every q or adjusted P value a user compares, and for the kuDIRECT runs (fdr).
ImpulseDE2's isTransient and isMonotonous are read as the tool returns them (its internal threshold of 0.001 on the
impulse-sigmoid and sigmoid-constant tests is not an argument of runImpulseDE2).
One filter: a value that carries no error control is read only where the method's own call selects the feature:
  splineTimeR adj.P.Val < ALPHA, ImpulseDE2 padj < ALPHA, cpam significant in the model the value comes from
  (case-control for divergence time and difference, case-only for onset and response), DEtime llr > DETIME_LLR (the cut every
  run applied before DEtime_infer; DEtime documents no value, its help calls the example cut of 45 arbitrary), Trendy
  adjusted R2 >= TRENDY_R2 (the default adjR2Cut of topTrendy()), cpam change point not at the last sampled time
  (a change point at the last time is cpam's null model, no change in the window; results() drops those targets when
  select_shape has run; the module drops them in every case). kuDIRECT values are read as the package returns them,
  with no extra screen (the divergence is
  divergence_call, not divergence_screen_q; the times and the lag are the significant values, see below).
Constructions (marks of the mark table; 1 = built by comparing or subtracting returned values, from one run or one run
per level of a design factor):
  limma, edgeR, DESeq2  divergence = moderated F / QL F / LRT q < ALPHA; time points = per-time-point contrast q < ALPHA
      (cell-means design); pre-existing = the first time point's contrast; divergence time = first time point with a
      significant difference contrast; onset time = first time point with a significant change from the first time point;
      order = sign(divergence time - onset time); difference transient = significant at some time point but not at the last,
      persistent = significant at the last; response the same on the onset contrasts; lag = median of the pairwise
      differences of the divergence times of the two layers (Hodges-Lehmann); lag changed = the two lags differ by more
      than one sampling interval;
      second intervention: difference changed = dose-by-genotype test q < ALPHA, time points = per-time-point interaction
      q < ALPHA, timing changed = the day with the largest |logFC| among the
      significant days of each genotype's dose difference differs between the genotypes by more than one sampling interval
      (the wider interval next to either day, the margin of the peak-time test; ties go to the earliest day),
      size changed = the two peak days within one sampling interval and a significant per-time-point interaction. No F
      screen on any per-time-point construction.
  maSigPro  divergence = significant group profile (p.vector Q = ALPHA, T.fit, get.siggenes rsq 0.7); pre-existing =
      p.valor_casevscontrol < ALPHA with the first sampled time at 0 (sim_cascade_worker.R shifts
      the times); difference changed = the genoXdose group list of one maSigPro run of the 2 x 2 design
      (masigpro3.tsv of sim_tools_worker.R: group columns WT.Low, dose, geno, genoXdose, degree 4, min.obs 6, p.vector
      Q 0.05 with BH, T.fit backward alfa 0.05, get.siggenes rsq 0.7); no value where masigpro3.tsv is missing
      (sec2_pending lists it). The three values are returned without error control (mark 3), because maSigPro selects
      its group terms by unadjusted stepwise P values after a screen of the whole model.
  splineTimeR  divergence = adj.P.Val < ALPHA; the pre-existing difference is not returned (mark 0): d_0 is the
      difference at the first time point; it is never exactly zero, so every returned d_0 would claim a difference.
  ImpulseDE2  divergence = padj < ALPHA; onset (3) = t1 of the case impulse fit; response (2) = isTransient (back) or
      isMonotonous (sustained), both for padj < ALPHA ("transiently ... and differentially expressed", runImpulseDE2).
  DEtime  divergence (3) = llr > DETIME_LLR; divergence time (3) = MAP; lag and lag changed (1) as limma; timing
      changed: mark 0. DETIME_ON_SAMPLED_TIMES (default False): True reads the MAP, which DEtime evaluates on its
      41-point test grid (step 0.15 day, without days 2, 3, 5 and 6 in the simulation), on the nearest sampled time
      (on_sampled_times; a MAP halfway between two sampled times goes to the later one). The simulation scorer of
      Fig. 2 sets it; the value feeds the divergence time and the two lag rows (one construction).
  cpam  divergence = case-control significant; divergence time (3) = cp (cpam's tau, the last time of the constant
      segment as cpam defines it, read as returned); onset (3) = case-only cp; order (1) =
      sign(cp case-control - cp case-only); difference (3) and response (3) = shape label of the case-control or case-only
      model: cv, cx transient (transient up- and down-regulation, NAR 2025 cpam paper), micv, mdcx, micx, mdcv, ilin,
      dlin, lin persistent or sustained (monotone transition or linear change), tp (unconstrained) no value; lag (1) as
      limma; timing changed (1) = per genotype, the day with the largest |difference| of cpam's fitted log-fold changes
      (results(add_lfc = TRUE); cpam subtracts one shared reference, so case minus ctrl is the fitted difference, zero at t_1)
      for a feature cpam calls, differing between the genotypes by more than one sampling interval.
  kuDIRECT  every row reads the run with the package defaults.
      Time rows: only values significant at the fdr count, divergence_time_call "began in (t_{k-1}, t_k]" and
      "at or before t_1" (value t_1, both certified by the change point interval test), onset_time_call "began in",
      lag_call of the lag test ("lag" or "lead", value lag). Lag changed: lag_changed_call
      ("lag changed"; "lag unchanged*" is not error-controlled and is not read). Effect modification: difference changed =
      difference_changed_call (the interaction screen), timing changed = peak_time_call "peak later" or "peak earlier"
      (peak-time test), size changed = size_changed_call ("size changed"), which reads the unaligned size test
      (size_changed_q) only. The aligned size test on features whose peak moved (size_aligned_q, no error-control
      guarantee) is not read. The lag rows call the package on the saved kuDIRECT outputs; the version and file times are
      written with the scores (kudirect_version).
  Trendy  onset (3) = start of the first nonzero segment of the intervention-group series; response (3) = back when the
      first and last nonzero segment trends have opposite signs, sustained otherwise; a series with no nonzero segment
      returns no response.
Raw inputs: the loaders raw_sim_single, raw_sec2 and raw_lag read each
tool's output file into one canonical table per method; a method whose file is missing is absent and returns no value,
and `pending` lists the inputs that a cell needs and that do not exist yet.

Scoring rules (one rule for every method, applied by every scorer that reads this module):
  at or before t_1  a divergence time at or before the first sampled time t_1 claims a difference at t_1, so it is scored by
      the t_1 reading of the truth (t1_claim, time_outcome), for every method whose value states a difference at t_1 (kuDIRECT
      "at or before t_1", limma/edgeR/DESeq2 first significant time point t_1). DEtime and cpam are left out: DEtime's
      MAP is the branching point, where the two fitted curves are still equal, and cpam's change point is the last time
      of the constant segment, so a value at t_1 places the difference after t_1 for both.
  interval values  a time value certified as an interval (t_{k-1}, t_k] wider than one sampling interval is right when
      the truth time lies in the interval (time_outcome with lo).
  lag claim  a lag between layers is a claim when it lies beyond one sampling interval (grid_margin); it is right when
      the truth lag lies beyond the margin in the same direction and wrong when the truth lies inside the margin or in
      the other direction; a truth exactly on the margin is not scored. "answerable" (the key and column name) means
      only a data set whose truth lag lies beyond the margin; these sets are the denominator of the share of correct
      values returned (score_lag_claim).
  lag changed  score_lag_changed_claim: one state for every method, a "changed" claim; right when the lag truly changed
      (2 or 3 days), wrong when it did not (0 days); "unchanged" is no claim; targets = the pairs whose lag changed.
  limma family, second intervention  size changed uses the peak days of the timing row (the two peak days within one
      sampling interval and a significant per-time-point interaction), and lag changed needs the two lags to differ by
      more than one sampling interval."""
import glob
import os

import numpy as np
import pandas as pd

from .pkg import import_kudirect as _import_kudirect  # the repository package (src/ first on sys.path)

kudirect = _import_kudirect()

HERE_INPUTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "inputs")


def RESOLVE(path):
    """the path to read for an output file of a method; the driver replaces this function so that a file
    missing in the output folder is read from the folder given with --methods-from. Default: the path itself."""
    return path

ALPHA = 0.05
DETIME_LLR = 1.0
DETIME_ON_SAMPLED_TIMES = False
TRENDY_R2 = 0.5
CPAM_TRANSIENT = ("cv", "cx")
CPAM_STEADY = ("micv", "mdcx", "micx", "mdcv", "ilin", "dlin", "lin")
LIMMA_FAMILY = ("limma", "edgeR", "DESeq2")
MARKS_TSV = os.path.join(HERE_INPUTS, "marks.tsv")

ROWS = ["Divergence at any time point", "Time points with a difference", "Pre-existing difference", "Divergence time",
        "Onset time", "Order of onset and divergence", "Lag between omics layers",
        "Lag changed by a second intervention", "Order of one feature between layers", "Difference transient or persistent",
        "Response back to baseline or sustained", "Difference changed by a second intervention",
        "Time points of the changed difference", "Peak time of the difference changed", "Size of the difference changed"]


def marks():
    T = pd.read_csv(MARKS_TSV, sep="\t")
    return {(r.row_key, r.method_key): int(r.cap_code) for r in T.itertuples()}


MARKS = marks()
assert sorted({r for r, _ in MARKS}) == sorted(ROWS)

# the order of the rows in the tables that list the values (ROW_TABLE_ORDER) or the method keys (METHOD_TABLE_ORDER)
ROW_TABLE_ORDER = ["Difference transient or persistent", "Divergence at any time point",
                   "Difference changed by a second intervention", "Divergence time", "Lag between omics layers",
                   "Lag changed by a second intervention", "Onset time", "Order of one feature between layers",
                   "Order of onset and divergence", "Pre-existing difference", "Response back to baseline or sustained",
                   "Size of the difference changed", "Time points with a difference",
                   "Time points of the changed difference", "Peak time of the difference changed"]
METHOD_TABLE_ORDER = ["DESeq2", "DEtime", "kuDIRECT", "ImpulseDE2", "Trendy", "cpam", "edgeR", "limma", "maSigPro",
                      "splineTimeR"]
assert sorted(ROW_TABLE_ORDER) == sorted(ROWS) and sorted(METHOD_TABLE_ORDER) == sorted({m for _, m in MARKS})


def row_rank(column):
    """sort key for a column of value names: the position in ROW_TABLE_ORDER"""
    return column.map({v: i for i, v in enumerate(ROW_TABLE_ORDER)})


def method_rank(column):
    """sort key for a column of method keys: the position in METHOD_TABLE_ORDER"""
    return column.map({m: i for i, m in enumerate(METHOD_TABLE_ORDER)})


def marked(row, method):
    return MARKS.get((row, method), 0) > 0


# ============================================================================================ small helpers
def _b(s):
    """boolean array from a column that may hold True/False, TRUE/FALSE strings or NaN"""
    s = pd.Series(s)
    if s.dtype == bool:
        return s.to_numpy()
    return s.astype(str).str.upper().isin(["TRUE", "1", "1.0"]).to_numpy()


def _f(s):
    return pd.to_numeric(pd.Series(s), errors="coerce").to_numpy(float)


def _q(s):
    """a q value with no value read as 1 (not significant)"""
    return np.nan_to_num(_f(s), nan=1.0)


def first_time(sig, times):
    """sig: bool matrix features x time points; the time of the first True (nan if none)"""
    sig = np.asarray(sig, bool)
    t = np.asarray(times, float)
    return np.where(sig.any(1), t[sig.argmax(1)], np.nan)


def yes(mask):
    return np.where(np.asarray(mask, bool), 1.0, np.nan)


def two(one_mask, other_mask):
    """+1 where one_mask, -1 where other_mask, nan elsewhere (the masks never overlap)"""
    a, b = np.asarray(one_mask, bool), np.asarray(other_mask, bool)
    assert not np.any(a & b)
    return np.where(a, 1.0, np.where(b, -1.0, np.nan))


def hl(a, b):
    """Hodges-Lehmann shift of b against a: median of the pairwise differences b - a over the returned values"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if not len(a) or not len(b):
        return np.nan
    return float(np.median(b[None, :] - a[:, None]))


# ============================================================================================ values, one data set
def divergence_times(raw, times):
    """the divergence time of every method that returns or builds one (Divergence time and the two lag rows):
    kuDIRECT the certified divergence time (kudirect_time); limma, edgeR, DESeq2 the first time point with a significant difference contrast; DEtime MAP
    where llr > DETIME_LLR; cpam the case-control change point where significant"""
    t = np.asarray(times, float)
    out = {}
    if "kuDIRECT" in raw:
        v = kudirect_time(raw["kuDIRECT"], "divergence")
        if v is not None:
            out["kuDIRECT"] = v
    for m in LIMMA_FAMILY:
        if m in raw:
            gcols = [f"gap_{k}_q" for k in range(1, len(t) + 1)]
            if all(c in raw[m].columns for c in gcols):
                out[m] = first_time(np.column_stack([_q(raw[m][c]) < ALPHA for c in gcols]), t)
    if "DEtime" in raw:
        E = raw["DEtime"]
        v = np.where(_f(E.llr) > DETIME_LLR, _f(E.MAP), np.nan)
        out["DEtime"] = on_sampled_times(v, t) if DETIME_ON_SAMPLED_TIMES else v
    if "cpam" in raw:
        C = raw["cpam"]
        out["cpam"] = cpam_cp(C.cc_sig, C.cc_cp, t)
    return out


def on_sampled_times(v, times):
    t = np.sort(np.asarray(times, float))
    v = np.asarray(v, float)
    out = np.full(v.shape, np.nan)
    ok = np.isfinite(v)
    if len(t) < 2:
        out[ok] = t[0] if len(t) else np.nan
        return out
    j = np.clip(np.searchsorted(t, v[ok], side="left"), 1, len(t) - 1)       # t[j - 1] < v <= t[j] inside the range
    lo, hi = t[j - 1], t[j]
    out[ok] = np.where(v[ok] - lo < hi - v[ok] - 1e-9, lo, hi)
    return out


def kudirect_time(R, kind):
    """Certified endpoint from the returned interval, not the fitted change point.
    Divergence also accepts the package's certified at-or-before-t1 value.
    Return None when the run has no certificate column.
    kind: "divergence" (divergence_time_call) or "onset" (onset_time_call).
    """
    col = f"{kind}_time_call"
    if col not in R.columns:
        return None
    _, hi = kudirect_interval(R, kind)
    if kind != "divergence":
        hi = np.where(R[col].astype(str).str.startswith("began in").to_numpy(), hi, np.nan)
    return hi


def kudirect_lag(R, layer, times, reference_layer="ref"):
    R = R.copy()
    R.attrs["fdr"] = ALPHA
    row = kudirect.test_lag_between_layers(R, reference_layer=reference_layer,
                                           layer=pd.Series(np.asarray(layer), index=R.index),
                                           times=np.asarray(times, float)).iloc[0]
    return kudirect_lag_row(row), row.to_dict()


def kudirect_lag_row(row):
    return float(row["lag"]) if str(row["lag_call"]) in ("lag", "lead") else np.nan


def kudirect_lag_change_row(row):
    """the kuDIRECT lag changed value of one row of test_lag_change: "changed" where lag_changed_call is "lag changed";
    "lag unchanged*", "not significant" and "not tested" are no value"""
    return "changed" if str(row["lag_changed_call"]) == "lag changed" else None


def kudirect_interval(R, kind):
    """the certified interval of kuDIRECT's divergence or onset time (kind "divergence" or "onset"): (lo, hi) arrays,
    lo = t_{k-1} and hi = t_k for "began in (t_{k-1}, t_k]", lo = -inf for "at or before t_1", nan where no value is
    certified"""
    col = f"{kind}_time_call"
    n = len(R)
    lo, hi = np.full(n, np.nan), np.full(n, np.nan)
    if col not in R.columns:
        return lo, hi
    lab = R[col].astype(str).to_numpy()
    for i, s in enumerate(lab):
        if s.startswith("began in"):
            a, b = s[s.index("(") + 1:s.index("]")].split(",")
            lo[i], hi[i] = float(a), float(b)
        elif s.startswith("at or before"):
            lo[i], hi[i] = -np.inf, float(s.split()[-1])
    return lo, hi


def cpam_cp(sig, cp, times):
    """cpam's change point where the model calls the feature, none at the last sampled time (cpam's null model)"""
    v = np.where(_b(sig), _f(cp), np.nan)
    return np.where(v < np.max(np.asarray(times, float)), v, np.nan)


def divergence_calls(raw):
    out = {}
    if "kuDIRECT" in raw:
        out["kuDIRECT"] = raw["kuDIRECT"].divergence_call.astype(str).to_numpy() == "divergence"
    for m in LIMMA_FAMILY + ("maSigPro", "splineTimeR"):
        if m in raw and "div_q" in raw[m].columns:
            out[m] = _q(raw[m].div_q) < ALPHA
    if "ImpulseDE2" in raw:
        out["ImpulseDE2"] = _q(raw["ImpulseDE2"].padj) < ALPHA
    if "DEtime" in raw:
        out["DEtime"] = _f(raw["DEtime"].llr) > DETIME_LLR
    if "cpam" in raw:
        out["cpam"] = _b(raw["cpam"].cc_sig)
    return out


def feature_values(raw, times):
    """raw: method -> canonical table (feature index shared), times: the K sampled times of the analysed data.
    Returns {(row, method): value} for the feature-level rows of Fig. 2a, marked methods only (mark > 0)."""
    t = np.asarray(times, float)
    K = len(t)
    V = {}

    def put(row, m, v):
        if marked(row, m):
            V[(row, m)] = v

    for m, v in divergence_times(raw, t).items():        # one divergence time for the time row and the lag rows
        put("Divergence time", m, v)
    DIV = divergence_calls(raw)
    for m, v in DIV.items():                             # one divergence value for every row that reads it
        put("Divergence at any time point", m, yes(v))
    if "kuDIRECT" in raw:
        R = raw["kuDIRECT"]
        dec = [f"decl_{k}" for k in range(1, K + 1)]
        if all(c in R.columns for c in dec):
            put("Time points with a difference", "kuDIRECT", np.column_stack([_b(R[c]) for c in dec]))
        put("Pre-existing difference", "kuDIRECT", yes(R.pre_existing_call.astype(str).to_numpy() == "pre-existing"))
        v = kudirect_time(R, "onset")
        if v is not None:
            put("Onset time", "kuDIRECT", v)
        o = R.onset_divergence_order_call.astype(str).to_numpy()
        put("Order of onset and divergence", "kuDIRECT",
            np.select([o == "onset first", o == "divergence first", o == "same sampling interval"], [1.0, -1.0, 0.0],
                      np.nan))
        c3 = R.difference_persistence_call.astype(str).to_numpy()
        put("Difference transient or persistent", "kuDIRECT", two(c3 == "difference transient", c3 == "difference persistent"))
        r3 = R.response_persistence_call.astype(str).to_numpy()
        put("Response back to baseline or sustained", "kuDIRECT",
            two(r3 == "response back to baseline", r3 == "response sustained"))
    for m in LIMMA_FAMILY:
        if m not in raw:
            continue
        L = raw[m]
        gcols = [f"gap_{k}_q" for k in range(1, K + 1)]
        ocols = [f"onset_{k}_q" for k in range(2, K + 1)]
        if not all(c in L.columns for c in gcols + ocols):
            continue
        G = np.column_stack([_q(L[c]) < ALPHA for c in gcols])
        O = np.column_stack([_q(L[c]) < ALPHA for c in ocols])
        fd, fo = first_time(G, t), first_time(O, t[1:])
        put("Time points with a difference", m, G)
        put("Pre-existing difference", m, yes(G[:, 0]))
        put("Onset time", m, fo)
        put("Order of onset and divergence", m, np.where(np.isfinite(fd) & np.isfinite(fo), np.sign(fd - fo), np.nan))
        put("Difference transient or persistent", m, two(G.any(1) & ~G[:, -1], G[:, -1]))
        put("Response back to baseline or sustained", m, two(O.any(1) & ~O[:, -1], O[:, -1]))
    if "maSigPro_pre" in raw:
        put("Pre-existing difference", "maSigPro", yes(_q(raw["maSigPro_pre"].pre_p) < ALPHA))
    if "splineTimeR" in raw:
        put("Pre-existing difference", "splineTimeR", yes(DIV["splineTimeR"]))          # d_0, returned where splineTimeR calls the feature
    if "ImpulseDE2" in raw:
        I = raw["ImpulseDE2"]
        s = DIV["ImpulseDE2"]
        if "t1_case" in I.columns:
            put("Onset time", "ImpulseDE2", np.where(s, _f(I.t1_case), np.nan))
        if "isMonotonous" in I.columns:
            put("Response back to baseline or sustained", "ImpulseDE2",
                two(s & _b(I.isTransient), s & _b(I.isMonotonous) & ~_b(I.isTransient)))
    if "cpam" in raw:
        C = raw["cpam"]
        cc, co = _b(C.cc_sig), _b(C.co_sig)
        ccp, cop = cpam_cp(C.cc_sig, C.cc_cp, t), cpam_cp(C.co_sig, C.co_cp, t)
        co = co & np.isfinite(cop)                     # a case-only call with its change point at the last time: none
        put("Onset time", "cpam", cop)
        put("Order of onset and divergence", "cpam",
            np.where(np.isfinite(ccp) & np.isfinite(cop), np.sign(ccp - cop), np.nan))
        if "cc_shape" in C.columns:
            sh = C.cc_shape.astype(str).to_numpy()
            put("Difference transient or persistent", "cpam", two(cc & np.isin(sh, CPAM_TRANSIENT), cc & np.isin(sh, CPAM_STEADY)))
        if "co_shape" in C.columns:
            sh = C.co_shape.astype(str).to_numpy()
            put("Response back to baseline or sustained", "cpam",
                two(co & np.isin(sh, CPAM_TRANSIENT), co & np.isin(sh, CPAM_STEADY)))
    if "Trendy" in raw:
        Tr = raw["Trendy"]
        okA = _f(Tr.intervention_r2) >= TRENDY_R2
        put("Onset time", "Trendy", np.where(okA, _f(Tr.intervention_dep), np.nan))
        if "intervention_first" in Tr.columns:
            f1, fl = _f(Tr.intervention_first), _f(Tr.intervention_last)
            moved = okA & (f1 != 0)
            put("Response back to baseline or sustained", "Trendy", two(moved & (f1 == -fl), moved & (f1 != -fl)))
    return V


def pending(raw, times=None):
    """the marked feature-level cells whose inputs are missing in `raw` (method present, column or file absent)"""
    out = []
    if "kuDIRECT" in raw and "divergence_time_call" not in raw["kuDIRECT"].columns:
        out.append(("Divergence time", "kuDIRECT", "divergence_time_call not in this run"))
        out.append(("Onset time", "kuDIRECT", "onset_time_call not in this run"))
    if "ImpulseDE2" in raw and "isMonotonous" not in raw["ImpulseDE2"].columns:
        out.append(("Response back to baseline or sustained", "ImpulseDE2", "isMonotonous not kept by this run"))
    if "ImpulseDE2" in raw and "t1_case" not in raw["ImpulseDE2"].columns:
        out.append(("Onset time", "ImpulseDE2", "t1_case not kept by this run"))
    if "cpam" in raw and "co_shape" not in raw["cpam"].columns:
        out.append(("Response back to baseline or sustained", "cpam", "case-only shape not kept by this run"))
    if "Trendy" in raw and "intervention_first" not in raw["Trendy"].columns:
        out.append(("Response back to baseline or sustained", "Trendy", "intervention_first, intervention_last not kept by this run"))
    return out


def sec2_values(raw, times):
    """second intervention (dose x genotype x time): {(row, method): value} for the four rows of the effect
    modification test. raw: kuDIRECT (difference_changed_call, peak_time_call, size_changed_call, decl_k), limma/edgeR/DESeq2 (q of the dose-by-genotype test, iq_k of the
    per-time-point interaction, wt_k and ko_k of the per-genotype dose difference), maSigPro_lvl (wt_q, ko_q), cpam_lvl
    (wt_sig, wt_cp, ko_sig, ko_cp), DEtime_lvl (wt_llr, wt_MAP, ko_llr, ko_MAP)."""
    t = np.asarray(times, float)
    K = len(t)
    V = {}

    def put(row, m, v):
        if marked(row, m):
            V[(row, m)] = v

    if "kuDIRECT" in raw:
        D = raw["kuDIRECT"]
        # the difference changed is the interaction screen (difference_changed_call), the timing changed is the
        # peak-time test (peak_time_call "peak later" or "peak earlier"), the size changed is size_changed_call
        assert "difference_changed_call" in D.columns and "peak_time_call" in D.columns, "output of test_second_intervention needed"
        put("Difference changed by a second intervention", "kuDIRECT",
            yes(D.difference_changed_call.astype(str).to_numpy() == "difference changed"))
        put("Time points of the changed difference", "kuDIRECT", np.column_stack([_b(D[f"decl_{k}"]) for k in range(1, K + 1)]))
        put("Peak time of the difference changed", "kuDIRECT",
            yes(np.isin(D.peak_time_call.astype(str).to_numpy(), ["peak later", "peak earlier"])))
        sz = D.size_changed_call.astype(str).to_numpy() == "size changed"
        put("Size of the difference changed", "kuDIRECT", yes(sz))
    for m in LIMMA_FAMILY:
        if m not in raw:
            continue
        L = raw[m]
        if "q" in L.columns:
            put("Difference changed by a second intervention", m, yes(_q(L.q) < ALPHA))
        icols = [f"iq_{k}" for k in range(1, K + 1)]
        if all(c in L.columns for c in icols):
            I = np.column_stack([_q(L[c]) < ALPHA for c in icols])
            put("Time points of the changed difference", m, I)
            gw = [f"wt_{k}" for k in range(1, K + 1)]
            gk = [f"ko_{k}" for k in range(1, K + 1)]
            lw, lk = [f"lfc_wt_{k}" for k in range(1, K + 1)], [f"lfc_ko_{k}" for k in range(1, K + 1)]
            # without the *_gapdays_lfc.tsv run the timing and size rows return no value and are listed by
            # sec2_pending
            if all(c in L.columns for c in gw + gk + lw + lk):
                Sw = np.column_stack([_q(L[c]) < ALPHA for c in gw])
                Sk = np.column_stack([_q(L[c]) < ALPHA for c in gk])
                pw = peak_day(Sw, np.column_stack([_f(L[c]) for c in lw]), t)
                pk = peak_day(Sk, np.column_stack([_f(L[c]) for c in lk]), t)
                moved = peak_moved(pw, pk, t)
                put("Peak time of the difference changed", m, yes(moved))
                # size changed: the peak-day rule of the timing row, the two peak
                # days within one sampling interval of each other and a significant per-time-point interaction
                both = np.isfinite(pw) & np.isfinite(pk)
                put("Size of the difference changed", m, yes(both & ~moved & I.any(1)))
    if "maSigPro3" in raw:
        put("Difference changed by a second intervention", "maSigPro", yes(_q(raw["maSigPro3"].q) < ALPHA))
    if "cpam_lvl" in raw:
        C = raw["cpam_lvl"]
        pd_ = {}
        for g in ("wt", "ko"):
            cc = [f"{g}_lfc_{int(x) if float(x).is_integer() else x}_case" for x in t]
            cl = [f"{g}_lfc_{int(x) if float(x).is_integer() else x}_ctrl" for x in t]
            if not all(c in C.columns for c in cc + cl):
                break
            difference = np.column_stack([_f(C[a]) - _f(C[b]) for a, b in zip(cc, cl)])
            sig = _b(C[f"{g}_sig"])[:, None] & np.isfinite(difference)
            pd_[g] = peak_day(sig, difference, t)
        if len(pd_) == 2:
            put("Peak time of the difference changed", "cpam", yes(peak_moved(pd_["wt"], pd_["ko"], t)))
    if "DEtime_lvl" in raw:
        E = raw["DEtime_lvl"]
        w = np.where(_f(E.wt_llr) > DETIME_LLR, _f(E.wt_MAP), np.nan)
        k = np.where(_f(E.ko_llr) > DETIME_LLR, _f(E.ko_MAP), np.nan)
        put("Peak time of the difference changed", "DEtime", yes(np.isfinite(w) & np.isfinite(k) & (w != k)))
    return V


def sec2_pending(raw, times):
    """the marked cells of the second intervention whose inputs are missing in `raw`"""
    K = len(np.asarray(times, float))
    out = []
    for m in LIMMA_FAMILY:
        if m in raw and not all(c in raw[m].columns for c in [f"lfc_{g}_{k}" for g in ("wt", "ko")
                                                               for k in range(1, K + 1)]):
            for row in ("Peak time of the difference changed", "Size of the difference changed"):
                if marked(row, m):
                    out.append((row, m, "<tool>_gapdays_lfc.tsv not run"))
    if marked("Difference changed by a second intervention", "maSigPro") and "maSigPro3" not in raw:
        out.append(("Difference changed by a second intervention", "maSigPro", "masigpro3.tsv not run"))
    if marked("Peak time of the difference changed", "cpam") and (
            "cpam_lvl" not in raw or not any(str(c).endswith("_case") for c in raw["cpam_lvl"].columns)):
        out.append(("Peak time of the difference changed", "cpam", "cpam_lvl.tsv (with lfc) not run"))
    return out


def peak_day(sig, lfc, times):
    """per feature, the sampled time with the largest |lfc| among the days where sig is True (nan if none)"""
    a = np.where(np.asarray(sig, bool), np.abs(np.asarray(lfc, float)), -np.inf)
    a = np.where(np.isnan(a), -np.inf, a)
    k = a.argmax(1)                                     # ties: the earliest day
    mx = a.max(1)
    return np.where(np.isfinite(mx) & (mx > 0), np.asarray(times, float)[k], np.nan)   # no peak when every |lfc| is 0


def peak_moved(p1, p2, times):
    """the two peak days differ by more than one sampling interval (the wider interval next to either peak day, as the
    margin of the package's peak-time test); False where either is missing"""
    t = np.asarray(times, float)
    p1, p2 = np.asarray(p1, float), np.asarray(p2, float)
    ok = np.isfinite(p1) & np.isfinite(p2)
    w = np.diff(t)

    def width(p):
        i = np.searchsorted(t, np.nan_to_num(p, nan=t[0]))
        i = np.clip(i, 0, len(t) - 1)
        left = np.where(i > 0, w[np.maximum(i - 1, 0)], 0.0)
        right = np.where(i < len(t) - 1, w[np.minimum(i, len(w) - 1)], 0.0)
        return np.maximum(left, right)
    m = np.maximum(width(p1), width(p2))
    return ok & (np.abs(p2 - p1) > m)


def kudirect_version():
    """version and file times of the kudirect package the lag rows call (the other kuDIRECT values come from saved files)"""
    import time as _t
    src = os.path.dirname(kudirect.__file__)
    return kudirect.__version__ + " " + ", ".join(
        f"{f} {_t.strftime('%Y-%m-%d %H:%M', _t.localtime(os.path.getmtime(os.path.join(src, f))))}"
        for f in ("layers.py", "core.py"))


def lag_value(method, t_ref, t_other, times=None):
    """lag between omics layers for every method except kuDIRECT: the Hodges-Lehmann median of the pairwise differences
    of the divergence times the method returns (mark 1). kuDIRECT's lag is its significant lag (kudirect_lag)."""
    assert method != "kuDIRECT", "kuDIRECT's lag is kudirect_lag (lag_call)"
    return hl(t_ref, t_other)


def lag_changed_value(method, lag_a, lag_b, kudirect_frames=None, times=None, margin=None):
    if method == "kuDIRECT":
        ra, rb = kudirect_frames
        # the call is lag_changed_call ("lag changed"; "not significant" and "not tested" are no value);
        # "lag unchanged*" is not error-controlled and is not read
        try:
            row = kudirect.test_lag_change(ra, rb, reference_layer="ref", layer_a=ra.layer, layer_b=rb.layer,
                                           times=np.asarray(times), fdr=ALPHA).iloc[0]
        except ValueError:            # a layer without diverging features in one genotype: no value
            return None
        return kudirect_lag_change_row(row)
    if lag_a is None or lag_b is None or not np.isfinite(lag_a) or not np.isfinite(lag_b):
        return None
    m = grid_margin(times) if margin is None else float(margin)
    assert np.isfinite(m), "lag changed needs the sampled times or a margin"
    return "changed" if abs(lag_b - lag_a) > m + 1e-9 else "unchanged"


def grid_margin(times):
    t = np.asarray(times, float) if times is not None else np.array([])
    return float(np.max(np.diff(np.sort(t)))) if t.size > 1 else np.nan


def score_lag_claim(value, true_lag, margin):
    """the claim rule for a lag between layers, one for every method: a returned lag
    is a claim when |value| > margin, the claimed direction sign(value). The truth decides when |true_lag| > margin
    (direction sign(true_lag)) or |true_lag| < margin (no lag beyond the margin); a truth exactly on the margin, or none,
    does not decide. A claim is right in the direction of a truth beyond the margin and wrong otherwise. `answerable`
    is 1 only for a truth beyond the margin (the denominator of the share of correct values returned), not for every
    truth that decides.
    Returns dict(claim, decided, right, wrong, answerable) of 0/1 counts for one data set."""
    v, tl, m = float(value) if value is not None else np.nan, float(true_lag), float(margin)
    claim = np.isfinite(v) and abs(v) > m + 1e-9
    if not np.isfinite(tl) or abs(abs(tl) - m) <= 1e-9:
        tdir = None                                      # no truth, or the truth on the margin: not scored
    else:
        tdir = int(np.sign(tl)) if abs(tl) > m else 0
    decided = bool(claim and tdir is not None)
    right = bool(decided and tdir != 0 and int(np.sign(v)) == tdir)
    return dict(claim=int(claim), decided=int(decided), right=int(right), wrong=int(decided and not right),
                answerable=int(tdir is not None and tdir != 0))


def score_lag_changed_claim(call, truth):
    made = call == "changed"
    return dict(made=int(made), right=int(made and truth == "changed"), target=int(truth == "changed"))


# ============================================================================================ loaders, simulation
def _read(path, index=None, sep="\t"):
    path = RESOLVE(path)                     # the output folder, or the folder of --methods-from
    if path is None or not os.path.exists(path):
        return None
    T = pd.read_csv(path, sep=sep)
    T = T.set_index(T.columns[0])
    T.index = T.index.astype(str)
    return T if index is None else T.reindex(index)


def raw_sim_single(d, index):
    """out/sim_cascade*/rep<k>: kudirect.tsv and the tool files of sim_cascade_worker.R (impulse_full.tsv of
    values_runs_worker.R in place of impulse.tsv when it exists)"""
    raw = {}
    R = _read(os.path.join(d, "kudirect.tsv"), index)
    if R is not None:
        raw["kuDIRECT"] = R
    for tool, m in (("limma", "limma"), ("edger", "edgeR"), ("deseq2", "DESeq2"), ("masigpro", "maSigPro"),
                    ("masigpro_pre", "maSigPro_pre"), ("splinetimer", "splineTimeR"), ("detime", "DEtime"),
                    ("cpam", "cpam"), ("trendy", "Trendy")):
        T = _read(os.path.join(d, tool + ".tsv"), index)
        if T is not None:
            raw[m] = T
    I = _read(os.path.join(d, "impulse_full.tsv"), index)
    if I is None:
        I = _read(os.path.join(d, "impulse.tsv"), index)
        if I is not None:
            I = I.rename(columns={"div_q": "padj"})
    if I is not None:
        raw["ImpulseDE2"] = I
    return raw


def raw_sec2(d, index):
    """out/sim_sec2*/B_rep<k>: kudirect_days.tsv; limma3/edger3/deseq23 (test of the dose-by-genotype terms),
    <tool>_days.tsv (per-time-point interaction), <tool>_gapdays.tsv (per-genotype dose difference); the per-genotype runs of
    values_runs_worker.R (masigpro_lvl, cpam_lvl, detime_lvl) when they exist"""
    raw = {}
    D = _read(os.path.join(d, "kudirect_days.tsv"), index)
    if D is not None:
        raw["kuDIRECT"] = D
    for tool, m in (("limma", "limma"), ("edger", "edgeR"), ("deseq2", "DESeq2")):
        parts = []
        T3 = _read(os.path.join(d, {"limma": "limma3", "edger": "edger3", "deseq2": "deseq23"}[tool] + ".tsv"), index)
        if T3 is not None:
            parts.append(T3[["q"]])
        Td = _read(os.path.join(d, f"{tool}_days.tsv"), index)
        if Td is not None:
            parts.append(Td.rename(columns={c: "i" + c for c in Td.columns}))
        Tg = _read(os.path.join(d, f"{tool}_gapdays_lfc.tsv"), index)     # with logFC
        if Tg is None:
            Tg = _read(os.path.join(d, f"{tool}_gapdays.tsv"), index)
        if Tg is not None:
            parts.append(Tg)
        if parts:
            raw[m] = pd.concat(parts, axis=1)
    for tool, m in (("masigpro_lvl", "maSigPro_lvl"), ("cpam_lvl", "cpam_lvl"), ("detime_lvl", "DEtime_lvl"),
                    ("masigpro3", "maSigPro3")):          # masigpro3: the factorial run
        T = _read(os.path.join(d, tool + ".tsv"), index)
        if T is not None:
            raw[m] = T
    return raw


def raw_lag(p, index):
    """out/sim_layer_lag*/r<k>_d<d>_<g>: kudirect.tsv, limma/edger/deseq2.tsv, detime.tsv, cpam.tsv"""
    raw = {m: T for m, T in ((m, _read(os.path.join(p, f), index)) for f, m in
                              (("limma.tsv", "limma"), ("edger.tsv", "edgeR"),
                               ("deseq2.tsv", "DESeq2"), ("detime.tsv", "DEtime"), ("cpam.tsv", "cpam")))
            if T is not None}
    context = os.path.join(p, "kudirect.pkl")
    if os.path.exists(context):
        raw["kuDIRECT"] = pd.read_pickle(context).reindex(index)
    elif os.path.exists(os.path.join(p, "kudirect.tsv")):
        raise ValueError("lag scoring needs kudirect.pkl with sample context; rerun the kudirect lag stage")
    return raw


# ============================================================================================ time rule
# one rule for every time row (divergence time, onset time) of every method. The simulation scorer (score_values.py)
# counts a time right when |value - true time| <= 1 day on its daily grid; score_time_abs is that rule for any grid.
def score_time_abs(times, v, truth_idx, **rules):
    """a time value scored by its absolute distance to the truth time times[truth_idx]: right when
    |v - truth| <= one sampling step, the step being the sampling interval next to the truth time on the side of v
    (beyond the first or last sampled time, the first or last interval); on a regular grid of step 1 this is
    |v - truth| <= 1. No snapping: a value more than one step from the truth is wrong, also outside the sampled
    range. truth_idx < 0 means the truth half decides nothing (no score). Returns (n values, right, wrong).
    `rules` are the keywords of time_outcome (t1_claim, t1_truth, lo)."""
    o = time_outcome(times, v, truth_idx, **rules)
    return int(np.isfinite(o).sum()), int((o == 1).sum()), int((o == -1).sum())


def time_outcome(times, v, truth_idx, t1_claim=None, t1_truth=None, lo=None):
    times = np.asarray(times, float)
    v = np.asarray(v, float)
    truth_idx = np.asarray(truth_idx)
    has = np.isfinite(v)
    dec = has & (truth_idx >= 0)
    K = len(times)
    i = np.clip(truth_idx, 0, K - 1)
    t = times[i]
    up = np.where(i < K - 1, times[np.minimum(i + 1, K - 1)] - t, t - times[np.maximum(i - 1, 0)])
    dn = np.where(i > 0, t - times[np.maximum(i - 1, 0)], times[np.minimum(i + 1, K - 1)] - t)
    step = np.where(v >= t, up, dn)
    right = dec & (np.abs(v - t) <= step + 1e-9)
    if lo is not None:
        lo = np.asarray(lo, float)
        j = np.searchsorted(times, np.nan_to_num(v, nan=times[0]) - 1e-9)        # v = times[j] on the grid
        prev = np.where(j > 0, times[np.maximum(j - 1, 0)], np.nan)
        wide = has & np.isfinite(lo) & (lo < prev - 1e-9)                          # (lo, v] spans more than one interval
        inside = (t > lo + 1e-9) & (t <= v + 1e-9)
        right = np.where(wide, dec & inside, right)
    out = np.where(~has, np.nan, np.where(~dec, 0.0, np.where(right, 1.0, -1.0)))
    if t1_claim is not None:
        c = has & np.asarray(t1_claim, bool)
        out = np.where(c, np.asarray(t1_truth, float), out)
    return out


T1_CLAIM_METHODS = ("kuDIRECT",) + LIMMA_FAMILY


def t1_claim(method, v, times):
    v = np.asarray(v, float)
    if method not in T1_CLAIM_METHODS:
        return np.zeros(len(v), bool)
    return np.isfinite(v) & (v <= float(np.asarray(times, float)[0]) + 1e-9)
