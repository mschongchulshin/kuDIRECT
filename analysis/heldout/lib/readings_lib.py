"""Independent re-implementation of the held-out readings of Supplementary Method 2 as coded in score_divergence.py,
score_time_points.py, score_order_welch.py, score_heldout_persistence.py, score_times_persistence.py and values.py. Pure functions; reads the saved inputs only."""
import os

import numpy as np
import pandas as pd
from scipy import stats

A = 0.05


def welch(a, b):
    """Welch t of a - b per feature, BH across the features of this time point; absent = |diff| + t0.95 se < 2 pooled SD"""
    na, nb = a.shape[1], b.shape[1]
    va, vb = a.var(1, ddof=1) / na, b.var(1, ddof=1) / nb
    se = np.sqrt(va + vb)
    with np.errstate(invalid="ignore", divide="ignore"):
        dfw = (va + vb) ** 2 / (va ** 2 / (na - 1) + vb ** 2 / (nb - 1))
        diff = a.mean(1) - b.mean(1)
        p = 2 * stats.t.sf(np.abs(diff / se), dfw)
        sd = np.sqrt((a.var(1, ddof=1) * (na - 1) + b.var(1, ddof=1) * (nb - 1)) / (na + nb - 2))
        absent = (np.abs(diff) + stats.t.ppf(0.95, dfw) * se) < 2 * sd
    q = stats.false_discovery_control(np.nan_to_num(p, nan=1.0))
    return dict(q=q, absent=absent, diff=diff, se=se, df=dfw, sd=sd)


def tail_rule(W):
    """score_heldout_persistence.py truth: last two time points pooled by inverse variance, margin min(2 SD, half the peak before the tail),
    TOST for transient/back to baseline (+1), one-sided for persistent/sustained (-1), else 0"""
    D = np.column_stack([w["diff"] for w in W]); S = np.column_stack([w["se"] for w in W])
    F = np.column_stack([w["df"] for w in W]); SD = np.column_stack([w["sd"] for w in W])
    tail = max(1, min(2, D.shape[1] - 1))
    with np.errstate(invalid="ignore", divide="ignore"):
        peak = np.nanmax(np.abs(D[:, :-tail]), axis=1)
        w = 1.0 / S[:, -tail:] ** 2
        b = np.nansum(w * D[:, -tail:], axis=1) / np.nansum(w, axis=1)
        se, df = 1.0 / np.sqrt(np.nansum(w, axis=1)), np.nanmin(F[:, -tail:], axis=1)
        marg = np.minimum(2 * np.sqrt(np.nanmean(SD ** 2, axis=1)), 0.5 * peak)
        p_eq = np.maximum(stats.t.sf((b + marg) / se, df), stats.t.sf((marg - b) / se, df))
        p_ap = stats.t.sf((np.abs(b) - marg) / se, df)
    return np.where(p_eq < A, 1, np.where(p_ap < A, -1, 0))


def interval(lab):
    lo, hi = np.full(len(lab), np.nan), np.full(len(lab), np.nan)
    for i, s in enumerate(lab):
        if s.startswith("began in"):
            a, b = s[s.index("(") + 1:s.index("]")].split(",")
            lo[i], hi[i] = float(a), float(b)
        elif s.startswith("at or before"):
            lo[i], hi[i] = -np.inf, float(s.split()[-1])
    return lo, hi


def time_outcome(times, v, ti, t1_claim=None, t1_truth=None, exact=False):
    """values.time_outcome without the lo clause (score_values.py passes none); exact=True: right only when v equals the truth"""
    times = np.asarray(times, float); v = np.asarray(v, float); ti = np.asarray(ti)
    has = np.isfinite(v); dec = has & (ti >= 0)
    K = len(times); i = np.clip(ti, 0, K - 1); t = times[i]
    up = np.where(i < K - 1, times[np.minimum(i + 1, K - 1)] - t, t - times[np.maximum(i - 1, 0)])
    dn = np.where(i > 0, t - times[np.maximum(i - 1, 0)], times[np.minimum(i + 1, K - 1)] - t)
    step = np.where(v >= t, up, dn)
    right = dec & (np.abs(v - t) <= (1e-9 if exact else step + 1e-9))
    out = np.where(~has, np.nan, np.where(~dec, 0.0, np.where(right, 1.0, -1.0)))
    if t1_claim is not None:
        c = has & np.asarray(t1_claim, bool)
        out = np.where(c, np.asarray(t1_truth, float), out)
    return out


def counts(o):
    return int(np.isfinite(o).sum()), int((o == 1).sum()), int((o == -1).sum())


def two(val, tv):
    a, b = val == 1, val == -1
    return int((a | b).sum()), int(((a & (tv == 1)) | (b & (tv == -1))).sum()), int(((a & (tv == -1)) | (b & (tv == 1))).sum())


def _b(s):
    return s.astype(str).str.upper().isin(["TRUE", "1", "1.0"]).to_numpy()


def load_contrast(cdir):
    X = pd.read_csv(os.path.join(cdir, "X.tsv.gz"), sep="\t", index_col=0)
    X.index = X.index.astype(str)
    meta = pd.read_csv(os.path.join(cdir, "meta.tsv"), sep="\t").set_index("sample")
    sp = pd.read_csv(os.path.join(cdir, "splits.tsv"), sep="\t")
    return X, meta, sp


def _start(R, offset):
    """index of the first present time point (+1) when every earlier one is absent (-1); -1 when there is none"""
    out = np.full(R.shape[0], -1)
    for i, r in enumerate(R):
        j = np.flatnonzero(r == 1)
        if len(j) and (r[:j[0]] == -1).all():
            out[i] = j[0] + offset
    return out


def split_readings(cdir, d, X, meta, sp, result="kudirect"):
    """held-out readings of split d and kuDIRECT's values from <result>_d<d>_test.tsv"""
    R = pd.read_csv(os.path.join(cdir, f"{result}_d{d}_test.tsv"), sep="\t", index_col=0)
    R.index = R.index.astype(str)
    V = X.loc[R.index]
    ids = list(sp[(sp.draw == d) & (sp.half == "truth")]["sample"])
    m = meta.loc[ids]
    days = np.array(sorted(set(m[m.group == "control"].time) & set(m[m.group == "case"].time)), float)
    cell = lambda group, t: V[m.index[(m.group == group).to_numpy() & (m.time == t).to_numpy()]].to_numpy(float)  # noqa
    G = [welch(cell("case", t), cell("control", t)) for t in days]
    O = [welch(cell("case", t), cell("case", days[0])) for t in days[1:]]
    O0 = [welch(cell("case", t), cell("case", days[0])) for t in days]
    TG = np.column_stack([np.where(w["q"] < A, 1, np.where(w["absent"], -1, 0)) for w in G])
    TOc = np.column_stack([np.where(w["q"] < A, 1, np.where(w["absent"], -1, 0)) for w in O])
    fd, fo = _start(TG, 0), _start(TOc, 1)          # held-out starts (Fig. 3a reference): first present, every earlier absent
    wl = lambda w: np.where(w["q"] < A, -1, np.where(w["absent"], 1, 0))  # noqa: E731
    T = dict(days=days, TG=TG, tdiv=np.where((TG == 1).any(1), 1, np.where((TG == -1).all(1), -1, 0)), fd=fd, fo=fo,
             tO=np.where((fd >= 0) & (fo >= 0), np.sign(days[np.maximum(fd, 0)] - days[np.maximum(fo, 0)]), np.nan),
             tDifference=tail_rule(G), tResp=tail_rule(O0), tDifferenceW=wl(G[-1]), tRespW=wl(O[-1]), T1=TG[:, 0])
    K = len(days)
    blo, bhi = interval(R.divergence_time_call.astype(str).to_numpy())
    olo, ohi = interval(R.onset_time_call.astype(str).to_numpy())
    ohi = np.where(R.onset_time_call.astype(str).str.startswith("began in").to_numpy(), ohi, np.nan)
    olo = np.where(np.isfinite(ohi), olo, np.nan)
    o = R.onset_divergence_order_call.astype(str).to_numpy()
    c3, r3 = R.difference_persistence_call.astype(str).to_numpy(), R.response_persistence_call.astype(str).to_numpy()
    Vd = dict(diverging=(R.divergence_call.astype(str) == "divergence").to_numpy(), decl=np.column_stack([_b(R[f"decl_{k}"]) for k in range(1, K + 1)]),
              pre=(R.pre_existing_call.astype(str) == "pre-existing").to_numpy(), blo=blo, bhi=bhi, olo=olo, ohi=ohi,
              order=np.select([o == "onset first", o == "divergence first", o == "same sampling interval"], [1.0, -1.0, 0.0], np.nan),
              difference=np.where(c3 == "difference transient", 1.0, np.where(c3 == "difference persistent", -1.0, np.nan)),
              resp=np.where(r3 == "response back to baseline", 1.0, np.where(r3 == "response sustained", -1.0, np.nan)))
    Vd["t1c"] = np.isfinite(bhi) & (bhi <= days[0] + 1e-9)
    return T, Vd
