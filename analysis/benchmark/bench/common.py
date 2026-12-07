"""Shared loading of the scoring scripts: the scoring module bench/values.py as the scorer of Fig. 2 sets it
(bench/score_values.py), and the truth and the right/wrong rule of that scorer (PRE_TRUTH = difference). The folders are
read under the output folder `out` passed to every function."""
import glob
import os

import numpy as np
import pandas as pd

from . import values as VL

VL.DETIME_ON_SAMPLED_TIMES = True
DAYS = np.arange(1, 8).astype(float)
RESP = ["step", "bump", "shared-split", "div-first", "catch-up"]
SET = {3: ("sim_cascade", "sim_sec2", "sim_layer_lag"), 6: ("sim_cascade_n6", "sim_sec2_n6", "sim_layer_lag_n6"),
       30: ("sim_cascade_n30", "sim_sec2_n30", "sim_layer_lag_n30")}
CLASS_ROWS = {"Order of onset and divergence", "Difference transient or persistent", "Response back to baseline or sustained"}
TIME_ROWS = {"Divergence time", "Onset time"}
CELL_ROWS = {"Time points with a difference", "Time points of the changed difference"}
ROWS5 = ["Divergence time", "Onset time", "Order of onset and divergence", "Difference transient or persistent",
         "Response back to baseline or sustained"]


def rep_dirs(out, folder, pat="rep*"):
    return sorted([p for p in glob.glob(os.path.join(out, folder, pat)) if os.path.isdir(p)],
                  key=lambda p: int(p.rsplit("rep", 1)[1]))


def single_truth(d):
    """truth of one single-contrast data set, as bench/score_values.py builds it (PRE_TRUTH = difference)"""
    T = pd.read_csv(os.path.join(d, "truth.tsv"), sep="\t", index_col=0, keep_default_na=False, na_values=[""])
    T.index = T.index.astype(str)
    resp = T.cls.isin(RESP).to_numpy()
    pre = (T.cls == "pre-existing").to_numpy()
    tdiv, ton = T.tdiv.to_numpy(float), T.ton.to_numpy(float)
    ordm = {"onset first": 1.0, "divergence first": -1.0, "neither": 0.0}
    differencecells = T[[f"gapday_{int(t)}" for t in DAYS]].astype(str).apply(lambda s: s.str.upper() == "TRUE").to_numpy(bool)
    assert differencecells[pre].all()
    tdiv_raw = tdiv.copy()
    tdiv = np.where(pre, DAYS[0], tdiv)
    TR = {"Divergence at any time point": np.where(resp | pre, 1.0, np.nan),
          "Time points with a difference": differencecells,
          "Pre-existing difference": np.where(pre, 1.0, np.nan),
          "Divergence time": tdiv, "Onset time": ton,
          "Order of onset and divergence": np.array([ordm.get(o, np.nan) for o in T.order.astype(str)]),
          "Difference transient or persistent": np.where(np.isfinite(tdiv), np.where(
              T.gap_transient.astype(str).str.upper() == "TRUE", 1.0, -1.0), np.nan),
          "Response back to baseline or sustained": np.where(np.isfinite(ton), np.where(
              T.back.astype(str).str.upper() == "TRUE", 1.0, -1.0), np.nan)}
    return T, TR, dict(resp=resp, pre=pre, tdiv_raw=tdiv_raw, differencecells=differencecells, cls=T.cls.astype(str).to_numpy())


def outcome(row, v, truth, t1=None, t1_truth=None):
    """per feature (or cell): has (a value is returned), right, tdef (the truth of the row exists); the rule of
    score_values.score"""
    if row in CELL_ROWS:
        v, tr = np.asarray(v, bool), np.asarray(truth, bool)
        return v, v & tr, tr
    v, tr = np.asarray(v, float), np.asarray(truth, float)
    has, tdef = np.isfinite(v), np.isfinite(tr)
    if row in TIME_ROWS:
        right = has & tdef & (np.abs(v - tr) <= 1)
        if t1 is not None:
            c = has & np.asarray(t1, bool)
            right = np.where(c, np.asarray(t1_truth, bool), right)
    elif row in CLASS_ROWS:
        right = has & tdef & (v == tr)
    else:
        right = has & tdef
    return has, np.asarray(right, bool), tdef


def counts(row, m, v, TR, ex):
    """[made, right, targets] of one value of one data set under the rule of bench/score_values.py"""
    kw = dict(t1=VL.t1_claim(m, v, DAYS), t1_truth=ex["differencecells"][:, 0]) if row == "Divergence time" else {}
    has, right, tdef = outcome(row, v, TR[row], **kw)
    return np.array([has.sum(), right.sum(), tdef.sum()], float)


def sec2_truth(d):
    T = pd.read_csv(os.path.join(d, "truth_days.tsv"), sep="\t", index_col=0)
    T.index = T.index.astype(str)
    cls = T.cls.astype(str).to_numpy()
    TR = {"Difference changed by a second intervention": np.where(np.isin(cls, ["timing", "size", "timing and size"]), 1.0, np.nan),
          "Time points of the changed difference": T[[f"changed_{int(t)}" for t in DAYS]].astype(str).apply(
              lambda s: s.str.upper() == "TRUE").to_numpy(bool),
          "Peak time of the difference changed": np.where(np.isin(cls, ["timing", "timing and size"]), 1.0, np.nan),
          "Size of the difference changed": np.where(np.isin(cls, ["size", "timing and size"]), 1.0, np.nan)}
    return T, TR, cls


def wilson(k, n, z=1.959963984540054):
    """Wilson score interval (in %) for k successes of n"""
    if n == 0:
        return np.nan, np.nan
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return 100 * max(0.0, c - h), 100 * min(1.0, c + h)


def score_table(out):
    return pd.read_csv(os.path.join(out, "value_scores.tsv"), sep="\t")
