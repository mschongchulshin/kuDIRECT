"""Fig. 3a base rates: in every row of Fig. 3a, the precision of returning the same
value for every feature, scored per contrast and split against the held-out half exactly as the row's scorer reads it
(its decided set and its rule for right and wrong). The truths come from the scorers' own code (their function
definitions are executed here, as score_order_welch.py and score_times_persistence.py do), and a split that a scorer skips is skipped here.
  Divergence at any time point (score_divergence.py, Welch reading)  "divergence" for every analysed feature: right where the held-out
      half diverges, wrong where every time point lies within two pooled SD.
  Time points with a difference (score_time_points.py, Welch reading)  "diverged" at every time point of every analysed feature, with the
      truth of each (feature, time point) as score_time_points.py reads it.
  Pre-existing difference (score_time_points.py)  "pre-existing" for every analysed feature, against the first time point.
  Divergence time, Onset time (score_times_persistence.py held_out_start)  the one sampled time point with the most right answers,
      scored as score_values.py scores a time value (values.time_outcome) against the held-out start; a constant divergence
      time at the first time point is scored by the held-out reading there; onset time takes the time points after the first.
  Order of onset and divergence (score_order_welch.py and score_times_persistence.py read one truth)  the one answer of onset first, divergence first
      and same interval with the most right answers.
  Difference transient or persistent, Response back to baseline or sustained (score_times_persistence.py, truth of score_heldout_persistence.py)  transient (back to
      baseline) or persistent (sustained), whichever has more right answers.
The best constant answer is chosen in each contrast and split, which is generous to the baseline on purpose.
Writes out/heldout/base_rate_draws.tsv (cid, draw, call, method = "base rate", answer, n = answers given, right, wrong,
right_dir and wrong_dir empty), read by score_values.py, persistence_welch_last.py and base_rate_comparison.py."""
import glob
import os

import sys

import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.join(os.environ["HELDOUT_OUT"], "heldout")
SRC = os.environ["HELDOUT_LIB"]
sys.path.insert(0, SRC)
import values as VL  # noqa: E402


def defs(name):
    """the function definitions of a scorer (its text before the main loop), in a namespace of their own"""
    s = open(os.path.join(SRC, name), encoding="utf-8").read()
    ns = {}
    exec(s[:s.index("\nrows = []")], ns)
    return ns


S07 = defs("score_divergence.py")                 # truth_welch
S10 = defs("score_time_points.py")               # welch_truth
S11 = defs("score_order_welch.py")               # welch_reading (order O)
S15 = defs("score_times_persistence.py")             # held_out_start; truth of score_heldout_persistence.py (persistence)
A = S10["A"]


def truth_10(cdir, d, Xall, meta, sp):
    """the truth of score_time_points.py with READING Welch: limma on the held-out half, replaced by Welch t when
    the Welch reading has the same number of time points"""
    L = pd.read_csv(os.path.join(cdir, f"limma_d{d}_truth.tsv"), sep="\t").set_index("feature")
    K = len([c for c in L.columns if c.startswith("gap_") and c.endswith("_q")])
    sd = np.sqrt(L.s2_post.to_numpy(float))
    tq = stats.t.ppf(0.95, L.df_total.to_numpy(float))

    def truth(prefix):
        q = L[f"{prefix}_q"].to_numpy(float)
        absent = (np.abs(L[f"{prefix}_coef"].to_numpy(float)) + tq * L[f"{prefix}_se"].to_numpy(float)) < 2 * sd
        return np.where(q < A, 1, np.where(absent, -1, 0))

    TG = np.column_stack([truth(f"gap_{k}") for k in range(1, K + 1)])
    idx = L.index
    TGw, _ = S10["welch_truth"](Xall.reindex(idx), meta, sp, d)
    if TGw.shape[1] == K:
        TG = TGw
    return TG


def best_time(days, tv, t1=None):
    """the one sampled time point with the most right answers, scored with values.time_outcome as score_values.py scores
    a time value; t1 given (divergence time): every sampled time point, a value at the first time point scored by the
    held-out reading t1; t1 None (onset time): the time points after the first. Ties: the earliest time point."""
    best = None
    for k in (range(len(days)) if t1 is not None else range(1, len(days))):
        v = np.full(len(tv), days[k])
        rules = dict(t1_claim=VL.t1_claim("kuDIRECT", v, days), t1_truth=t1) if t1 is not None else {}
        o = VL.time_outcome(days, v, tv, **rules)
        r, w = int((o == 1).sum()), int((o == -1).sum())
        if best is None or r > best[1]:
            best = (f"{days[k]:g}", r, w)
    return best


def best_of(tv, answers):
    """the one answer (value, name) with the most right answers among the decided features; ties to the first"""
    dec = np.isfinite(tv) & np.isin(tv, [v for v, _ in answers])
    right = [int((tv == v).sum()) for v, _ in answers]
    j = int(np.argmax(right))
    return answers[j][1], right[j], int(dec.sum()) - right[j]


def best_two(tv, one, two):
    """two answers of score_times_persistence.py put_cls: `one` right where the truth is +1 and wrong where -1, `two` the reverse"""
    r1, r2 = int((tv == 1).sum()), int((tv == -1).sum())
    return (one, r1, r2) if r1 >= r2 else (two, r2, r1)


rows = []
for cdir in sorted(glob.glob(os.path.join(ROOT, "*"))):
    if not os.path.isdir(cdir):
        continue
    cid = os.path.basename(cdir)
    Xall = pd.read_csv(os.path.join(cdir, "X.tsv.gz"), sep="\t", index_col=0)
    meta = pd.read_csv(os.path.join(cdir, "meta.tsv"), sep="\t")
    sp = pd.read_csv(os.path.join(cdir, "splits.tsv"), sep="\t")
    for d in range(20):
        def put(call, n, answer, right, wrong):
            rows.append(dict(cid=cid, draw=d, call=call, method="base rate", answer=answer, n=int(n), right=int(right),
                             wrong=int(wrong), right_dir=np.nan, wrong_dir=np.nan))

        # score_divergence.py: every split with a limma truth file, every feature of X
        if os.path.exists(os.path.join(cdir, f"limma_d{d}_truth.tsv")):
            tv = S07["truth_welch"](cid, d, Xall, meta, sp).to_numpy()
            put("Divergence at any time point", len(tv), "divergence", (tv == 1).sum(), (tv == -1).sum())
        # Use the analyzed fit to align the held-out readings to the feature order.
        if os.path.exists(os.path.join(cdir, f"limma_d{d}_truth.tsv")) and \
                os.path.exists(os.path.join(cdir, f"kudirect_d{d}_test.tsv")):
            TG = truth_10(cdir, d, Xall, meta, sp)
            put("Time points with a difference", TG.size, "diverged", (TG == 1).sum(), (TG == -1).sum())
            put("Pre-existing difference", len(TG), "pre-existing", (TG[:, 0] == 1).sum(), (TG[:, 0] == -1).sum())
        # Use the analyzed fit's feature order and divergence screen.
        fd_ = os.path.join(cdir, f"kudirect_d{d}_test.tsv")
        if os.path.exists(fd_):
            idx = pd.read_csv(fd_, sep="\t", index_col=0).index
            days, tdiv, ton, t1 = S15["held_out_start"](Xall, meta, sp, d, idx)
            put("Divergence time", len(idx), *best_time(days, tdiv, t1))
            put("Onset time", len(idx), *best_time(days, ton))
            TG, TO = S15["truth"](Xall, meta, sp, d, idx)
            put("Difference transient or persistent", len(idx), *best_two(TG, "transient", "persistent"))
            put("Response back to baseline or sustained", len(idx), *best_two(TO, "back to baseline", "sustained"))
        # score_order_welch.py: splits with an analyzed fit; the order truth of score_order_welch.py (+1 onset first, -1 divergence first,
        # 0 same interval), built from the two held-out starts as score_times_persistence.py held_out_start reads them
        if os.path.exists(fd_):
            idx = pd.read_csv(fd_, sep="\t", index_col=0).index
            tO = S11["welch_reading"](Xall, meta, sp, d, idx)["O"]
            put("Order of onset and divergence", len(idx),
                *best_of(tO, [(0.0, "same interval"), (1.0, "onset first"), (-1.0, "divergence first")]))
    print(cid, flush=True)
B = pd.DataFrame(rows)
B.to_csv(os.path.join(ROOT, "base_rate_draws.tsv"), sep="\t", index=False)
P = B.groupby("call")[["right", "wrong"]].sum()
P["precision"] = (100 * P.right / (P.right + P.wrong)).round(2)
print(P.to_string())
print(B.groupby(["call", "answer"]).size().to_string())
