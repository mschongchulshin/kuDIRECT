"""The lag changed by a second intervention under two scorings. Every value is built by bench/values.py
(divergence_times, lag_value, lag_changed_value), as in bench/score_values.py.
lag_changed_scorings(out, dest) writes dest/lag_changed_pairs.tsv (one row per replicate setting, pair and method) and
dest/lag_changed_two_scorings.tsv (one row per replicate setting, method and scoring) and returns both tables."""
import os
import warnings

import numpy as np
import pandas as pd

from . import values as VL

kudirect = VL.kudirect
DIRS = {3: "sim_layer_lag", 6: "sim_layer_lag_n6", 30: "sim_layer_lag_n30"}
DAYS = np.arange(1, 8).astype(float)
GUARD = "kuDIRECT (package defaults)"
NOGUARD = "kuDIRECT (matched=False)"
DETIME_DAY = "DEtime (nearest sampled day)"
DETIME_MAP = "DEtime (most probable time as returned)"
OTHERS = ["limma", "edgeR", "DESeq2", "cpam"]


def wilson(x, n, z=1.959963984540054):
    if not n:
        return (np.nan, np.nan)
    p = x / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (100 * max(0.0, c - h), 100 * min(1.0, c + h))


def _load(out, n, name):
    p = os.path.join(out, DIRS[n], name)
    T = pd.read_csv(os.path.join(p, "truth.tsv"), sep="\t").set_index("feature")
    T.index = T.index.astype(str)
    return T.layer.to_numpy(), VL.raw_lag(p, T.index)


def pair_rows(out, n, rep, d):
    """the rows of one pair of data sets (lag 0 at level a, lag d at level b) of one replicate setting"""
    lags, frames = {}, {}
    keep = VL.DETIME_ON_SAMPLED_TIMES
    try:
        for g in "ab":
            lay, raw = _load(out, n, f"r{rep}_d{d}_{g}")
            if "kuDIRECT" in raw:
                frames[g] = raw["kuDIRECT"].assign(layer=lay)
            for name, flag in ((DETIME_DAY, True), (DETIME_MAP, False)):
                VL.DETIME_ON_SAMPLED_TIMES = flag
                TT = VL.divergence_times(raw, DAYS)
                for m in (OTHERS if flag else []) + ["DEtime"]:
                    key = name if m == "DEtime" else m
                    lags[(key, g)] = VL.lag_value(m, TT[m][lay == "ref"], TT[m][lay == "other"], DAYS) if m in TT else None
    finally:
        VL.DETIME_ON_SAMPLED_TIMES = keep
    base = dict(replicates=n, repeat=rep, true_lag_at_second_level=d, truth="unchanged" if d == 0 else "changed")
    rows = []
    for m in OTHERS + [DETIME_DAY, DETIME_MAP]:
        la, lb = lags[(m, "a")], lags[(m, "b")]
        ran = la is not None and lb is not None
        call = VL.lag_changed_value(m.split(" (")[0], la, lb, times=DAYS) if ran else None
        rows.append(dict(base, method=m, ran=ran, lag_a=la, lag_b=lb, value=call or ""))
    if len(frames) == 2:
        for label, kw in ((GUARD, {}), (NOGUARD, dict(matched=False))):
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    r = kudirect.test_lag_change(frames["a"], frames["b"], reference_layer="ref", layer_a=frames["a"].layer,
                                                 layer_b=frames["b"].layer, times=DAYS, fdr=VL.ALPHA, **kw).iloc[0]
                # kudirect_call: lag_changed_call with "lag unchanged*" (not error-controlled) read as "not significant"
                call = str(r["lag_changed_call"])
                rows.append(dict(base, method=label, ran=True, lag_a=float(r["lag_a"]), lag_b=float(r["lag_b"]),
                                 value=VL.kudirect_lag_change_row(r) or "",
                                 kudirect_call="not significant" if call == "lag unchanged*" else call,
                                 lag_changed_p=float(r["lag_changed_p"])))
            except ValueError as e:        # a layer without diverging features at one level: no value
                rows.append(dict(base, method=label, ran=True, value="", kudirect_call=f"no value ({e})"[:150]))
    return rows


def score(P):
    """both scorings from the table of pairs"""
    rows = []
    for (n, m), g in P.groupby(["replicates", "method"], sort=False):
        ran = g.ran.to_numpy(bool)
        tr = g.truth.to_numpy()
        v = g.value.fillna("").to_numpy()
        if m.startswith("kuDIRECT"):
            made = v == "changed"
            right = made & (tr == "changed")
        else:
            made = ran & (v != "")
            right = made & (v == tr)
        rows.append(dict(replicates=n, method=m, scoring="changed and unchanged pairs", pairs_run=int(ran.sum()), made=int(made.sum()),
                         right=int(right.sum()), wrong=int((made & ~right).sum()), targets=int(ran.sum()),
                         wrong_unchanged_on_true_change=int((made & (v == "unchanged") & (tr == "changed")).sum()),
                         wrong_changed_on_unchanged_pair=int((made & (v == "changed") & (tr == "unchanged")).sum())))
        made = ran & (v == "changed")
        right = made & (tr == "changed")
        rows.append(dict(replicates=n, method=m, scoring="changed pairs", pairs_run=int(ran.sum()), made=int(made.sum()),
                         right=int(right.sum()), wrong=int((made & ~right).sum()),
                         targets=int((ran & (tr == "changed")).sum()), wrong_unchanged_on_true_change=0,
                         wrong_changed_on_unchanged_pair=int((made & ~right).sum())))
    S = pd.DataFrame(rows)
    S["precision_pct"] = np.where(S.made > 0, 100 * S.right / S.made.where(S.made > 0, 1), np.nan)
    S["correct_calls_returned_pct"] = 100 * S.right / S.targets
    ci = [wilson(r, m) for r, m in zip(S.right, S.made)]
    S["precision_wilson_lo"] = [a for a, b in ci]
    S["precision_wilson_hi"] = [b for a, b in ci]
    # row_of: the rows of the paper and the rows of the scoring on changed and unchanged pairs
    S["row_of"] = ""
    S.loc[(S.scoring == "changed and unchanged pairs") & S.method.isin(OTHERS + [DETIME_MAP, NOGUARD]), "row_of"] = "changed and unchanged pairs"
    S.loc[(S.scoring == "changed pairs") & S.method.isin(OTHERS + [DETIME_DAY, GUARD]), "row_of"] = "paper"
    return S


def lag_changed_scorings(out, dest, ns=(3, 6, 30), repeats=range(34), progress=None):
    rows = []
    for n in ns:
        for rep in repeats:
            for d in (0, 2, 3):            # a lag of 1 day equals the margin and is not scored
                if all(os.path.isdir(os.path.join(out, DIRS[n], f"r{rep}_d{d}_{g}")) for g in "ab"):
                    rows += pair_rows(out, n, rep, d)
        if progress:
            progress(f"lag changed, both scorings: {n} replicates done")
    P = pd.DataFrame(rows)
    S = score(P)
    os.makedirs(dest, exist_ok=True)
    P.to_csv(os.path.join(dest, "lag_changed_pairs.tsv"), sep="\t", index=False, lineterminator="\n")
    S.to_csv(os.path.join(dest, "lag_changed_two_scorings.tsv"), sep="\t", index=False, lineterminator="\n")
    return P, S
