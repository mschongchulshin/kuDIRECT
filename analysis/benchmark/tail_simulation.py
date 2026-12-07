"""Persistence tail simulation (Supplementary Note 6): difference persistent and difference transient calls of the persistence test under the
three tails of the package (persistence_tail = "mean", the default; "each"; "last") for a difference that peaks at the second-to-last
time point and has closed at the last.

Grid A, unequal spacing (3, 24, 48 and 192 h, the design of GSE72076), 2,000 features per data set:
  no_difference 1,000 (no difference at any time point) | transient_peak48_rise (0, .5, 1, 0) 200 | transient_peak48_plateau (0, 1, 1, 0) 200 |
  transient_closed_by48 (0, 1, 0, 0) 200 | persistent_rise (0, .5, 1, 1) 200 | persistent_plateau (0, 1, 1, 1) 200
Grid B, equal spacing (days 1 to 7, the grid of the benchmark), 2,000 features per data set:
  no_difference 1,000 (no difference at any time point) | transient_late_peak (difference on days 5 and 6 only: 0,0,0,0,.5,1,0) 250 |
  transient_bump_days3_4 (0,0,1,1,0,0,0; the kind of transient of the benchmark) 250 |
  persistent_step (from day 4) 250 | persistent_rise (.5 on day 4, 1 from day 5) 250
The difference profile of a feature is multiplied by size x s x sign (sign +1 or -1 with equal probability); the intervention
group carries the difference. Feature mean U(6, 10), residual SD s = 0.3 exp(N(0, 0.3^2)), Gaussian noise (Supplementary Note 6).
Size sets: "benchmark" = {1.5, 2, 3, 4} (the effect sizes of the benchmark) and "larger" = {6, 8, 12}.
n = 3, 6 and 30 replicates per group and time point, 10 data sets per grid, size set and n.
Seed of a data set: numpy default_rng(731000 + 100000 * size_set + 1000 * grid + 10 * n + k), size_set 0 or 1, grid 0 or 1,
k = 0 to 9. kuDIRECT: test_intervention(timing=None, seed=0) with every other setting at its default and the three
persistence_tail values (the persistence test does not read the change points; timing=None skips the change point bootstrap).

Usage: python analysis/benchmark/tail_simulation.py --out OUT [--workers 8]
Writes OUT/tail_sim_long.tsv (one row per data set, option, class and size), tail_sim_summary.tsv (per grid, size set, n,
option and class, with Wilson 95% intervals), tail_sim_precision.tsv (the two calls read as statements about the last time
point) and tail_sim_runs.tsv (seed, package version and calls of every run). The package is the kudirect of this repository
(bench/pkg.py)."""
import argparse
import os
import sys
import time
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
GRIDS = {
    "A_3_24_48_192h": dict(times=[3.0, 24.0, 48.0, 192.0], classes=[
        ("no_difference", 1000, [0, 0, 0, 0]),
        ("transient_peak48_rise", 200, [0, .5, 1, 0]),
        ("transient_peak48_plateau", 200, [0, 1, 1, 0]),
        ("transient_closed_by48", 200, [0, 1, 0, 0]),
        ("persistent_rise", 200, [0, .5, 1, 1]),
        ("persistent_plateau", 200, [0, 1, 1, 1])]),
    "B_days_1_7": dict(times=[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0], classes=[
        ("no_difference", 1000, [0, 0, 0, 0, 0, 0, 0]),
        ("transient_late_peak", 250, [0, 0, 0, 0, .5, 1, 0]),
        ("transient_bump_days3_4", 250, [0, 0, 1, 1, 0, 0, 0]),
        ("persistent_step", 250, [0, 0, 0, 1, 1, 1, 1]),
        ("persistent_rise", 250, [0, 0, 0, .5, 1, 1, 1])]),
}
SIZESETS = {"benchmark": [1.5, 2, 3, 4], "larger": [6, 8, 12]}
NS = [3, 6, 30]
K = 10
TAILS = ["mean", "each", "last"]
CALLS = ["difference persistent", "difference transient", "undetermined", "divergence not significant"]


def seed_of(sizeset, grid, n, k):
    return 731000 + 100000 * list(SIZESETS).index(sizeset) + 1000 * list(GRIDS).index(grid) + 10 * n + k


def simulate(sizeset, grid, n, k):
    g = GRIDS[grid]
    rng = np.random.default_rng(seed_of(sizeset, grid, n, k))
    cls, prof = [], []
    for c, m, p in g["classes"]:
        cls += [c] * m
        prof += [p] * m
    cls = np.array(cls)
    prof = np.array(prof, float)
    G = len(cls)
    mu = rng.uniform(6, 10, G)
    s = 0.3 * np.exp(rng.normal(0, 0.3, G))
    size = rng.choice(SIZESETS[sizeset], G)
    difference = prof * (size * s * rng.choice([-1, 1], G))[:, None]
    cols, X, meta = [], [], []
    for group in ("control", "intervention"):
        for j, t in enumerate(g["times"]):
            for r in range(n):
                X.append(mu + (difference[:, j] if group == "intervention" else 0.0) + s * rng.standard_normal(G))
                cols.append(f"{group}_{t:g}_{r}")
                meta.append((cols[-1], group, t))
    idx = [f"f{i:04d}" for i in range(G)]
    Xd = pd.DataFrame(np.column_stack(X), index=idx, columns=cols)
    md = pd.DataFrame(meta, columns=["sample", "group", "time"]).set_index("sample")
    return Xd, md, pd.DataFrame({"cls": cls, "size": size}, index=idx)


def job(arg):
    sizeset, grid, n, k = arg
    from bench.pkg import import_kudirect
    kudirect = import_kudirect()
    Xd, md, truth = simulate(sizeset, grid, n, k)
    rows = []
    info = dict(size_set=sizeset, grid=grid, n=n, k=k, seed=seed_of(sizeset, grid, n, k), kudirect=kudirect.__version__)
    for tail in TAILS:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = kudirect.test_intervention(Xd, md, "group", control="control", intervention="intervention",
                                           time_col="time", warn_first_time_point=False, timing=None, seed=0,
                                           persistence_tail=tail)
        assert r.attrs["persistence_tail"] == tail and list(r.index) == list(truth.index)
        c = r["difference_persistence_call"].astype(str).to_numpy(object)
        info[f"diverging_{tail}"] = int((r["divergence_call"] == "divergence").sum())
        info[f"calls_{tail}"] = "; ".join(f"{a}={b}" for a, b in sorted(pd.Series(c).value_counts().items()))
        for cls_ in pd.unique(truth.cls):
            for size in SIZESETS[sizeset]:
                m = ((truth.cls == cls_) & np.isclose(truth["size"], size)).to_numpy()
                rows.append(dict(size_set=sizeset, grid=grid, n=n, k=k, persistence_tail=tail, cls=cls_, size=size,
                                 features=int(m.sum()),
                                 difference_persistent=int((m & (c == "difference persistent")).sum()),
                                 difference_transient=int((m & (c == "difference transient")).sum()),
                                 undetermined=int((m & (c == "undetermined")).sum()),
                                 other_call=int((m & ~np.isin(c, CALLS[:3])).sum())))
    return rows, info


def wilson(x, n, z=1.959963984540054):
    if n == 0:
        return (np.nan, np.nan)
    p = x / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (100 * (c - h), 100 * (c + h))


def main(OUTD, nproc=8):
    os.makedirs(OUTD, exist_ok=True)
    jobs = [(s, g, n, k) for s in SIZESETS for g in GRIDS for n in NS for k in range(K)]
    t0 = time.time()
    rows, infos = [], []
    with Pool(nproc) as p:
        for r, info in p.imap_unordered(job, jobs):
            rows += r
            infos.append(info)
            print(f"{info['size_set']} {info['grid']} n={info['n']} k={info['k']} diverging {info['diverging_mean']} "
                  f"[{time.time() - t0:.0f}s]", flush=True)
    keys = ["size_set", "grid", "n", "k"]
    D = pd.DataFrame(rows).sort_values(keys + ["persistence_tail", "cls", "size"], kind="stable")
    D.to_csv(os.path.join(OUTD, "tail_sim_long.tsv"), sep="\t", index=False, lineterminator="\n")
    pd.DataFrame(infos).sort_values(keys).to_csv(os.path.join(OUTD, "tail_sim_runs.tsv"), sep="\t", index=False,
                                                 lineterminator="\n")
    cnt = ["features", "difference_persistent", "difference_transient", "undetermined", "other_call"]
    S = D.groupby(["size_set", "grid", "n", "persistence_tail", "cls"], sort=False)[cnt].sum().reset_index()
    for c in ("difference_persistent", "difference_transient"):
        S[f"{c}_pct"] = 100 * S[c] / S.features
        ci = [wilson(x, n) for x, n in zip(S[c], S.features)]
        S[f"{c}_wilson_lo"] = [a for a, b in ci]
        S[f"{c}_wilson_hi"] = [b for a, b in ci]
    S.to_csv(os.path.join(OUTD, "tail_sim_summary.tsv"), sep="\t", index=False, lineterminator="\n")
    # precision of the two calls read as statements about the last time point (classes with a response only):
    # difference persistent is right when the true difference at the last time point is not zero, difference transient when it is zero
    T = D[D.cls != "no_difference"].copy()
    T["closed_at_last"] = T.cls.str.startswith("transient")
    P = []
    for key, d in T.groupby(["size_set", "grid", "n", "persistence_tail"], sort=False):
        pers = int(d.difference_persistent.sum())
        pers_wrong = int(d.loc[d.closed_at_last, "difference_persistent"].sum())
        tr = int(d.difference_transient.sum())
        tr_wrong = int(d.loc[~d.closed_at_last, "difference_transient"].sum())
        P.append(dict(zip(["size_set", "grid", "n", "persistence_tail"], key), difference_persistent_calls=pers,
                      difference_persistent_on_difference_closed_at_last=pers_wrong,
                      difference_persistent_precision_pct=100 * (pers - pers_wrong) / pers if pers else np.nan,
                      difference_transient_calls=tr, difference_transient_on_difference_open_at_last=tr_wrong,
                      difference_transient_precision_pct=100 * (tr - tr_wrong) / tr if tr else np.nan))
    pd.DataFrame(P).to_csv(os.path.join(OUTD, "tail_sim_precision.tsv"), sep="\t", index=False, lineterminator="\n")
    pd.set_option("display.width", 250, "display.max_columns", 30, "display.max_rows", 500)
    print(S[["size_set", "grid", "n", "persistence_tail", "cls", "features", "difference_persistent_pct", "difference_transient_pct"]]
          .round(1).to_string(index=False))
    print(pd.DataFrame(P).round(1).to_string(index=False))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="output folder (created)")
    ap.add_argument("--workers", type=int, default=8, help="parallel processes (default 8)")
    a = ap.parse_args()
    main(a.out, a.workers)
