"""kuDIRECT on the full replicate sets (all samples, not halves) of the 12 held-out contrasts, on two feature sets:
  u1000  the 1,000-feature universe of the held-out analysis (<out>/heldout/<cid>/X.tsv.gz)
  all    every feature without a missing value, rebuilt from the GEO series matrix with the preparation of the held-out
         inputs (the contrast's samples; log2(x + 1) after clipping at 0 when the 99th percentile exceeds 50; features
         with more than 30% missing values removed; then complete features only). Check: the 1,000 features of largest
         variance of this matrix equal X.tsv.gz (identifiers and values).
Call: test_intervention(X, meta, "group", control="control", intervention="case", time_col="time", warn_first_time_point=False,
seed=0, n_boot=B) with every other argument at the package default, for B = 200 and B = 2,000 bootstrap draws; on the five
contrasts split by participant also subject_col (the participant of each sample, inputs/designs; additional_common.with_subject).
Writes <out>/additional/runs/full/<cid>__<set>_B<B>.tsv (call columns and the P and q values of the timing values), .info (design), and
<out>/additional/tables/universe_check.tsv.
Usage: python -B full_set_runs.py [processes]"""
import gzip
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from additional_common import *  # noqa: F401,F403

OUT = os.path.join(RUNS, "full")
SETS = {}
for _c in CIDS12:
    SETS.setdefault(gse(_c), []).append(_c)
KEEP = ["divergence_screen_q", "divergence_change_point", "onset_change_point", "onset_first_p", "divergence_first_p",
        "onset_divergence_order_p", "onset_divergence_order_q", "same_sampling_interval_q", "divergence_time_q",
        "onset_time_q", "divergence_call", "pre_existing_call", "divergence_time_call", "onset_time_call",
        "onset_divergence_order_call", "difference_persistence_call", "response_persistence_call"]
BS = (200, 2000)


def matrix_path(g):
    return series_matrix(g)


def read_columns(path, keep):
    begin = None
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f):
            if line.startswith("!series_matrix_table_begin"):
                begin = i
                break
    assert begin is not None
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
        for _ in range(begin + 1):
            f.readline()
        header = [c.strip('"') for c in f.readline().rstrip("\r\n").split("\t")]
    want = set(keep)
    idx = [0] + [i for i, c in enumerate(header) if i > 0 and c in want]
    X = pd.read_csv(path, sep="\t", skiprows=begin + 1, usecols=idx, index_col=0, dtype=str, compression="gzip",
                    quotechar='"', low_memory=False)
    X = X[~X.index.astype(str).str.startswith("!series_matrix_table_end")]
    X.index = X.index.astype(str).str.strip('"')
    X.columns = [c.strip('"') for c in X.columns]
    X = X.apply(pd.to_numeric, errors="coerce")
    assert not (want - set(X.columns))
    return X


def prep(X, cols):
    V = X[cols]
    q = np.nanpercentile(V.to_numpy(float), 99)
    if q > 50:
        V = np.log2(V.clip(lower=0) + 1)
    return V[V.isna().mean(axis=1) <= 0.30]


def job(arg):
    cid, fset, B, path_w = arg
    out = os.path.join(OUT, f"{cid}__{fset}_B{B}.tsv")
    if os.path.exists(out):
        return cid, fset, B, 0.0
    import warnings
    warnings.filterwarnings("ignore")
    Xm = pd.read_pickle(path_w) if path_w else pd.read_csv(os.path.join(HELDOUT, cid, "X.tsv.gz"), sep="\t", index_col=0)
    meta = pd.read_csv(os.path.join(HELDOUT, cid, "meta.tsv"), sep="\t").set_index("sample")
    ids = list(meta.index)
    m = pd.DataFrame({"group": meta.loc[ids, "group"].values, "time": meta.loc[ids, "time"].astype(float).values}, index=ids)
    m, sk = with_subject(cid, m)          # contrasts split by participant: the participant as subject_col
    t0 = time.time()
    r = kudirect.test_intervention(Xm[ids], m, "group", control="control", intervention="case", time_col="time",
                                   warn_first_time_point=False, seed=0, n_boot=B, **sk)
    dt = time.time() - t0
    D = r[[c for c in KEEP if c in r.columns]].copy()
    D.attrs = {}
    D.to_csv(out + ".part", sep="\t")
    os.replace(out + ".part", out)
    tp = [float(t) for t in r.attrs["time_points"]]
    reps = m[m.time.isin(tp)].groupby(["group", "time"]).size()
    with open(out[:-4] + ".info", "w", encoding="utf-8") as f:
        f.write(f"cid\t{cid}\nfeature_set\t{fset}\nn_boot\t{B}\nseed\t0\nkudirect\t{kudirect.__version__}\nseconds\t{dt:.1f}\n"
                f"features\t{len(D)}\ntime_points\t{','.join(format(t, 'g') for t in tp)}\nsamples\t{len(ids)}\n"
                f"reps_min\t{int(reps.min())}\nreps_max\t{int(reps.max())}\n")
    return cid, fset, B, dt


if __name__ == "__main__":
    procs = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    os.makedirs(OUT, exist_ok=True)
    jobs, checks, tmp = [], [], []
    for cid in CIDS12:
        jobs += [(cid, "u1000", B, None) for B in BS]
    for g, cids in SETS.items():
        if all(os.path.exists(os.path.join(OUT, f"{c}__all_B{B}.tsv")) for c in cids for B in BS):
            continue
        t0 = time.time()
        metas = {c: pd.read_csv(os.path.join(HELDOUT, c, "meta.tsv"), sep="\t") for c in cids}
        X = read_columns(matrix_path(g), sorted({s for c in cids for s in metas[c]["sample"]}))
        print(f"{g}: {X.shape[0]} features x {X.shape[1]} samples read in {time.time() - t0:.0f} s", flush=True)
        for c in cids:
            ids = list(metas[c]["sample"])
            V = prep(X, ids)
            Wc = V[V.notna().all(axis=1)]
            top = Wc.loc[Wc.var(axis=1).sort_values(ascending=False).index[:1000]]
            U = pd.read_csv(os.path.join(HELDOUT, c, "X.tsv.gz"), sep="\t", index_col=0)
            U.index = U.index.astype(str)
            same = set(top.index.astype(str)) == set(U.index)
            md = float(np.nanmax(np.abs(top.loc[U.index, U.columns].to_numpy(float) - U.to_numpy(float)))) if same else np.nan
            checks.append(dict(contrast=c, features_after_preparation=len(V), features_complete=len(Wc),
                               universe_identifiers_equal=same, universe_largest_abs_difference=md))
            pw = os.path.join(OUT, f"_{c}_W.pkl")
            Wc.to_pickle(pw)
            tmp.append(pw)
            jobs += [(c, "all", B, pw) for B in BS]
        del X
    if checks:
        write_tsv(pd.DataFrame(checks), "universe_check.tsv")
        print(pd.DataFrame(checks).to_string(index=False), flush=True)
    with ProcessPoolExecutor(procs) as ex:
        for cid, fset, B, dt in ex.map(job, jobs):
            print(f"{cid} {fset} B={B}: {dt:.1f} s", flush=True)
    for p in tmp:
        os.remove(p)
    print(f"kudirect {kudirect.__version__} from {kudirect.__file__}; {len(jobs)} runs")
