# -*- coding: utf-8 -*-
"""Sensitivity of the divergence time and the onset time to `timing_shares` of kudirect.test_intervention, on the
simulated data sets of one intervention (sim_cascade, sim_cascade_n6, sim_cascade_n30) of a benchmark output folder.

For every data set of the three replicate settings and every upper share w of W_UP the script runs
    kudirect.test_intervention(X, meta, "arm", "control", "case", fdr=0.05, **SINGLE_KW,
                               timing_shares={"divergence": (w, 1 - w), "onset": (w, 1 - w)})
(SINGLE_KW of bench/runs.py, the settings of the benchmark) and scores the rows "Divergence time" and "Onset time" as
bench/matched_recall.py fdr_sweep_job does (C.outcome on VL.feature_values, with the t1 keywords for the divergence time).

Wrong calls are split with the certified interval (lo, hi] that the scoring module reads from the value column
(VL.kudirect_interval) and the true time tr of truth.tsv (the true sampling interval is (tr - 1, tr]):
    wrong_before        tr exists and hi < tr   (the certified interval ends before the true time: upper end too early)
    wrong_after         tr exists and lo >= tr  (the certified interval starts at or after the true time: lower end too late)
    wrong_no_true_time  the feature has no true time of the row
    wrong_other         none of the three (expected 0; checked)

Checks (the script stops with exit code 1 where one fails):
  a   w = 0.25 (the default of both values): divergence_time_call and onset_time_call equal the saved kudirect.tsv on every
      feature of every data set
  a2  the other columns of CMP of matched_recall.py equal the saved kudirect.tsv at every w
  a3  (cross runs, one more run per data set and w != 0.25, timing_shares={"divergence": (0.25, 0.75), "onset": (w, 1 - w)})
      divergence_time_call of the cross run equals the saved kudirect.tsv (divergence_time_call does not depend on the onset
      shares) and onset_time_call of the cross run equals onset_time_call of the run with both shares at w
      (onset_time_call does not depend on the divergence shares); --no-cross skips these runs
  b   the totals at the defaults (divergence time w = 0.25, onset time w = 0.25) equal the FDR 0.05 rows of
      <out>/matched_recall/kudirect_fdr_sweep.tsv

Outputs under --work: shares_per_dataset.tsv, shares_summary.tsv, shares_checks.tsv, shares_run_info.json.

Usage (from the repository root; the package is imported from src/ of this repository, as run_benchmark.py does):
  python analysis/benchmark/timing_shares_sweep.py --out OUT --work WORK [--workers 8] [--no-cross]"""
import argparse
import json
import os
import sys
import time
import warnings
from multiprocessing import get_context

sys.dont_write_bytecode = True
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

W_UP = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]
FDR = 0.05
ROWS = {"Divergence time": "divergence", "Onset time": "onset"}   # row of the score table -> kind of VL.kudirect_interval
DEFAULT_W = {"Divergence time": 0.25, "Onset time": 0.25}          # INTERVAL_SHARES of kudirect.core
DEFAULT_COL = [(0.25, "divergence_time_call"), (0.25, "onset_time_call")]   # the columns that are at their default at this w


def shares(w):
    return (float(w), round(1.0 - float(w), 12))


def log(msg):
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def _same(a, b, c):
    """number of features whose column c reads the same in a and b (the comparison of fdr_sweep_job)"""
    return int((a[c].astype(str).to_numpy() == b[c].astype(str).to_numpy()).sum())


def job(arg):
    """one data set at one upper share: the run, its scores and its checks (and the cross run)"""
    import numpy as np
    import pandas as pd
    warnings.filterwarnings("ignore")
    from bench import common as C, matched_recall as MR
    from bench.pkg import import_kudirect
    from bench.runs import SINGLE_KW
    kd = import_kudirect()
    VL = C.VL
    n, d, w, cross = arg
    t0 = time.time()
    sh = shares(w)
    Tt, TR, ex = C.single_truth(d)
    X = pd.read_csv(os.path.join(d, "X.tsv"), sep="\t", index_col=0)
    meta = pd.read_csv(os.path.join(d, "meta.tsv"), sep="\t").set_index("sample")
    saved = pd.read_csv(os.path.join(d, "kudirect.tsv"), sep="\t", index_col=0)
    saved.index = saved.index.astype(str)
    S_ = saved.reindex(Tt.index)

    def run(ts):
        r = kd.test_intervention(X[meta.index], meta, "arm", "control", "case", fdr=FDR, timing_shares=ts, **SINGLE_KW)
        got = r.attrs["timing_shares"]
        assert {k: tuple(v) for k, v in got.items()} == {k: tuple(v) for k, v in ts.items()}, (got, ts)
        r.index = r.index.astype(str)
        return r.reindex(Tt.index)

    R = run({"divergence": sh, "onset": sh})
    base = dict(replicates=n, data_set=os.path.basename(d), w_up=sh[0], w_low=sh[1])
    V = VL.feature_values({"kuDIRECT": R}, C.DAYS)
    rows = []
    for row, kind in ROWS.items():
        v = V[(row, "kuDIRECT")]
        kw = dict(t1=VL.t1_claim("kuDIRECT", v, C.DAYS), t1_truth=ex["differencecells"][:, 0]) if row == "Divergence time" else {}
        has, right, tdef = C.outcome(row, v, TR[row], **kw)
        wrong = has & ~right
        lo, hi = VL.kudirect_interval(R, kind)
        tr = np.asarray(TR[row], float)
        with np.errstate(invalid="ignore"):
            before = wrong & tdef & (hi < tr)
            after = wrong & tdef & (lo >= tr)
        notrue = wrong & ~tdef
        other = wrong & ~before & ~after & ~notrue
        assert not (before & after).any()
        rows.append(dict(base, value=row, made=int(has.sum()), right=int(right.sum()), wrong=int(has.sum() - right.sum()),
                         targets=int(tdef.sum()), wrong_before=int(before.sum()), wrong_after=int(after.sum()),
                         wrong_no_true_time=int(notrue.sum()), wrong_other=int(other.sum())))
    check = dict(base, features=len(Tt), **{f"same_{c}": _same(R, S_, c) for c in MR.CMP})
    if cross and sh != (0.25, 0.75):
        Rx = run({"divergence": (0.25, 0.75), "onset": sh})
        check.update(cross_run=True, cross_divergence_time_call_same_as_saved=_same(Rx, S_, "divergence_time_call"),
                     cross_onset_time_call_same_as_both_at_w=_same(Rx, R, "onset_time_call"),
                     **{f"cross_same_{c}": _same(Rx, S_, c) for c in MR.CMP
                        if c not in ("divergence_time_call", "onset_time_call")})
    else:
        check.update(cross_run=False)
    check.update(seconds=round(time.time() - t0, 1), kudirect_version=kd.__version__,
                 kudirect_file=os.path.abspath(kd.__file__))
    return rows, check


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True, help="benchmark output folder (holds sim_cascade, sim_cascade_n6, sim_cascade_n30)")
    ap.add_argument("--work", required=True, help="folder the tables of this script are written to")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--no-cross", action="store_true", help="skip the cross runs of check a3")
    ap.add_argument("--first-only", action="store_true", help="run the first data set at the first share only, print its "
                                                              "run time and the expected total, write nothing")
    a = ap.parse_args()
    a.out, a.work = os.path.abspath(a.out), os.path.abspath(a.work)
    warnings.filterwarnings("ignore")
    import numpy as np
    import pandas as pd
    from bench import common as C, matched_recall as MR
    from bench.pkg import import_kudirect, package_record, SRC
    from bench.runs import SINGLE_KW
    kd = import_kudirect()
    rec = package_record(kd)
    log(f"kudirect {kd.__version__} from {os.path.abspath(kd.__file__)}")
    assert rec["repository_src"], f"kudirect was not imported from {SRC}"
    log(f"INTERVAL_SHARES of the package: {kd.core.INTERVAL_SHARES}; SINGLE_KW: {SINGLE_KW}")
    assert {k: tuple(v) for k, v in kd.core.INTERVAL_SHARES.items()} == {"divergence": (0.25, 0.75), "onset": (0.25, 0.75)}
    sets = {n: C.rep_dirs(a.out, C.SET[n][0]) for n in C.SET}
    log("data sets per replicate setting: " + ", ".join(f"{n}: {len(v)}" for n, v in sets.items()))
    assert all(len(v) for v in sets.values()), "a replicate setting has no data set"
    cross = not a.no_cross
    jobs = [(n, d, w, cross) for n in sorted(sets, reverse=True) for d in sets[n] for w in W_UP]   # the long runs first
    runs = len(jobs) + (sum(1 for j in jobs if shares(j[2]) != (0.25, 0.75)) if cross else 0)
    if a.first_only:
        t0 = time.time()
        rows, check = job((3, sets[3][0], W_UP[0], False))
        log(f"first data set ({sets[3][0]}, w = {W_UP[0]}): {time.time() - t0:.1f} s for one run; rows: {rows}")
        return
    os.makedirs(a.work, exist_ok=True)
    log(f"{len(jobs)} jobs, {runs} runs of test_intervention, {a.workers} workers")
    t0 = time.time()
    rows, checks = [], []
    with get_context("spawn").Pool(a.workers) as pool:
        for i, (r_, c_) in enumerate(pool.imap_unordered(job, jobs), 1):
            rows += r_
            checks.append(c_)
            if i % 10 == 0 or i == len(jobs):
                log(f"{i}/{len(jobs)} jobs done, {time.time() - t0:.0f} s")
    seconds = time.time() - t0
    num = lambda s: s.map(lambda x: int(str(x)[3:])) if s.name == "data_set" else s  # noqa: E731
    R = pd.DataFrame(rows).sort_values(["replicates", "data_set", "w_up", "value"], key=num, kind="stable")
    CH = pd.DataFrame(checks).sort_values(["replicates", "data_set", "w_up"], key=num, kind="stable")
    R.to_csv(os.path.join(a.work, "shares_per_dataset.tsv"), sep="\t", index=False)
    CH.to_csv(os.path.join(a.work, "shares_checks.tsv"), sep="\t", index=False)
    cnt = ["made", "right", "wrong", "targets", "wrong_before", "wrong_after", "wrong_no_true_time", "wrong_other"]
    G = R.groupby(["replicates", "value", "w_up", "w_low"], as_index=False)[cnt].sum()
    G.insert(G.columns.get_loc("targets") + 1, "precision", 100 * G.right / G.made.where(G.made > 0))
    G.insert(G.columns.get_loc("precision") + 1, "correct_calls_returned", 100 * G.right / G.targets)
    G["data_sets"] = R.groupby(["replicates", "value", "w_up", "w_low"], as_index=False).data_set.nunique().data_set
    G.to_csv(os.path.join(a.work, "shares_summary.tsv"), sep="\t", index=False)

    # ---------------------------------------------------------------------------------------------------- checks
    ok = True
    files = sorted(set(CH.kudirect_file))
    vers = sorted(set(CH.kudirect_version))
    log(f"workers imported kudirect {vers} from {files}")
    good = len(files) == 1 and os.path.normcase(files[0]).startswith(os.path.normcase(SRC)) and vers == [kd.__version__]
    ok &= good
    log(f"check package: {'PASS' if good else 'FAIL'}")
    good = len(R) == 2 * len(jobs) and len(CH) == len(jobs) and (R.wrong == R.made - R.right).all() and \
        (R.wrong == R.wrong_before + R.wrong_after + R.wrong_no_true_time + R.wrong_other).all()
    ok &= bool(good)
    log(f"check rows: {len(R)} score rows of {2 * len(jobs)}, wrong = made - right = before + after + no true time + other: "
        f"{'PASS' if good else 'FAIL'}; wrong_other total {int(R.wrong_other.sum())}")
    for w, col in DEFAULT_COL:                                                       # check a
        s = CH[np.isclose(CH.w_up, w)]
        bad = s[s[f"same_{col}"] != s.features]
        good = len(s) == sum(len(v) for v in sets.values()) and not len(bad)
        ok &= good
        log(f"check a, w = {w}: {col} identical to the saved kudirect.tsv on {int(s[f'same_{col}'].sum())} of "
            f"{int(s.features.sum())} features, {len(s) - len(bad)} of {len(s)} data sets: {'PASS' if good else 'FAIL'}")
    for w in W_UP:                                                                   # for the record: the swept columns
        s = CH[np.isclose(CH.w_up, w)]
        log(f"  w = {w}: features that differ from the saved kudirect.tsv: divergence_time_call "
            f"{int((s.features - s.same_divergence_time_call).sum())}, onset_time_call "
            f"{int((s.features - s.same_onset_time_call).sum())} (of {int(s.features.sum())})")
    other = [c for c in MR.CMP if c not in ("divergence_time_call", "onset_time_call")]   # check a2
    for c in other:
        diff = int((CH.features - CH[f"same_{c}"]).sum())
        ok &= diff == 0
        log(f"check a2, {c}: {diff} features differ from the saved kudirect.tsv over all {len(CH)} runs: "
            f"{'PASS' if diff == 0 else 'FAIL'}")
    if cross:                                                                        # check a3
        s = CH[CH.cross_run.astype(bool)]
        n_exp = sum(1 for j in jobs if shares(j[2]) != (0.25, 0.75))
        d1 = int((s.features - s.cross_divergence_time_call_same_as_saved).sum())
        d2 = int((s.features - s.cross_onset_time_call_same_as_both_at_w).sum())
        d3 = int(sum((s.features - s[f"cross_same_{c}"]).sum() for c in other))
        good = len(s) == n_exp and d1 == 0 and d2 == 0 and d3 == 0
        ok &= good
        log(f"check a3, {len(s)} cross runs (divergence shares at the default, onset shares at w), "
            f"{int(s.features.sum())} features: divergence_time_call differs from the saved kudirect.tsv on {d1}; onset_time_call differs "
            f"from the run with both shares at w on {d2}; other CMP columns differ from the saved kudirect.tsv on {d3}: "
            f"{'PASS' if good else 'FAIL'}")
    else:
        log("check a3: cross runs skipped (--no-cross)")
    reference_table_path = os.path.join(a.out, "matched_recall", "kudirect_fdr_sweep.tsv")   # check b
    B = pd.read_csv(reference_table_path, sep="\t")
    for row, w in DEFAULT_W.items():
        for n in sorted(sets):
            g = G[(G.replicates == n) & (G.value == row) & np.isclose(G.w_up, w)]
            b = B[(B.replicates == n) & (B.value == row) & np.isclose(B.fdr, FDR)]
            good = len(g) == 1 and len(b) == 1
            if good:
                g, b = g.iloc[0], b.iloc[0]
                good = [int(g.made), int(g.right), int(g.targets)] == [int(b.made), int(b.right), int(b.targets)] and \
                    bool(np.isclose(g.precision, b.precision, rtol=0, atol=1e-9)) and \
                    bool(np.isclose(g.correct_calls_returned, b.recall, rtol=0, atol=1e-9))
                log(f"check b, {row}, {n} replicates, w = {w}: made/right/targets {int(g.made)}/{int(g.right)}/"
                    f"{int(g.targets)} (table {int(b.made)}/{int(b.right)}/{int(b.targets)}), precision {g.precision:.6f} "
                    f"({b.precision:.6f}), correct calls returned {g.correct_calls_returned:.6f} ({b.recall:.6f}): "
                    f"{'PASS' if good else 'FAIL'}")
            else:
                log(f"check b, {row}, {n} replicates: row missing: FAIL")
            ok &= bool(good)
    info = dict(command=sys.argv, out=a.out, work=a.work, workers=a.workers, cross_runs=cross, w_up=W_UP, fdr=FDR,
                single_kw=SINGLE_KW, kudirect=rec, data_sets={str(n): len(v) for n, v in sets.items()}, jobs=len(jobs),
                runs_of_test_intervention=runs, seconds=round(seconds, 1), reference_table=reference_table_path,
                all_checks_passed=bool(ok), finished=time.strftime("%Y-%m-%d %H:%M:%S"))
    with open(os.path.join(a.work, "shares_run_info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2, default=str)
    log(f"run time {seconds:.0f} s; tables in {a.work}")
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_rows", 200):
        print(G.to_string(index=False), flush=True)
    if not ok:
        log("A CHECK FAILED")
        sys.exit(1)
    log("all checks passed")


if __name__ == "__main__":
    main()
