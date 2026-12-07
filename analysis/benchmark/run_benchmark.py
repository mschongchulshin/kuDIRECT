# -*- coding: utf-8 -*-
"""Driver of the simulation benchmark of the paper (Fig. 2a-c, Supplementary Figs 1 and 2, Supplementary Table 2, Supplementary
Methods 1 and 3, the numbers of Results 2).

Stages (run in this order; --stage selects some of them):
  simulate        the four simulations: one intervention (sim_cascade*), second intervention (sim_sec2*), lag between two
                  layers (sim_layer_lag*), order between layers (sim_layer_order/n*); every data set of every
                  replicate setting (3, 6, 30), with the recorded seeds; SHA-256 of every file written
                  (simulated_data_sha256.tsv) and, where inputs/simulated_data_sha256.tsv holds the hashes of the data of the
                  paper, the comparison with them
  kudirect        kuDIRECT on every data set (bench/runs.py lists the calls and settings)
  comparators     the nine comparators (R workers in R/): limma, edgeR, DESeq2, maSigPro, splineTimeR, ImpulseDE2, Trendy,
                  DEtime and cpam, with the benchmark settings
  score           Fig. 2 score table (value_scores.tsv, precision_at_3_replicates.tsv, values_pending.tsv),
                  layer order scores (sim_layer_order/scores.tsv), Supplementary Table 2 (benchmark_tables/marks_with_scores.tsv)
                  and the tables behind Fig. 2b and its text (the other tables of benchmark_tables/)
  matched-recall  kuDIRECT at other FDR levels and the comparators' thresholds swept (Supplementary Fig. 2):
                  benchmark_tables/matched_recall_curves.tsv, matched_recall_compact.tsv, matched_recall_statement.tsv
  timing          analysis time (Fig. 2c): analysis_time.tsv (+ .json) and sim_cascade_timing_compute.tsv

Usage (from the repository root; the package is imported from src/ of this repository):
  python analysis/benchmark/run_benchmark.py --out OUT [--stage STAGE ...] [--n 3 6 30] [--datasets 0 1 ...]
         [--families single sec2 lag layer_order] [--lag-repeats 0 1 ...] [--lag-sets r0_d2_b ...] [--tools TOOL ...]
         [--workers 8]
         [--rscript PATH] [--rlib DIR] [--methods-from DIR] [--timing-tools TOOL ... | none] [--detime-subset N]
         [--prenone] [--force]
R: Rscript from --rscript or PATH; the R library from --rlib (put first through R_LIBS) or the R_LIBS of the environment.
--methods-from DIR: in the score and matched-recall stages, a comparator output file that is missing in OUT is read from
DIR with the same layout (for example a folder of deposited method outputs); kuDIRECT outputs and simulated data are only
read from OUT. run_info.json records every file read that way.
The README.md of this folder gives the run time of each stage, the outputs mapped to the figure panels and the text, the
seeds and the R and package versions."""
import argparse
import datetime
import glob
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import get_context

sys.dont_write_bytecode = True
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

STAGES = ["simulate", "kudirect", "comparators", "score", "matched-recall", "timing"]
FAMILIES = ["single", "sec2", "lag", "layer_order"]
NS = [3, 6, 30]
FOLDER = {"single": {3: "sim_cascade", 6: "sim_cascade_n6", 30: "sim_cascade_n30"},
          "sec2": {3: "sim_sec2", 6: "sim_sec2_n6", 30: "sim_sec2_n30"},
          "lag": {3: "sim_layer_lag", 6: "sim_layer_lag_n6", 30: "sim_layer_lag_n30"},
          "layer_order": {3: os.path.join("sim_layer_order", "n3"), 6: os.path.join("sim_layer_order", "n6"),
                          30: os.path.join("sim_layer_order", "n30")}}
TOOLS = {"single": ["limma", "edger", "deseq2", "masigpro", "masigpro_pre", "splinetimer", "impulse_full", "cpam", "trendy",
                    "detime"],
         "sec2": ["limma3", "masigpro3", "edger3", "deseq23", "limma_days", "edger_days", "deseq2_days", "limma_gapdays_lfc",
                  "edger_gapdays_lfc", "deseq2_gapdays_lfc", "cpam_lvl"],
         "lag": ["limma", "edger", "deseq2", "cpam", "detime"],
         "layer_order": ["limma", "edger", "deseq2"]}
TIMING_TOOLS = ["limma", "edger", "deseq2", "masigpro", "splinetimer", "impulse", "cpam", "trendy", "detime"]
LO_VARIANTS = ["thr2576", "thr196", "pen384", "pen2"]
# comparator output files that --methods-from may supply (never kuDIRECT outputs or simulated data)
METHOD_FILES = {f"{t}.tsv" for t in ("limma", "edger", "deseq2", "masigpro", "masigpro_pre", "splinetimer", "impulse_full",
                                     "impulse", "cpam", "trendy", "detime", "limma3", "edger3", "deseq23", "masigpro3",
                                     "masigpro_lvl", "cpam_lvl", "detime_lvl")}
METHOD_FILES |= {f"{t}_{s}.tsv" for t in ("limma", "edger", "deseq2") for s in ("days", "gapdays_lfc", "gapdays", "A", "B")}


def log(msg):
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def data_sets(a, family, n):
    """(ident, folder) of every data set of one family and replicate setting selected by the arguments"""
    root = os.path.join(a.out, FOLDER[family][n])
    if family in ("single", "sec2", "layer_order"):
        ks = a.datasets if a.datasets is not None else range(10)
        pre = {"single": "rep", "sec2": "B_rep", "layer_order": "rep"}[family]
        return [(k, os.path.join(root, f"{pre}{k}")) for k in ks]
    reps = a.lag_repeats if a.lag_repeats is not None else range(34)
    sets = [((rep, d, g), os.path.join(root, f"r{rep}_d{d}_{g}")) for rep in reps for d in (0, 1, 2, 3) for g in ("a", "b")]
    if a.lag_sets:
        sets = [s for s in sets if os.path.basename(s[1]) in a.lag_sets]
    return sets


def selected(a):
    return [(f, n) for f in a.families for n in a.n]


def file_hash(path):
    """SHA-256 of the content of a simulated data file with CRLF line ends read as LF (pandas writes os.linesep), so that
    the hash does not depend on the operating system; of the decompressed content for .gz files (the gzip header holds
    the time of writing)"""
    if path.endswith(".gz"):
        import gzip
        with gzip.open(path, "rb") as f:
            data = f.read()
    else:
        with open(path, "rb") as f:
            data = f.read()
    return hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()


# ======================================================================================================== stages
def stage_simulate(a, info):
    from bench import jobs
    todo = []
    for f, n in selected(a):
        for ident, folder in data_sets(a, f, n):
            first = "A.tsv.gz" if f == "layer_order" else "X.tsv"
            if a.force or not os.path.exists(os.path.join(folder, first)):
                todo.append((f, n, ident, folder))
    log(f"simulate: {len(todo)} data sets to write")
    with get_context("spawn").Pool(a.workers) as pool:
        for i, _ in enumerate(pool.imap_unordered(jobs.simulate_job, todo), 1):
            if i % 100 == 0:
                log(f"simulate {i}/{len(todo)}")
    rows = []
    for f, n in selected(a):
        for ident, folder in data_sets(a, f, n):
            for fn in sorted(os.listdir(folder)):
                if fn in ("X.tsv", "meta.tsv", "truth.tsv", "truth_days.tsv", "layer.tsv", "A.tsv.gz", "B.tsv.gz", "pairs.tsv",
                          "simulation.json"):
                    p = os.path.join(folder, fn)
                    rows.append((os.path.relpath(p, a.out).replace(os.sep, "/"), file_hash(p)))
    import pandas as pd
    H = pd.DataFrame(rows, columns=["file", "sha256"]).sort_values("file")
    H.to_csv(os.path.join(a.out, "simulated_data_sha256.tsv"), sep="\t", index=False)
    ref = os.path.join(HERE, "inputs", "simulated_data_sha256.tsv")
    if os.path.exists(ref):
        R = pd.read_csv(ref, sep="\t")
        M = H.merge(R, on="file", how="left", suffixes=("", "_paper"))
        bad = M[M.sha256_paper.notna() & (M.sha256 != M.sha256_paper)]
        info["simulate"] = dict(files=len(H), compared_with_paper=int(M.sha256_paper.notna().sum()),
                                differ_from_paper=bad.file.tolist())
        log(f"simulate: {int(M.sha256_paper.notna().sum())} files compared with inputs/simulated_data_sha256.tsv, "
            f"{len(bad)} differ")
    else:
        info["simulate"] = dict(files=len(H))


def stage_kudirect(a, info):
    from bench import jobs
    todo = []
    for f, n in selected(a):
        for ident, folder in data_sets(a, f, n):
            if not os.path.isdir(folder):
                raise FileNotFoundError(f"{folder}: run the simulate stage first")
            todo.append((f, folder, a.force) + ((tuple(a.layer_order_variants),) if f == "layer_order" else ()))
    # the slow calls first (second intervention, layer order, 30 replicates)
    rank = {"sec2": 0, "layer_order": 1, "single": 2, "lag": 3}
    todo.sort(key=lambda j: (rank[j[0]], "_n30" not in j[1] and "n30" not in j[1]))
    log(f"kudirect: {len(todo)} jobs, {a.workers} processes")
    errors = []
    t0 = time.time()
    with get_context("spawn").Pool(a.workers) as pool:
        for i, msg in enumerate(pool.imap_unordered(jobs.kudirect_job, todo), 1):
            with open(os.path.join(a.out, "logs", "kudirect.log"), "a", encoding="utf-8") as fh:
                fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}\t{msg}\n")
            if msg.startswith("ERROR"):
                errors.append(msg)
                log(msg)
            if i % 50 == 0:
                log(f"kudirect {i}/{len(todo)} {time.time() - t0:.0f}s")
    info["kudirect_stage"] = dict(jobs=len(todo), errors=errors)
    if errors:
        raise RuntimeError(f"{len(errors)} kuDIRECT jobs failed (logs/kudirect.log)")


def rscript_path(a):
    rs = a.rscript or shutil.which("Rscript") or shutil.which("Rscript.exe")
    if not rs or not os.path.exists(rs):
        raise FileNotFoundError("Rscript not found: give --rscript or put Rscript on PATH")
    return rs


def session_info(a, info):
    from bench import runs
    rs = rscript_path(a)
    prefix = os.path.join(a.out, "R_session_info")
    r = subprocess.run([rs, os.path.join(HERE, "R", "session_info.R"), prefix], env=runs.r_env(a.rlib),
                       capture_output=True, text=True)
    info["R"] = dict(rscript=rs, rlib=a.rlib or os.environ.get("R_LIBS", ""), session_info=prefix + ".txt",
                     packages=prefix + ".tsv", returncode=r.returncode)
    log(f"R session info: {prefix}.txt (rc {r.returncode})")


def stage_comparators(a, info):
    from bench import runs
    session_info(a, info)
    rs = rscript_path(a)
    env = runs.r_env(a.rlib)
    jobs_, post, lo_folders = [], [], []
    for f, n in selected(a):
        tools = [t for t in TOOLS[f] if a.tools is None or t in a.tools]
        for ident, folder in data_sets(a, f, n):
            if not os.path.isdir(folder):
                raise FileNotFoundError(f"{folder}: run the simulate stage first")
            if f == "single":
                j, p = runs.single_jobs(folder, n, tools, detime_subset=a.detime_subset)
            elif f == "sec2":
                j, p = runs.sec2_jobs(folder, tools), []
            elif f == "lag":
                j, p = runs.lag_jobs(folder, n, ident[0], tools, detime_subset=a.detime_subset)
            else:
                j, p = runs.layer_order_jobs(folder, tools), []
                lo_folders.append(folder)
            jobs_ += j
            post += p
    jobs_.sort(key=lambda j: -j.weight)                  # the long jobs first
    logp = os.path.join(a.out, "logs", "comparators.tsv")
    log(f"comparators: {len(jobs_)} R jobs, {a.workers} at a time; log {logp}")
    t0 = time.time()
    with ThreadPoolExecutor(a.workers) as ex:
        for i, msg in enumerate(ex.map(lambda j: runs.run_rjob(j, rs, env, logp), jobs_), 1):
            if i % 20 == 0 or not msg.startswith(("ok", "skip")):
                log(f"comparators {i}/{len(jobs_)} {time.time() - t0:.0f}s {msg}")
    joined = [fn() for fn in post]
    for folder in lo_folders:
        runs.cleanup_layer_order_work(folder)
    status = {}
    if os.path.exists(logp):
        for line in open(logp, encoding="utf-8", errors="replace"):
            f = line.rstrip("\n").split("\t")
            if len(f) >= 3:
                status[f[2]] = status.get(f[2], 0) + 1
    info["comparators"] = dict(jobs=len(jobs_), status_in_log=status, joined=sum(joined), seconds=round(time.time() - t0))


class Resolver:
    """values.RESOLVE: the output folder, or for a comparator output file missing there the same path under --methods-from"""

    def __init__(self, out, alt):
        self.out, self.alt, self.used = os.path.abspath(out), os.path.abspath(alt) if alt else None, {}

    def __call__(self, path):
        if os.path.exists(path) or not self.alt or os.path.basename(path) not in METHOD_FILES:
            return path
        rel = os.path.relpath(os.path.abspath(path), self.out)
        if rel.startswith(".."):
            return path
        alt = os.path.join(self.alt, rel)
        if os.path.exists(alt):
            key = (os.path.dirname(rel).split(os.sep)[0], os.path.basename(path))
            self.used[key] = self.used.get(key, 0) + 1
            return alt
        return path


def _setup_resolver(a):
    from bench import values as VL
    if not isinstance(VL.RESOLVE, Resolver):
        VL.RESOLVE = Resolver(a.out, a.methods_from)
    return VL.RESOLVE


def stage_score(a, info):
    from bench import tables, layer_order_score, score_values
    res = _setup_resolver(a)
    dest = os.path.join(a.out, "benchmark_tables")
    os.makedirs(dest, exist_ok=True)
    added = {}
    lo_root = os.path.join(a.out, "sim_layer_order")
    if os.path.isdir(lo_root):
        for folder in sorted(glob.glob(os.path.join(lo_root, "n*", "rep*"))):
            if os.path.isdir(folder) and os.path.exists(os.path.join(folder, "paired_feature_times.tsv")):
                added[os.path.relpath(folder, a.out)] = tables.add_comparator_times(folder)
        complete = all(len(glob.glob(os.path.join(lo_root, f"n{n}", "rep*"))) == 10
                       for n in NS if os.path.isdir(os.path.join(lo_root, f"n{n}")))
        layer_order_score.score(__import__("pathlib").Path(lo_root), allow_incomplete=not complete)
        log("layer order scores written")
    R = score_values.score_values(a.out, "difference")
    if a.prenone:
        score_values.score_values(a.out, "none")
    tables.marks_table(a.out, os.path.join(dest, "marks_with_scores.tsv"))
    tables.score_tables(a.out, dest)
    tables.detime_tables(a.out, dest)
    from bench import lag_scorings
    lag_scorings.lag_changed_scorings(a.out, dest, ns=a.n, progress=log)   # both scorings of the lag changed row
    info["score"] = dict(rows=len(R), layer_order_comparators_added=added,
                         methods_from={f"{k[0]}/{k[1]}": v for k, v in sorted(res.used.items())})
    log(f"score: {len(R)} rows; comparator files read from --methods-from: {sum(res.used.values())}")


def stage_matched_recall(a, info):
    from bench import jobs, matched_recall as MR, common as C
    res = _setup_resolver(a)
    mr = os.path.join(a.out, "matched_recall")
    dest = os.path.join(a.out, "benchmark_tables")
    os.makedirs(mr, exist_ok=True)
    os.makedirs(dest, exist_ok=True)
    fdr_sweep_jobs = [(n, d) for n in a.n for _, d in data_sets(a, "single", n)] if "single" in a.families else []
    fdr_run_jobs = []
    for n in a.n:
        if "sec2" in a.families:
            fdr_run_jobs += [(mr, "sec2", d, fdr) for _, d in data_sets(a, "sec2", n) for fdr in MR.FDRS_OTHER_VALUES]
        if "layer_order" in a.families:
            fdr_run_jobs += [(mr, "layer_order", d, fdr) for _, d in data_sets(a, "layer_order", n) for fdr in MR.FDRS_OTHER_VALUES]
    log(f"matched recall: {len(fdr_sweep_jobs)} FDR sweeps of one intervention, {len(fdr_run_jobs)} other kuDIRECT runs")
    rows, errors = [], []
    with get_context("spawn").Pool(a.workers) as pool:
        it_runs = pool.imap_unordered(jobs.fdr_run_job, sorted(fdr_run_jobs, key=lambda j: "n30" not in j[2] and "_n30" not in j[2]))
        for out_ in pool.imap_unordered(jobs.fdr_sweep_job, fdr_sweep_jobs):
            rows += out_
        for msg in it_runs:
            with open(os.path.join(a.out, "logs", "matched_recall.log"), "a", encoding="utf-8") as fh:
                fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}\t{msg}\n")
            if msg.startswith("ERROR"):
                errors.append(msg)
    if errors:
        raise RuntimeError(f"{len(errors)} kuDIRECT FDR runs failed (logs/matched_recall.log)")
    if rows:
        MR.fdr_sweep_table(rows, mr)
    pa = MR.curves_one_intervention(a.out, mr)
    log(f"curves_one_intervention: {pa[0]} curve points, {pa[1]} of {pa[2]} checks passed")
    pb = MR.curves_other_values(a.out, mr)
    log(f"curves_other_values: {pb[0]} curve points, {pb[1]} of {pb[2]} checks passed")
    pc = MR.matched_recall_tables(mr, dest)
    log(f"matched_recall_tables: {pc[0]} curve points, {pc[1]} written after thinning")
    info["matched_recall"] = dict(fdr_sweep_runs=len(fdr_sweep_jobs), fdr_runs=len(fdr_run_jobs), checks_one_intervention=f"{pa[1]} of {pa[2]}",
                                  checks_other_values=f"{pb[1]} of {pb[2]}", curve_points=pc[0], written=pc[1],
                                  methods_from={f"{k[0]}/{k[1]}": v for k, v in sorted(res.used.items())})


def stage_timing(a, info):
    from bench import timing, runs
    from bench.pkg import import_kudirect
    kd = import_kudirect()
    n_list = [n for n in a.n if os.path.isdir(os.path.join(a.out, FOLDER["single"][n]))]
    kudirect_rows, sources = timing.time_kudirect(kd, a.out, n_list)
    tools = [] if a.timing_tools == ["none"] else (a.timing_tools or TIMING_TOOLS)
    tool_rows = []
    if tools:
        session_info(a, info)
        tool_rows = timing.time_tools(a.out, n_list, tools, rscript_path(a), runs.r_env(a.rlib), rdir=os.path.join(HERE, "R"))
    allr, fd = timing.write_tables(a.out, kudirect_rows, tool_rows, sources, kd)
    info["timing"] = dict(kudirect_rows=len(kudirect_rows), tool_rows=len(tool_rows), tools=tools)


# ======================================================================================================== main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="output folder (created)")
    ap.add_argument("--stage", nargs="+", choices=STAGES + ["all"], default=["all"])
    ap.add_argument("--n", nargs="+", type=int, choices=NS, default=NS, help="replicate settings")
    ap.add_argument("--families", nargs="+", choices=FAMILIES, default=FAMILIES,
                    help="single = one intervention, sec2 = second intervention, lag = lag between layers, "
                         "layer_order = order between layers")
    ap.add_argument("--datasets", nargs="+", type=int, help="data sets 0-9 (one intervention, second intervention, layer order)")
    ap.add_argument("--lag-repeats", nargs="+", type=int, help="repeats 0-33 of the lag simulation (8 data sets each)")
    ap.add_argument("--lag-sets", nargs="+", help="lag data sets by name, e.g. r0_d2_b (within --lag-repeats)")
    ap.add_argument("--tools", nargs="+", help="comparator tools to run (names of the R workers, e.g. limma cpam_lvl)")
    ap.add_argument("--layer-order-variants", nargs="+", choices=LO_VARIANTS, default=LO_VARIANTS)
    ap.add_argument("--workers", type=int, default=8, help="parallel processes (default 8)")
    ap.add_argument("--rscript", help="path of Rscript (default: Rscript on PATH)")
    ap.add_argument("--rlib", help="R library folder, put first through R_LIBS (default: R_LIBS of the environment)")
    ap.add_argument("--methods-from", help="folder with comparator outputs read where OUT has none (score, matched-recall)")
    ap.add_argument("--timing-tools", nargs="+", help="R tools of the timing stage (default all nine; 'none' = kuDIRECT only)")
    ap.add_argument("--detime-subset", type=int, default=0,
                    help="quick check: DEtime on this many features per data set, written as detime_subset.tsv (not read "
                         "by the score stage); 0 = all features (default)")
    ap.add_argument("--prenone", action="store_true", help="also write the PRE_TRUTH = none sensitivity score tables")
    ap.add_argument("--force", action="store_true", help="rewrite simulated data and kuDIRECT outputs that exist")
    a = ap.parse_args()
    a.out = os.path.abspath(a.out)
    stages = STAGES if "all" in a.stage else [s for s in STAGES if s in a.stage]
    os.makedirs(os.path.join(a.out, "logs"), exist_ok=True)
    warnings.filterwarnings("ignore")
    from bench.pkg import import_kudirect, package_record
    kd = import_kudirect()
    import numpy, pandas, scipy
    info_path = os.path.join(a.out, "run_info.json")
    info = dict(started=datetime.datetime.now().isoformat(timespec="seconds"), command=sys.argv, stages=stages,
                arguments={k: v for k, v in vars(a).items()}, kudirect=package_record(kd),
                python=platform.python_version(), numpy=numpy.__version__, pandas=pandas.__version__,
                scipy=scipy.__version__, platform=platform.platform(), stage_seconds={})
    log(f"kudirect {kd.__version__} from {os.path.dirname(kd.__file__)}; stages {stages}")
    fns = {"simulate": stage_simulate, "kudirect": stage_kudirect, "comparators": stage_comparators, "score": stage_score,
           "matched-recall": stage_matched_recall, "timing": stage_timing}
    try:
        for s in stages:
            t0 = time.time()
            log(f"stage {s}")
            fns[s](a, info)
            info["stage_seconds"][s] = round(time.time() - t0, 1)
            log(f"stage {s} done in {time.time() - t0:.0f}s")
    finally:
        info["finished"] = datetime.datetime.now().isoformat(timespec="seconds")
        append_record(info_path, info)


def append_record(info_path, info):
    """add the record of this run to run_info.json: read the file just before writing (runs of the driver on the same
    output folder at the same time keep each other's records), write a temporary file and replace"""
    runs_ = []
    if os.path.exists(info_path):
        try:
            with open(info_path, encoding="utf-8") as f:
                runs_ = json.load(f)
        except (OSError, ValueError):
            os.replace(info_path, info_path + f".unreadable.{os.getpid()}")
    runs_.append(info)
    tmp = f"{info_path}.{os.getpid()}.part"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(runs_, f, indent=2, default=str)
    os.replace(tmp, info_path)


if __name__ == "__main__":
    main()
