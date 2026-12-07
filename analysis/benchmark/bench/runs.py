"""Fit kuDIRECT and the comparison methods for the simulation benchmark."""
import json
import os
import shutil
import subprocess
import time
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RDIR = os.path.join(HERE, "R")

# ---------------------------------------------------------------------------------------------------------- settings
SINGLE_KW = dict(n_boot=200, seed=0, time_col="time", warn_first_time_point=False, confirm="stagewise",
                 persistence_margin="sd:2&peak:0.5", persistence_tail="mean", timing="change_point",
                 min_reps=2)                                              # the simulation of one intervention
SINGLE_COLS = ["divergence_screen_q", "divergence_call", "pre_existing_call", "first_difference_time", "first_response_time",
               "divergence_change_point", "divergence_change_point_lo", "divergence_change_point_hi",
               "onset_change_point", "onset_change_point_lo", "onset_change_point_hi", "onset_divergence_order_p",
               "onset_divergence_order_q", "same_sampling_interval_q", "onset_divergence_order_call",
               "difference_persistence_call", "response_persistence_call", "divergence_time_p", "divergence_time_q",
               "divergence_time_call", "divergence_time_margin", "onset_time_p", "onset_time_q", "onset_time_call",
               "onset_time_margin", "difference_transient_p", "difference_persistent_p", "response_back_to_baseline_p",
               "response_sustained_p", "control_response_back_to_baseline_p", "control_response_sustained_p",
               "control_response_persistence_call"]
SEC2_KW = dict(group_col="dose", second_col="geno", control="Low", intervention="High", second_control="WT",
               second_intervention="KO", time_col="time", warn_first_time_point=False, n_boot=50)   # second intervention
SEC2_COLS = ["difference_changed_call", "peak_time_call", "peak_time_reason", "peak_later_p", "peak_earlier_p",
             "peak_time_p", "peak_time_q", "second_control_peak_time", "second_intervention_peak_time", "peak_shift",
             "peak_time_margin", "size_changed_p", "size_changed_q", "size_changed_call",
             "size_aligned_p", "size_aligned_q"]
LAG_KW = dict(time_col="time", warn_first_time_point=False, timing="change_point", n_boot=50, seed=1)  # each lag data set
# the columns of kudirect.tsv of a lag data set
LAG_COLS = ["divergence_call", "divergence_screen_q", "first_difference_time", "divergence_change_point",
            "max_abs_difference", "residual_sd", "onset_divergence_order_call", "onset_divergence_order_p",
            "onset_divergence_order_q", "same_sampling_interval_q", "divergence_change_point_lo",
            "divergence_change_point_hi", "divergence_time_p", "divergence_time_q", "divergence_time_call",
            "divergence_time_margin", "half_peak_time"]
LO_SETTINGS = dict(fdr=0.05, n_boot=2000, seed=0)                                      # order between layers
LO_VARIANTS = {"thr2576": dict(draw_rule="threshold", draw_threshold=2.576),
               "thr196": dict(draw_rule="threshold", draw_threshold=1.96),
               "pen384": dict(draw_rule="penalty", change_point_penalty=3.84),
               "pen2": dict(draw_rule="penalty", change_point_penalty=2.0)}
ANSWERS = ("B later", "B earlier", "same sampling interval")


def _read_xm(d):
    X = pd.read_csv(os.path.join(d, "X.tsv"), sep="\t", index_col=0)
    meta = pd.read_csv(os.path.join(d, "meta.tsv"), sep="\t").set_index("sample")
    return X, meta


def _atomic(df, path, **kw):
    df.to_csv(path + ".part", sep="\t", **kw)
    os.replace(path + ".part", path)


# ---------------------------------------------------------------------------------------------------------- kuDIRECT
def kudirect_single(kd, d, force=False):
    f = os.path.join(d, "kudirect.tsv")
    if os.path.exists(f) and not force:
        return f"skip {f}"
    X, meta = _read_xm(d)
    t0 = time.time()
    r = kd.test_intervention(X[meta.index], meta, "arm", "control", "case", **SINGLE_KW)
    with open(os.path.join(d, "kudirect.time"), "w") as fh:
        fh.write(f"{time.time() - t0:.1f}\n")
    D = r[[c for c in SINGLE_COLS if c in r.columns]].copy()
    dd = r.attrs["confirmed_time_points"]
    for j, t in enumerate(r.attrs["time_points"]):
        D[f"decl_{int(t)}"] = dd[:, j]
    _atomic(D, f)
    return f"done {f} {time.time() - t0:.0f}s"


def kudirect_sec2(kd, d, force=False):
    fd = os.path.join(d, "kudirect_days.tsv")
    if os.path.exists(fd) and not force:
        return f"skip {fd}"
    X, meta = _read_xm(d)
    t0 = time.time()
    r = kd.test_second_intervention(X[meta.index], meta, **SEC2_KW)
    D = pd.DataFrame(r.attrs["confirmed_time_points"], index=r.index,
                     columns=[f"decl_{int(t)}" for t in r.attrs["time_points"]])
    for c in SEC2_COLS:
        if c in r.columns:
            D[c] = r[c]
    _atomic(D, fd)
    return f"done {fd} {time.time() - t0:.0f}s"


def kudirect_lag(kd, p, force=False):
    f = os.path.join(p, "kudirect.tsv")
    context = os.path.join(p, "kudirect.pkl")
    if os.path.exists(f) and os.path.exists(context) and not force:
        return f"skip {f}"
    X, meta = _read_xm(p)
    t0 = time.time()
    r = kd.test_intervention(X[meta.index], meta, "arm", "control", "case", **LAG_KW)
    r.to_pickle(context)
    _atomic(r[[c for c in LAG_COLS if c in r.columns]], f)
    return f"done {f} {time.time() - t0:.0f}s"


def _derive(delta, both):
    """the answer of a pair from the difference of two times (both features diverging)"""
    answer = np.full(len(delta), "", dtype=object)
    answer[both & (delta >= 1)] = ANSWERS[0]
    answer[both & (delta <= -1)] = ANSWERS[1]
    answer[both & (delta == 0)] = ANSWERS[2]
    return answer


def _read_layers(folder):
    A = pd.read_csv(os.path.join(folder, "A.tsv.gz"), sep="\t", index_col=0)
    B = pd.read_csv(os.path.join(folder, "B.tsv.gz"), sep="\t", index_col=0)
    meta = pd.read_csv(os.path.join(folder, "meta.tsv"), sep="\t").set_index("sample")
    pairs = pd.read_csv(os.path.join(folder, "pairs.tsv"), sep="\t", index_col=0)
    if not A.columns.equals(B.columns) or not A.columns.equals(meta.index):
        raise ValueError(f"Paired samples must have identical ordering in both layers and metadata: {folder}")
    return A, B, meta, pairs


def paired_feature_times(kd, folder, force=False):
    """test_intervention on each layer (time column `day`, the default), the divergence change point and the first
    significant time point of each paired feature, and the answers built from their difference (columns of kuDIRECT;
    the comparator columns are added by the score stage, tables.add_comparator_times)"""
    path = os.path.join(folder, "paired_feature_times.tsv")
    if os.path.exists(path) and not force:
        return f"skip {path}"
    A, B, meta, pairs = _read_layers(folder)
    t0 = time.time()
    result = pairs.copy()
    for label, matrix, ids in (("a", A, pairs.a), ("b", B, pairs.b)):
        single = kd.test_intervention(matrix, meta, "group", "ref", "alt", **LO_SETTINGS)
        for column in ("divergence_call", "divergence_change_point", "first_difference_time"):
            result[f"{column}_{label}"] = single.loc[ids, column].to_numpy()
    both = (result.divergence_call_a == "divergence").to_numpy() & (result.divergence_call_b == "divergence").to_numpy()
    result["divergence_change_point_difference"] = result.divergence_change_point_b - result.divergence_change_point_a
    result["first_significant_difference"] = result.first_difference_time_b - result.first_difference_time_a
    result["divergence_change_point_answer"] = _derive(result.divergence_change_point_difference.to_numpy(), both)
    result["first_significant_answer"] = _derive(result.first_significant_difference.to_numpy(), both)
    result.index.name = "pair"
    _atomic(result, path)
    with open(os.path.join(folder, "paired_feature_times.done.json"), "w", encoding="utf-8") as fh:
        fh.write(json.dumps(dict(settings=LO_SETTINGS), indent=2))
    return f"done {path} {time.time() - t0:.0f}s"


def run_layer_order(kd, folder, variant, force=False):
    """test_order_between_layers with the settings of the variant"""
    out = os.path.join(folder, f"layer_order_{variant}.tsv")
    if os.path.exists(out) and not force:
        return f"skip {out}"
    A, B, meta, pairs = _read_layers(folder)
    started = time.perf_counter()
    result = kd.test_order_between_layers(A, B, meta, pairs, group_col="group", control="ref", intervention="alt",
                                          **LO_SETTINGS, **LO_VARIANTS[variant])
    if not pairs.index.equals(result.index):
        raise ValueError(f"test_order_between_layers returned unexpected pair IDs: {folder}")
    unknown = set(result.layer_order_call.dropna()) - set(ANSWERS) - {"not tested", "not significant"}
    if unknown:
        raise ValueError(f"Unexpected layer order calls: {unknown}")
    result["layer_order_answer"] = result.layer_order_call.where(result.layer_order_call.isin(ANSWERS), "")
    result.index.name = "pair"
    _atomic(result, out)
    with open(os.path.join(folder, f"layer_order_{variant}.done.json"), "w", encoding="utf-8") as fh:
        fh.write(json.dumps(dict(settings={**LO_SETTINGS, **LO_VARIANTS[variant]},
                                 seconds=time.perf_counter() - started, pairs=len(result)), indent=2))
    return f"done {out} {time.perf_counter() - started:.0f}s"


# ---------------------------------------------------------------------------------------------------------- R jobs
class RJob:
    """one call of an R worker; `target` is the file the job writes (skipped when it or <target>.fail exists)"""

    def __init__(self, label, script, args, target, cwd_prepare=None, finish=None, weight=1.0):
        self.label, self.script, self.args, self.target = label, script, list(args), target
        self.cwd_prepare, self.finish, self.weight = cwd_prepare, finish, weight

    def __repr__(self):
        return f"RJob({self.label})"


def r_env(rlib):
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    if rlib:
        env["R_LIBS"] = rlib + (os.pathsep + env["R_LIBS"] if env.get("R_LIBS") else "")
    return env


def run_rjob(job, rscript, env, log_path, timeout=8 * 3600):
    fail = job.target[:-4] + ".fail" if job.target.endswith(".tsv") else job.target + ".fail"
    if os.path.exists(job.target) or os.path.exists(fail):
        return f"skip {job.label}"
    if job.cwd_prepare:
        job.cwd_prepare()
    t0 = time.time()
    status = "ok"
    try:
        r = subprocess.run([rscript, os.path.join(RDIR, job.script), *job.args], env=env, timeout=timeout,
                           capture_output=True, text=True)
        err = (r.stderr or "")[-400:].replace("\r", " ").replace("\n", " ").replace("\t", " ")
    except subprocess.TimeoutExpired:
        status, err = "timeout", ""
    if job.finish and status == "ok":
        job.finish()
    if not os.path.exists(job.target):
        status = "fail" if status == "ok" else status
    sec = time.time() - t0
    with open(log_path, "a", encoding="utf-8") as fh:
        fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}\t{job.label}\t{status}\t{sec:.1f}\t{err if status != 'ok' else ''}\n")
    return f"{status} {job.label} {sec:.0f}s"


def _subset_job(d, part_dir, rows, label, target_part):
    """a work folder with the rows `rows` of X.tsv (and meta.tsv) of data set d, for DEtime on part of the features
    (prepared here, before any job starts)"""
    os.makedirs(part_dir, exist_ok=True)
    if not os.path.exists(os.path.join(part_dir, "X.tsv")):
        X = pd.read_csv(os.path.join(d, "X.tsv"), sep="\t", index_col=0)
        X.iloc[rows].to_csv(os.path.join(part_dir, "X.tsv"), sep="\t")
        shutil.copy(os.path.join(d, "meta.tsv"), part_dir)
    return RJob(label, "sim_cascade_worker.R", [part_dir, "detime"], target_part, weight=3.0)


def join_parts(d, parts, target):
    """the DEtime tables of the parts of one data set, joined in feature order"""
    paths = [os.path.join(p, "detime.tsv") for p in parts]
    if all(os.path.exists(p) for p in paths) and not os.path.exists(target):
        pd.concat([pd.read_csv(p, sep="\t") for p in paths]).to_csv(target, sep="\t", index=False)
    return os.path.exists(target)


def single_jobs(d, n, tools, detime_subset=0, detime_parts=4):
    """the comparator jobs of one data set of the simulation of one intervention"""
    jobs, post = [], []
    W = {"cpam": 4.0, "impulse_full": 3.0, "trendy": 2.0, "detime": 5.0 if n == 3 else 8.0}
    for t in tools:
        if t == "impulse_full":
            jobs.append(RJob(f"{d}|impulse_full", "values_runs_worker.R", ["dir", d, "impulse_full"],
                             os.path.join(d, "impulse_full.tsv"), weight=W[t]))
        elif t == "detime" and detime_subset:
            # Optional subset: DEtime on every k-th feature (DEtime fits each feature on its own and
            # draws no random number, so these rows equal the rows of the full run); written as detime_subset.tsv
            G = len(pd.read_csv(os.path.join(d, "X.tsv"), sep="\t", usecols=[0]))
            rows = np.arange(0, G, max(1, G // detime_subset))[:detime_subset]
            parts = np.array_split(rows, detime_parts)
            pdirs = [os.path.join(d, f"detime_subset_part{j}") for j in range(len(parts))]
            for j, (pr, pdir) in enumerate(zip(parts, pdirs)):
                jobs.append(_subset_job(d, pdir, pr, f"{d}|detime_subset{j}", os.path.join(pdir, "detime.tsv")))
            post.append(lambda d=d, pdirs=pdirs: join_parts(d, pdirs, os.path.join(d, "detime_subset.tsv")))
        elif t == "detime" and n == 30:
            # four chunks of 500 features, each its own R process (set.seed(1) each), joined
            G = len(pd.read_csv(os.path.join(d, "X.tsv"), sep="\t", usecols=[0]))
            pdirs = [os.path.join(d, f"detime_chunk{c}") for c in range(4)]
            for c, pdir in enumerate(pdirs):
                jobs.append(_subset_job(d, pdir, np.arange(c * 500, min((c + 1) * 500, G)), f"{d}|detime_chunk{c}",
                                        os.path.join(pdir, "detime.tsv")))
            post.append(lambda d=d, pdirs=pdirs: join_parts(d, pdirs, os.path.join(d, "detime.tsv")))
        else:
            jobs.append(RJob(f"{d}|{t}", "sim_cascade_worker.R", [d, t, "raw"], os.path.join(d, t + ".tsv"),
                             weight=W.get(t, 1.0)))
    return jobs, post


def sec2_jobs(d, tools):
    jobs = []
    for t in tools:
        if t in ("limma3", "masigpro3", "edger3", "deseq23"):
            jobs.append(RJob(f"{d}|{t}", "sim_tools_worker.R", [d, "B", t], os.path.join(d, t + ".tsv")))
        elif t.endswith("_days"):
            tool = t[:-5]
            jobs.append(RJob(f"{d}|{t}", "sim_interaction_days.R", [d, tool], os.path.join(d, f"{tool}_days.tsv")))
        elif t.endswith("_gapdays_lfc"):
            tool = t[:-12]
            jobs.append(RJob(f"{d}|{t}", "sim_interaction_gapdays_lfc.R", [d, tool],
                             os.path.join(d, f"{tool}_gapdays_lfc.tsv")))
        elif t == "cpam_lvl":
            jobs.append(RJob(f"{d}|cpam_lvl", "values_runs_worker.R", ["dir", d, "cpam_lvl"],
                             os.path.join(d, "cpam_lvl.tsv"), weight=6.0))
        else:
            raise ValueError(f"unknown second-intervention tool {t}")
    return jobs


def lag_jobs(p, n, rep, tools, detime_subset=0, detime_parts=2, detime_repeats_n30=3):
    jobs, post = [], []
    for t in tools:
        if t == "detime":
            if n == 30 and rep >= detime_repeats_n30:
                continue                     # at 30 replicates: DEtime on repeats 0 to 2 only
            if detime_subset:
                G = len(pd.read_csv(os.path.join(p, "X.tsv"), sep="\t", usecols=[0]))
                rows = np.arange(0, G, max(1, G // detime_subset))[:detime_subset]
                pdirs = [os.path.join(p, f"detime_subset_part{j}") for j in range(detime_parts)]
                for j, (pr, pdir) in enumerate(zip(np.array_split(rows, detime_parts), pdirs)):
                    jobs.append(_subset_job(p, pdir, pr, f"{p}|detime_subset{j}", os.path.join(pdir, "detime.tsv")))
                post.append(lambda p=p, pdirs=pdirs: join_parts(p, pdirs, os.path.join(p, "detime_subset.tsv")))
                continue
            jobs.append(RJob(f"{p}|detime", "sim_cascade_worker.R", [p, "detime"], os.path.join(p, "detime.tsv"),
                             weight=4.0 if n == 30 else 2.0))
        else:
            jobs.append(RJob(f"{p}|{t}", "sim_cascade_worker.R", [p, t], os.path.join(p, t + ".tsv"),
                             weight=2.0 if t == "cpam" else 1.0))
    return jobs, post


def layer_order_jobs(folder, tools):
    """sim_cascade_worker.R on each layer in a work folder with X.tsv and
    meta.tsv (sample, arm = control for group ref and case for group alt, time = day); the output is moved to
    <folder>/<tool>_<A|B>.tsv and the work folder removed"""
    jobs = []
    for label in ("A", "B"):
        wd = os.path.join(folder, f"_work_{os.path.basename(os.path.dirname(folder))}_{os.path.basename(folder)}_{label}")
        todo = [t for t in tools if not os.path.exists(os.path.join(folder, f"{t}_{label}.tsv"))]
        if todo:                                       # the work folder, prepared before any job starts
            os.makedirs(wd, exist_ok=True)
            if not os.path.exists(os.path.join(wd, "X.tsv")):
                mat = pd.read_csv(os.path.join(folder, f"{label}.tsv.gz"), sep="\t", index_col=0)
                mat.to_csv(os.path.join(wd, "X.tsv"), sep="\t")
            if not os.path.exists(os.path.join(wd, "meta.tsv")):
                meta = pd.read_csv(os.path.join(folder, "meta.tsv"), sep="\t")
                arm = meta["group"].map({"ref": "control", "alt": "case"})
                if arm.isna().any():
                    raise ValueError(f"Unexpected group values in {folder}")
                pd.DataFrame({"sample": meta["sample"], "arm": arm, "time": meta["day"]}).to_csv(
                    os.path.join(wd, "meta.tsv"), sep="\t", index=False)
        for t in tools:
            target = os.path.join(folder, f"{t}_{label}.tsv")

            def fin(wd=wd, t=t, target=target):
                if os.path.exists(os.path.join(wd, f"{t}.tsv")):
                    shutil.move(os.path.join(wd, f"{t}.tsv"), target)
            jobs.append(RJob(f"{folder}|{t}_{label}", "sim_cascade_worker.R", [wd, t], target, finish=fin))
    return jobs


def cleanup_layer_order_work(folder):
    for label in ("A", "B"):
        wd = os.path.join(folder, f"_work_{os.path.basename(os.path.dirname(folder))}_{os.path.basename(folder)}_{label}")
        if os.path.isdir(wd) and not [f for f in os.listdir(wd) if f.endswith(".tsv") and f not in ("X.tsv", "meta.tsv")]:
            shutil.rmtree(wd)


def warn_off():
    warnings.filterwarnings("ignore")
