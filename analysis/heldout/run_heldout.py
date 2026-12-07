# -*- coding: utf-8 -*-
"""Held-out replicates, mock comparisons and the held-out test of effect modification (Fig. 3a-c, Supplementary Fig. 3,
Results 3 and Supplementary Method 2), computed from the GEO series matrices.

The driver uses the per-sample designs and half assignments in inputs/:

  prepare      held-out data (write_contrast(), within_cell(), the participant split): per analysed contrast
               the 1,000 features of largest variance over all its samples, meta.tsv and the 20 splits (regenerated
               from the seeds and checked against inputs/designs); mock comparisons (seed
               1000 + d); the three designs of the held-out test of effect modification
  kudirect     kuDIRECT on every analysed half (seed d, 200 bootstrap draws, package defaults; on the five contrasts
               split by participant with
               the participant of each sample as subject_col, from inputs/designs)
               and on every mock comparison of the 8 distinct control groups; the effect modification test on GSE71766
               and GSE26600 and its held-out reading (lib/effect_modification_run.py)
  limma        limma on every held-out half (methods_worker.R, tool limma; the truth reading of score_time_points.py and base_rates.py reads it)
               and limma on the analysed halves of the effect modification designs (lib/effect_modification_limma.R)
  methods      the comparison methods (methods_worker_divergence.R, methods_worker.R, methods_worker_segments.R, values_runs_worker.R,
               effect_modification_methods.R); --methods selects the tools, --contrasts and --draws a part of the jobs
  import       comparison-method outputs that this run did not compute, copied from --method-outputs (a folder with
               the layout of --out); recorded in run_info.json
  score        base_rates.py (base rates), score_values.py (values, pooled tables, mock draws of all 8 control groups and the summary
               of the 5 scored ones; the three vaccine placebo groups are not scored, lib/scope.py), mock_intervals.py (mock intervals),
               persistence_welch_last.py (Welch-last reading), precision_per_dataset.py (Supplementary Fig. 3, per data set), mock_per_feature.py (mock per feature),
               base_rate_comparison.py (base-rate comparison); effect_modification_score.py and effect_modification_score_methods.py (Fig. 3b)
  text         the tables behind the numbers of Results 3 and Supplementary Method 2 that the score tables do not hold
               (lib/text_*.py; <out>/text)
  additional   the additional analyses of Supplementary Method 2 on the outputs above (<out>/additional): kuDIRECT
               again on the analysed halves with the persistence test on the last usable time point alone
               (persistence_tail="last") and with 2,000 bootstrap draws, and on the mock comparisons with 2,000 draws;
               participant-level mock comparisons of the three vaccine placebo groups (570 kuDIRECT runs); the mock
               comparisons per control group; the interval of every Supplementary Fig. 3 cell over the 20 divisions; what the
               held-out analysis tests (divergence-time calls at or before t1, base rates, order); the persistence
               calls by closing pattern and tail rule; the tables in the layout of the Source Data
  timing       the timing values kuDIRECT returned on the real data of the paper
               (<out>/additional/timing_values.tsv): kuDIRECT on all replicates of the 12 contrasts, on the 1,000 features and on
               every complete feature of the series matrix, with 200 and 2,000 bootstrap draws (lib/full_set_runs.py), then the
               table (lib/timing_values_table.py) of the analysed halves, the full sets and the mock comparisons; the rows of the
               published-claims contrasts and of the influenza experiment are added when --claims-b200, --claims-b2000,
               --influenza-b and --influenza-run name the outputs of those drivers (timing_values/README.md)
  sessioninfo  R version and the versions of the R packages used, written to <out>/R_sessionInfo.txt

Usage:
  python run_heldout.py --geo-dir DIR --out DIR [--rscript PATH] [--rlib DIR] [--workers N] [--steps LIST]
                        [--methods all|fast|slow|none|tool,...] [--contrasts CID,...] [--draws 0,1,...]
                        [--method-outputs DIR] [--mock-groups scored|all] [--download]
                        [--claims-b200 DIR --claims-b2000 DIR] [--influenza-b DIR --influenza-run DIR]

--geo-dir   GEO series matrices, found as DIR/<GSE>_series_matrix.txt.gz, DIR/<GSE>/<GSE>_series_matrix.txt.gz or
            DIR/_field/<GSE>/<GSE>_series_matrix.txt.gz (inputs/geo_files.tsv lists the files and their SHA-256)
--download  fetch the missing series matrices from GEO into --geo-dir first (not needed when they are there)
--out       output folder: <out>/heldout, <out>/mock, <out>/effect_modification, <out>/markdown, <out>/text,
            <out>/additional (README.md maps the files to the panels)
--rscript   Rscript executable (default: Rscript on PATH); --rlib  R library folder put first (sets R_LIBS)
README.md lists the seeds. Package: kudirect of this repository (installed with
`pip install -e .`, or src/ of the repository when it is not installed); R 4.6.1 with the packages of
inputs/R_sessionInfo.txt."""
import sys
sys.dont_write_bytecode = True

import argparse
import gzip
import hashlib
import json
import os
import platform
import shutil
import subprocess
import threading
import time
import urllib.request
import warnings
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
LIB = HERE / "lib"
INPUTS = HERE / "inputs"
N_DRAWS, N_FEAT, K_MOCK = 20, 1000, 3

# kuDIRECT columns written per analysed half, then decl_1 .. decl_K (the confirmed time points)
KD_COLS = ["divergence_call", "divergence_screen_q", "pre_existing_call", "first_response_time", "first_difference_time",
           "onset_first_p", "divergence_first_p", "onset_change_point", "divergence_change_point",
           "divergence_change_point_lo", "divergence_change_point_hi", "onset_change_point_lo", "onset_change_point_hi",
           "difference_persistence_call", "response_persistence_call", "onset_divergence_order_p",
           "onset_divergence_order_q", "same_sampling_interval_q", "same_sampling_interval_p",
           "onset_divergence_order_call", "divergence_time_p", "divergence_time_q", "divergence_time_call",
           "divergence_time_margin", "onset_time_p", "onset_time_q", "onset_time_call", "onset_time_margin",
           "difference_transient_p", "difference_persistent_p", "response_back_to_baseline_p", "response_sustained_p",
           "control_response_back_to_baseline_p", "control_response_sustained_p", "control_response_persistence_call"]
KD_REQUIRED = ["divergence_call", "pre_existing_call", "onset_divergence_order_call", "difference_persistence_call",
               "response_persistence_call", "divergence_change_point", "onset_change_point", "divergence_time_call",
               "onset_time_call", "decl_1"]

# comparison methods: (tool, R script, half) on the analysed halves of <out>/heldout and on the mock comparisons
FAST = ["limmaF", "limmadays", "edger", "edgerdays", "deseq2", "deseq2days", "masigpro", "masigpro_pre", "splinetimer"]
HELDOUT_TOOLS = {**{t: "methods_worker_divergence.R" for t in FAST}, "detime": "methods_worker.R", "cpam": "methods_worker.R",
                 "impulse2": "methods_worker_segments.R", "trendy2": "methods_worker_segments.R", "cpam_co": "values_runs_worker.R"}
MOCK_TOOLS = {**{t: "methods_worker_divergence.R" for t in FAST}, "detime": "methods_worker.R", "cpam": "methods_worker.R",
              "impulse": "methods_worker.R"}
EFFECT_MODIFICATION_TOOLS = ["edger", "deseq2", "cpam"]                                # effect_modification_methods.R, GSE71766 only
SLOW = ["detime", "cpam", "cpam_co", "impulse2", "trendy2", "impulse"]
TIMEOUT = {"detime": 4 * 3600, "cpam": 2 * 3600, "impulse": 2 * 3600, "impulse2": 2 * 3600, "trendy2": 2 * 3600,
           "cpam_co": 8 * 3600, "limma": 1800}                            # tool time limits; 3,600 s for the others
SCORE_STEPS = ["base_rates.py", "score_values.py", "mock_intervals.py", "persistence_welch_last.py",
               "precision_per_dataset.py", "mock_per_feature.py", "base_rate_comparison.py"]
EFFECT_MODIFICATION_SCORE = ["effect_modification_score.py", "effect_modification_score_methods.py"]
TEXT_STEPS = ["text_readings.py", "text_sign_check.py", "text_design_facts.py", "text_gse42641_cohorts.py"]
# the additional analyses of Supplementary Method 2: (script, arguments; "{workers}" is replaced by --workers)
ADDITIONAL_STEPS = [("additional_kudirect_runs.py", ["heldout_last,heldout_B2000,mock_B2000", "{workers}"]),
             ("participant_level_mock.py", ["{workers}"]), ("mock_by_control_group.py", []),
             ("precision_division_intervals.py", []), ("what_is_tested.py", ["{workers}"]),
             ("persistence_tail.py", ["{workers}"]), ("smaller_items.py", []), ("additional_tables.py", [])]
STEPS = ["sessioninfo", "prepare", "kudirect", "limma", "methods", "import", "score", "text", "additional", "timing"]
_LOG_LOCK = threading.Lock()
R_PACKAGES = ["limma", "edgeR", "DESeq2", "maSigPro", "splineTimeR", "Biobase", "ImpulseDE2", "DEtime", "cpam", "dplyr",
              "Trendy"]


def import_kudirect():
    """kudirect of this repository: the installed package, or src/ of the repository when it is not installed"""
    try:
        import kudirect as kd
    except ImportError:
        sys.path.insert(0, str(REPO / "src"))
        import kudirect as kd
    return kd


def log(msg, fh=None):
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    if fh is not None:
        fh.write(line + "\n")
        fh.flush()


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# ----------------------------------------------------------------------------------------------------------- GEO files
def series_path(geo_dir, gse):
    root = Path(geo_dir)
    for p in (root / f"{gse}_series_matrix.txt.gz", root / gse / f"{gse}_series_matrix.txt.gz",
              root / "_field" / gse / f"{gse}_series_matrix.txt.gz"):
        if p.exists():
            return p
    raise FileNotFoundError(f"series matrix of {gse} not found under {root} (use --download or see README.md)")


def download(geo_dir, gses):
    """fetch <GSE>_series_matrix.txt.gz from the GEO FTP site into <geo-dir>/<GSE>/ (only missing files) and check the
    SHA-256 of inputs/geo_files.tsv"""
    ref = pd.read_csv(INPUTS / "geo_files.tsv", sep="\t").set_index("gse")
    for gse in gses:
        try:
            series_path(geo_dir, gse)
            continue
        except FileNotFoundError:
            pass
        url = f"https://ftp.ncbi.nlm.nih.gov/geo/series/{gse[:-3]}nnn/{gse}/matrix/{gse}_series_matrix.txt.gz"
        dst = Path(geo_dir) / gse / f"{gse}_series_matrix.txt.gz"
        dst.parent.mkdir(parents=True, exist_ok=True)
        log(f"download {url}")
        with urllib.request.urlopen(url, timeout=600) as r, open(str(dst) + ".part", "wb") as f:
            shutil.copyfileobj(r, f)
        os.replace(str(dst) + ".part", dst)
        if gse in ref.index and sha256(dst) != ref.loc[gse, "sha256"]:
            log(f"WARNING: {gse}: SHA-256 differs from the copy the paper used (GEO may have updated the file)")


def read_series_matrix(path, columns=None):
    """numeric table (ID x GSM) of a GEO series matrix:
    tab split, quotes stripped from the IDs and the header, values through pandas.to_numeric(errors='coerce') column by
    column. `columns`: keep only these GSM columns (each column is converted on its own, so the values are the same)."""
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("!series_matrix_table_begin"):
                break
        cols = [c.strip('"') for c in f.readline().rstrip("\r\n").split("\t")]
        keep = list(range(1, len(cols))) if columns is None else [cols.index(c) for c in columns]
        ids, data = [], []
        for line in f:
            line = line.rstrip("\r\n")
            if line.startswith("!series_matrix_table_end"):
                break
            if not line:
                continue
            r = line.split("\t")
            ids.append(r[0].strip('"'))
            data.append([r[j] for j in keep])
    X = pd.DataFrame(data, index=ids, columns=[cols[j] for j in keep])
    return X.apply(pd.to_numeric, errors="coerce")


# ----------------------------------------------------------------------------------------------- held-out preparation
def prep(X, cols):
    """log2(x + 1) when the 99th percentile of the contrast's values exceeds 50, features with more
    than 30% missing values removed"""
    V = X[cols]
    q = np.nanpercentile(V.to_numpy(float), 99)
    if q > 50:
        V = np.log2(V.clip(lower=0) + 1)
    return V[V.isna().mean(axis=1) <= 0.30]


def within_cell(S, label, d):
    """in repetition d, default_rng(d) shuffles each time x group cell (cells in the sort
    order of time and the group label); its first 3 samples are the analysed half"""
    rng = np.random.default_rng(d)
    test, truth = [], []
    for _, idx in S.groupby(["time", label]).groups.items():
        idx = list(idx); rng.shuffle(idx); test += idx[:3]; truth += idx[3:]
    return test, truth


def participant_splits(S, control, vac):
    """default_rng(d) draws 3 participants per group (control first) whose samples form
    the analysed half"""
    parts = {a: sorted(S[S.treatment == a].participant.unique()) for a in (control, vac)}
    splits = {}
    for d in range(N_DRAWS):
        rng = np.random.default_rng(d)
        test_p = {a: set(rng.choice(p, 3, replace=False)) for a, p in parts.items()}
        is_test = S.apply(lambda r: r.participant in test_p[r.treatment], axis=1)
        splits[d] = (list(S.index[is_test]), list(S.index[~is_test]))
    return splits


def write_contrast(root, cid, V, S, group_label, control, treated, splits, info):
    """the files of one contrast: X.tsv.gz (the features of largest variance), meta.tsv, splits.tsv, info.tsv"""
    d = os.path.join(root, cid)
    os.makedirs(d, exist_ok=True)
    W = V[list(S.index)]
    W = W[W.notna().all(axis=1)]
    W = W.loc[W.var(axis=1).sort_values(ascending=False).index[:N_FEAT]]
    W.to_csv(os.path.join(d, "X.tsv.gz"), sep="\t", compression="gzip")
    pd.DataFrame({"sample": S.index, "group": np.where(group_label.loc[S.index].astype(str) == str(control), "control", "case"),
                  "time": S["time"].astype(float).values}).to_csv(os.path.join(d, "meta.tsv"), sep="\t", index=False)
    rows = [(dd, s, h) for dd, (te, tr) in splits.items() for h, ids in (("test", te), ("truth", tr)) for s in ids]
    pd.DataFrame(rows, columns=["draw", "sample", "half"]).to_csv(os.path.join(d, "splits.tsv"), sep="\t", index=False)
    pd.Series(dict(info, control=control, treated=treated, n_samples=len(S), n_universe=len(W))).to_csv(
        os.path.join(d, "info.tsv"), sep="\t", header=False)
    return len(W)


def prepare_heldout(out, geo_dir, fh):
    C = pd.read_csv(INPUTS / "contrasts.tsv", sep="\t", dtype={"control": str, "intervention": str})
    cache = {}
    for _, c in C.iterrows():
        des = pd.read_csv(INPUTS / "designs" / f"{c.cid}.tsv", sep="\t", dtype={"gsm": str, "group": str, "replicate": str})
        g = c.gse
        if g not in cache:
            cols = sorted(set().union(*[set(pd.read_csv(INPUTS / "designs" / f"{x}.tsv", sep="\t", usecols=["gsm"]).gsm)
                                        for x in C[C.gse == g].cid]))
            t0 = time.time()
            cache = {g: read_series_matrix(series_path(geo_dir, g), columns=cols)}    # one series at a time
            log(f"read {g}: {cache[g].shape[0]} features x {cache[g].shape[1]} samples ({time.time() - t0:.0f} s)", fh)
        X = cache[g]
        S = pd.DataFrame({"time": des.time.astype(float).values, "treatment": des.group.values,
                          "participant": des.replicate.values}, index=des.gsm.values)
        label = pd.Series(des.group.values, index=des.gsm.values).astype(str)
        V = prep(X, list(S.index))
        if c.split == "participant":
            splits = participant_splits(S, c.control, c.intervention)
        else:
            splits = {d: within_cell(S, label, d) for d in range(N_DRAWS)}
        # the regenerated halves must be the deposited ones
        for d, (te, tr) in splits.items():
            dep = set(des.gsm[des[f"analysed_d{d}"] == 1])
            if set(te) != dep or set(tr) != set(des.gsm) - dep:
                raise SystemExit(f"{c.cid} repetition {d}: the regenerated analysed half differs from inputs/designs")
        info = dict(dataset=g, source=c.source, log_ratio=bool(c.log_ratio))
        n = write_contrast(os.path.join(out, "heldout"), c.cid, V, S, label, c.control, c.intervention, splits, info)
        log(f"{c.cid}: {len(S)} samples, universe {n}; 20 splits equal the deposited halves", fh)
    cache.clear()


def prepare_mock(out, fh):
    """for every analysed contrast and repetition d, at every time point six control replicates
    drawn with default_rng(1000 + d) (permutation of the sorted control samples, first six) and split 3 against 3"""
    SRC, DST = os.path.join(out, "heldout"), os.path.join(out, "mock")
    dep = pd.read_csv(INPUTS / "mock_assignment.tsv", sep="\t")
    for cid in sorted(os.listdir(SRC)):
        c = os.path.join(SRC, cid, "meta.tsv")
        if not os.path.exists(c):
            continue
        meta = pd.read_csv(c, sep="\t")
        X = pd.read_csv(os.path.join(SRC, cid, "X.tsv.gz"), sep="\t", index_col=0)
        ctl = meta[meta.group == "control"]
        times = sorted(set(ctl.time) & set(meta[meta.group == "case"].time))
        cols, mrows, srows = [], [], []
        for d in range(N_DRAWS):
            rng = np.random.default_rng(1000 + d)
            for t in times:
                pick = rng.permutation(sorted(ctl[ctl.time == t]["sample"]))[:2 * K_MOCK]
                for j, s in enumerate(pick):
                    nm = f"{s}__d{d}"
                    cols.append((nm, s))
                    mrows.append(dict(sample=nm, group="control" if j < K_MOCK else "case", time=t))
                    srows.append(dict(draw=d, sample=nm, half="test"))
        os.makedirs(os.path.join(DST, cid), exist_ok=True)
        Xm = pd.DataFrame({nm: X[s].values for nm, s in cols}, index=X.index)
        Xm.index.name = X.index.name
        Xm.to_csv(os.path.join(DST, cid, "X.tsv.gz"), sep="\t", compression="gzip")
        M = pd.DataFrame(mrows)
        M.to_csv(os.path.join(DST, cid, "meta.tsv"), sep="\t", index=False)
        pd.DataFrame(srows).to_csv(os.path.join(DST, cid, "splits.tsv"), sep="\t", index=False)
        info = os.path.join(SRC, cid, "info.tsv")
        open(os.path.join(DST, cid, "info.tsv"), "w").write(open(info).read() + "mock\tcontrol against control\n")
        # the deposited assignment of the control groups
        g = dep[dep.group == cid]
        if len(g):
            M["base"] = M["sample"].str.rsplit("__d", n=1).str[0]
            M["draw"] = M["sample"].str.rsplit("__d", n=1).str[1].astype(int)
            for r in g.itertuples():
                x = M[(M.draw == r.draw) & (M.time == r.time)]
                if ",".join(x[x.group == "control"].base) != r.mock_control or ",".join(x[x.group == "case"].base) != r.mock_case:
                    raise SystemExit(f"mock {cid} repetition {r.draw} time {r.time}: differs from inputs/mock_assignment.tsv")
        log(f"mock {cid}: {len(times)} time points {Xm.shape}" + ("; equals inputs/mock_assignment.tsv" if len(g) else ""), fh)


def effect_modification_within_cell(S, d):
    """in repetition d, default_rng(d) shuffles each time x intervention x second-intervention cell; its first 3 samples
    are the analysed half"""
    rng = np.random.default_rng(d)
    test, truth = [], []
    for _, idx in S.groupby(["time", "trt", "geno"]).groups.items():
        idx = list(idx); rng.shuffle(idx); test += idx[:3]; truth += idx[3:]
    return test, truth


def prepare_effect_modification(out, geo_dir, fh):
    """the files of the effect modification designs, from the deposited designs (inputs/effect_modification/<cid>.tsv)"""
    root = os.path.join(out, "effect_modification")
    E = pd.read_csv(INPUTS / "effect_modification" / "contrasts.tsv", sep="\t")
    cache = {}
    for _, c in E.iterrows():
        D = pd.read_csv(INPUTS / "effect_modification" / f"{c.cid}.tsv", sep="\t", dtype={"gsm": str})
        if c.gse not in cache:
            cache = {c.gse: read_series_matrix(series_path(geo_dir, c.gse))}
        X = cache[c.gse]
        M = pd.DataFrame({"trt": D.trt.values, "geno": D.geno.values, "time": D.time.astype(float).values},
                         index=pd.Index(D.gsm.values))
        M = M[M.index.isin(X.columns)].sort_values(["time", "geno", "trt"])
        V = X[list(M.index)]
        if np.nanmedian(V.to_numpy()) > 100:          # values on a linear scale are log2 transformed
            V = np.log2(V.clip(lower=1))
        V = V.dropna(how="all")
        V = V[V.notna().all(axis=1)]
        V = V.loc[V.var(axis=1).sort_values(ascending=False).index[:N_FEAT]]
        d = os.path.join(root, c.cid)
        os.makedirs(d, exist_ok=True)
        V.to_csv(os.path.join(d, "X.tsv.gz"), sep="\t", compression="gzip")
        M.rename_axis("sample").reset_index().to_csv(os.path.join(d, "meta.tsv"), sep="\t", index=False)
        rows = []
        for dd in range(N_DRAWS):
            te, tr = effect_modification_within_cell(M, dd)
            dep = set(D.gsm[D[f"analysed_d{dd}"] == 1])
            if set(te) != dep:
                raise SystemExit(f"{c.cid} repetition {dd}: the regenerated analysed half differs from inputs/effect_modification")
            rows += [(dd, s, "analysed") for s in te] + [(dd, s, "heldout") for s in tr]
        pd.DataFrame(rows, columns=["draw", "sample", "half"]).to_csv(os.path.join(d, "splits.tsv"), sep="\t", index=False)
        ct = M.groupby(["time", "geno", "trt"]).size().unstack([1, 2])
        ct.to_csv(os.path.join(d, "cells.tsv"), sep="\t")
        pd.Series(dict(gse=c.gse, intervention=c.intervention, second=c.second_intervention, n_samples=len(M), n_universe=len(V),
                       median=float(np.nanmedian(V.to_numpy())))).to_csv(os.path.join(d, "info.tsv"), sep="\t", header=False)
        log(f"effect_modification {c.cid}: {len(M)} samples, universe {len(V)}; 20 splits equal the deposited halves", fh)


# ------------------------------------------------------------------------------------------------------------- kuDIRECT
def participant_ids(cid):
    """the participant of each sample (GSM) of a contrast split by participant (inputs/designs/<cid>.tsv, column
    replicate, read as the participant by prepare_heldout); None for a contrast split within cell"""
    C = pd.read_csv(INPUTS / "contrasts.tsv", sep="\t").set_index("cid")
    if C.loc[cid, "split"] != "participant":
        return None
    des = pd.read_csv(INPUTS / "designs" / f"{cid}.tsv", sep="\t", dtype={"gsm": str, "replicate": str})
    return dict(zip(des.gsm, des.replicate))


def kd_job(arg):
    """kuDIRECT with the package defaults on the analysed half of
    repetition d (seed d, 200 bootstrap draws); columns KD_COLS and decl_1 .. decl_K. With `subject` (the analysed
    halves of the contrasts split by participant) the participant of each sample is passed as subject_col."""
    root, cid, d, subject = arg
    warnings.filterwarnings("ignore")
    kd = import_kudirect()
    out = os.path.join(root, cid, f"kudirect_d{d}_test.tsv")
    if os.path.exists(out):
        try:
            if set(KD_REQUIRED) <= set(pd.read_csv(out, sep="\t", nrows=0).columns):
                return out, 0.0
        except Exception:                                   # noqa: BLE001  (truncated file: redo)
            pass
    t0 = time.time()
    X = pd.read_csv(os.path.join(root, cid, "X.tsv.gz"), sep="\t", index_col=0)
    meta = pd.read_csv(os.path.join(root, cid, "meta.tsv"), sep="\t").set_index("sample")
    sp = pd.read_csv(os.path.join(root, cid, "splits.tsv"), sep="\t")
    ids = list(sp[(sp.draw == d) & (sp.half == "test")]["sample"])
    m = pd.DataFrame({"group": meta.loc[ids, "group"].values, "time": meta.loc[ids, "time"].astype(float).values}, index=ids)
    kw = {}
    if subject:
        part = participant_ids(cid)
        m["subject"] = [part[s] for s in ids]
        kw = dict(subject_col="subject")
    r = kd.test_intervention(X[ids], m, "group", "control", "case", time_col="time", warn_first_time_point=False,
                             confirm="stagewise", timing="change_point", min_reps=2, n_boot=200, seed=d, **kw)
    D = r[[c for c in KD_COLS if c in r.columns]].copy()
    for j, _ in enumerate(r.attrs["time_points"]):
        D[f"decl_{j + 1}"] = r.attrs["confirmed_time_points"][:, j]
    D.to_csv(out + ".part", sep="\t")
    os.replace(out + ".part", out)
    return out, round(time.time() - t0, 1)


def mock_groups(out, which):
    """the mock folders kuDIRECT and the methods run on: the 8 distinct control groups (the first analysed contrast in
    name order of each, as score_values.py reads them; it scores 5 of them, lib/scope.py) or every analysed contrast"""
    C = pd.read_csv(INPUTS / "contrasts.tsv", sep="\t")
    cids = sorted(C.mock_group.unique()) if which == "scored" else sorted(C.cid)
    return [c for c in cids if os.path.isdir(os.path.join(out, "mock", c))]


def run_kudirect(out, workers, mock_which, fh):
    heldout, mock = os.path.join(out, "heldout"), os.path.join(out, "mock")
    C = pd.read_csv(INPUTS / "contrasts.tsv", sep="\t")
    by_participant = set(C.cid[C.split == "participant"])        # analysed halves fitted with subject_col
    jobs = [(heldout, c, d, c in by_participant) for c in sorted(C.cid) for d in range(N_DRAWS)]
    jobs += [(mock, c, d, False) for c in mock_groups(out, mock_which) for d in range(N_DRAWS)]
    t0 = time.time()
    with ProcessPoolExecutor(workers) as ex:
        for i, (o, s) in enumerate(ex.map(kd_job, jobs, chunksize=2), 1):
            if i % 50 == 0 or i == len(jobs):
                log(f"kuDIRECT {i}/{len(jobs)} ({time.time() - t0:.0f} s)", fh)
    env = script_env(out)
    run_py("effect_modification_run.py", [str(workers)], env, out, fh)          # effect modification test and its held-out reading


# ------------------------------------------------------------------------------------------------------------------- R
def find_rscript(arg):
    p = arg or shutil.which("Rscript") or shutil.which("Rscript.exe")
    if not p or not os.path.exists(p):
        raise SystemExit("Rscript not found: give --rscript or put Rscript on PATH")
    return p


def r_env(rlib, extra):
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", **extra)
    if rlib:
        env["R_LIBS"] = rlib + (os.pathsep + env["R_LIBS"] if env.get("R_LIBS") else "")
    return env


def r_job(j):
    """one R job: skipped when its output or a .fail file exists; a timeout writes a .fail file"""
    rscript, script, args, env, out, timeout, logf = j
    if os.path.exists(out) or os.path.exists(out[:-4] + ".fail"):
        return out, "exists", 0.0
    t0 = time.time()
    try:
        subprocess.run([rscript, str(LIB / script), *args], env=env, timeout=timeout, capture_output=True)
        status = "ok" if os.path.exists(out) else "fail"
    except subprocess.TimeoutExpired:
        with open(out[:-4] + ".fail", "w") as f:
            f.write(f"timeout after {timeout} s\n")
        status = "timeout"
    sec = round(time.time() - t0, 1)
    with _LOG_LOCK, open(logf, "a", encoding="utf-8") as f:       # one writer at a time (threads of run_r_jobs)
        f.write("\t".join([script, *args, status, f"{sec}", time.strftime("%Y-%m-%d %H:%M:%S")]) + "\n")
    return out, status, sec


def run_r_jobs(jobs, workers, label, fh):
    if not jobs:
        return
    t0, n_ok, n_fail = time.time(), 0, 0
    with ThreadPoolExecutor(workers) as ex:
        for i, (o, st, s) in enumerate(ex.map(r_job, jobs), 1):
            n_ok += st in ("ok", "exists")
            n_fail += st in ("fail", "timeout")
            if st in ("fail", "timeout"):
                log(f"  {st}: {o}", fh)
            if i % 100 == 0 or i == len(jobs):
                log(f"{label} {i}/{len(jobs)} ({time.time() - t0:.0f} s, {n_fail} failed)", fh)


def tool_list(spec, pool):
    if spec == "none":
        return []
    if spec == "all":
        return list(pool)
    if spec == "fast":
        return [t for t in pool if t in FAST or t in ("edger", "deseq2")]
    if spec == "slow":
        return [t for t in pool if t in SLOW]
    want = spec.split(",")
    return [t for t in pool if t in want]


def select(values, spec, cast=str):
    return list(values) if not spec else [v for v in values if v in [cast(x) for x in spec.split(",")]]


def run_limma(out, rscript, rlib, workers, fh):
    C = pd.read_csv(INPUTS / "contrasts.tsv", sep="\t")
    logf = os.path.join(out, "logs", "r_jobs.tsv")
    env = r_env(rlib, {"HELDOUT_ROOT": os.path.join(out, "heldout").replace("\\", "/")})
    jobs = [(rscript, "methods_worker.R", [c, str(d), "truth", "limma"], env,
             os.path.join(out, "heldout", c, f"limma_d{d}_truth.tsv"), TIMEOUT["limma"], logf)
            for c in sorted(C.cid) for d in range(N_DRAWS)]
    run_r_jobs(jobs, workers, "limma (held-out halves)", fh)
    E = pd.read_csv(INPUTS / "effect_modification" / "contrasts.tsv", sep="\t")
    env = r_env(rlib, {"EFFECT_MODIFICATION_ROOT": os.path.join(out, "effect_modification").replace("\\", "/")})
    jobs = [(rscript, "effect_modification_limma.R", [c, str(d)], env, os.path.join(out, "effect_modification", c, f"limma_d{d}.tsv"), 3600, logf)
            for c in sorted(E.cid) for d in range(N_DRAWS)]
    run_r_jobs(jobs, workers, "limma (effect modification, analysed halves)", fh)


def run_methods(out, rscript, rlib, workers, spec, contrasts, draws, mock_which, fh):
    """the comparison methods on the analysed halves, the mock comparisons and the analysed halves of GSE71766, in one
    queue (the slow tools first)"""
    C = pd.read_csv(INPUTS / "contrasts.tsv", sep="\t")
    logf = os.path.join(out, "logs", "r_jobs.tsv")
    cids = select(sorted(C.cid), contrasts)
    dd = select(range(N_DRAWS), draws, int)
    env = r_env(rlib, {"HELDOUT_ROOT": os.path.join(out, "heldout").replace("\\", "/")})
    jobs = []
    for t in tool_list(spec, HELDOUT_TOOLS):
        w = HELDOUT_TOOLS[t]
        for d in dd:
            for c in cids:
                args = ["heldout", c, str(d), "test", t] if w == "values_runs_worker.R" else [c, str(d), "test", t]
                jobs.append((rscript, w, args, env, os.path.join(out, "heldout", c, f"{t}_d{d}_test.tsv"),
                             TIMEOUT.get(t, 3600), logf))
    env = r_env(rlib, {"HELDOUT_ROOT": os.path.join(out, "mock").replace("\\", "/")})
    mc = [c for c in mock_groups(out, mock_which) if not contrasts or c in cids]
    jobs += [(rscript, MOCK_TOOLS[t], [c, str(d), "test", t], env, os.path.join(out, "mock", c, f"{t}_d{d}_test.tsv"),
              TIMEOUT.get(t, 3600), logf) for t in tool_list(spec, MOCK_TOOLS) for d in dd for c in mc]
    E = pd.read_csv(INPUTS / "effect_modification" / "contrasts.tsv", sep="\t")
    env = r_env(rlib, {"EFFECT_MODIFICATION_ROOT": os.path.join(out, "effect_modification").replace("\\", "/")})
    ecids = [c for c in sorted(E.cid) if c.startswith("GSE71766") and (not contrasts or c in contrasts.split(","))]
    jobs += [(rscript, "effect_modification_methods.R", [c, str(d), t], env, os.path.join(out, "effect_modification", c, f"{t}_d{d}.tsv"),
              TIMEOUT.get(t, 3600), logf) for t in tool_list(spec, EFFECT_MODIFICATION_TOOLS) for d in dd for c in ecids]
    jobs.sort(key=lambda j: j[2][-1] not in SLOW)               # stable: the slow tools first
    run_r_jobs(jobs, workers, "methods", fh)


def method_files(out, mock_which):
    """every comparison-method output the scorers read (values.raw_heldout, raw_mock; effect_modification_score.py, effect_modification_score_methods.py), relative to --out"""
    C = pd.read_csv(INPUTS / "contrasts.tsv", sep="\t")
    f = [f"heldout/{c}/{t}_d{d}_test.tsv" for c in sorted(C.cid) for t in HELDOUT_TOOLS for d in range(N_DRAWS)]
    f += [f"mock/{c}/{t}_d{d}_test.tsv" for c in mock_groups(out, mock_which) for t in MOCK_TOOLS
          for d in range(N_DRAWS)]
    E = pd.read_csv(INPUTS / "effect_modification" / "contrasts.tsv", sep="\t")
    f += [f"effect_modification/{c}/{t}_d{d}.tsv" for c in sorted(E.cid) if c.startswith("GSE71766") for t in EFFECT_MODIFICATION_TOOLS
          for d in range(N_DRAWS)]
    return f


def import_methods(out, src, mock_which, fh):
    """copy the comparison-method outputs that this run did not compute from `src` (a folder with the layout of
    --out); each copied file is listed in <out>/logs/imported_method_outputs.tsv with its SHA-256"""
    rows = []
    for rel in method_files(out, mock_which):
        dst = os.path.join(out, rel)
        if os.path.exists(dst):
            continue
        s = os.path.join(src, rel)
        if os.path.exists(s):
            shutil.copyfile(s, dst)
            rows.append(dict(file=rel, sha256=sha256(dst)))
    pd.DataFrame(rows, columns=["file", "sha256"]).to_csv(os.path.join(out, "logs", "imported_method_outputs.tsv"),
                                                         sep="\t", index=False)
    missing = [r for r in method_files(out, mock_which) if not os.path.exists(os.path.join(out, r))]
    log(f"imported {len(rows)} method outputs from {src}; still missing {len(missing)}", fh)
    return rows, missing


# --------------------------------------------------------------------------------------------------------------- score
def script_env(out):
    return dict(os.environ, HELDOUT_OUT=str(out), HELDOUT_LIB=str(LIB), HELDOUT_INPUTS=str(INPUTS),
                PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=os.pathsep.join([str(LIB), os.environ.get("PYTHONPATH", "")]))


def run_py(script, args, env, out, fh):
    t0 = time.time()
    lp = os.path.join(out, "logs", script.replace(".py", ".log"))
    with open(lp, "w", encoding="utf-8") as f:
        r = subprocess.run([sys.executable, "-B", str(LIB / script), *args], env=env, cwd=str(LIB), stdout=f,
                           stderr=subprocess.STDOUT)
    log(f"{script} rc={r.returncode} ({time.time() - t0:.0f} s, log {os.path.relpath(lp, out)})", fh)
    if r.returncode:
        raise SystemExit(f"{script} failed; see {lp}")


def run_score(out, fh):
    env = script_env(out)
    os.makedirs(os.path.join(out, "markdown"), exist_ok=True)
    for s in SCORE_STEPS:
        run_py(s, [], env, out, fh)
    # effect_modification_score_methods.py appends its rows to the tables of effect_modification_score.py and keeps a copy
    # of them; start from the tables of this run
    for f in ("results_kudirect_limma.tsv", "results_by_split_kudirect_limma.tsv"):
        p = os.path.join(out, "effect_modification", f)
        if os.path.exists(p):
            os.remove(p)
    for s in EFFECT_MODIFICATION_SCORE:
        run_py(s, [], env, out, fh)


def run_text(out, geo_dir, fh):
    """the tables behind the numbers of Results 3 and Supplementary Method 2 that the score tables do not hold
    (<out>/text)"""
    env = dict(script_env(out), HELDOUT_GEO=os.path.abspath(geo_dir))
    os.makedirs(os.path.join(out, "text"), exist_ok=True)
    for s in TEXT_STEPS:
        run_py(s, [], env, out, fh)


def run_additional(out, geo_dir, workers, fh):
    """the additional analyses of Supplementary Method 2 (<out>/additional/tables, <out>/additional/runs, and the tables in the layout of
    the Source Data in <out>/additional); needs the outputs of the steps prepare, kudirect, limma, score"""
    env = dict(script_env(out), HELDOUT_GEO=os.path.abspath(geo_dir))
    for s, args in ADDITIONAL_STEPS:
        run_py(s, [x.format(workers=workers) for x in args], env, out, fh)


def run_timing(out, geo_dir, workers, a, fh):
    """the table of timing values (<out>/additional/timing_values.tsv); needs the steps prepare, kudirect and additional. The full sets hold up to
    48,000 features and 308 samples, so at most three processes run at a time."""
    env = dict(script_env(out), HELDOUT_GEO=os.path.abspath(geo_dir))
    run_py("full_set_runs.py", [str(min(int(workers), 3))], env, out, fh)
    args = []
    for opt, val in (("--claims200", a.claims_b200), ("--claims2000", a.claims_b2000), ("--flu-b", a.influenza_b),
                     ("--flu-run", a.influenza_run)):
        if val:
            args += [opt, os.path.abspath(val)]
    run_py("timing_values_table.py", args, env, out, fh)


# --------------------------------------------------------------------------------------------------------- sessioninfo
def session_info(out, rscript, rlib, fh):
    code = ("cat(R.version.string, '\\n\\n'); pk <- c(" + ", ".join(f"'{p}'" for p in R_PACKAGES) + "); "
            "lp <- .libPaths(); for (p in pk) { d <- find.package(p, quiet = TRUE); "
            "w <- if (length(d)) match(normalizePath(dirname(d), '/'), normalizePath(lp, '/')) else NA; "
            "cat(sprintf('%-12s %-10s library %s\\n', p, if (length(d)) as.character(packageVersion(p)) else 'missing', "
            "if (is.na(w)) '?' else w)) }; cat('\\nlibrary 1 = --rlib when given; the others are the R defaults "
            "(user library, R library)\\n\\n'); suppressMessages(for (p in pk) library(p, character.only = TRUE)); "
            "print(sessionInfo())")
    r = subprocess.run([rscript, "-e", code], env=r_env(rlib, {}), capture_output=True, text=True)
    txt = r.stdout
    for pth in [rlib, os.path.dirname(os.path.dirname(os.path.dirname(rscript)))]:
        if pth:
            for v in {pth, pth.replace("\\", "/")}:
                txt = txt.replace(v, "<R library>" if pth == rlib else "<R home>")
    p = os.path.join(out, "R_sessionInfo.txt")
    open(p, "w", encoding="utf-8", newline="\n").write(txt)
    log(f"R session info written ({'ok' if r.returncode == 0 else 'rc ' + str(r.returncode)}): {p}", fh)


# ---------------------------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--geo-dir", required=True, help="folder with the GEO series matrices")
    ap.add_argument("--out", required=True, help="output folder")
    ap.add_argument("--rscript", default=None, help="Rscript executable (default: Rscript on PATH)")
    ap.add_argument("--rlib", default=None, help="R library folder put first (R_LIBS)")
    ap.add_argument("--workers", type=int, default=4, help="parallel processes (default 4)")
    ap.add_argument("--steps", default="all", help="comma list of " + ", ".join(STEPS) + " (default all)")
    ap.add_argument("--methods", default="all", help="comparison methods to run: all, fast, slow, none or tool,...")
    ap.add_argument("--contrasts", default="", help="run the methods step for these contrasts only (comma list)")
    ap.add_argument("--draws", default="", help="run the methods step for these repetitions only (comma list)")
    ap.add_argument("--method-outputs", default=None, help="folder (layout of --out) to copy method outputs not run here")
    ap.add_argument("--mock-groups", default="scored", choices=["scored", "all"],
                    help="mock comparisons run: the 8 distinct control groups (default; 5 of them are scored) or every "
                         "analysed contrast")
    ap.add_argument("--download", action="store_true", help="fetch missing series matrices from GEO into --geo-dir")
    ap.add_argument("--claims-b200", default=None, help="step timing: runs folder of the claims driver, 200 bootstrap draws")
    ap.add_argument("--claims-b2000", default=None, help="step timing: runs folder of the claims driver, 2,000 bootstrap draws")
    ap.add_argument("--influenza-b", default=None, help="step timing: output of timing_values/influenza_runs.py (both numbers of draws)")
    ap.add_argument("--influenza-run", default=None, help="step timing: folder atlas/ of an output folder of the influenza driver (layer order, lag, lag change)")
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    os.makedirs(os.path.join(out, "logs"), exist_ok=True)
    steps = STEPS if a.steps == "all" else a.steps.split(",")
    bad = [s for s in steps if s not in STEPS]
    if bad:
        raise SystemExit(f"unknown steps {bad}")
    fh = open(os.path.join(out, "logs", "run_heldout.log"), "a", encoding="utf-8")
    kd = import_kudirect()
    log(f"run_heldout.py steps {','.join(steps)}; kudirect {kd.__version__} from {os.path.dirname(kd.__file__)}; "
        f"Python {platform.python_version()}, numpy {np.__version__}, pandas {pd.__version__}", fh)
    gses = sorted(set(pd.read_csv(INPUTS / "contrasts.tsv", sep="\t").gse) |
                  set(pd.read_csv(INPUTS / "effect_modification" / "contrasts.tsv", sep="\t").gse))
    if a.download:
        download(a.geo_dir, gses)
    info_path = os.path.join(out, "run_info.json")
    info = json.load(open(info_path, encoding="utf-8")) if os.path.exists(info_path) else {"runs": []}
    run = dict(started=time.strftime("%Y-%m-%d %H:%M:%S"), steps=steps,
               args={k: v for k, v in vars(a).items() if k not in ("geo_dir", "out", "rscript", "rlib", "method_outputs", "claims_b200",
                                                                 "claims_b2000", "influenza_b", "influenza_run")},
               method_outputs_given=bool(a.method_outputs),
               kudirect=kd.__version__, python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
               package_files={f: sha256(os.path.join(os.path.dirname(kd.__file__), f))
                              for f in sorted(os.listdir(os.path.dirname(kd.__file__))) if f.endswith(".py")},
               inputs={str(p.relative_to(HERE)).replace("\\", "/"): sha256(p) for p in sorted(INPUTS.rglob("*")) if p.is_file()},
               lib={p.name: sha256(p) for p in sorted(LIB.iterdir()) if p.is_file()}, seconds={})
    rscript = find_rscript(a.rscript) if any(s in steps for s in ("sessioninfo", "limma", "methods")) else None
    if "prepare" in steps:
        run["geo_files"] = {g: dict(file=series_path(a.geo_dir, g).name, bytes=series_path(a.geo_dir, g).stat().st_size,
                                    sha256=sha256(series_path(a.geo_dir, g))) for g in gses}
    for s in steps:
        t0 = time.time()
        log(f"== step {s}", fh)
        if s == "sessioninfo":
            session_info(out, rscript, a.rlib, fh)
        elif s == "prepare":
            prepare_heldout(out, a.geo_dir, fh)
            prepare_mock(out, fh)
            prepare_effect_modification(out, a.geo_dir, fh)
        elif s == "kudirect":
            run_kudirect(out, a.workers, a.mock_groups, fh)
        elif s == "limma":
            run_limma(out, rscript, a.rlib, a.workers, fh)
        elif s == "methods":
            run_methods(out, rscript, a.rlib, a.workers, a.methods, a.contrasts, a.draws, a.mock_groups, fh)
        elif s == "import":
            if a.method_outputs:
                rows, missing = import_methods(out, a.method_outputs, a.mock_groups, fh)
                run["imported_method_outputs"] = len(rows)
                run["missing_method_outputs"] = len(missing)
        elif s == "score":
            run_score(out, fh)
        elif s == "text":
            run_text(out, a.geo_dir, fh)
        elif s == "additional":
            run_additional(out, a.geo_dir, a.workers, fh)
        elif s == "timing":
            run_timing(out, a.geo_dir, a.workers, a, fh)
        run["seconds"][s] = round(time.time() - t0, 1)
    run["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    info["runs"].append(run)
    json.dump(info, open(info_path, "w", encoding="utf-8"), indent=1)
    log(f"done ({sum(run['seconds'].values()):.0f} s)", fh)


if __name__ == "__main__":
    main()
