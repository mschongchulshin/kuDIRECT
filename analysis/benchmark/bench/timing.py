"""Analysis time of every method (Fig. 2c).

Jobs: data sets rep0, rep1 and rep2 of the simulation of one intervention at 3, 6 and 30 replicates (2,000 features, two
groups, seven days). kuDIRECT: test_intervention with the settings of the simulation (n_boot 200, seed 0), timed in
process after a warm-up call on 50 features with n_boot 10, the data read beforehand. R tools: sim_cascade_worker.R with
CASCADE_TIME=1, which loads the packages and reads the data first and writes the time of the analysis call alone to
<tool>.ctime; the tools of one data set run at once, each single-threaded. DEtime at 6 and 30 replicates runs after these,
its six data sets at once, each single-threaded.
Writes sim_cascade_timing_compute.tsv (every row) and analysis_time.tsv (the R tool rows, then the kuDIRECT rows)
with analysis_time.json (package, protocol, sources), the table behind Fig. 2c."""
import hashlib
import json
import os
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

TOOLS = ["limma", "edger", "deseq2", "masigpro", "splinetimer", "impulse", "cpam", "trendy", "detime"]
FOLDER = {3: "sim_cascade", 6: "sim_cascade_n6", 30: "sim_cascade_n30"}
PROTOCOL = "same nine 2000-feature jobs; startup/read excluded; n_boot=200, warmup=50 features/n_boot=10; one thread"


def time_kudirect(kd, out, n_list, reps=(0, 1, 2)):
    """kuDIRECT alone on the nine data sets"""
    rows, sources = [], []
    for n in n_list:
        for rep in reps:
            src = os.path.join(out, FOLDER[n], f"rep{rep}")
            X = pd.read_csv(os.path.join(src, "X.tsv"), sep="\t", index_col=0)
            m = pd.read_csv(os.path.join(src, "meta.tsv"), sep="\t").set_index("sample")
            sources += [os.path.join(src, "X.tsv"), os.path.join(src, "meta.tsv")]
            kw = dict(n_boot=200, seed=0, time_col="time", warn_first_time_point=False, confirm="stagewise",
                      timing="change_point", min_reps=2)
            kd.test_intervention(X.iloc[:50][m.index], m, "arm", "control", "case", **{**kw, "n_boot": 10})
            t0 = time.perf_counter()
            kd.test_intervention(X[m.index], m, "arm", "control", "case", **kw)
            rows.append(dict(replicates=n, rep=rep, method="kuDIRECT", seconds=round(time.perf_counter() - t0, 3),
                             ok=True))
            print("kuDIRECT timed", rows[-1], flush=True)
    return rows, sources


def time_tools(out, n_list, tools, rscript, env, reps=(0, 1, 2), rdir=None):
    """the R tools of one data set at once (each in its own single-threaded process); DEtime at more than three
    replicates afterwards, its data sets at once"""
    W = os.path.join(rdir, "sim_cascade_worker.R")
    env = dict(env, CASCADE_TIME="1")

    def one(job):
        tool, n, rep, work = job
        for ext in (".tsv", ".ctime"):
            if os.path.exists(os.path.join(work, tool + ext)):
                os.remove(os.path.join(work, tool + ext))
        subprocess.run([rscript, W, work, tool], env=env, capture_output=True)
        ct = os.path.join(work, tool + ".ctime")
        ok = os.path.exists(os.path.join(work, tool + ".tsv")) and os.path.exists(ct)
        sec = float(open(ct).read()) if os.path.exists(ct) else float("nan")
        return dict(replicates=n, rep=rep, method=tool, seconds=round(sec, 3), ok=ok)

    def run(jobs):
        with ThreadPoolExecutor(max(1, len(jobs))) as ex:
            for r_ in ex.map(one, jobs):
                rows.append(r_)
                print("tool timed", r_, flush=True)

    rows, late = [], []
    for n in n_list:
        for rep in reps:
            src = os.path.join(out, FOLDER[n], f"rep{rep}")
            work = os.path.join(out, "sim_cascade_timing_compute", f"n{n}_rep{rep}")
            os.makedirs(work, exist_ok=True)
            for f in ("X.tsv", "meta.tsv"):
                shutil.copy(os.path.join(src, f), work)
            late += [(t, n, rep, work) for t in tools if t == "detime" and n > 3]
            run([(t, n, rep, work) for t in tools if not (t == "detime" and n > 3)])
    run(late)
    return rows


def _fp(path, root):
    p = Path(path).resolve()
    st = p.stat()
    return dict(path=p.relative_to(Path(root).resolve()).as_posix(), mtime=st.st_mtime, mtime_ns=st.st_mtime_ns,
                sha1=hashlib.sha1(p.read_bytes()).hexdigest())


def write_tables(out, kudirect_rows, tool_rows, sources, kd):
    """sim_cascade_timing_compute.tsv (rows sorted by replicates, data set and method, kuDIRECT first) and
    analysis_time.tsv (the tool rows, then the kuDIRECT rows) with its provenance .json"""
    allr = pd.DataFrame(kudirect_rows + tool_rows)
    allr = allr.assign(_first=allr.method != "kuDIRECT").sort_values(["replicates", "rep", "_first", "method"],
                                                                  kind="mergesort").drop(columns="_first").reset_index(drop=True)
    allr.to_csv(os.path.join(out, "sim_cascade_timing_compute.tsv"), sep="\t", index=False)
    tools = allr[allr.method != "kuDIRECT"]
    fd = pd.concat([tools, pd.DataFrame(kudirect_rows)], ignore_index=True)
    target = os.path.join(out, "analysis_time.tsv")
    fd.to_csv(target, sep="\t", index=False)
    src = os.path.dirname(kd.__file__)
    pkg = dict(version=kd.__version__, files=[_fp(os.path.join(src, f), os.path.dirname(os.path.dirname(src)))
                                              for f in sorted(os.listdir(src)) if f.endswith(".py")])
    with open(os.path.join(out, "analysis_time.json"), "w", encoding="utf-8") as f:
        f.write(json.dumps(dict(package=pkg, protocol=PROTOCOL,
                                sources=[_fp(p, out) for p in sorted(set(sources))] +
                                [_fp(os.path.join(out, "sim_cascade_timing_compute.tsv"), out)]), indent=2))
    return allr, fd
