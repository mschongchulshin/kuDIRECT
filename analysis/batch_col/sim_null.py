"""Supplementary Fig. 6: false divergence calls in null simulations with a batch effect, without and with batch_col.

Each data set is analysed by kudirect.test_intervention without and with batch_col (simulator simlib.py; seeds, layouts, batch
effect sizes and 200 data sets per size as below). Needs the installed package (pip install -e . in the repository).
Usage: python sim_null.py [workers]   Output: sim_null_runs.tsv in this folder (one row per data set and analysis), resumable:
data sets already in the table are skipped, so delete the table to run everything again."""
import argparse
import os, sys, time, warnings
warnings.filterwarnings("ignore")
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("MKL_NUM_THREADS", "1")
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
SIZES = [0, 0.5, 1, 1.5, 2, 3]
NSET = 200
LAYOUTS = ["spec", "aligned"]
OUT = HERE / "sim_null_runs.tsv"


def seed_of(layout, si, rep):
    return 700000 + 100000 * LAYOUTS.index(layout) + 1000 * si + rep


def job(a):
    layout, si, rep = a
    sys.path.insert(0, str(HERE))
    from simlib import simulate
    from kudirect import test_intervention
    size, seed = SIZES[si], seed_of(layout, si, rep)
    X, meta = simulate(seed, size, 1000, layout)
    rows = []
    for bc in (None, "batch"):
        try:
            r = test_intervention(X, meta, "group", "control", "case", time_col="time", warn_first_time_point=False, confirm="stagewise",
                                  timing="change_point", min_reps=2, n_boot=200, seed=0, batch_col=bc)
            rows.append(dict(layout=layout, size=size, rep=rep, seed=seed, method="batch_col" if bc else "none",
                             any_div=int((r.divergence_call == "divergence").any()), n_div=int((r.divergence_call == "divergence").sum()),
                             any_pre=int((r.pre_existing_call == "pre-existing").any()),
                             n_pre=int((r.pre_existing_call == "pre-existing").sum()),
                             min_gate_q=float(np.nanmin(r.divergence_screen_q)), error=""))
        except Exception as e:
            rows.append(dict(layout=layout, size=size, rep=rep, seed=seed, method="batch_col" if bc else "none",
                             any_div=np.nan, n_div=np.nan, any_pre=np.nan, n_pre=np.nan, min_gate_q=np.nan, error=str(e)[:200]))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workers", nargs="?", type=int, default=24, help="worker processes (default: 24)")
    nw = parser.parse_args().workers
    done = set()
    prev = pd.read_csv(OUT, sep="\t") if OUT.exists() else None
    if prev is not None:
        done = set(zip(prev.layout, prev["size"], prev.rep))
    jobs = [(l, si, r) for l in LAYOUTS for si in range(len(SIZES)) for r in range(NSET) if (l, SIZES[si], r) not in done]
    print(len(jobs), "data sets to do", flush=True)
    t0 = time.time(); allrows = [] if prev is None else [prev]
    with ProcessPoolExecutor(nw) as ex:
        for i, rows in enumerate(ex.map(job, jobs, chunksize=2), 1):
            allrows.append(pd.DataFrame(rows))
            if i % 100 == 0:
                pd.concat(allrows).to_csv(OUT, sep="\t", index=False)
                print(i, len(jobs), f"{time.time()-t0:.0f}s", flush=True)
    pd.concat(allrows).to_csv(OUT, sep="\t", index=False)
    print("done", f"{time.time()-t0:.0f}s", flush=True)
