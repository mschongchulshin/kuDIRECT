"""kuDIRECT on the analysed halves (12 contrasts x 20 repetitions) and the mock comparisons (8 control groups x 20), with
the call of the driver's kudirect step (package defaults, stage-wise screen, change point timing, min_reps 2, seed d), in
three further settings:
  heldout_B2000  analysed halves, 2,000 bootstrap draws (the order test without the Monte Carlo floor of 2/201)
  mock_B2000 mock comparisons, 2,000 draws
  heldout_last   analysed halves, 200 draws, persistence_tail="last" (the persistence test on the last usable time point alone)
The analysed halves of the five contrasts split by participant are fitted with the participant as subject_col, as in
the driver's kudirect step (additional_common.with_subject); the mock comparisons without it.
Inputs: <out>/heldout/<cid>/X.tsv.gz, meta.tsv, splits.tsv; <out>/mock/<cid>/... .
Output: <out>/additional/runs/<setting>/<cid>/kudirect_d<d>_test.tsv (the columns of the driver's files, then decl_1 .. decl_K).
Usage: python -B additional_kudirect_runs.py <setting>[,<setting>...] [processes]"""
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from additional_common import *  # noqa: F401,F403

SETTINGS = {"heldout_B2000": (HELDOUT, CIDS12, 2000, {}), "mock_B2000": (MOCK, MOCK8, 2000, {}),
            "heldout_last": (HELDOUT, CIDS12, 200, {"persistence_tail": "last"})}


def job(arg):
    setting, cid, d = arg
    root, _, n_boot, kw = SETTINGS[setting]
    out = os.path.join(runs_dir(setting), cid, f"kudirect_d{d}_test.tsv")
    if os.path.exists(out):
        return out, 0.0
    t0 = time.time()
    X, meta, sp = load_contrast(cid, root)
    m = half_design(meta, sp, d)
    sk = {}
    if root == HELDOUT:                       # analysed halves of a contrast split by participant: the participant as subject_col
        m, sk = with_subject(cid, m)
    r = run_kd(X[list(m.index)], m, seed=d, n_boot=n_boot, **kw, **sk)
    D = kd_table(r)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    D.to_csv(out + ".part", sep="\t")
    os.replace(out + ".part", out)
    return out, round(time.time() - t0, 1)


if __name__ == "__main__":
    settings = sys.argv[1].split(",")
    procs = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    jobs = [(s, c, d) for s in settings for c in SETTINGS[s][1] for d in range(20)]
    t0 = time.time()
    with ProcessPoolExecutor(procs) as ex:
        for i, (o, s) in enumerate(ex.map(job, jobs, chunksize=2), 1):
            if i % 40 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} ({time.time() - t0:.0f} s)", flush=True)
    print(f"kudirect {kudirect.__version__} from {kudirect.__file__}; {len(jobs)} runs in {time.time() - t0:.0f} s")
