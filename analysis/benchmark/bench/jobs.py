"""Picklable job functions for the worker processes of run_benchmark.py (spawned processes import this module; each job
imports the repository package kudirect through bench.pkg)."""
import os
import warnings

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")


def _kd():
    from .pkg import import_kudirect
    return import_kudirect()


def kudirect_job(arg):
    """arg = (kind, path, force[, variant])"""
    warnings.filterwarnings("ignore")
    from . import runs
    kd = _kd()
    kind, path, force = arg[0], arg[1], arg[2]
    try:
        if kind == "single":
            msg = runs.kudirect_single(kd, path, force)
        elif kind == "sec2":
            msg = runs.kudirect_sec2(kd, path, force)
        elif kind == "lag":
            msg = runs.kudirect_lag(kd, path, force)
        elif kind == "layer_order":
            msg = runs.paired_feature_times(kd, path, force)
            for v in arg[3]:
                msg += "; " + runs.run_layer_order(kd, path, v, force)
        else:
            raise ValueError(kind)
    except Exception as e:                       # reported, the run goes on
        return f"ERROR {kind} {path}: {type(e).__name__}: {e}"
    return msg


def fdr_sweep_job(arg):
    warnings.filterwarnings("ignore")
    from . import matched_recall as MR
    n, d = arg
    return MR.fdr_sweep_job(_kd(), n, d)


def fdr_run_job(arg):
    warnings.filterwarnings("ignore")
    from . import matched_recall as MR
    mr, kind, d, fdr = arg
    try:
        return MR.fdr_run_job(_kd(), mr, kind, d, fdr)
    except Exception as e:
        return f"ERROR FDR run {kind} {d} {fdr}: {type(e).__name__}: {e}"


def simulate_job(arg):
    """arg = (family, n, ident, folder)"""
    from . import simulate as S
    family, n, ident, folder = arg
    if family == "single":
        S.write_single(folder, ident, n)
    elif family == "sec2":
        S.write_sec2(folder, ident, n)
    elif family == "lag":
        rep, d, g = ident
        S.write_lag(folder, rep, d, g, n)
    elif family == "layer_order":
        S.write_order(folder, n, ident)
    return folder
