"""The first analyses of the influenza experiment (14 separate analyses: 7 layers x 2 genotypes; 2 joint analyses of the
six layers measured in the same animals) with the loader, the joint matrix, the settings INTERVENTION_KW and the drop of the features
constant or unmeasured within a genotype (constant_features.py) of
the influenza driver's step fit_omics_layers.py, for a number of bootstrap draws B (INTERVENTION_KW has n_boot = 200; B = 2,000
sets the initial order draw count and the descriptive timing bootstrap; candidate probabilities are independently refined).
Writes <out>/calls_sep_<layer>_<genotype>_B<B>.tsv and calls_joint_<genotype>_B<B>.tsv (result and call columns of the
timing values, layer) and <out>/grid_B<B>.tsv (time points and replicates of each analysis).

The step module is imported from analysis/influenza/steps (or the folder given).
Usage: python -B influenza_runs.py <B> <out folder> <job: sep:<layer> | joint> <data folder> [steps folder] [inputs folder]
(<data folder>: the processed data of the influenza experiment, as analysis/influenza/README.md names it; layers lung_rna,
lung_protein, blood_rna, mln_rna, lung_metab, plasma_metab, gut_species; 16 jobs for both numbers of draws)"""
import argparse
import os
import sys
import time

sys.dont_write_bytecode = True
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
HERE = os.path.dirname(os.path.abspath(__file__))
import kudirect  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("draws", type=int)
parser.add_argument("out")
parser.add_argument("job")
parser.add_argument("data")
parser.add_argument("steps", nargs="?")
parser.add_argument("inputs", nargs="?")
args = parser.parse_args()
B, OUT, JOB, DATA = args.draws, os.path.abspath(args.out), args.job, args.data
STEPS = args.steps or os.path.join(HERE, "..", "..", "influenza", "steps")
INPUTS = args.inputs or os.path.join(HERE, "..", "..", "influenza", "inputs")

os.environ.update(KUDIRECT_FLU_CONSTANT="drop", KUDIRECT_FLU_DATA=DATA, KUDIRECT_FLU_OUT=os.path.join(OUT, "_flu_paths"), KUDIRECT_FLU_INPUTS=INPUTS,
                  KUDIRECT_FLU_WORKERS="1", KUDIRECT_FLU_PKG=os.path.dirname(os.path.abspath(kudirect.__file__)))
sys.path.insert(1, STEPS)
import warnings  # noqa: E402

warnings.filterwarnings("ignore")
import fit_omics_layers as S  # noqa: E402
from kudirect import test_intervention  # noqa: E402

KW = dict(S.INTERVENTION_KW, n_boot=B)
KEEP = ["divergence_screen_q", "divergence_change_point", "onset_change_point", "onset_first_p", "divergence_first_p",
        "onset_divergence_order_p", "onset_divergence_order_q", "same_sampling_interval_q", "divergence_time_q",
        "onset_time_q", "divergence_call", "pre_existing_call", "divergence_time_call", "onset_time_call",
        "onset_divergence_order_call", "difference_persistence_call", "layer"]


def save(r, name, mg, grid):
    D = r[[c for c in KEEP if c in r.columns]].copy()
    D.attrs = {}
    D.to_csv(os.path.join(OUT, f"calls_{name}_B{B}.tsv"), sep="\t", lineterminator="\n")
    tp = [float(t) for t in r.attrs["time_points"]]
    reps = mg[mg["day"].astype(float).isin(tp)].groupby(["dose_str", "day"]).size()
    grid.append(dict(analysis=name, n_boot=B, features=len(D), time_points=",".join(format(t, "g") for t in tp),
                     animals=len(mg), reps_min=int(reps.min()), reps_max=int(reps.max()), kudirect=kudirect.__version__))


def write_grid(grid, tag):
    pd.DataFrame(grid).to_csv(os.path.join(OUT, f"grid_{tag}_B{B}.tsv"), sep="\t", index=False, lineterminator="\n")


if JOB.startswith("sep:"):
    layer = JOB[4:]
    files, lab_col = {n: (f, l) for n, f, l, _ in S.LAYERS}[layer]
    V, m, lab = S.load(files, lab_col)
    grid = []
    for g in S.GENOTYPES:
        mg = m[m.genotype == g]
        if mg.empty:
            continue
        t = time.time()
        kf = S.CF.keep(V, [mg.index], "separate", layer, g)          # as the step: constant or unmeasured features dropped
        r = test_intervention(V.loc[kf, mg.index], mg, "dose_str", "Low", "High", **KW)
        save(r, f"sep_{layer}_{g}", mg, grid)
        print(f"{layer} {g}: {len(r)} features, B = {B}, {time.time() - t:.0f} s", flush=True)
    write_grid(grid, f"sep_{layer}")
elif JOB == "joint":
    raw = {}
    for name, files, lab_col, mtype in S.LAYERS:
        if name == "mln_rna":
            continue
        V, m, lab = S.load(files, lab_col)
        raw[name] = (V, m, lab, mtype)
    Zs, keys, layer_of = [], [], []
    for name, (V, m, lab, mtype) in raw.items():          # the joint matrix as the step builds it
        Z = V.sub(V.mean(axis=1), axis=0).div(V.std(axis=1).replace(0, np.nan), axis=0)
        Z = Z.loc[Z.notna().sum(axis=1) >= 0.7 * Z.shape[1]]
        Z.columns = S.animal_key(Z.columns, m.loc[Z.columns, "genotype"])
        mk = m.loc[V.columns].copy()
        mk.index = S.animal_key(mk.index, mk["genotype"])
        mk = mk[~mk.index.duplicated()]
        Z.index = [f"{name}:{i}" for i in Z.index]
        Zs.append(Z)
        keys.append(mk)
        layer_of += [name] * len(Z)
    common = sorted(set.intersection(*[set(z.columns) for z in Zs]))
    meta = pd.concat(keys)
    meta = meta[~meta.index.duplicated()].loc[common]
    J = pd.concat([z[common] for z in Zs])
    LAYER = pd.Series(layer_of, index=J.index)
    print(f"joint matrix: {J.shape[0]} features x {J.shape[1]} animals", flush=True)
    grid = []
    for g in S.GENOTYPES:
        mg = meta[meta.genotype == g]
        t = time.time()
        kj = S.CF.keep_by_layer(J, LAYER, [mg.index], "joint", g)     # as the step
        rj = test_intervention(J.loc[kj, mg.index], mg, "dose_str", "Low", "High", **KW)
        rj["layer"] = LAYER.reindex(rj.index).values
        save(rj, f"joint_{g}", mg, grid)
        print(f"joint {g}: {len(rj)} features, B = {B}, {time.time() - t:.0f} s", flush=True)
    write_grid(grid, "joint")
else:
    sys.exit("unknown job " + JOB)
