"""Write the pre-existing q values and effect modification screening p and q values for the atlas.

The pre-existing q comes from the first-intervention result. Screening uses the BH q of the Simes
p over days. Both calculations are checked against the calls and confirmed cells in the atlas
pickles. Writes atlas/qextra_first_<layer>_<genotype>.tsv and qextra_second_<layer>.tsv.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

warnings.filterwarnings("ignore")
import flu_paths
import constant_features as CF
import numpy as np
import pandas as pd
import kudirect
import kudirect.core as kcore
from kudirect.second_order import _interaction, _usable_days

OUT = flu_paths.ATLAS_DIR


def _layer(name):
    import fit_omics_layers as L
    for n, files, lab_col, _t in L.LAYERS:
        if n == name:
            return L, L.load(files, lab_col)


def first(name, g):
    L, (V, m, lab) = _layer(name)
    mg = m[m.genotype == g]
    kf = CF.keep(V, [mg.index], "separate", name, g)
    r = kudirect.test_intervention(V.loc[kf, mg.index], mg, "dose_str", "Low", "High", **L.INTERVENTION_KW)
    pre_q = r["pre_existing_q"].to_numpy(float)
    stored = pd.read_pickle(os.path.join(OUT, "pkl", f"ind_first_{name}_{g}.pkl"))
    assert r.index.equals(stored.index)
    stored_pre = (stored["pre_existing_call"] == "pre-existing").to_numpy()
    ok = bool(np.array_equal(np.nan_to_num(pre_q, nan=1.0) < r.attrs["fdr"], stored_pre))
    same = bool(np.array_equal((r["pre_existing_call"] == "pre-existing").to_numpy(), stored_pre))
    T = pd.DataFrame({"pre_q": pre_q}, index=r.index)
    T.to_csv(os.path.join(OUT, f"qextra_first_{name}_{g}.tsv"), sep="\t")
    return ("first", name, g, ok and same, int((pre_q < 0.05).sum()))


def second(name):
    L, (V, m, lab) = _layer(name)
    if not set(L.GENOTYPES) <= set(m.genotype):
        return ("second", name, None, None, None)
    V = V.loc[CF.keep(V, [m.index[m.genotype == g] for g in L.GENOTYPES], "effect modification", name,
                      "WT and IFNAR_KO")]
    md = m.copy(); md["__t"] = md["day"]
    days = _usable_days(md, "dose_str", "genotype", L.DOSES, L.GENOTYPES)
    stored = pd.read_pickle(os.path.join(OUT, "pkl", f"ind_second_{name}.pkl"))
    E, P = _interaction(V[md.index], md, days, "dose_str", "genotype", L.DOSES, L.GENOTYPES,
                        pool_variance=stored.attrs["pool_variance"])
    q, screened, H, _ = kcore._stagewise(P, 0.05, "stagewise")
    ok = (bool(np.array_equal(screened, np.asarray(stored.attrs["screened"], bool)))
          and bool(np.array_equal(np.asarray(H, bool), np.asarray(stored.attrs["confirmed_time_points"], bool)))
          and list(days) == list(stored.attrs["time_points"]))
    T = pd.DataFrame({"screen_p": kcore._simes(P), "screen_q": q}, index=V.index)
    assert T.index.equals(stored.index)
    T.to_csv(os.path.join(OUT, f"qextra_second_{name}.tsv"), sep="\t")
    return ("second", name, None, ok, int(screened.sum()))


def run(t):
    return globals()[t[0]](*t[1])


if __name__ == "__main__":
    import fit_omics_layers as L
    names = [n for n, *_ in L.LAYERS]
    tasks = [("first", (n, g)) for n in names for g in L.GENOTYPES] + [("second", (n,)) for n in names]
    with ProcessPoolExecutor(max_workers=min(flu_paths.WORKERS, len(tasks))) as ex:
        res = list(ex.map(run, tasks))
    bad = 0
    for kind, n, g, ok, k in res:
        print(f"  {kind} {n} {g or ''}: check {'passed' if ok else 'FAILED'} (significant/screened {k})")
        bad += (ok is False)
    sys.exit(1 if bad else 0)
