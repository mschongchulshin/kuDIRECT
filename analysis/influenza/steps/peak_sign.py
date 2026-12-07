"""Atlas input: the sign of the difference at its peak in each genotype of the effect modification test.

kudirect.peaktime.peak_time_test aligns the difference of genotype g by s_g, the sign of the difference at the day of its largest |z|
(z = difference / sd, sd = difference_seu * sqrt(s2_post / day_w)). It does not return s_g. Computed here with the same formula on the
`_interaction(..., details=True)` output with the variance model recorded in the stored result.
Check: for every feature with a peak_time_call (peak later / peak earlier / not significant), the reported
second_control_peak_time and second_intervention_peak_time lie within half a sampling interval of the sampled maximum of
the sign-aligned difference s_g * difference_g of their genotype (the vertex rule of peaktime.vertex).
Writes atlas/qextra_peaksign_<layer>.tsv (sign_1 WT, sign_2 IFNAR_KO, day_1, day_2). Usage: python peak_sign.py
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

warnings.filterwarnings("ignore")
import flu_paths
import constant_features as CF
import numpy as np
import pandas as pd
from kudirect.second_order import _interaction, _usable_days

OUT = flu_paths.ATLAS_DIR


def run(name):
    import fit_omics_layers as L
    files, lab_col = [(f, lc) for n, f, lc, _t in L.LAYERS if n == name][0]
    V, m, lab = L.load(files, lab_col)
    if not set(L.GENOTYPES) <= set(m.genotype):
        return name, None
    V = V.loc[CF.keep(V, [m.index[m.genotype == g] for g in L.GENOTYPES], "effect modification", name,
                      "WT and IFNAR_KO")]
    md = m.copy(); md["__t"] = md["day"]
    days = _usable_days(md, "dose_str", "genotype", L.DOSES, L.GENOTYPES)
    r2 = pd.read_pickle(os.path.join(OUT, "pkl", f"ind_second_{name}.pkl"))
    _, _, info = _interaction(V[md.index], md, days, "dose_str", "genotype", L.DOSES, L.GENOTYPES,
                              details=True, pool_variance=r2.attrs["pool_variance"])
    difference, seu = np.asarray(info["difference"], float), info["difference_seu"]
    sd = seu * np.sqrt(np.asarray(info["s2_post"], float)[None] / np.asarray(info["day_w"], float)[None, None])
    with np.errstate(invalid="ignore", divide="ignore"):
        z = difference / sd
    zz = np.where(np.isfinite(z), z, 0.0)
    jm = np.abs(zz).argmax(axis=2)
    sgn = np.sign(np.take_along_axis(zz, jm[..., None], axis=2)[..., 0])
    sgn = np.where(sgn == 0, 1.0, sgn)
    t = np.asarray(days, float)
    y = sgn[..., None] * difference                       # the sign-aligned difference whose sampled maximum the vertex starts from
    km = np.where(np.isfinite(y), y, -np.inf).argmax(axis=2)
    T = pd.DataFrame(dict(sign_1=sgn[0], sign_2=sgn[1], day_1=t[km[0]], day_2=t[km[1]]), index=V.index)
    # how far each aligned difference crosses to the opposite sign, as a share of its own peak:
    # cross_g = max(0, -min_t y_g(t)) / max_t y_g(t)
    with np.errstate(invalid="ignore", divide="ignore"):
        ymax = np.nanmax(np.where(np.isfinite(y), y, np.nan), axis=2)
        ymin = np.nanmin(np.where(np.isfinite(y), y, np.nan), axis=2)
        cross = np.maximum(0.0, -ymin) / ymax
    T["cross_1"], T["cross_2"] = cross[0], cross[1]
    # the difference of _interaction equals the High minus Low difference of the group means drawn in the panels
    cell = md.groupby(["genotype", "dose_str", "day"]).groups
    for gi, g in enumerate(L.GENOTYPES):
        for k_, d in enumerate(days):
            dm = (V[list(cell[(g, "High", d)])].mean(axis=1) - V[list(cell[(g, "Low", d)])].mean(axis=1)).to_numpy()
            assert np.allclose(dm, difference[gi, :, k_], equal_nan=True, rtol=1e-9, atol=1e-9), (name, g, d)
    assert r2.index.equals(T.index)
    tested = (r2.peak_time_call.isin(["peak later", "peak earlier", "not significant"])
              & r2.second_control_peak_time.notna())
    half = np.diff(t).max() / 2 + 1e-9
    ok = bool(((r2.second_control_peak_time[tested] - T.day_1[tested]).abs() <= half).all()
              and ((r2.second_intervention_peak_time[tested] - T.day_2[tested]).abs() <= half).all())
    T.to_csv(os.path.join(OUT, f"qextra_peaksign_{name}.tsv"), sep="\t")
    return name, (ok, int(tested.sum()))


if __name__ == "__main__":
    names = ["lung_rna", "lung_protein", "blood_rna", "mln_rna", "lung_metab", "plasma_metab", "gut_species"]
    with ProcessPoolExecutor(max_workers=min(flu_paths.WORKERS, len(names))) as ex:
        res = list(ex.map(run, names))
    bad = 0
    for n, r in res:
        print(f"  {n}: check {'passed' if r[0] else 'FAILED'} ({r[1]} features with a timing test)")
        bad += not r[0]
    sys.exit(1 if bad else 0)
