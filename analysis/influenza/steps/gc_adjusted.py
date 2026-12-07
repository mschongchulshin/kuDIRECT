"""Library-quality correction of IFNAR-KO lung RNA.

The within-cell association of every lung RNA gene with a library covariate is removed from the 40 analysed IFNAR-KO
lung RNA samples: y - slope x (covariate - reference), the slope from the per-gene OLS of y ~ dose x day cell + covariate
on those samples (covariate centred). Covariates: library GC% (reference 49.0) and spliced-read share (reference 35.0),
from inputs/library_qc_ifnar_ko_lung_rna.tsv (QC table of the sequencing provider). WT lung RNA and every other layer stay as
analysed. Then, with the loader and arguments of the analysis (fit_omics_layers: load, INTERVENTION_KW, second_order, joint matrix of
section 2): the separate IFNAR-KO lung RNA analysis, the separate lung RNA effect modification analysis, the joint
first-order analysis of both genotypes, the lags behind lung RNA and the lag change with the four day-1 variants
(lag_variants). The reference fit is read from the separate and joint result tables.
Writes sensitivity/gc_*.tsv. Usage: python gc_adjusted.py (through run_influenza.py)"""
import os
import sys
import time
import warnings

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import flu_paths  # noqa: E402
import constant_features as CF  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import kudirect  # noqa: E402
from kudirect import test_intervention  # noqa: E402
import fit_omics_layers as L  # noqa: E402
import lag_variants as T  # noqa: E402

TABLES = flu_paths.SENS                       # flu_paths.py checked that kudirect is the package of the repository
QC = pd.read_csv(os.path.join(flu_paths.INPUTS, "library_qc_ifnar_ko_lung_rna.tsv"), sep="\t",
                 index_col=0)
raw = {n: L.load(f, lc) for n, f, lc, _t in L.LAYERS}
V, m, lab = raw["lung_rna"]
mk = m[m.genotype == "IFNAR_KO"]
assert len(mk) == 40 and QC.GC.reindex(mk.index).notna().all()
cells = (mk.dose_str.astype(str) + "@" + mk.day.astype(str)).to_numpy()
keys = sorted(set(cells))
D0 = np.zeros((len(mk), len(keys)))
for k, c in enumerate(keys):
    D0[cells == c, k] = 1


def adjusted(cov, ref):
    x = QC[cov].reindex(mk.index).to_numpy(float)
    Y = V[mk.index].to_numpy(float)
    D = np.column_stack([D0, x - x.mean()])
    B, *_ = np.linalg.lstsq(D, Y.T, rcond=None)
    A = V.copy()
    A.loc[:, mk.index] = Y - np.outer(B[-1], x - ref)
    return A


def joint_matrix(raw2):
    """fit_omics_layers.py section 2."""
    Zs, keys_, layer_of, labs = [], [], [], []
    for name, (Vx, mx, lb) in raw2.items():
        if name == "mln_rna":
            continue
        Z = Vx.sub(Vx.mean(axis=1), axis=0).div(Vx.std(axis=1).replace(0, np.nan), axis=0)
        Z = Z.loc[Z.notna().sum(axis=1) >= 0.7 * Z.shape[1]]
        Z.columns = L.animal_key(Z.columns, mx.loc[Z.columns, "genotype"])
        mkk = mx.loc[Vx.columns].copy(); mkk.index = L.animal_key(mkk.index, mkk["genotype"])
        Z.index = [f"{name}:{i}" for i in Z.index]
        Zs.append(Z); keys_.append(mkk[~mkk.index.duplicated()]); layer_of += [name] * len(Z)
        labs.append(pd.Series(lb.reindex([i.split(":", 1)[1] for i in Z.index]).values, index=Z.index))
    common = sorted(set.intersection(*[set(z.columns) for z in Zs]))
    meta = pd.concat(keys_); meta = meta[~meta.index.duplicated()].loc[common]
    J = pd.concat([z[common] for z in Zs])
    return J, meta, pd.Series(layer_of, index=J.index), pd.concat(labs)


separate_rows, modification_rows, lag_rows, chg_rows, sh_rows, cf_log = [], [], [], [], [], []
FIRST_COLS = ["label", "divergence_screen_q", "divergence_change_point", "divergence_call", "difference_time_call",
              "pre_existing_call", "divergence_time_call", "difference_persistence_call"]
SECOND_COLS = ["label", "difference_changed_call", "changed_difference_time_call", "peak_time_call", "size_changed_call",
               "peak_time_q", "size_changed_q", "second_control_peak_time", "second_intervention_peak_time"]
for tag, cov, ref in (("gc_adjusted", "GC", 49.0), ("splice_adjusted", "splice_pct", 35.0)):
    t0 = time.time()
    Vx = adjusted(cov, ref)
    kf = CF.keep(Vx, [mk.index], f"{tag}: separate", "lung_rna", "IFNAR_KO", cf_log)
    r = test_intervention(Vx.loc[kf, mk.index], mk, "dose_str", "Low", "High", **L.INTERVENTION_KW)
    r.insert(0, "label", lab.reindex(r.index).values)
    if tag == "gc_adjusted":
        r[FIRST_COLS].to_csv(os.path.join(TABLES, "gc_calls_first_lung_rna_IFNAR_KO.tsv"), sep="\t")
    scr = (r.divergence_screen_q < 0.05) & r.divergence_change_point.notna()
    row = dict(variant=tag, analysis="separate lung RNA", genotype="IFNAR_KO", features=len(r),
               diverging=int((r.divergence_call == "divergence").sum()),
               pre_existing=int((r.pre_existing_call == "pre-existing").sum()),
               pre_existing_flag=int((r.pre_existing_call == "pre-existing").sum()),
               screened_with_change_point=int(scr.sum()), share_day1=float((r.divergence_change_point[scr] == 1).mean()),
               difference_persistent=int((r.difference_persistence_call == "difference persistent").sum()),
               difference_transient=int((r.difference_persistence_call == "difference transient").sum()))
    for d in range(1, 8):
        row[f"cp_day{d}"] = int((r.divergence_change_point[scr] == d).sum())
    separate_rows.append(row); print(row, flush=True)
    k2 = CF.keep(Vx, [m.index[m.genotype == g] for g in L.GENOTYPES], f"{tag}: effect modification", "lung_rna",
                 "WT and IFNAR_KO", cf_log)
    r2 = L.second_order(Vx.loc[k2], m)
    r2.insert(0, "label", lab.reindex(r2.index).values)
    if tag == "gc_adjusted":
        r2[SECOND_COLS].to_csv(os.path.join(TABLES, "gc_calls_second_lung_rna.tsv"), sep="\t")
    changed = (r2.difference_changed_call == "difference changed").to_numpy()
    wid = r2.widens_without_receptor.to_numpy(float)
    modification_rows.append(dict(variant=tag, analysis="separate lung RNA, effect modification", difference_changed=int(changed.sum()),
                        widens=int(np.nansum(wid[changed])), widens_share=float(np.nanmean(wid[changed])),
                        peak_later=int((r2.peak_time_call == "peak later").sum()),
                        peak_earlier=int((r2.peak_time_call == "peak earlier").sum()),
                        size_changed=int((r2.size_changed_call == "size changed").sum())))
    print(modification_rows[-1], flush=True)
    raw2 = dict(raw); raw2["lung_rna"] = (Vx, m, lab)
    J, meta, LAYER, LAB = joint_matrix(raw2)
    R = {}
    for g in L.GENOTYPES:
        mg = meta[meta.genotype == g]
        kj = CF.keep_by_layer(J, LAYER, [mg.index], f"{tag}: joint", g, cf_log)
        rj = test_intervention(J.loc[kj, mg.index], mg, "dose_str", "Low", "High", **L.INTERVENTION_KW)
        rj["layer"] = LAYER.reindex(rj.index).values
        rj.insert(0, "label", LAB.reindex(rj.index).values)
        R[g] = rj
        s = T.screened(rj)
        for lay in (T.REF,) + T.LAYERS:
            v = rj.loc[s & (rj.layer == lay), "divergence_change_point"]
            sh_rows.append(dict(variant=tag, genotype=g, layer=lay,
                                diverging=int(((rj.divergence_call == "divergence") & (rj.layer == lay)).sum()),
                                screened_with_change_point=len(v), on_day1=int((v == 1).sum()),
                                share_day1=float((v == 1).mean()), **{f"n_day{d}": int((v == d).sum()) for d in range(1, 8)}))
        lag_rows.append(T.lag_table(rj, g, tag))
    chg_rows.append(T.lagchange_table(R["WT"], R["IFNAR_KO"], tag))
    print(tag, f"done {time.time() - t0:.0f}s", flush=True)
CF.table(cf_log).to_csv(os.path.join(TABLES, "gc_constant_features.tsv"), sep="\t", index=False)
pd.DataFrame(separate_rows).to_csv(os.path.join(TABLES, "gc_separate_lung_rna_ko.tsv"), sep="\t", index=False)
pd.DataFrame(modification_rows).to_csv(os.path.join(TABLES, "gc_effect_modification_lung_rna.tsv"), sep="\t", index=False)
pd.DataFrame(sh_rows).to_csv(os.path.join(TABLES, "gc_joint_change_points.tsv"), sep="\t", index=False)
LAG = pd.concat(lag_rows, ignore_index=True)
LAG.to_csv(os.path.join(TABLES, "gc_joint_lags.tsv"), sep="\t", index=False)
CHG = pd.concat(chg_rows, ignore_index=True)
CHG.to_csv(os.path.join(TABLES, "gc_joint_lag_change.tsv"), sep="\t", index=False)
pd.set_option("display.width", 300); pd.set_option("display.max_rows", 300)
print(LAG[["source", "genotype", "variant", "layer", "n_reference_used", "n_layer_used", "lag", "lag_lo", "lag_hi", "lag_q",
           "lag_call"]].round(4).to_string(index=False))
print(CHG[["source", "variant", "layer", "lag_WT", "lag_KO", "lag_difference", "lag_difference_lo", "lag_difference_hi",
           "lag_changed_q", "lag_changed_call", "lag_changed_q_hl_only", "matched_lag_difference"]].round(4).to_string(index=False))
print(CF.table(cf_log).to_string(index=False))
