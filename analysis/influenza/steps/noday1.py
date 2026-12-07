"""Sensitivity of the lags to the first sampled day: the joint analysis, the lags behind lung RNA and
the lag changes without the samples of day 1 in every layer, so that the first sampled time is day 2.

Two ways to remove day 1, both reported:
  after_zscore   the joint matrix of the analysis (fit_omics_layers.py section 2: every feature z-scored within its
                 layer over all its samples, mice measured in all six layers), with the mice of day 1 left out of the test
  before_zscore  the samples of day 1 removed from every layer before the z-score and the 70% rule of the joint matrix
Then, as in the analysis: features constant or unmeasured within the genotype dropped (constant_features.py), the joint
analysis of each genotype (INTERVENTION_KW), the lag of each layer behind lung RNA (test_lag_between_layers, 300 resamples, seed 0) and the lag
change between the genotypes (test_lag_change, 2,000 resamples, seed 20261012), on the grid of days 2 to 7. A change
point on day 2 is then spread over one sampling interval, as a change point on day 1 is in the analysis, so this
variant is censored at day 2 in the same way; the share of the change points on day 2 is written next to each lag.
Writes sensitivity/noday1_lags.tsv, noday1_lag_change.tsv, noday1_change_points.tsv, noday1_constant_features.tsv.
Usage: python noday1.py (through run_influenza.py)"""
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
from kudirect import test_intervention  # noqa: E402
import fit_omics_layers as L  # noqa: E402
import lag_variants as T  # noqa: E402

TABLES = flu_paths.SENS
DAYS = np.arange(2, 8)
raw = {n: L.load(f, lc) for n, f, lc, _t in L.LAYERS if n != "mln_rna"}


def joint_matrix(drop_day1):
    """fit_omics_layers.py section 2; with drop_day1 the samples of day 1 leave every layer before the z-score."""
    Zs, keys, layer_of = [], [], []
    for name, (V, m, _lab) in raw.items():
        if drop_day1:
            m = m[m.day != 1]
            V = V[m.index]
        Z = V.sub(V.mean(axis=1), axis=0).div(V.std(axis=1).replace(0, np.nan), axis=0)
        Z = Z.loc[Z.notna().sum(axis=1) >= 0.7 * Z.shape[1]]
        Z.columns = L.animal_key(Z.columns, m.loc[Z.columns, "genotype"])
        mk = m.loc[V.columns].copy(); mk.index = L.animal_key(mk.index, mk["genotype"])
        Z.index = [f"{name}:{i}" for i in Z.index]
        Zs.append(Z); keys.append(mk[~mk.index.duplicated()]); layer_of += [name] * len(Z)
    common = sorted(set.intersection(*[set(z.columns) for z in Zs]))
    meta = pd.concat(keys); meta = meta[~meta.index.duplicated()].loc[common]
    J = pd.concat([z[common] for z in Zs])
    return J, meta, pd.Series(layer_of, index=J.index)


lag_rows, chg_rows, cp_rows, cf_log = [], [], [], []
for variant in ("after_zscore", "before_zscore"):
    t0 = time.time()
    J, meta, LAYER = joint_matrix(variant == "before_zscore")
    meta = meta[meta.day != 1]
    R = {}
    for g in L.GENOTYPES:
        mg = meta[meta.genotype == g]
        assert sorted(mg.day.unique()) == list(DAYS)
        kj = CF.keep_by_layer(J, LAYER, [mg.index], f"day 1 removed ({variant}): joint", g, cf_log)
        rj = test_intervention(J.loc[kj, mg.index], mg, "dose_str", "Low", "High", **L.INTERVENTION_KW)
        rj["layer"] = LAYER.reindex(rj.index).values
        R[g] = rj
        s = T.screened(rj)
        for lay in (T.REF,) + T.LAYERS:
            v = rj.loc[s & (rj.layer == lay), "divergence_change_point"]
            cp_rows.append(dict(variant=variant, genotype=g, layer=lay, mice=len(mg), features_tested=int((rj.layer == lay).sum()),
                                diverging=int(((rj.divergence_call == "divergence") & (rj.layer == lay)).sum()),
                                screened_with_change_point=len(v), on_day2=int((v == 2).sum()),
                                share_day2=float((v == 2).mean()) if len(v) else np.nan,
                                **{f"n_day{d}": int((v == d).sum()) for d in DAYS}))
        lag_rows.append(T.lag_table(rj, g, variant, days=DAYS, variants=("all",)))
    chg_rows.append(T.lagchange_table(R["WT"], R["IFNAR_KO"], variant, days=DAYS, variants=("all",)))
    print(variant, f"done {time.time() - t0:.0f}s", flush=True)
LAG = pd.concat(lag_rows, ignore_index=True).rename(columns={"source": "day1_removed"}).drop(columns="variant")
CHG = pd.concat(chg_rows, ignore_index=True).rename(columns={"source": "day1_removed"}).drop(columns="variant")
CP = pd.DataFrame(cp_rows)
LAG.to_csv(os.path.join(TABLES, "noday1_lags.tsv"), sep="\t", index=False)
CHG.to_csv(os.path.join(TABLES, "noday1_lag_change.tsv"), sep="\t", index=False)
CP.to_csv(os.path.join(TABLES, "noday1_change_points.tsv"), sep="\t", index=False)
CF.table(cf_log).to_csv(os.path.join(TABLES, "noday1_constant_features.tsv"), sep="\t", index=False)
pd.set_option("display.width", 300); pd.set_option("display.max_rows", 300)
print(LAG[["day1_removed", "genotype", "layer", "n_reference_used", "n_layer_used", "lag", "lag_lo", "lag_hi", "lag_q",
           "lag_call", "matched_lag"]].round(4).to_string(index=False))
print(CHG[["day1_removed", "layer", "lag_WT", "lag_KO", "lag_difference", "lag_difference_lo", "lag_difference_hi",
           "lag_changed_q", "lag_changed_call", "lag_changed_q_hl_only", "matched_lag_difference"]].round(4).to_string(index=False))
print(CP.to_string(index=False))
print(CF.table(cf_log).to_string(index=False))
