"""Day-1 sensitivity of the lags behind lung RNA and of the lag changes, on the joint tables
(layers/joint_first_<genotype>.tsv), through the public functions of the package (lag_variants): the features
whose change point, or whose half-peak time, is on the first sampled day set to missing in both layers, in the
reference layer (lung RNA) only, or in the tested layer only; the lag test with 300 resamples and seed 0, also with
matched=False and matched=True; the lag change test with 2,000 resamples and seed 20261012. Also the distribution of the screened change
points by day per layer and genotype.
Writes sensitivity/lag_day1_variants.tsv, lag_change_day1_variants.tsv and change_point_days.tsv.
Usage: python day1_variants.py"""
import os
import sys
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import flu_paths  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import lag_variants as T  # noqa: E402

OUT = flu_paths.LAYERS_DIR
TABLES = flu_paths.SENS
COLS = ["label", "layer", "divergence_call", "divergence_screen_q", "divergence_change_point", "half_peak_time",
        "first_difference_time", "max_abs_difference", "residual_sd", "pre_existing_call"]
R = {g: pd.read_pickle(os.path.join(OUT, f"joint_first_{g}.pkl")) for g in ("WT", "IFNAR_KO")}
lag = pd.concat([T.lag_table(R[g], g, "joint analysis") for g in R], ignore_index=True)
chg = T.lagchange_table(R["WT"], R["IFNAR_KO"], "joint analysis")
rows = []
for g, r in R.items():
    s = T.screened(r)
    for lay in (T.REF,) + T.LAYERS:
        v = r.loc[s & (r.layer == lay), "divergence_change_point"]
        rows.append(dict(genotype=g, layer=lay, features_in_joint=int((r.layer == lay).sum()),
                         diverging=int(((r.divergence_call == "divergence") & (r.layer == lay)).sum()),
                         screened_with_change_point=len(v), on_day1=int((v == 1).sum()),
                         share_day1=float((v == 1).mean()), median_change_point=float(v.median()),
                         mean_change_point=float(v.mean()), **{f"n_day{d}": int((v == d).sum()) for d in range(1, 8)},
                         **{f"n_half_day{d}": int((r.loc[s & (r.layer == lay), "half_peak_time"] == d).sum())
                            for d in range(1, 8)}))
SH = pd.DataFrame(rows)
lag.to_csv(os.path.join(TABLES, "lag_day1_variants.tsv"), sep="\t", index=False)
chg.to_csv(os.path.join(TABLES, "lag_change_day1_variants.tsv"), sep="\t", index=False)
SH.to_csv(os.path.join(TABLES, "change_point_days.tsv"), sep="\t", index=False)
pd.set_option("display.width", 300); pd.set_option("display.max_rows", 300)
print(lag[["genotype", "variant", "layer", "n_reference_used", "reference_dropped", "n_layer_used", "layer_dropped", "lag", "lag_lo",
           "lag_hi", "lag_q", "lag_call", "matched_lag"]].round(4).to_string(index=False))
print(chg[["variant", "layer", "lag_WT", "lag_KO", "lag_difference", "lag_difference_lo", "lag_difference_hi",
           "n_features_min", "lag_changed_q", "lag_changed_call"]].round(4).to_string(index=False))
print(SH.to_string(index=False))
