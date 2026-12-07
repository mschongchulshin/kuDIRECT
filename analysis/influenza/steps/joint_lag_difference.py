"""Results 5 lag-change table: the KO-minus-WT difference of each layer's lag behind lung RNA in the
six-layer joint call, test_lag_change on layers/joint_first_{WT,IFNAR_KO}.tsv (screened features at
fdr 0.05, 2,000 feature resamples, seed 20261012, margin one sampled day, half-peak times spread over the sampling
interval that ends at them on the grid of days 1-7; the defaults of kudirect.test_lag_change).
Writes layers/joint_lag_difference.tsv. Usage: python joint_lag_difference.py"""
import os
import sys

import numpy as np
import pandas as pd

import flu_paths  # noqa: E402
import kudirect  # noqa: E402

OUT = flu_paths.LAYERS_DIR
DAYS = np.arange(1, 8)                            # sampled days, passed as times

J = {g: pd.read_pickle(os.path.join(OUT, f"joint_first_{g}.pkl"))
     for g in ("WT", "IFNAR_KO")}
T = kudirect.test_lag_change(J["WT"], J["IFNAR_KO"], "lung_rna", layer_a=J["WT"].layer, layer_b=J["IFNAR_KO"].layer,
                             fdr=0.05, n_boot=2000, seed=20261012, times=DAYS)   # seed: the package default, written out
assert T.attrs["time_estimate"] == "half_peak_time" and not T.attrs["time_fallback"]
T.to_csv(os.path.join(OUT, "joint_lag_difference.tsv"), sep="\t", index=False)
pd.set_option("display.width", 250)
print("== KO minus WT lag behind lung RNA, joint call, half-peak time (days)")
# the error-controlled call is lag_changed_call (lag_changed_p, lag_changed_q, n_features_min)
print(T[["layer", "lag_a", "lag_b", "lag_difference", "lag_difference_lo", "lag_difference_hi", "n_features_min",
         "lag_changed_p", "lag_changed_q", "lag_changed_call"]].round(4).to_string(index=False))
