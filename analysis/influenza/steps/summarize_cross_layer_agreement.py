"""Summarize cross-layer agreement and lag from the joint analysis.

(a) Lag of every layer behind the lung transcriptome inside ONE joint call, on the first-significant
    day (first_difference_time) and on the half-peak time of the difference (half_peak_time, the time the lag test of the package reads). Hodges-Lehmann shift from 200,000 random feature pairs; 95% interval
    from 300 feature-bootstrap draws of 50,000 pairs each. The half-peak rows (half_peak_time) are
    kudirect.test_lag_between_layers with its defaults, each time spread over the sampling interval that ends at it
    (one lag definition); the first-significant-day rows keep the whole-day shift above.
(b) Gene-level agreement between layers in the joint second-order call: same direction of the
    receptor effect (widens / narrows) and which layer localises it first.
"""
import os
import sys
import numpy as np
import pandas as pd

import flu_paths  # noqa: E402
import kudirect  # noqa: E402

OUT = flu_paths.LAYERS_DIR
DAYS = np.arange(1, 8)                            # sampled days 1-7, the grid of the lag intervals


def hl(a, b, rng, n_pairs=200000):
    return float(np.median(rng.choice(b, n_pairs) - rng.choice(a, n_pairs)))


def hl_ci(a, b, seed=0, n_boot=300, n_pairs=50000):
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) == 0 or len(b) == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    est = hl(a, b, rng)
    bs = [hl(rng.choice(a, len(a)), rng.choice(b, len(b)), rng, n_pairs) for _ in range(n_boot)]
    return est, float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))


lag = []
for g in ("WT", "IFNAR_KO"):
    rj = pd.read_pickle(os.path.join(OUT, f"joint_first_{g}.pkl"))
    # the screened features with a change point, as test_lag_between_layers of the package
    s = (rj.divergence_screen_q < 0.05) & rj.half_peak_time.notna()
    ref = rj[s & (rj.layer == "lung_rna")]
    # the lag of the package with its defaults (half-peak time half_peak_time, matched="auto"): same screened features,
    # exact over all pairs, 300 resamples, seed 0
    LL = kudirect.test_lag_between_layers(rj, "lung_rna", layer=rj.layer, n_boot=300, seed=0, fdr=0.05, times=DAYS)
    assert LL.attrs["time_estimate"] == "half_peak_time" and not LL.attrs["time_fallback"]
    LL = LL.set_index("layer")
    for name in rj.layer.unique():
        if name == "lung_rna":
            continue
        oth = rj[s & (rj.layer == name)]
        for col in ("first_difference_time", "half_peak_time"):
            # the lag test of test_lag_between_layers is kept on the half-peak rows (lag_margin, lag_p, lag_q,
            # lag_call, lag_equivalence_p, n_reference_features; empty on the first-significant-day rows)
            test = {}
            if col == "half_peak_time":
                assert int(LL.loc[name, "n_features"]) == len(oth), name
                est, lo, hi = (float(LL.loc[name, c]) for c in ("lag", "lag_lo", "lag_hi"))
                test = {c: LL.loc[name, c] for c in ("lag_margin", "lag_p", "lag_q", "lag_call",
                                                     "lag_equivalence_p", "n_reference_features")
                        if c in LL.columns}
            else:
                est, lo, hi = hl_ci(ref[col], oth[col])
            lag.append(dict(genotype=g, layer=name, time_estimate=col, n_layer=len(oth),
                            median_layer=float(np.nanmedian(oth[col])),
                            median_lung_rna=float(np.nanmedian(ref[col])),
                            hl_days=est, lo95=lo, hi95=hi, **test))
TL = pd.DataFrame(lag)
TL.to_csv(os.path.join(OUT, "joint_lag_vs_lung_rna.tsv"), sep="\t", index=False)
print("== lag behind the lung transcriptome inside one joint call (HL, days)")
print(TL.round(3).to_string(index=False))

so = pd.read_csv(os.path.join(OUT, "joint_second_order.tsv"), sep="\t", index_col=0)
so = so[so.difference_changed_call == "difference changed"].copy()
so["sym"] = so.label.astype(str).str.upper()
agree = []
for a_, b_ in (("lung_rna", "lung_protein"), ("lung_rna", "blood_rna"), ("lung_protein", "blood_rna")):
    A = so[so.layer == a_].drop_duplicates("sym").set_index("sym")
    B = so[so.layer == b_].drop_duplicates("sym").set_index("sym")
    sh = A.index.intersection(B.index).difference(["NAN", ""])
    if len(sh) == 0:
        continue
    wa = A.loc[sh, "widens_without_receptor"].astype(float) > 0.5
    wb = B.loc[sh, "widens_without_receptor"].astype(float) > 0.5
    dd = (B.loc[sh, "first_changed_difference_time"] - A.loc[sh, "first_changed_difference_time"]).astype(float)
    agree.append(dict(pair=f"{a_} -> {b_}", shared_genes=len(sh),
                      direction_agree=round(float((wa == wb).mean()), 3),
                      first_day_diff_median=float(np.nanmedian(dd)),
                      share_second_later=round(float(np.mean(dd > 0)), 3),
                      share_same_day=round(float(np.mean(dd == 0)), 3),
                      share_second_earlier=round(float(np.mean(dd < 0)), 3)))
TA = pd.DataFrame(agree)
TA.to_csv(os.path.join(OUT, "joint_cross_layer_agreement.tsv"), sep="\t", index=False)
print("\n== gene-level agreement in the joint second-order call")
print(TA.to_string(index=False))
