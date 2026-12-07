"""Results 5 genotype shifts of the change points, on the six-layer joint call
(layers/joint_first_{WT,IFNAR_KO}.tsv). Two checks.

  (a)  own-genotype shift: IFNAR-KO minus WT change points of one layer (lung RNA included), no shared clock. The
       Hodges-Lehmann shift of test_lag_between_layers (each change point spread over the sampling interval that ends at it,
       exact over all pairs) between the two genotypes, the screened features of each (divergence_screen_q < 0.05, a
       change point), 2,000 independent resamples of each genotype's features at seed 11, and the tests of
       test_lag_change on the draws: lag_changed_call reads "lag changed" when the adjusted P of the two-sided test
       beyond the one-day margin (lag_changed_q) is below 0.05; the P values of the two one-sided tests of
       equivalence (lag_unchanged_lower_p, lag_unchanged_upper_p, lag_unchanged_p) are written beside it (read as
       shift changed / unchanged).
  (b)  the KO-minus-WT difference of each layer's lag behind lung RNA with the features whose change point sits on the
       left-censored first sampled day dropped from both genotypes and both layers: kudirect.test_lag_change with
       its defaults (half-peak time) on the tables with the times of those features removed (2,000 resamples, seed
       20261012, as joint_lag_difference.py).
Writes layers/joint_genotype_shift.tsv. Usage: python joint_genotype_shift.py"""
import os
import sys

import numpy as np
import pandas as pd

import flu_paths  # noqa: E402
import kudirect  # noqa: E402
from kudirect.layers import _hl_interval, _widths  # noqa: E402

OUT = flu_paths.LAYERS_DIR
DAYS = np.arange(1, 8)                            # sampled days, passed as times
GENOS = ("WT", "IFNAR_KO")
REF = "lung_rna"
LAYERS = ("lung_protein", "blood_rna", "lung_metab", "plasma_metab", "gut_species")
MARGIN, ALPHA, B, SEED = 1.0, 0.05, 2000, 11
W = _widths(DAYS.astype(float))

J = {g: pd.read_pickle(os.path.join(OUT, f"joint_first_{g}.pkl")) for g in GENOS}


def change_points(g, layer):
    r = J[g]
    s = (r.divergence_screen_q < 0.05) & r.divergence_change_point.notna() & (r.layer == layer)
    return r.loc[s, "divergence_change_point"].to_numpy(float)


def verdict(draws, margin=MARGIN):
    """The tests of test_lag_change on the bootstrap draws of a difference."""
    n = draws.size
    p_low = (np.sum(draws <= -margin) + 1) / (n + 1)
    p_high = (np.sum(draws >= margin) + 1) / (n + 1)
    p_beyond = min((np.sum(draws < margin) + 1) / (n + 1), (np.sum(draws > -margin) + 1) / (n + 1))
    lo, hi = (float(x) for x in np.quantile(draws, [0.025, 0.975]))
    # the test of lag_changed_call, twice the smaller one-sided P beyond the margin (a draw
    # on the margin counting for the null); BH across the layers and the call are added below
    p_change = min(1.0, 2.0 * min((np.sum(draws <= margin) + 1) / (n + 1), (np.sum(draws >= -margin) + 1) / (n + 1)))
    return dict(lag_difference_lo=lo, lag_difference_hi=hi, lag_unchanged_lower_p=float(p_low),
                lag_unchanged_upper_p=float(p_high), lag_unchanged_p=float(max(p_low, p_high)),
                lag_changed_unguarded_p=float(p_beyond), lag_changed_p=float(p_change))


rows = []
for layer in (REF,) + LAYERS:
    v = {g: change_points(g, layer) for g in GENOS}
    (va, ca), (vb, cb) = (np.unique(v[g], return_counts=True) for g in GENOS)
    point = float(_hl_interval(va, ca, vb, cb, W)[0])
    rng = np.random.default_rng(SEED)
    draws = _hl_interval(va, rng.multinomial(int(ca.sum()), ca / ca.sum(), size=B),
                         vb, rng.multinomial(int(cb.sum()), cb / cb.sum(), size=B), W)
    rows.append(dict(check="own-genotype change-point shift (KO - WT)", layer=layer, n_WT=v["WT"].size,
                     n_KO=v["IFNAR_KO"].size, share_day1_WT=round(float(np.mean(v["WT"] == 1)), 3),
                     share_day1_KO=round(float(np.mean(v["IFNAR_KO"] == 1)), 3), value=point,
                     **verdict(draws[np.isfinite(draws)])))
    if min(v["WT"].size, v["IFNAR_KO"].size) < 10:                  # min_features of test_lag_change
        rows[-1]["lag_changed_p"] = np.nan
from kudirect.extra import bh  # noqa: E402
_q = bh(np.array([r_["lag_changed_p"] for r_ in rows], float))
for r_, q_ in zip(rows, _q):
    r_["lag_changed_q"] = q_
    r_["lag_changed_call"] = "not tested" if not np.isfinite(q_) else ("lag changed" if q_ < ALPHA else "not significant")

Jd = {}
for g in GENOS:                                   # day-1 change points removed from both genotypes and every layer
    r = J[g].copy()
    r.loc[r.divergence_change_point == DAYS[0], ["divergence_change_point", "half_peak_time"]] = np.nan   # the lag test reads half_peak_time
    Jd[g] = r
LD = kudirect.test_lag_change(Jd["WT"], Jd["IFNAR_KO"], REF, layer_a=Jd["WT"].layer, layer_b=Jd["IFNAR_KO"].layer,
                              fdr=0.05, n_boot=2000, seed=20261012, times=DAYS)   # seed: the package default, written out
assert LD.attrs["time_estimate"] == "half_peak_time" and not LD.attrs["time_fallback"]
for _, x in LD.iterrows():
    # the call of the two-sided test beyond the margin, as on the rows of check (a) ("lag unchanged*", the result of the
    # equivalence test, reads "not significant" here; its P value is lag_unchanged_p)
    call = "not significant" if x.lag_changed_call == "lag unchanged*" else x.lag_changed_call
    rows.append(dict(check="lag difference behind lung RNA, day-1 change points dropped both sides", layer=x.layer,
                     n_WT=int(((Jd["WT"].divergence_screen_q < 0.05) & Jd["WT"].half_peak_time.notna()
                               & (Jd["WT"].layer == x.layer)).sum()),
                     n_KO=int(((Jd["IFNAR_KO"].divergence_screen_q < 0.05) & Jd["IFNAR_KO"].half_peak_time.notna()
                               & (Jd["IFNAR_KO"].layer == x.layer)).sum()),
                     share_day1_WT=0.0, share_day1_KO=0.0, value=x.lag_difference, lag_WT=x.lag_a, lag_KO=x.lag_b,
                     lag_difference_lo=x.lag_difference_lo, lag_difference_hi=x.lag_difference_hi,
                     lag_unchanged_lower_p=x.lag_unchanged_lower_p, lag_unchanged_upper_p=x.lag_unchanged_upper_p,
                     lag_unchanged_p=x.lag_unchanged_p, lag_changed_unguarded_p=x.lag_changed_unguarded_p,
                     lag_changed_p=x.lag_changed_p, lag_changed_q=x.lag_changed_q, lag_changed_call=call))
T = pd.DataFrame(rows)
T.to_csv(os.path.join(OUT, "joint_genotype_shift.tsv"), sep="\t", index=False)
pd.set_option("display.width", 260)
print(T.round(4).to_string(index=False))
