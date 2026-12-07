"""Lag behind lung RNA and lag change with the day-1 variants, through the public functions of the package.

The lag tests read the half-peak time of the difference (column half_peak_time, the default of the package). A variant of the
day-1 rule sets the time of a feature to missing:
  all               nothing dropped
  both              features whose change point (divergence_change_point) is on the first sampled day, in the reference layer and in the
                    tested layers (check (b) of joint_genotype_shift.py)
  reference_only    the same features in the reference layer (lung RNA) only
  tested_only       the same features in the tested layers only
  half_both, half_reference_only, half_tested_only
                    as the three variants above, for the features whose half-peak time (half_peak_time) is on the first
                    sampled day
"""
import warnings
import numpy as np
import pandas as pd
import kudirect
from kudirect.extra import matched_layer_lag

DAYS = np.arange(1, 8)
REF = "lung_rna"
TIME = "half_peak_time"                          # the time the lag tests of the package read
CP = "divergence_change_point"                   # the change point
VARIANTS = ("all", "both", "reference_only", "tested_only", "half_both", "half_reference_only", "half_tested_only")
LAYERS = ("lung_protein", "blood_rna", "lung_metab", "plasma_metab", "gut_species")


def mask(r, variant, days=DAYS):
    """The table with the times of the features of a variant set to missing (half_peak_time and divergence_change_point)."""
    r = r.copy()
    if variant == "all":
        return r
    d1 = r[TIME if variant.startswith("half_") else CP] == days[0]
    side = variant.replace("half_", "")
    if side == "reference_only":
        d1 = d1 & (r.layer == REF)
    elif side == "tested_only":
        d1 = d1 & (r.layer != REF)
    elif side != "both":
        raise ValueError(variant)
    r.loc[d1, [TIME, CP]] = np.nan
    return r


def screened(r, timing=CP):
    """Features past the screen with a time; by default with a change point (the day tables of the change points)."""
    return (r.divergence_screen_q < 0.05) & r[timing].notna()


def lag_table(r, genotype, source, n_boot=300, seed=0, days=DAYS, variants=VARIANTS):
    rows = []
    s0 = screened(r, TIME)
    kw = dict(reference_layer=REF, n_boot=n_boot, seed=seed, fdr=0.05, times=days)
    for v in variants:
        rr = mask(r, v, days)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            LL = kudirect.test_lag_between_layers(rr, layer=rr.layer, **kw)                  # the defaults of the package
            LH = kudirect.test_lag_between_layers(rr, layer=rr.layer, matched=False, **kw)   # the lags alone
            LG = kudirect.test_lag_between_layers(rr, layer=rr.layer, matched=True, **kw)    # with the guard
            LM = matched_layer_lag(rr, reference_layer=REF, layer=rr.layer, time_estimate=TIME, n_boot=n_boot,
                                   seed=seed, fdr=0.05, times=days)
        assert LL.attrs["time_estimate"] == TIME and not LL.attrs["time_fallback"], LL.attrs
        LH, LG, LM = LH.set_index("layer"), LG.set_index("layer"), LM.set_index("layer")
        n_reference0 = int((s0 & (r.layer == REF)).sum())
        for _, x in LL.iterrows():
            n0 = int((s0 & (r.layer == x.layer)).sum())
            rows.append(dict(source=source, genotype=genotype, time_estimate=TIME, variant=v, layer=x.layer,
                             n_reference_all=n_reference0, n_reference_used=int(x.n_reference_features),
                             reference_dropped=n_reference0 - int(x.n_reference_features),
                             reference_dropped_share=round((n_reference0 - int(x.n_reference_features)) / n_reference0, 4),
                             n_layer_all=n0, n_layer_used=int(x.n_features), layer_dropped=n0 - int(x.n_features),
                             layer_dropped_share=round((n0 - int(x.n_features)) / n0, 4) if n0 else np.nan,
                             lag=x.lag, lag_lo=x.lag_lo, lag_hi=x.lag_hi, margin=x.lag_margin,
                             lag_p=x.lag_p, lag_q=x.lag_q, lag_call=x.lag_call,
                             detectability_ratio=x.lag_detectability_ratio, guard_used=bool(x.lag_matched),
                             lag_p_hl_only=LH.loc[x.layer, "lag_p"],
                             lag_q_hl_only=LH.loc[x.layer, "lag_q"],
                             lag_p_with_guard=LG.loc[x.layer, "lag_p"],
                             lag_q_with_guard=LG.loc[x.layer, "lag_q"],
                             lag_call_with_guard=LG.loc[x.layer, "lag_call"],
                             matched_lag=LM.loc[x.layer, "lag"], matched_lag_lo=LM.loc[x.layer, "lag_lo"],
                             matched_lag_hi=LM.loc[x.layer, "lag_hi"], matched_lag_p=LM.loc[x.layer, "lag_p"],
                             n_boot=n_boot, seed=seed))
    return pd.DataFrame(rows)


def lagchange_table(ra, rb, source, n_boot=2000, seed=20261012, days=DAYS, variants=VARIANTS):
    rows = []
    for v in variants:
        a, b = mask(ra, v, days), mask(rb, v, days)
        kw = dict(reference_layer=REF, layer_a=a.layer, layer_b=b.layer, fdr=0.05, n_boot=n_boot, seed=seed, times=days)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            T = kudirect.test_lag_change(a, b, **kw)                                  # the defaults of the package
            H = kudirect.test_lag_change(a, b, matched=False, **kw).set_index("layer")   # the lags alone
            G = kudirect.test_lag_change(a, b, matched=True, **kw).set_index("layer")    # with the guard
            M = {tag: matched_layer_lag(res, reference_layer=REF, layer=res.layer, time_estimate=TIME, n_boot=300,
                                        seed=0, fdr=0.05, times=days).set_index("layer")
                 for tag, res in (("a", a), ("b", b))}
        assert T.attrs["time_estimate"] == TIME and not T.attrs["time_fallback"], T.attrs
        for _, x in T.iterrows():
            ma, mb = (float(M[tag].loc[x.layer, "lag"]) for tag in ("a", "b"))
            rows.append(dict(source=source, time_estimate=TIME, variant=v, layer=x.layer, lag_WT=x.lag_a, lag_KO=x.lag_b,
                             lag_difference=x.lag_difference, lag_difference_lo=x.lag_difference_lo,
                             lag_difference_hi=x.lag_difference_hi, margin=x.lag_margin,
                             n_features_min=int(x.n_features_min),
                             lag_changed_p=x.lag_changed_p, lag_changed_q=x.lag_changed_q,
                             lag_changed_call=x.lag_changed_call, lag_unchanged_p=x.lag_unchanged_p,
                             detectability_ratio_change=x.lag_detectability_ratio_change, guard_used=bool(x.lag_matched),
                             lag_changed_p_hl_only=H.loc[x.layer, "lag_changed_p"],
                             lag_changed_q_hl_only=H.loc[x.layer, "lag_changed_q"],
                             lag_changed_p_with_guard=G.loc[x.layer, "lag_changed_p"],
                             lag_changed_q_with_guard=G.loc[x.layer, "lag_changed_q"],
                             lag_changed_call_with_guard=G.loc[x.layer, "lag_changed_call"],
                             matched_lag_WT=ma, matched_lag_KO=mb, matched_lag_difference=mb - ma,
                             n_boot=n_boot, seed=seed))
    return pd.DataFrame(rows)
