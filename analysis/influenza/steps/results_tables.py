"""The tables behind the numbers of Results 5 and of the Supplementary Fig. 5 text. Reads only the
outputs of the earlier steps and, for the level of the features with a dated divergence, the data through load() of
fit_omics_layers.py. Runs no test.

Not interpreted: lymph node RNA of wild-type mice (first sampled day 3, on which two of the three 300 TCID50 lymph nodes were
contaminated with other tissue) and the effect modification test of lymph node RNA. Tables with a column `interpreted` or a
scope "interpreted" leave these two analyses out of ranges, sums and shares; the scope "all" keeps them.

Writes into summary/
  separate_by_layer.tsv            separate analysis per layer and genotype: features, tested, calls, shares
  ranges.tsv                       smallest and largest share of features with divergence per genotype
  persistence.tsv                  difference persistent, difference transient and undetermined among the features with divergence
  dated_divergences.tsv            every feature with the call began in (t_{k-1}, t_k], its level and the expression rule
  joint_vs_alone.tsv               divergence calls of the joint analysis against each layer alone on the same rows
  effect_modification.tsv          effect modification calls per layer, totals with and without the library-GC
                                   correction of IFNAR-KO lung RNA
  effect_modification_gc.tsv       lung RNA: each call before and after the correction (kept, lost, new) and how many
                                   sit on features with a pre-existing call or a day-1 change point in IFNAR-KO mice
  effect_modification_gc_features.tsv  lung RNA features with a peak later or peak earlier call before or after
  lags.tsv, lag_changes.tsv        the lag and the lag change of every layer in the analysis and in every variant
  layer_order.tsv                  order of one feature between lung RNA and lung protein
  constant_features.tsv            features dropped before each test, every analysis and variant
Usage: python results_tables.py (through run_influenza.py)"""
import os
import sys
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import flu_paths  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import fit_omics_layers as L  # noqa: E402

LAYERS_DIR, ATLAS_DIR, SENS, OUT = flu_paths.LAYERS_DIR, flu_paths.ATLAS_DIR, flu_paths.SENS, flu_paths.SUMMARY
LAYERS = ["lung_rna", "lung_protein", "blood_rna", "mln_rna", "lung_metab", "plasma_metab", "gut_species"]
JOINT = ["lung_protein", "lung_rna", "blood_rna", "lung_metab", "plasma_metab", "gut_species"]
GENOS = ["WT", "IFNAR_KO"]
NOT_INTERPRETED_FIRST = {("mln_rna", "WT")}
NOT_INTERPRETED_SECOND = {"mln_rna"}
RNA = ("lung_rna", "blood_rna", "mln_rna")
EXPRESSED_MIN = 1.0          # RNA: mean log2(CPM + 1) over the analysed samples of the genotype of at least 1
FLOOR_MAX = 2                # every layer: no value shared by more than two analysed samples of the genotype


def tsv(folder, name, **kw):
    return pd.read_csv(os.path.join(folder, name), sep="\t", low_memory=False, **kw)


def write(T, name):
    T.to_csv(os.path.join(OUT, name), sep="\t", index=False)
    print(f"\n== {name}")
    print(T.to_string(index=False, max_colwidth=60))


FIRST = {(l, g): tsv(ATLAS_DIR, f"ind_first_{l}_{g}.tsv", index_col=0) for l in LAYERS for g in GENOS}
SECOND = {l: tsv(ATLAS_DIR, f"ind_second_{l}.tsv", index_col=0) for l in LAYERS}
JFIRST = {g: tsv(ATLAS_DIR, f"joint_first_{g}.tsv", index_col=0) for g in GENOS}
LF = tsv(ATLAS_DIR, "layer_features.tsv").set_index("layer")
CFT = tsv(LAYERS_DIR, "constant_features.tsv")
DATA = {}


def data(l):
    if l not in DATA:
        files, lab_col = [(f, lc) for n, f, lc, _t in L.LAYERS if n == l][0]
        DATA[l] = L.load(files, lab_col)
    return DATA[l]


def ended(r):
    """Features with divergence whose difference is confirmed at none of the last two usable time points: no time
    point of that tail (one time point when the analysis has two) is listed in difference_time_call."""
    times = [c.split("@", 1)[1] for c in r.columns if c.startswith("difference@")]
    tail = set(times[-max(1, min(2, len(times) - 1)):])
    listed = r.difference_time_call.astype(str).map(lambda s: set(s.split(" at ", 1)[1].split(", ")) if " at " in s else set())
    return r.divergence_call.eq("divergence") & ~listed.map(lambda x: bool(x & tail))


# ------------------------------------------------------------------ separate analyses per layer and genotype
rows = []
for l in LAYERS:
    for g in GENOS:
        r = FIRST[(l, g)]
        cf = CFT[(CFT.analysis == "separate") & (CFT.layer == l) & (CFT.genotype == g)].iloc[0]
        assert cf.tested == len(r), (l, g)
        div = r.divergence_call.eq("divergence")
        gp, dt = r.difference_persistence_call.astype(str), r.divergence_time_call.astype(str)
        end = ended(r)
        rows.append(dict(
            layer=l, genotype=g, interpreted=(l, g) not in NOT_INTERPRETED_FIRST, features=int(cf.features),
            unmeasured=int(cf.unmeasured), constant=int(cf.constant), dropped=int(cf.dropped), tested=len(r),
            diverging=int(div.sum()), diverging_share_of_tested=float(div.mean()),
            pre_existing=int(r.pre_existing_call.eq("pre-existing").sum()),
            at_or_before_t1=int(dt.str.startswith("at or before").sum()),
            dated_divergence=int(dt.str.startswith("began in").sum()),
            difference_persistent=int((gp == "difference persistent").sum()), difference_transient=int((gp == "difference transient").sum()),
            difference_undetermined=int((gp == "undetermined").sum()),
            ended_by_first_significance=int(end.sum()),
            ended_difference_transient=int((end & (gp == "difference transient")).sum()),
            ended_difference_persistent=int((end & (gp == "difference persistent")).sum()),
            ended_undetermined=int((end & (gp == "undetermined")).sum())))
SEP = pd.DataFrame(rows)
assert (SEP.difference_persistent + SEP.difference_transient + SEP.difference_undetermined == SEP.diverging).all()
write(SEP, "separate_by_layer.tsv")

rows, prow = [], []
for g in GENOS:
    for scope in ("all", "interpreted"):
        s = SEP[(SEP.genotype == g) & (SEP.interpreted | (scope == "all"))]
        lo, hi = s.loc[s.diverging_share_of_tested.idxmin()], s.loc[s.diverging_share_of_tested.idxmax()]
        rows.append(dict(genotype=g, scope=scope, layers=len(s), smallest_share=lo.diverging_share_of_tested,
                         smallest_layer=lo.layer, largest_share=hi.diverging_share_of_tested, largest_layer=hi.layer,
                         diverging=int(s.diverging.sum()), tested=int(s.tested.sum()),
                         layers_with_divergence=int((s.diverging > 0).sum())))
        dec = int(s.difference_persistent.sum() + s.difference_transient.sum())
        prow.append(dict(genotype=g, scope=scope, diverging=int(s.diverging.sum()), decided=dec,
                         difference_persistent=int(s.difference_persistent.sum()), difference_transient=int(s.difference_transient.sum()),
                         difference_persistent_share_of_decided=s.difference_persistent.sum() / dec,
                         undetermined=int(s.difference_undetermined.sum()),
                         undetermined_share_of_diverging=s.difference_undetermined.sum() / s.diverging.sum(),
                         pre_existing=int(s.pre_existing.sum()), at_or_before_t1=int(s.at_or_before_t1.sum()),
                         dated_divergence=int(s.dated_divergence.sum())))
write(pd.DataFrame(rows), "ranges.tsv")
write(pd.DataFrame(prow), "persistence.tsv")

# ------------------------------------------------------------------ dated divergences and where they sit
GC1 = tsv(SENS, "gc_calls_first_lung_rna_IFNAR_KO.tsv", index_col=0)
rows = []
for analysis, results in (("separate", FIRST), ("joint", {(None, g): JFIRST[g] for g in GENOS})):
    for (l0, g), r in results.items():
        hit = r[r.divergence_time_call.astype(str).str.startswith("began in")]
        for fid, x in hit.iterrows():
            l = l0 if analysis == "separate" else x.layer
            fid0 = fid if analysis == "separate" else fid.split(":", 1)[1]
            V, m, _lab = data(l)
            mg = m[m.genotype == g]
            v = V.loc[V.index.astype(str) == str(fid0), mg.index].iloc[0].astype(float)
            cellmean = v.groupby([mg.dose_str.values, mg.day.values]).mean()
            sep = FIRST[(l, g)]
            means = data(l)[0].loc[sep.index, mg.index].mean(axis=1) if analysis == "separate" else None
            row = dict(analysis=analysis, layer=l, genotype=g,
                       interpreted=(l, g) not in NOT_INTERPRETED_FIRST, feature_id=fid0, label=x.label,
                       call=x.divergence_time_call, divergence_time_q=x.divergence_time_q,
                       divergence_screen_q=x.divergence_screen_q,
                       difference_time_call=x.difference_time_call, pre_existing_call=x.pre_existing_call,
                       difference_persistence_call=x.difference_persistence_call, max_abs_difference=x.max_abs_difference,
                       mean_value=float(v.mean()), smallest_value=float(v.min()), largest_value=float(v.max()),
                       smallest_group_mean=float(cellmean.min()), largest_group_mean=float(cellmean.max()),
                       samples_without_value=int(v.isna().sum()), samples_at_zero=int((v == 0).sum()),
                       samples_at_the_most_frequent_value=int(v.round(9).value_counts().iloc[0]),
                       most_frequent_value=float(v.round(9).value_counts().index[0]),
                       share_of_tested_features_with_lower_mean=(float((means < v.mean()).mean())
                                                                 if means is not None else np.nan))
            no_floor = bool(v.notna().all() and row["samples_at_the_most_frequent_value"] <= FLOOR_MAX)
            row["expressed"] = bool(no_floor and (v.mean() >= EXPRESSED_MIN if l in RNA else True))
            row["expression_rule"] = (f"a value in every analysed sample of the genotype and no value shared by more "
                                      f"than {FLOOR_MAX} samples"
                                      + (f"; mean log2(CPM + 1) of the genotype >= {EXPRESSED_MIN:g}" if l in RNA else ""))
            row["call_after_gc_correction"] = (GC1.divergence_time_call.get(fid0, "not in the corrected analysis")
                                               if (analysis, l, g) == ("separate", "lung_rna", "IFNAR_KO") else "")
            rows.append(row)
DD = pd.DataFrame(rows).sort_values(["analysis", "layer", "genotype", "divergence_time_q"], ascending=[False, True, True, True])
write(DD, "dated_divergences.tsv")

# ------------------------------------------------------------------ joint against each layer alone
G = tsv(ATLAS_DIR, "joint_vs_alone_calls.tsv")
G["alone"], G["joint"] = G.alone_only + G.both, G.joint_only + G.both
G["lost_share_of_alone"] = G.alone_only / G.alone
G["gained_share_of_joint"] = G.joint_only / G.joint
tot = G.groupby("genotype", sort=False)[["joint_only", "alone_only", "both", "alone", "joint"]].sum().reset_index()
tot.insert(0, "layer", "total")
tot["lost_share_of_alone"], tot["gained_share_of_joint"] = tot.alone_only / tot.alone, tot.joint_only / tot.joint
G = pd.concat([G, tot], ignore_index=True)
for c, t in (("joint_only", "share_of_all_gained"), ("alone_only", "share_of_all_lost")):
    G[t] = [x / tot.set_index("genotype").at[g, c] for x, g in zip(G[c], G.genotype)]
for g in GENOS:
    assert tot.set_index("genotype").at[g, "joint"] == int(JFIRST[g].divergence_call.eq("divergence").sum())
write(G, "joint_vs_alone.tsv")

# ------------------------------------------------------------------ effect modification
GC2 = tsv(SENS, "gc_calls_second_lung_rna.tsv", index_col=0)


def em_counts(r):
    return dict(tested=len(r), difference_changed=int(r.difference_changed_call.eq("difference changed").sum()),
                size_changed=int(r.size_changed_call.eq("size changed").sum()),
                peak_later=int(r.peak_time_call.eq("peak later").sum()),
                peak_earlier=int(r.peak_time_call.eq("peak earlier").sum()))


rows = [dict(layer=l, library_gc_correction="none", interpreted=l not in NOT_INTERPRETED_SECOND, **em_counts(SECOND[l]))
        for l in LAYERS]
rows.append(dict(layer="lung_rna", library_gc_correction="IFNAR-KO lung RNA corrected", interpreted=True, **em_counts(GC2)))
EM = pd.DataFrame(rows)
EM["peak_later_or_earlier"] = EM.peak_later + EM.peak_earlier
num = ["tested", "difference_changed", "size_changed", "peak_later", "peak_earlier", "peak_later_or_earlier"]
unc, cor = EM[EM.library_gc_correction == "none"], EM[(EM.layer != "lung_rna") | (EM.library_gc_correction != "none")]
tots = []
for label, T_, gc in (("total, seven layers", unc, "none"), ("total, interpreted layers", unc[unc.interpreted], "none"),
                      ("total, seven layers", cor, "IFNAR-KO lung RNA corrected"),
                      ("total, interpreted layers", cor[cor.interpreted], "IFNAR-KO lung RNA corrected")):
    tots.append(dict(layer=label, library_gc_correction=gc, interpreted=True, **T_[num].sum().astype(int).to_dict()))
EM = pd.concat([EM, pd.DataFrame(tots)], ignore_index=True)
write(EM, "effect_modification.tsv")

A, B = SECOND["lung_rna"], GC2
KO = FIRST[("lung_rna", "IFNAR_KO")]
pre = KO.index[KO.pre_existing_call.eq("pre-existing")]
day1 = KO.index[(KO.divergence_screen_q < 0.05) & (KO.divergence_change_point == 1)]
SETS = [("difference changed", "difference_changed_call", ["difference changed"]),
        ("size changed", "size_changed_call", ["size changed"]),
        ("peak later", "peak_time_call", ["peak later"]), ("peak earlier", "peak_time_call", ["peak earlier"]),
        ("peak later or peak earlier", "peak_time_call", ["peak later", "peak earlier"])]
rows = []
for label, col, calls in SETS:
    a, b = A.index[A[col].isin(calls)], B.index[B[col].isin(calls)]
    kept_any = a.intersection(b)
    same = [i for i in kept_any if A.at[i, col] == B.at[i, col]]
    lost = a.difference(pd.Index(same))
    rows.append(dict(call=label, without_correction=len(a), with_correction=len(b), same_call_in_both=len(same),
                     lost_with_correction=len(lost), new_with_correction=len(b.difference(pd.Index(same))),
                     without_correction_on_ko_pre_existing=len(a.intersection(pre)),
                     without_correction_on_ko_day1_change_point=len(a.intersection(day1)),
                     lost_on_ko_pre_existing=len(lost.intersection(pre)),
                     tested_without_correction=len(A), tested_with_correction=len(B)))
write(pd.DataFrame(rows), "effect_modification_gc.tsv")
peak = ["peak later", "peak earlier"]
ids = A.index[A.peak_time_call.isin(peak)].union(B.index[B.peak_time_call.isin(peak)])
F = pd.DataFrame(dict(
    label=A.label.reindex(ids).fillna(B.label.reindex(ids)),
    peak_time_call=A.peak_time_call.reindex(ids), peak_time_q=A.peak_time_q.reindex(ids),
    difference_changed_call=A.difference_changed_call.reindex(ids), size_changed_call=A.size_changed_call.reindex(ids),
    peak_time_call_corrected=B.peak_time_call.reindex(ids), peak_time_q_corrected=B.peak_time_q.reindex(ids),
    difference_changed_call_corrected=B.difference_changed_call.reindex(ids),
    size_changed_call_corrected=B.size_changed_call.reindex(ids),
    ko_pre_existing_call=KO.pre_existing_call.reindex(ids), ko_change_point=KO.divergence_change_point.reindex(ids),
    ko_divergence_screen_q=KO.divergence_screen_q.reindex(ids),
    wt_pre_existing_call=FIRST[("lung_rna", "WT")].pre_existing_call.reindex(ids)))
F.insert(0, "feature_id", ids)
F["same_peak_call_with_correction"] = F.peak_time_call.isin(peak) & (F.peak_time_call == F.peak_time_call_corrected)
F["ko_day1_change_point"] = (F.ko_divergence_screen_q < 0.05) & (F.ko_change_point == 1)
F.to_csv(os.path.join(OUT, "effect_modification_gc_features.tsv"), sep="\t", index=False)
print(f"\n== effect_modification_gc_features.tsv: {len(F)} features")

# ------------------------------------------------------------------ lags and lag changes, analysis and variants
VNAME = {"all": "", "both": "; day-1 change points removed in both layers",
         "reference_only": "; day-1 change points removed in lung RNA only",
         "tested_only": "; day-1 change points removed in the tested layer only",
         "half_both": "; day-1 half-peak times removed in both layers",
         "half_reference_only": "; day-1 half-peak times removed in lung RNA only",
         "half_tested_only": "; day-1 half-peak times removed in the tested layer only"}
D1, D1C = tsv(SENS, "lag_day1_variants.tsv"), tsv(SENS, "lag_change_day1_variants.tsv")
GL, GLC = tsv(SENS, "gc_joint_lags.tsv"), tsv(SENS, "gc_joint_lag_change.tsv")
N1, N1C = tsv(SENS, "noday1_lags.tsv"), tsv(SENS, "noday1_lag_change.tsv")
SRC = {"gc_adjusted": "IFNAR-KO lung RNA corrected for library GC",
       "splice_adjusted": "IFNAR-KO lung RNA corrected for the spliced-read share"}
lag_cols = ["genotype", "layer", "n_reference_used", "n_layer_used", "lag", "lag_lo", "lag_hi", "margin", "lag_p",
            "lag_q", "lag_call", "detectability_ratio", "guard_used", "lag_p_hl_only", "lag_q_hl_only",
            "lag_p_with_guard", "lag_q_with_guard", "lag_call_with_guard", "matched_lag", "matched_lag_lo",
            "matched_lag_hi", "matched_lag_p"]
chg_cols = ["layer", "lag_WT", "lag_KO", "lag_difference", "lag_difference_lo", "lag_difference_hi", "margin",
            "n_features_min", "lag_changed_p", "lag_changed_q",
            "lag_changed_call", "detectability_ratio_change", "guard_used", "lag_changed_p_hl_only",
            "lag_changed_q_hl_only", "lag_changed_p_with_guard", "lag_changed_q_with_guard", "lag_changed_call_with_guard",
            "matched_lag_WT", "matched_lag_KO", "matched_lag_difference"]
parts, cparts = [], []
for T_, C_, name in ((D1, D1C, "analysis"), (GL, GLC, None)):
    for (src, v), x in T_.groupby(["source", "variant"], sort=False):
        parts.append(x[lag_cols].assign(variant=(name or SRC[src]) + VNAME[v]))
    for (src, v), x in C_.groupby(["source", "variant"], sort=False):
        cparts.append(x[chg_cols].assign(variant=(name or SRC[src]) + VNAME[v]))
for way, text in (("after_zscore", "day-1 samples removed from every layer (joint matrix of the analysis)"),
                  ("before_zscore", "day-1 samples removed from every layer before the z-score")):
    parts.append(N1[N1.day1_removed == way][lag_cols].assign(variant=text))
    cparts.append(N1C[N1C.day1_removed == way][chg_cols].assign(variant=text))
LAGS = pd.concat(parts, ignore_index=True)
CHGS = pd.concat(cparts, ignore_index=True)
LAGS = LAGS[["variant"] + lag_cols]
CHGS = CHGS[["variant"] + chg_cols]
# the rows "analysis" equal the tables of the analysis
for g in GENOS:
    a = tsv(ATLAS_DIR, f"layer_lag_{g}.tsv").set_index("layer")
    b = LAGS[(LAGS.variant == "analysis") & (LAGS.genotype == g)].set_index("layer")
    assert np.allclose(a.lag.reindex(b.index), b.lag) and (a.lag_call.reindex(b.index) == b.lag_call).all()
    assert np.allclose(a.lag_q.reindex(b.index), b.lag_q)
a = tsv(ATLAS_DIR, "joint_lag_difference.tsv").set_index("layer")
b = CHGS[CHGS.variant == "analysis"].set_index("layer")
assert np.allclose(a.lag_difference.reindex(b.index), b.lag_difference)
assert np.allclose(a.lag_changed_q.reindex(b.index), b.lag_changed_q, equal_nan=True)
assert (a.lag_changed_call.reindex(b.index) == b.lag_changed_call).all()
write(LAGS, "lags.tsv")
write(CHGS, "lag_changes.tsv")

# ------------------------------------------------------------------ layer order
LO = tsv(ATLAS_DIR, "layer_order_summary.tsv")
write(LO, "layer_order.tsv")

# ------------------------------------------------------------------ features dropped before each test
parts = [CFT.assign(table="layers/constant_features.tsv"),
         tsv(LAYERS_DIR, "layer_order_constant_features.tsv").assign(table="layers/layer_order_constant_features.tsv"),
         tsv(SENS, "gc_constant_features.tsv").assign(table="sensitivity/gc_constant_features.tsv"),
         tsv(SENS, "noday1_constant_features.tsv").assign(table="sensitivity/noday1_constant_features.tsv")]
write(pd.concat(parts, ignore_index=True), "constant_features.tsv")
