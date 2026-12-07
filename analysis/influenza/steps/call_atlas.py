"""Call atlas: call counts of the 15 kuDIRECT values on the influenza experiment and the strongest lung example of
each value. Reads only the results of atlas/ (fit_atlas.py, extra_q_values.py, peak_sign.py) and the sample tables
through load() of fit_omics_layers.py.

Writes
  atlas/call_counts_long.tsv   one row per value, call, unit, analysis, layer and genotype (and the totals)
  atlas/call_counts.tsv        the same as one row per value, call and unit with one column per layer|genotype
  atlas/call_counts_detail.tsv the time-carrying calls by their time (began in (1, 2], ...)
  atlas/call_counts_testable_both.tsv  per layer, the features testable for both peak time and size (both the
                               peak-time test and the size test of the effect modification test ran) and, among
                               them, those with peak later or peak earlier and those with size changed (Fig. 5b,
                               Supplementary Fig. 5); column interpreted, totals over all and over interpreted layers
  atlas/examples.tsv           the strongest example of each value (the driver keeps it as examples_lung.tsv; step
                               s12, select_examples.py, writes the examples of the figure)
  atlas/design_mice.tsv        mice per genotype, dose and day (union over the seven layers after QC)
  atlas/layer_features.tsv     features per layer in the separate and in the joint analysis
Usage: python call_atlas.py

Example rule. Candidates: the features (layers, gene pairs) with a significant call of the value in every layer and
genotype of the analysis, except lymph node RNA in wild-type mice for first-order values (no day 1 and day 2 samples, so its
first sampled time is day 3) and lymph node RNA for the effect modification values (its second-order analysis is marked
"not interpreted").
  1. A feature with a significant pre-existing difference (in that genotype; in either genotype for the effect
     modification values and the layer order across genotypes) is the example of no value other than pre-existing
     difference.
  2. Divergence time takes the dated call began in (t_{k-1}, t_k]: expressed features only where there are any
     (expressed()), and the candidates of IFNAR-KO lung RNA are set aside when candidates of other layers or genotypes
     remain. It falls back to at or before t_1 only when no feature has the dated call.
  3. Peak time of the difference changed: the difference has the same sign in both genotypes at their peaks
     (peak_sign.py) and neither aligned difference crosses to the opposite sign by more than 25% of its own peak.
  4. Lung RNA or lung protein for every value with a significant lung call after the other rules, and no gene in more
     than two example panels (values taken in the order of Supplementary Table 1).
  5. Time points with a difference: features with 3 to 5 contiguous confirmed time points without t_1 (Ifit3 left
     out). Pre-existing difference: features whose largest |difference| over the later days lies within a factor of 2
     of |difference| at t_1 and whose difference keeps the sign of t_1 on every later day. Their difference curves are
     written in the column curve.
  6. Among the candidates left: for difference at t and changed difference at t the most confirmed time points first;
     then the smallest q (or P) of the value's test. Within a factor of 2 of the smallest q a lung RNA or lung protein
     feature with a gene name is preferred, otherwise a feature with a gene or species name over an unnamed ID. Equal
     q values (relative difference below 1e-9) are broken by the larger effect (max_abs_difference first order,
     max_abs_changed_difference second order, |difference| of the lags; layer order
     |change_point_b - change_point_a| and then the weaker screen evidence of its RNA and protein features), then by
     the feature id.
A value without a significant candidate takes the feature with the smallest q of the value's test (status
"not significant").
"""
import os
import re
import sys

import numpy as np
import pandas as pd

import flu_paths  # noqa: E402
OUT = flu_paths.ATLAS_DIR
PKL = os.path.join(OUT, "pkl")
LAYERS = ["lung_rna", "lung_protein", "blood_rna", "mln_rna", "lung_metab", "plasma_metab", "gut_species"]
JOINT_LAYERS = ["lung_protein", "lung_rna", "blood_rna", "lung_metab", "plasma_metab", "gut_species"]
GENOS = ["WT", "IFNAR_KO"]
ALPHA = 0.05

# A feature with no value in any
# analysed sample of a genotype (load() of fit_omics_layers.py: days 1 to 7, both doses, QC exclusions) was never measured in that
# genotype. The package gives it the call "not significant" (screen P = 1). The counts leave it out of that genotype, so that
# every first-order column counts the features measured in its genotype, and the effect modification counts leave out every
# feature not measured in both genotypes. Only the lung and plasma metabolome have such features. layer_features.tsv gives the
# features measured per genotype (features_WT, features_IFNAR_KO) and in both (features_both); `features` stays the union.
import fit_omics_layers as L    # noqa: E402  (its import writes nothing; layers/ exists)
_LAYER_DATA = {}


def layer_data(name):
    """(values, sample table, labels) of one layer through load() of fit_omics_layers.py, read once."""
    if name not in _LAYER_DATA:
        files, lab_col = [(f, lc) for n, f, lc, _t in L.LAYERS if n == name][0]
        _LAYER_DATA[name] = L.load(files, lab_col)
    return _LAYER_DATA[name]


MEASURED = {}
for _l in LAYERS:
    _V, _m, _lab = layer_data(_l)
    for _g in GENOS:
        _X = _V[_m.index[_m.genotype == _g]].to_numpy(float)
        MEASURED[(_l, _g)] = pd.Series(np.isfinite(_X).any(axis=1), index=_V.index.astype(str))
    MEASURED[(_l, "both")] = MEASURED[(_l, "WT")] & MEASURED[(_l, "IFNAR_KO")]


def measured_only(r, a, mask):
    """The rows of a result (and the per-row arrays of its attrs) of the features measured according to `mask`."""
    keep = mask.reindex(r.index.astype(str))
    assert keep.notna().all(), "every result row is a feature of the layer"
    keep = keep.to_numpy(bool)
    a2 = dict(a)
    for k_ in ("confirmed_time_points", "screened"):
        if k_ in a2 and a2[k_] is not None:
            arr = np.asarray(a2[k_])
            assert arr.shape[0] == len(r), (k_, arr.shape, len(r))
            a2[k_] = arr[keep]
    return r[keep], a2


RNA_LAYERS = ("lung_rna", "blood_rna", "mln_rna")
EXPRESSED_MIN = 1.0
FLOOR_MAX = 2


def expressed(l, g, fid):
    """Is the feature expressed in the genotype (rule 2 of the examples)? A value in every analysed sample of the genotype,
    no value shared by more than FLOOR_MAX of those samples (the feature does not sit at a floor: zero reads, or the
    value filled in for a metabolite below detection) and, for RNA layers, a mean log2(CPM + 1) of at least
    EXPRESSED_MIN."""
    V, m, _lab = layer_data(l)
    x = V.loc[fid, m.index[m.genotype == g]].astype(float)
    if x.isna().any() or int(x.round(9).value_counts().iloc[0]) > FLOOR_MAX:
        return False
    return bool(x.mean() >= EXPRESSED_MIN) if l in RNA_LAYERS else True


UNMEASURED = []
for (_l, _g), _s in MEASURED.items():
    if _g != "both" and (~_s).any():
        UNMEASURED.append(dict(layer=_l, genotype=_g, features=len(_s), measured=int(_s.sum()), left_out=int((~_s).sum())))
for _l in LAYERS:
    _s = MEASURED[(_l, "both")]
    if (~_s).any():
        UNMEASURED.append(dict(layer=_l, genotype="WT vs IFNAR_KO", features=len(_s), measured=int(_s.sum()), left_out=int((~_s).sum())))


def load(stem):
    r = pd.read_pickle(os.path.join(PKL, stem + ".pkl"))
    a = dict(r.attrs)
    r = r.copy(); r.attrs = {}
    return r, a


FIRST = {(l, g): load(f"ind_first_{l}_{g}") for l in LAYERS for g in GENOS}
SECOND = {l: load(f"ind_second_{l}") for l in LAYERS}
for (l, g), (r, a) in FIRST.items():
    r["pre_q"] = pd.read_csv(os.path.join(OUT, f"qextra_first_{l}_{g}.tsv"), sep="\t", index_col=0)["pre_q"].reindex(r.index).values
for l, (r, a) in SECOND.items():
    q = pd.read_csv(os.path.join(OUT, f"qextra_second_{l}.tsv"), sep="\t", index_col=0)
    r["screen_q"] = q["screen_q"].reindex(r.index).values
LAG = {g: load(f"layer_lag_{g}")[0] for g in GENOS}
LAGD = load("joint_lag_difference")[0]
ORDER = {a: load(f"layer_order_{a}")[0] for a in ("WT", "IFNAR_KO", "receptor")}

# ------------------------------------------------------------------ the 15 values and their calls (Supp. Table 1)
NS, NT = "not significant", "not tested"
BEGAN = "began in (t_{k-1}, t_k]"
VALUES = [  # (test, value, call column, [calls], analysis)
    ("Divergence test", "divergence at any time point", "divergence_call", ["divergence", NS], "first"),
    ("Divergence test", "time points with a difference", "difference_time_call", ["difference at t", "not significant at every t", NT], "first"),
    ("Divergence test", "pre-existing difference", "pre_existing_call", ["pre-existing", NS], "first"),
    ("Change point test", "divergence time", "divergence_time_call", [BEGAN, "at or before t_1", NS, NT], "first"),
    ("Change point test", "onset time", "onset_time_call", [BEGAN, NS, NT], "first"),
    ("Change point test", "order of onset and divergence", "onset_divergence_order_call",
     ["onset first", "divergence first", "same sampling interval", NS, NT], "first"),
    ("Change point test", "lag between omics layers", "lag_call", ["lag", "lead", NS, NT], "lag"),
    ("Change point test", "lag changed by a second intervention", "lag_changed_call",
     ["lag changed", "lag unchanged*", NS, NT], "lagdiff"),
    ("Change point test", "order of one feature between layers", "layer_order_call",
     ["B later", "B earlier", "same sampling interval", NS, NT], "layerorder"),
    ("Persistence test", "difference transient or persistent", "difference_persistence_call",
     ["difference transient", "difference persistent", "undetermined", "divergence not significant"], "first"),
    ("Persistence test", "response back to baseline or sustained", "response_persistence_call",
     ["response back to baseline", "response sustained", "undetermined", "onset not significant"], "first"),
    ("Effect modification test", "difference changed by a second intervention", "difference_changed_call", ["difference changed", NS], "second"),
    ("Effect modification test", "time points of the changed difference", "changed_difference_time_call",
     ["changed difference at t", "not significant at every t", NT], "second"),
    ("Effect modification test", "peak time of the difference changed", "peak_time_call",
     ["peak later", "peak earlier", NS, NT], "second"),
    ("Effect modification test", "size of the difference changed", "size_changed_call", ["size changed", NS, NT], "second"),
]
SIGNIFICANT = {"divergence", "difference at t", "pre-existing", BEGAN, "at or before t_1", "onset first", "divergence first",
               "same sampling interval", "lag", "lead", "lag changed", "B later", "B earlier", "difference transient",
               "difference persistent", "response back to baseline", "response sustained", "difference changed", "changed difference at t",
               "peak later", "peak earlier", "size changed"}


def generic(call):
    """The call string of the table for a call string of the package (times replaced by t)."""
    if call.startswith("began in ("):
        return BEGAN
    if call.startswith("at or before "):
        return "at or before t_1"
    if call.startswith("difference at "):
        return "difference at t"
    if call.startswith("changed difference at "):
        return "changed difference at t"
    return call


def cells_per_time(r, a, col):
    """feature x time point counts of a time-point value: confirmed, not significant at t (screened features),
    not tested (features outside the screen)."""
    D = np.asarray(a["confirmed_time_points"], bool)
    scr = np.asarray(a["screened"], bool)
    T = D.shape[1]
    conf = int(D.sum())
    return {("difference at t" if col == "difference_time_call" else "changed difference at t"): conf,
            "not significant at t": int(scr.sum() * T - conf), NT: int((~scr).sum() * T)}


rows, detail = [], []
for test, value, col, calls, kind in VALUES:
    units = ["features"]
    if kind == "first":                  # the features measured in the genotype
        cells = [(l, g, measured_only(*FIRST[(l, g)], MEASURED[(l, g)])) for l in LAYERS for g in GENOS]
    elif kind == "second":               # the features measured in both genotypes
        cells = [(l, "WT vs IFNAR_KO", measured_only(*SECOND[l], MEASURED[(l, "both")])) for l in LAYERS]
    elif kind == "lag":
        cells = [(l, g, (LAG[g].set_index("layer").loc[[l]], None)) for g in GENOS for l in JOINT_LAYERS if l != "lung_rna"]
        units = ["layers"]
    elif kind == "lagdiff":
        cells = [(l, "IFNAR_KO vs WT", (LAGD.set_index("layer").loc[[l]], None)) for l in JOINT_LAYERS if l != "lung_rna"]
        units = ["layers"]
    else:
        cells = [("lung_rna vs lung_protein", a_, (ORDER[a_], None)) for a_ in ("WT", "IFNAR_KO", "receptor")]
        units = ["gene pairs"]
    for layer, geno, (r, a) in cells:
        s = r[col].astype(str)
        gen = s.map(generic)
        vc = gen.value_counts()
        unexpected = set(vc.index) - set(calls)
        assert not unexpected, (value, layer, geno, unexpected)
        for c in calls:
            rows.append(dict(test=test, value=value, call=c, unit=units[0], analysis=kind, layer=layer, genotype=geno,
                             count=int(vc.get(c, 0))))
        for c, n in s.value_counts().items():
            if generic(c) != c:
                detail.append(dict(value=value, call=c, layer=layer, genotype=geno, count=int(n)))
        if col in ("difference_time_call", "changed_difference_time_call"):
            for c, n in cells_per_time(r, a, col).items():
                rows.append(dict(test=test, value=value, call=c, unit="feature x time points", analysis=kind,
                                 layer=layer, genotype=geno, count=n))
LONG = pd.DataFrame(rows)
# totals per value: over layers and genotypes. The total of the order of one feature between layers adds
# WT and IFNAR-KO only; the dose x genotype analysis (receptor) is a block of its own, whose total is its one cell
_TOT_SRC = LONG[~((LONG.analysis == "layerorder") & (LONG.genotype == "receptor"))]
tot = _TOT_SRC.groupby(["test", "value", "call", "unit", "analysis"], sort=False)["count"].sum().reset_index()
tot["layer"], tot["genotype"] = "total", "total"
LONG = pd.concat([LONG, tot[LONG.columns]], ignore_index=True)
LONG.to_csv(os.path.join(OUT, "call_counts_long.tsv"), sep="\t", index=False)
# the same table with the two analyses that are not interpreted marked (lymph node RNA of wild-type mice, the effect
# modification test of lymph node RNA) and the totals over the interpreted analyses only
_cells = LONG[LONG.layer != "total"].copy()
_cells["interpreted"] = ~((_cells.layer == "mln_rna") & _cells.genotype.isin(["WT", "WT vs IFNAR_KO"]))
_src = _cells[_cells.interpreted & ~((_cells.analysis == "layerorder") & (_cells.genotype == "receptor"))]
_tot = _src.groupby(["test", "value", "call", "unit", "analysis"], sort=False)["count"].sum().reset_index()
_tot["layer"], _tot["genotype"], _tot["interpreted"] = "total", "total", True
pd.concat([_cells, _tot[_cells.columns]], ignore_index=True).to_csv(
    os.path.join(OUT, "call_counts_long_interpreted.tsv"), sep="\t", index=False)
pd.DataFrame(detail).to_csv(os.path.join(OUT, "call_counts_detail.tsv"), sep="\t", index=False)
LONG["column"] = LONG.layer + "|" + LONG.genotype
order_cols = list(dict.fromkeys(LONG.column))
WIDE = LONG.pivot_table(index=["test", "value", "call", "unit"], columns="column", values="count", sort=False,
                        aggfunc="first").reindex(columns=order_cols).reset_index()
WIDE.columns.name = None
WIDE[order_cols] = WIDE[order_cols].astype("Int64")
# rows in the order of Supplementary Table 1: value, unit (features first), call
_vo = {v: i for i, (_t, v, _c, _cl, _k) in enumerate(VALUES)}
_co = {(v, c): j for _t, v, _c, cl, _k in VALUES for j, c in enumerate(cl)}
_tc = {"difference at t": 0, "changed difference at t": 0, "not significant at t": 1, NT: 2}
WIDE["_k"] = [(_vo[v], u == "feature x time points", _co.get((v, c), _tc.get(c, 9)) if u != "feature x time points"
               else _tc.get(c, 9)) for v, c, u in zip(WIDE.value, WIDE.call, WIDE.unit)]
WIDE = WIDE.sort_values("_k", kind="stable").drop(columns="_k")
WIDE.to_csv(os.path.join(OUT, "call_counts.tsv"), sep="\t", index=False)
# Lymph node RNA of wild-type mice (first sampled day 3, two of its three 300 TCID50 nodes contaminated with other tissue) and
# the effect modification test of lymph node RNA are not interpreted: their two columns are emptied and taken out of the totals
NOT_INTERPRETED = ["mln_rna|WT", "mln_rna|WT vs IFNAR_KO"]
INTERP = WIDE.copy()
INTERP["total|total"] = INTERP["total|total"] - INTERP[NOT_INTERPRETED].fillna(0).sum(axis=1)
INTERP[NOT_INTERPRETED] = pd.NA
INTERP.to_csv(os.path.join(OUT, "call_counts_interpreted.tsv"), sep="\t", index=False)
_chk = pd.read_csv(os.path.join(OUT, "call_counts_long_interpreted.tsv"), sep="\t")
_chk = _chk[_chk.layer == "total"].set_index(["value", "call", "unit"])["count"]
assert all(int(_chk[(v, c, u)]) == int(t) for v, c, u, t in zip(INTERP.value, INTERP.call, INTERP.unit,
                                                                INTERP["total|total"]))
# features testable for both peak time and size: the peak-time test and the size test both ran on the feature. The
# three rows of Fig. 5b and Supplementary Fig. 5 count these features and, among them, the two kinds of change
BOTH_UNIT = "features testable for both peak time and size"
_both = []
for l in LAYERS:
    r, _a = measured_only(*SECOND[l], MEASURED[(l, "both")])
    pk, sz = r["peak_time_call"].astype(str), r["size_changed_call"].astype(str)
    ok = (pk != NT) & (sz != NT)
    assert ok.sum() == (pk != NT).sum(), (l, "a feature with the peak-time test but without the size test")
    for value, call, n in (("peak time and size of the difference changed", "testable features", ok.sum()),
                           ("peak time of the difference changed", "peak later or peak earlier",
                            (ok & pk.isin(["peak later", "peak earlier"])).sum()),
                           ("size of the difference changed", "size changed", (ok & (sz == "size changed")).sum())):
        _both.append(dict(test="Effect modification test", value=value, call=call, unit=BOTH_UNIT, analysis="second",
                          layer=l, genotype="WT vs IFNAR_KO", count=int(n), interpreted=(l != "mln_rna")))
BOTH = pd.DataFrame(_both)
_k = ["test", "value", "call", "unit", "analysis"]
_ta = BOTH.groupby(_k, sort=False)["count"].sum().reset_index().assign(layer="total", genotype="total", interpreted=False)
_ti = BOTH[BOTH.interpreted].groupby(_k, sort=False)["count"].sum().reset_index().assign(layer="total", genotype="total",
                                                                                         interpreted=True)
BOTH = pd.concat([BOTH, _ta[BOTH.columns], _ti[BOTH.columns]], ignore_index=True)
BOTH.to_csv(os.path.join(OUT, "call_counts_testable_both.tsv"), sep="\t", index=False)

# ------------------------------------------------------------------ examples
def is_named(fid, label, layer):
    lab = "" if label is None or (isinstance(label, float) and np.isnan(label)) else str(label).strip()
    if lab in ("", "nan", "None") or lab == str(fid):
        return False
    if layer in ("lung_rna", "blood_rna", "mln_rna"):
        return not re.match(r"^(ENSMUSG\d+|Gm\d+|\d+\w*Rik)$", lab)
    if layer == "gut_species":
        return not re.match(r"^GGB\d+_SGB\d+$", lab)
    if layer in ("lung_metab", "plasma_metab"):
        return not re.match(r"^C\d+H\d+[A-Za-z0-9]*$", lab)
    return True


def pick(cand):
    """cand: DataFrame with columns key, stat, effect, named, ntimes (optional). Returns (row, reason)."""
    cand = cand[np.isfinite(cand.stat)].copy()
    reason = []
    if "ntimes" in cand and cand.ntimes.notna().any():
        mx = cand.ntimes.max()
        reason.append(f"most confirmed time points ({int(mx)}) among {len(cand)} significant")
        cand = cand[cand.ntimes == mx]
    qmin = cand.stat.min()
    near = cand[cand.stat <= 2 * qmin]
    named = near[near.named]
    pref = near[near.prefer.astype(bool)] if "prefer" in near else near.iloc[:0]
    pool = pref if len(pref) else (named if len(named) else near)
    best = pool.stat.min()
    tie = pool[np.isclose(pool.stat, best, rtol=1e-9, atol=0)]
    tie = tie.sort_values(["effect", "key"], ascending=[False, True])
    row = tie.iloc[0]
    reason.append(f"smallest {row.statname} = {qmin:.3g} among {len(cand)} candidates")
    if len(pref) and not near.prefer.astype(bool).all():
        reason.append(f"lung RNA or lung protein feature with a gene name within a factor of 2 ({row.stat:.3g}) "
                      f"preferred over {int((~near.prefer.astype(bool)).sum())} others")
    elif not np.isclose(row.stat, qmin, rtol=1e-9, atol=0):
        reason.append(f"named feature within a factor of 2 ({row.stat:.3g}) preferred over unnamed IDs")
    elif len(named) and not near.named.all():
        reason.append("named; unnamed IDs within a factor of 2 passed over")
    if len(tie) > 1:
        reason.append(f"{len(tie)} tied at this value, larger effect then id")
    return row, "; ".join(reason)


def first_calls(l, g, fid, skip=None):
    r, _ = FIRST[(l, g)]
    cols = ["divergence_call", "difference_time_call", "pre_existing_call", "divergence_time_call", "onset_time_call",
            "onset_divergence_order_call", "difference_persistence_call", "response_persistence_call"]
    return [f"{c}={r.at[fid, c]}" for c in cols if c != skip]


def second_calls(l, fid, skip=None):
    r, _ = SECOND[l]
    if fid not in r.index:
        return []
    return [f"{c}={r.at[fid, c]}" for c in ("difference_changed_call", "changed_difference_time_call", "peak_time_call", "size_changed_call")
            if c != skip]


def order_calls(l, label, analyses=("WT", "IFNAR_KO", "receptor"), fid=None):
    out = []
    if l not in ("lung_rna", "lung_protein"):
        return out
    for a_ in analyses:
        o = ORDER[a_]
        hit = o[o.a.astype(str).eq(str(fid))] if l == "lung_rna" else o[o.b.astype(str).eq(str(fid))]
        if len(hit):
            out.append(f"layer order {a_}={hit.layer_order_call.iloc[0]}")
    return out


STAT = {  # call column -> (q column per significant call)
    "divergence_call": {"divergence": "divergence_screen_q"},
    "difference_time_call": {"difference at t": "divergence_screen_q"},
    "pre_existing_call": {"pre-existing": "pre_q"},
    "divergence_time_call": {BEGAN: "divergence_time_q", "at or before t_1": "divergence_time_q"},
    "onset_time_call": {BEGAN: "onset_time_q"},
    "onset_divergence_order_call": {"onset first": "onset_divergence_order_q", "divergence first": "onset_divergence_order_q",
                                    "same sampling interval": "same_sampling_interval_q"},
    "difference_persistence_call": {"difference transient": "difference_transient_p", "difference persistent": "difference_persistent_p"},
    "response_persistence_call": {"response back to baseline": "response_back_to_baseline_p", "response sustained": "response_sustained_p"},
    "difference_changed_call": {"difference changed": "screen_q"},
    "changed_difference_time_call": {"changed difference at t": "screen_q"},
    "peak_time_call": {"peak later": "peak_time_q", "peak earlier": "peak_time_q"},
    "size_changed_call": {"size changed": "size_changed_q"},
}
NOTSIG_STAT = {"divergence_call": "divergence_screen_q", "difference_time_call": "divergence_screen_q", "pre_existing_call": "pre_q",
               "divergence_time_call": "divergence_time_q", "onset_time_call": "onset_time_q",
               "onset_divergence_order_call": "onset_divergence_order_q",
               "difference_persistence_call": "difference_persistent_p", "response_persistence_call": "response_sustained_p",
               "difference_changed_call": "screen_q", "changed_difference_time_call": "screen_q", "peak_time_call": "peak_time_q",
               "size_changed_call": "size_changed_q"}

# The rules are numbered as in the module docstring. Rule 3 reads the signs s_1 and s_2 of kudirect.peaktime that
# peak_sign.py wrote (sign_1, sign_2) and the crossings (cross_1, cross_2).
PRE = {(l, g): set(FIRST[(l, g)][0].index[FIRST[(l, g)][0].pre_existing_call.eq("pre-existing")])
       for l in LAYERS for g in GENOS}
PSIGN = {l: pd.read_csv(os.path.join(OUT, f"qextra_peaksign_{l}.tsv"), sep="\t", index_col=0) for l in LAYERS}
LUNG = ("lung_rna", "lung_protein")
CROSS_MAX = 0.25        # rule 3: largest crossing to the opposite sign, as a share of the difference's own peak
USED = {}               # rule 4: gene -> number of example panels so far (at most two)


def gene_key(label, fid, named):
    return str(label).strip().upper() if named else str(fid)


_DIFFERENCES = {}


def differences(l, g):
    """High minus Low group mean per feature and sampled day of a separate analysis (load() of fit_omics_layers.py)."""
    if (l, g) not in _DIFFERENCES:
        import fit_omics_layers as _L
        files, lab_col = [(f, lc) for n, f, lc, _t in _L.LAYERS if n == l][0]
        V, m, _lab = _L.load(files, lab_col)
        mg = m[m.genotype == g]
        cols = {}
        for d in sorted(mg.day.unique()):
            hi = mg.index[(mg.day == d) & (mg.dose_str == "High")]
            lo = mg.index[(mg.day == d) & (mg.dose_str == "Low")]
            cols[d] = V[hi].mean(axis=1) - V[lo].mean(axis=1)
        _DIFFERENCES[(l, g)] = pd.DataFrame(cols)
    return _DIFFERENCES[(l, g)]


def cap(C, notes):
    """Rule 4: drop the genes already used in two example panels."""
    banned = {k for k, n in USED.items() if n >= 2}
    if not len(C) or not banned:
        return C
    drop = C.gene.isin(banned)
    if drop.any():
        notes.append(f"{int(drop.sum())} candidates of a gene already in two panels "
                     f"({', '.join(sorted(set(C.loc[drop, 'gene'])))}) passed over")
    return C[~drop]


ex = []
for test, value, col, calls, kind in VALUES:
    parts = []
    notes = []
    n_pre = n_sign = n_cross = 0
    if kind in ("first", "second"):
        src = ([(l, g, FIRST[(l, g)][0]) for l in LAYERS for g in GENOS if not (l == "mln_rna" and g == "WT")]
               if kind == "first" else [(l, "WT vs IFNAR_KO", SECOND[l][0]) for l in LAYERS if l != "mln_rna"])
        for l, g, r in src:
            gen = r[col].astype(str).map(generic)
            sig = gen.isin(SIGNIFICANT)
            if not sig.any():
                continue
            d = pd.DataFrame(index=r.index[sig])
            d["call"] = gen[sig].values
            d["callraw"] = r.loc[sig, col].astype(str).values
            d["statname"] = [STAT[col][c] for c in d.call]
            d["stat"] = [float(r.at[i, sn]) for i, sn in zip(d.index, d.statname)]
            d["effect"] = (r.loc[sig, "max_abs_difference"].abs() if kind == "first"
                           else r.loc[sig, "max_abs_changed_difference"].abs()).values
            d["label"] = r.loc[sig, "label"].values
            d["named"] = [is_named(i, lb, l) for i, lb in zip(d.index, d.label)]
            d["layer"], d["genotype"], d["fid"] = l, g, d.index
            d["key"] = l + "|" + g + "|" + d.index.astype(str)
            d["prefer"] = d.named & (l in ("lung_rna", "lung_protein"))
            if col in ("difference_time_call", "changed_difference_time_call"):
                d["ntimes"] = d.callraw.str.count(",") + 1
            if col != "pre_existing_call":                                   # rule 1
                pre = PRE[(l, g)] if kind == "first" else (PRE[(l, "WT")] | PRE[(l, "IFNAR_KO")])
                drop = d.index.isin(list(pre))
                n_pre += int(drop.sum()); d = d[~drop]
            if col == "peak_time_call":                                         # rule 3
                ps = PSIGN[l].reindex(d.index)
                same = (ps.sign_1 == ps.sign_2).to_numpy()
                n_sign += int((~same).sum()); d = d[same]
                ps = ps[same]
                flat = ((ps.cross_1 <= CROSS_MAX) & (ps.cross_2 <= CROSS_MAX)).to_numpy()      # rule 3, crossing
                n_cross += int((~flat).sum()); d = d[flat]
            parts.append(d)
        C = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
        if n_pre:
            notes.append(f"{n_pre} significant candidates with a pre-existing difference excluded")
        if n_sign:
            notes.append(f"{n_sign} with the difference of opposite sign at the two peaks excluded")
        if n_cross:
            notes.append(f"{n_cross} whose difference crosses to the opposite sign by more than {CROSS_MAX:.0%} of its peak "
                         f"excluded")
        if col == "divergence_time_call" and len(C):                         # rule 2
            dated = C[C.call.eq(BEGAN)]
            if len(dated):
                notes.append(f"dated call began in (t_{{k-1}}, t_k] only, {int((~C.call.eq(BEGAN)).sum())} at or "
                             f"before t_1 set aside")
                C = dated
                ex_ = np.array([expressed(l_, g_, f_) for l_, g_, f_ in zip(C.layer, C.genotype, C.fid)], bool)
                if ex_.any():                                                # rule 2, expressed features
                    notes.append(f"expressed features only ({int(ex_.sum())} of {len(C)} dated candidates: RNA mean "
                                 f"log2(CPM + 1) of the genotype >= {EXPRESSED_MIN:g}; every layer a value in every "
                                 f"analysed sample and no value shared by more than {FLOOR_MAX} samples)")
                    C = C[ex_]
                gc_ = (C.layer.eq("lung_rna") & C.genotype.eq("IFNAR_KO")).to_numpy()
                if gc_.any() and not gc_.all():                              # rule 2, IFNAR-KO lung RNA
                    notes.append(f"{int(gc_.sum())} candidates of IFNAR-KO lung RNA set aside (library GC content differs "
                                 f"between the doses), {int((~gc_).sum())} candidates of other layers or genotypes remain")
                    C = C[~gc_]
            else:
                notes.append("no feature with the dated call began in (t_{k-1}, t_k] and no pre-existing difference; "
                             "fallback to at or before t_1")
        if len(C):
            C["gene"] = [gene_key(lb, f, nm) for lb, f, nm in zip(C.label, C.fid, C.named)]
            lungC = C[C.layer.isin(LUNG)]                                    # rule 4
            if len(lungC):
                if len(lungC) < len(C):
                    notes.append(f"restricted to lung RNA and lung protein ({len(lungC)} of {len(C)} candidates)")
                C = lungC
            else:
                notes.append("no significant lung RNA or lung protein candidate; other layers used")
            C = cap(C, notes)
        curve = {}
        if col == "difference_time_call" and len(C):                                # rule 5, time points
            def _ok(r_):
                tps = list(FIRST[(r_.layer, r_.genotype)][1]["time_points"])
                ts = [float(x) for x in r_.callraw.split(" at ", 1)[1].split(", ")]
                idx = [tps.index(t_) for t_ in ts]
                return (3 <= len(ts) <= 5 and float(tps[0]) not in ts
                        and idx == list(range(idx[0], idx[0] + len(idx))))
            sel = C[np.array([_ok(r_) for r_ in C.itertuples()], bool) & ~C.gene.eq("IFIT3").to_numpy()]
            if len(sel):
                notes.append(f"panel rule: 3 to 5 contiguous confirmed time points without t_1, Ifit3 not reused "
                             f"({len(sel)} of {len(C)} candidates); smallest divergence_screen_q")
                C = sel.drop(columns=["ntimes"])
            else:
                notes.append("panel rule for time points with a difference: no candidate; rule not applied")
        if col == "pre_existing_call" and len(C):                            # rule 5, pre-existing difference
            ratio, first = [], []
            for r_ in C.itertuples():
                G = differences(r_.layer, r_.genotype).loc[r_.fid]
                g1 = abs(float(G.iloc[0]))
                ratio.append(float(G.iloc[1:].abs().max()) / g1 if g1 > 0 else np.inf)
            C = C.assign(later_ratio=ratio)
            sel = C[(C.later_ratio >= 0.5) & (C.later_ratio <= 2.0)]
            same_sign = []
            for r_ in sel.itertuples():
                G = differences(r_.layer, r_.genotype).loc[r_.fid]
                same_sign.append(bool((np.sign(G.iloc[1:]) == np.sign(G.iloc[0])).all()))
            SAME = sel[np.array(same_sign, bool)] if len(sel) else sel
            if len(SAME):                    # the difference also keeps the sign of t_1 on every later day
                notes.append(f"panel rule: largest |difference| over the later days within a factor of 2 of |difference| at t_1 "
                             f"({len(sel)} of {len(C)} candidates) and the difference keeps the sign of t_1 on every later "
                             f"day ({len(SAME)} of {len(sel)}); smallest pre_q")
                C = SAME
            elif len(sel):
                notes.append(f"panel rule: largest |difference| over the later days within a factor of 2 of |difference| at t_1 "
                             f"({len(sel)} of {len(C)} candidates); no candidate keeps the sign of t_1; smallest pre_q")
                C = sel
            else:
                notes.append("panel rule for pre-existing difference: no candidate; rule not applied")
        other_lung = {}
        if len(C):
            row, why = pick(C)
            status = "significant"
            lung = C[C.prefer.astype(bool)]
            if not bool(row.prefer) and len(lung):                           # information only
                b_ = lung.sort_values(["stat", "key"]).iloc[0]
                other_lung = dict(other_lung_feature=b_.fid, other_lung_name=b_.label, other_lung_layer=b_.layer,
                                  other_lung_genotype=b_.genotype, other_lung_call=b_.callraw, other_lung_stat=b_.stat,
                                  other_lung_ratio_to_example=b_.stat / row.stat)
        else:    # no significant call anywhere: smallest q of the value's test
            sn = NOTSIG_STAT[col]
            allr = pd.concat([pd.DataFrame(dict(stat=r[sn].values, statname=sn, call=r[col].astype(str).values,
                                                callraw=r[col].astype(str).values, label=r.label.values, layer=l,
                                                genotype=g, fid=r.index, key=l + "|" + g + "|" + r.index.astype(str),
                                                effect=0.0, named=[is_named(i, lb, l) for i, lb in
                                                                   zip(r.index, r.label)])) for l, g, r in src])
            row, why = pick(allr)
            status = "not significant"
            notes.append("no significant candidate left after the rules")
        l, g, fid = row.layer, row.genotype, row.fid
        if col in ("pre_existing_call", "difference_time_call") and status == "significant":
            G = differences(l, g).loc[fid]
            curve = dict(curve="; ".join(f"day {d:g}: {v:.3g}" for d, v in G.items()),
                         later_ratio=(float(G.iloc[1:].abs().max()) / abs(float(G.iloc[0]))
                                      if float(G.iloc[0]) != 0 else np.inf),
                         sign_kept=bool((np.sign(G.iloc[1:]) == np.sign(G.iloc[0])).all()))
            if col == "pre_existing_call" and not curve["sign_kept"] and len(SAME):   # information only
                b_ = SAME.sort_values(["stat", "key"]).iloc[0]
                Gb = differences(b_.layer, b_.genotype).loc[b_.fid]
                curve.update(other_same_sign_name=b_.label, other_same_sign_layer=b_.layer,
                             other_same_sign_genotype=b_.genotype, other_same_sign_stat=b_.stat,
                             other_same_sign_curve="; ".join(f"day {d:g}: {v:.3g}" for d, v in Gb.items()),
                             other_same_sign_n=len(SAME))
        if status == "significant":
            USED[row.gene] = USED.get(row.gene, 0) + 1
        if kind == "first":
            other = first_calls(l, g, fid, skip=col) + second_calls(l, fid) + order_calls(l, row.label, (g,), fid)
        else:
            other = ([f"{g_}: {c}" for g_ in GENOS for c in first_calls(l, g_, fid)] + second_calls(l, fid, skip=col)
                     + order_calls(l, row.label, ("receptor",), fid))
        ex.append(dict(value=value, test=test, status=status, call=row.callraw, layer=l, genotype=g, feature_id=fid,
                       name=row.label, named=bool(row.named), stat_name=row.statname, stat=row.stat,
                       other_calls="; ".join(other), why="; ".join(notes + [why]), **other_lung, **curve))
    elif kind == "lag":
        d = pd.concat([LAG[g].assign(genotype=g) for g in GENOS], ignore_index=True)
        d["stat"], d["statname"] = d.lag_q.astype(float), "lag_q"
        d["effect"], d["named"], d["key"] = d.lag.abs(), True, d.layer + "|" + d.genotype
        sig = d[d.lag_call.isin(["lag", "lead"])]
        row, why = pick(sig if len(sig) else d)
        other = [f"lag_call {g_}={LAG[g_].set_index('layer').at[row.layer, 'lag_call']}" for g_ in GENOS if g_ != row.genotype]
        other.append(f"lag_changed_call={LAGD.set_index('layer').at[row.layer, 'lag_changed_call']}")
        ex.append(dict(value=value, test=test, status="significant" if len(sig) else "not significant",
                       call=row.lag_call, layer=row.layer, genotype=row.genotype, feature_id=row.layer, name=row.layer,
                       named=True, stat_name="lag_q", stat=row.stat, other_calls="; ".join(other),
                       why=why + f"; lag {row.lag:.3g} days behind lung RNA"))
    elif kind == "lagdiff":
        d = LAGD.copy()
        d["stat"], d["statname"] = d.lag_changed_q.astype(float), "lag_changed_q"
        d["effect"], d["named"], d["key"] = d.lag_difference.abs(), True, d.layer
        sig = d[d.lag_changed_call.eq("lag changed")]
        row, why = pick(sig if len(sig) else d)
        other = [f"lag_call {g_}={LAG[g_].set_index('layer').at[row.layer, 'lag_call']}" for g_ in GENOS]
        ex.append(dict(value=value, test=test, status="significant" if len(sig) else "not significant",
                       call=row.lag_changed_call, layer=row.layer, genotype="IFNAR_KO vs WT", feature_id=row.layer,
                       name=row.layer, named=True, stat_name="lag_changed_q", stat=row.stat,
                       other_calls="; ".join(other), why=why + f"; change of the lag {row.lag_difference:.3g} days"))
    else:
        d = pd.concat([ORDER[a_].assign(analysis=a_) for a_ in ORDER], ignore_index=True)
        d["statname"] = np.where(d.layer_order_call.eq("same sampling interval"), "same_sampling_interval_q", "layer_order_q")
        d["stat"] = np.where(d.statname.eq("same_sampling_interval_q"), d.same_sampling_interval_q, d.layer_order_q).astype(float)
        # effect for ties: |change_point_b - change_point_a|, then the weaker of the two layers' screen evidence (-log10 of the larger
        # of the RNA and protein screen q: divergence_screen_q in a genotype, the effect modification screen q for the receptor)
        def _ev(row_):
            if row_.analysis == "receptor":
                qa, qb = SECOND["lung_rna"][0].at[row_.a, "screen_q"], SECOND["lung_protein"][0].at[row_.b, "screen_q"]
            else:
                qa = FIRST[("lung_rna", row_.analysis)][0].at[row_.a, "divergence_screen_q"]
                qb = FIRST[("lung_protein", row_.analysis)][0].at[row_.b, "divergence_screen_q"]
            return -np.log10(max(float(qa), float(qb), 1e-300))
        d["effect"] = list(zip((d.change_point_b - d.change_point_a).abs().fillna(0), [_ev(x) for x in d.itertuples()]))
        d["named"], d["prefer"], d["key"] = True, True, d.analysis + "|" + d.gene.astype(str)

        def _pre(row_):                                                      # rule 1 for a gene pair
            gs_ = GENOS if row_.analysis == "receptor" else [row_.analysis]
            return any(row_.a in PRE[("lung_rna", g_)] or row_.b in PRE[("lung_protein", g_)] for g_ in gs_)
        d["pre"] = [_pre(x) for x in d.itertuples()]
        sig = d[d.layer_order_call.isin(["B later", "B earlier", "same sampling interval"])]
        n_pre = int(sig.pre.sum()); sig = sig[~sig.pre]
        if n_pre:
            notes.append(f"{n_pre} significant gene pairs with a pre-existing difference excluded")
        sig = sig.assign(gene=sig.gene.astype(str).str.upper())
        sig = cap(sig, notes)
        row, why = pick(sig if len(sig) else d[~d.pre].assign(statname="layer_order_q", stat=d.layer_order_q.astype(float)))
        why = "; ".join(notes + [why])
        g = row.analysis
        if len(sig):
            USED[str(row.gene).upper()] = USED.get(str(row.gene).upper(), 0) + 1
        gs = GENOS if g == "receptor" else [g]
        other = ([f"RNA {g_}: {c}" for g_ in gs for c in first_calls("lung_rna", g_, row.a)]
                 + [f"protein {g_}: {c}" for g_ in gs for c in first_calls("lung_protein", g_, row.b)]
                 + [f"layer order {a_}={ORDER[a_].set_index('gene').at[row.gene, 'layer_order_call']}" for a_ in ORDER
                    if a_ != g and row.gene in set(ORDER[a_].gene)])
        ex.append(dict(value=value, test=test, status="significant" if len(sig) else "not significant",
                       call=row.layer_order_call, layer="lung_rna vs lung_protein", genotype=g,
                       feature_id=f"{row.a} / {row.b}", name=row.gene, named=True, stat_name=row.statname,
                       stat=row.stat, other_calls="; ".join(other),
                       why=why + f"; change point RNA {row.change_point_a:g}, change point protein {row.change_point_b:g}"))
EX = pd.DataFrame(ex)
EX.to_csv(os.path.join(OUT, "examples.tsv"), sep="\t", index=False)

# ------------------------------------------------------------------ design (panel a)
import fit_omics_layers as L    # noqa: E402
mice, feats = [], []
for name, files, lab_col, _t in L.LAYERS:
    V, m, lab = layer_data(name)
    k = L.animal_key(m.index, m.genotype)
    mice.append(pd.DataFrame(dict(key=k, genotype=m.genotype.values, dose=m.dose_str.values, day=m.day.values,
                                  layer=name)))
    feats.append(dict(layer=name, features=V.shape[0], features_WT=int(MEASURED[(name, "WT")].sum()),
                      features_IFNAR_KO=int(MEASURED[(name, "IFNAR_KO")].sum()),
                      features_both=int(MEASURED[(name, "both")].sum()),
                      tested_WT=len(FIRST[(name, "WT")][0]), tested_IFNAR_KO=len(FIRST[(name, "IFNAR_KO")][0]),
                      tested_both=len(SECOND[name][0])))
M = pd.concat(mice, ignore_index=True)
per_layer = M.groupby(["layer", "genotype", "dose", "day"]).size().rename("mice").reset_index()
# the cells of panel a: mice per genotype, dose and day in the joint analysis (animal keys present in all six joint
# layers, as the joint matrix of fit_omics_layers.py); checked equal to the lung RNA sample table and to the joint n_samples
Zk = set.intersection(*[set(M.key[M.layer == l]) for l in JOINT_LAYERS])
lrm = M[M.layer.eq("lung_rna")]
D = (lrm[lrm.key.isin(Zk)].groupby(["genotype", "dose", "day"]).size().rename("mice").reset_index()
     .merge(lrm.groupby(["genotype", "dose", "day"]).size().rename("mice_lung_rna").reset_index(),
            on=["genotype", "dose", "day"], how="outer"))
n_joint = sum(int(pd.read_pickle(os.path.join(PKL, f"joint_first_{g}.pkl")).attrs["n_samples"]) for g in GENOS)
assert (D.mice == D.mice_lung_rna).all() and int(D.mice.sum()) == n_joint == len(Zk)
cell = per_layer.groupby(["genotype", "dose", "day"]).mice
D = D.merge(cell.min().rename("mice_min_over_layers").reset_index(), on=["genotype", "dose", "day"])      .merge(cell.size().rename("layers_sampled").reset_index(), on=["genotype", "dose", "day"])
D.to_csv(os.path.join(OUT, "design_mice.tsv"), sep="\t", index=False)
per_layer.to_csv(os.path.join(OUT, "design_mice_by_layer.tsv"), sep="\t", index=False)
jf = load("joint_first_WT")[0]
# the rows of the joint matrix per layer (before the features constant within a genotype are dropped) and the
# features tested in the joint analysis of each genotype
_CFJ = pd.read_csv(os.path.join(flu_paths.LAYERS_DIR, "constant_features.tsv"), sep="\t")
_CFJ = _CFJ[_CFJ.analysis == "joint"]
jcount = _CFJ[_CFJ.genotype == "WT"].set_index("layer").features
jtested = {g_: load(f"joint_first_{g_}")[0].layer.value_counts() for g_ in GENOS}
for g_ in GENOS:
    assert (_CFJ[_CFJ.genotype == g_].set_index("layer").tested == jtested[g_].reindex(
        _CFJ[_CFJ.genotype == g_].layer.values).values).all()
LF = pd.DataFrame(feats)
LF["samples"] = [int(per_layer[per_layer.layer == l].mice.sum()) for l in LF.layer]
LF["joint"] = LF.layer.isin(JOINT_LAYERS)
LF["joint_features"] = [int(jcount.get(l, 0)) if j else 0 for l, j in zip(LF.layer, LF.joint)]
for g_ in GENOS:
    LF[f"joint_tested_{g_}"] = [int(jtested[g_].get(l, 0)) if j else 0 for l, j in zip(LF.layer, LF.joint)]
jm = pd.read_pickle(os.path.join(PKL, "joint_first_WT.pkl")).attrs["n_samples"] + \
    pd.read_pickle(os.path.join(PKL, "joint_first_IFNAR_KO.pkl")).attrs["n_samples"]
LF["joint_mice"] = np.where(LF.joint, jm, 0)
LF.to_csv(os.path.join(OUT, "layer_features.tsv"), sep="\t", index=False)

pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 60)
print(WIDE.to_string(index=False))
print(EX[["value", "status", "call", "layer", "genotype", "feature_id", "name", "stat_name", "stat"]].to_string(index=False))
print(D.pivot_table(index=["genotype", "dose"], columns="day", values="mice"))
print(LF.to_string(index=False))
print("features left out of the counts (no value in any analysed sample of the genotype; effect modification: not measured in "
      "both genotypes):")
print(pd.DataFrame(UNMEASURED).to_string(index=False))
