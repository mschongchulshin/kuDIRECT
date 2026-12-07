"""Choose the examples of the atlas so that all seven layers appear.

Starts from the lung examples (atlas/examples_lung.tsv, all lung RNA / lung protein, written by call_atlas.py) and moves five values to the
five other layers (blood RNA, lymph node RNA, lung metabolome, plasma metabolome, gut microbiome), one layer each, chosen by
code:
  candidates of a value in a layer: its significant calls there that pass the rules of call_atlas.py
    - no feature with a significant pre-existing difference (that genotype; either genotype for effect modification)
      except for the value pre-existing difference itself
    - divergence time: a dated call in (t_{k-1}, t_k] on an expressed feature. The feature
      needs a value in every analyzed sample of the genotype, with no value shared by more than two samples.
      RNA features must have mean log2(CPM + 1) of at least 1
    - time points with a difference: 3 to 5 contiguous confirmed time points without t_1
    - pre-existing difference: largest later |difference| within a factor of 2 of |difference| at t_1 and the sign of t_1 kept
    - peak time: the same sign at both peaks and no crossing to the other sign beyond 25% of the own peak
    - lymph node RNA only in IFNAR-KO for first-order values and not for effect modification values (as in call_atlas.py)
  plus a readability rule: the largest |difference| over the days at most 3 times the second largest (every difference curve drawn:
  High - Low in the genotype, or both genotypes' differences for effect modification)
  plus a colour rule: a layer whose full colour has a contrast below 2:1 with white (blood RNA) takes only a value drawn
  without the light tint (the lag panels), because its tint cannot be seen
  within a (value, layer): smallest q of the value's test; a named feature within a factor of 2 preferred; ties by the
  larger effect, then the id; changed difference at t: most confirmed time points first (as in call_atlas.py)
  lag changed by a second intervention: a layer with the call lag changed (lag_changed_q from the lag-change file)
  score of (value, layer) = log10 q of the best candidate - log10 q of the value's lung example
  assignment: one value per layer and each value at most once, minimising the summed score
  (scipy.optimize.linear_sum_assignment); ties broken towards more significant calls of the value in that layer
  (panel b counts), then the value order of Supplementary Table 1
A layer with no candidate under the colour rule is allowed to use its other candidates.
Then the selected example of a value (inputs/examples_selected.tsv) is kept when the run returns its call, including
a not-significant call.
For a not-significant divergence date, report the replicates needed for the interval ending at the estimate.
Writes atlas/examples.tsv, examples_all_layers.tsv, layer_assignment.tsv, layer_assignment_check.txt and
examples_selected_check.tsv.
"""
import os
import re
import argparse

if __name__ == '__main__':
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

import flu_paths  # noqa: E402
OUT = flu_paths.ATLAS_DIR
PKL = os.path.join(OUT, "pkl")
GENOS = ["WT", "IFNAR_KO"]
OTHER = ["blood_rna", "mln_rna", "lung_metab", "plasma_metab", "gut_species"]
LNAME = {"lung_rna": "lung RNA", "lung_protein": "lung protein", "blood_rna": "blood RNA", "mln_rna": "lymph node RNA",
         "lung_metab": "lung metabolome", "plasma_metab": "plasma metabolome", "gut_species": "gut microbiome"}
BEGAN = "began in (t_{k-1}, t_k]"
SPIKE_MAX = 3.0
CROSS_MAX = 0.25
EX_LUNG = pd.read_csv(os.path.join(OUT, "examples_lung.tsv"), sep="\t")
LONG = pd.read_csv(os.path.join(OUT, "call_counts_long.tsv"), sep="\t")
LAGD = pd.read_pickle(os.path.join(PKL, "joint_lag_difference.pkl"))
LAGD.attrs = {}


def _to_rgb(c):
    """'#rrggbb' -> (r, g, b) in [0, 1], as matplotlib.colors.to_rgb converts a hex colour."""
    return tuple(int(n, 16) / 255 for n in (c[1:3], c[3:5], c[5:7]))


def contrast_white(c):
    v = [x / 12.92 if x <= 0.03928 else ((x + 0.055) / 1.055) ** 2.4 for x in _to_rgb(c)]
    lum = 0.2126 * v[0] + 0.7152 * v[1] + 0.0722 * v[2]
    return 1.05 / (lum + 0.05)


# the layer colours of the figures
LAYER_COLOUR = {"blood_rna": "#88CCEE", "mln_rna": "#44AA99", "lung_metab": "#117733", "plasma_metab": "#999933",
                "gut_species": "#CC6677"}
TINT_OK = {l: contrast_white(LAYER_COLOUR[l]) >= 2.0 for l in OTHER}


def generic(call):
    if call.startswith("began in ("):
        return BEGAN
    if call.startswith("at or before "):
        return "at or before t_1"
    if call.startswith("difference at "):
        return "difference at t"
    if call.startswith("changed difference at "):
        return "changed difference at t"
    return call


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


def load_res(stem):
    r = pd.read_pickle(os.path.join(PKL, stem + ".pkl"))
    a = dict(r.attrs); r = r.copy(); r.attrs = {}
    return r, a


FIRST = {(l, g): load_res(f"ind_first_{l}_{g}") for l in OTHER for g in GENOS}
SECOND = {l: load_res(f"ind_second_{l}") for l in OTHER}
for (l, g), (r, a) in FIRST.items():
    r["pre_q"] = pd.read_csv(os.path.join(OUT, f"qextra_first_{l}_{g}.tsv"), sep="\t", index_col=0)["pre_q"].reindex(r.index).values
for l, (r, a) in SECOND.items():
    r["screen_q"] = pd.read_csv(os.path.join(OUT, f"qextra_second_{l}.tsv"), sep="\t", index_col=0)["screen_q"].reindex(r.index).values
PSIGN = {l: pd.read_csv(os.path.join(OUT, f"qextra_peaksign_{l}.tsv"), sep="\t", index_col=0) for l in OTHER}
PRE = {(l, g): set(FIRST[(l, g)][0].index[FIRST[(l, g)][0].pre_existing_call.eq("pre-existing")])
       for l in OTHER for g in GENOS}
_G = {}


def differences(l, g):
    """High minus Low group mean per feature and sampled day (load() of fit_omics_layers.py)."""
    if (l, g) not in _G:
        import fit_omics_layers as L
        files, lab_col = [(f, lc) for n, f, lc, _t in L.LAYERS if n == l][0]
        V, m, _lab = L.load(files, lab_col)
        mg = m[m.genotype == g]
        cols = {}
        for d in sorted(mg.day.unique()):
            hi = mg.index[(mg.day == d) & (mg.dose_str == "High")]
            lo = mg.index[(mg.day == d) & (mg.dose_str == "Low")]
            if len(hi) and len(lo):
                cols[d] = V[hi].mean(axis=1) - V[lo].mean(axis=1)
        _G[(l, g)] = pd.DataFrame(cols)
    return _G[(l, g)]


_V = {}
RNA_LAYERS = ("lung_rna", "blood_rna", "mln_rna")
EXPRESSED_MIN = 1.0
FLOOR_MAX = 2


def expressed(l, g, fid):
    """Is the feature expressed in the genotype? A value in every analysed sample of the genotype,
    no value shared by more than FLOOR_MAX of those samples (the feature does not sit at a floor: zero reads, or the
    value filled in for a metabolite below detection) and, for RNA layers, a mean log2(CPM + 1) of at least
    EXPRESSED_MIN."""
    if l not in _V:
        import fit_omics_layers as L
        files, lab_col = [(f, lc) for n, f, lc, _t in L.LAYERS if n == l][0]
        _V[l] = L.load(files, lab_col)
    V, m, _lab = _V[l]
    x = V.loc[fid, m.index[m.genotype == g]].astype(float)
    if x.isna().any() or int(x.round(9).value_counts().iloc[0]) > FLOOR_MAX:
        return False
    return bool(x.mean() >= EXPRESSED_MIN) if l in RNA_LAYERS else True


def spike_ok(G):
    """Largest |difference| over the days at most SPIKE_MAX times the second largest (rows: features)."""
    A = np.sort(np.abs(G.to_numpy(float)), axis=1)[:, ::-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        return pd.Series(A[:, 0] <= SPIKE_MAX * A[:, 1], index=G.index)


STAT = {"divergence_call": {"divergence": "divergence_screen_q"}, "difference_time_call": {"difference at t": "divergence_screen_q"},
        "pre_existing_call": {"pre-existing": "pre_q"},
        "divergence_time_call": {BEGAN: "divergence_time_q"}, "onset_time_call": {BEGAN: "onset_time_q"},
        "onset_divergence_order_call": {"onset first": "onset_divergence_order_q", "divergence first": "onset_divergence_order_q",
                                        "same sampling interval": "same_sampling_interval_q"},
        "difference_persistence_call": {"difference transient": "difference_transient_p", "difference persistent": "difference_persistent_p"},
        "response_persistence_call": {"response back to baseline": "response_back_to_baseline_p", "response sustained": "response_sustained_p"},
        "difference_changed_call": {"difference changed": "screen_q"}, "changed_difference_time_call": {"changed difference at t": "screen_q"},
        "peak_time_call": {"peak later": "peak_time_q", "peak earlier": "peak_time_q"}, "size_changed_call": {"size changed": "size_changed_q"}}
VALUE_COL = {"divergence at any time point": "divergence_call", "time points with a difference": "difference_time_call",
             "pre-existing difference": "pre_existing_call", "divergence time": "divergence_time_call",
             "onset time": "onset_time_call", "order of onset and divergence": "onset_divergence_order_call",
             "difference transient or persistent": "difference_persistence_call",
             "response back to baseline or sustained": "response_persistence_call",
             "difference changed by a second intervention": "difference_changed_call",
             "time points of the changed difference": "changed_difference_time_call",
             "peak time of the difference changed": "peak_time_call", "size of the difference changed": "size_changed_call"}
SECOND_COLS = {"difference_changed_call", "changed_difference_time_call", "peak_time_call", "size_changed_call"}


def candidates(value, l):
    col = VALUE_COL[value]
    second = col in SECOND_COLS
    if second:
        if l == "mln_rna":
            return pd.DataFrame(), "lymph node RNA not a candidate for effect modification values"
        src = [(SECOND[l][0], "WT vs IFNAR_KO", SECOND[l][1])]
    else:
        src = [(FIRST[(l, g)][0], g, FIRST[(l, g)][1]) for g in GENOS if not (l == "mln_rna" and g == "WT")]
    parts, notes = [], []
    for r, g, a in src:
        gen = r[col].astype(str).map(generic)
        sig = gen.isin(STAT[col].keys())
        d = pd.DataFrame(index=r.index[sig])
        if not len(d):
            continue
        d["call"], d["callraw"] = gen[sig].values, r.loc[sig, col].astype(str).values
        d["statname"] = [STAT[col][c] for c in d.call]
        d["stat"] = [float(r.at[i, sn]) for i, sn in zip(d.index, d.statname)]
        d["effect"] = (r.loc[sig, "max_abs_changed_difference"] if second else r.loc[sig, "max_abs_difference"]).abs().values
        d["label"] = r.loc[sig, "label"].values
        d["named"] = [is_named(i, lb, l) for i, lb in zip(d.index, d.label)]
        d["layer"], d["genotype"], d["fid"] = l, g, d.index
        d["key"] = l + "|" + g + "|" + d.index.astype(str)
        if col != "pre_existing_call":
            pre = (PRE[(l, "WT")] | PRE[(l, "IFNAR_KO")]) if second else PRE[(l, g)]
            d = d[~d.index.isin(list(pre))]
        if col == "peak_time_call":
            ps = PSIGN[l].reindex(d.index)
            keep = ((ps.sign_1 == ps.sign_2) & (ps.cross_1 <= CROSS_MAX) & (ps.cross_2 <= CROSS_MAX)).to_numpy()
            d = d[keep]
        if col == "difference_time_call":
            tps = [float(t) for t in a["time_points"]]

            def ok(c):
                ts = [float(x) for x in c.split(" at ", 1)[1].split(", ")]
                idx = [tps.index(t_) for t_ in ts]
                return 3 <= len(ts) <= 5 and tps[0] not in ts and idx == list(range(idx[0], idx[0] + len(idx)))
            d = d[np.array([ok(c) for c in d.callraw], bool)] if len(d) else d
        if col == "changed_difference_time_call" and len(d):
            d["ntimes"] = d.callraw.str.count(",") + 1
        # difference curves for the readability rule (and the pre-existing rule)
        if len(d):
            if second:
                okk = np.ones(len(d), bool)
                for g_ in GENOS:
                    okk &= spike_ok(differences(l, g_).loc[d.index]).to_numpy()
            else:
                G = differences(l, g).loc[d.index]
                okk = spike_ok(G).to_numpy().copy()         # a copy: pandas 3 returns a read-only array
                if col == "pre_existing_call":
                    g1 = G.iloc[:, 0].abs()
                    ratio = G.iloc[:, 1:].abs().max(axis=1) / g1
                    same = (np.sign(G.iloc[:, 1:]).eq(np.sign(G.iloc[:, 0]), axis=0)).all(axis=1)
                    okk &= ((ratio >= 0.5) & (ratio <= 2.0) & same).to_numpy()
            d = d[okk]
        parts.append(d)
    C = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    if col == "divergence_time_call" and len(C):
        C = C[C.call.eq(BEGAN)]
        if len(C):
            ex_ = np.array([expressed(l, g_, f_) for g_, f_ in zip(C.genotype, C.fid)], bool)
            notes.append(f"expressed features only ({int(ex_.sum())} of {len(C)} dated candidates)")
            C = C[ex_]
    return C, "; ".join(notes)


def pick(C):
    C = C[np.isfinite(C.stat)]
    why = []
    if "ntimes" in C and C.ntimes.notna().any():
        C = C[C.ntimes == C.ntimes.max()]
        why.append(f"most confirmed time points ({int(C.ntimes.max())})")
    qmin = C.stat.min()
    near = C[C.stat <= 2 * qmin]
    pool = near[near.named] if near.named.any() else near
    best = pool.stat.min()
    tie = pool[np.isclose(pool.stat, best, rtol=1e-9, atol=0)].sort_values(["effect", "key"], ascending=[False, True])
    row = tie.iloc[0]
    why.append(f"smallest {row.statname} = {qmin:.3g} among {len(C)} candidates")
    if not np.isclose(row.stat, qmin, rtol=1e-9, atol=0):
        why.append(f"named feature within a factor of 2 ({row.stat:.3g}) preferred")
    if len(tie) > 1:
        why.append(f"{len(tie)} tied, larger effect then id")
    return row, "; ".join(why)


def sig_count(value, l):
    s = LONG[(LONG.value == value) & (LONG.layer == l) & (LONG.unit != "feature x time points")]
    col = VALUE_COL.get(value)
    keys = set(STAT[col].keys()) | {"at or before t_1"} if col else {"lag changed"}
    return int(s[s.call.isin(keys)]["count"].sum())


values = list(EX_LUNG.value)


def layer_rows(value, lift=()):
    """One row per other layer for a value; the layers in `lift` take their candidates without the colour rule."""
    rows = []
    q_lung = float(EX_LUNG.loc[EX_LUNG.value == value, "stat"].iloc[0])
    for l in OTHER:
        lifted = l in lift
        rec = dict(value=value, layer=l, n_candidates=0, feature_id="", name="", call="", genotype="", stat_name="",
                   q=np.nan, q_lung_example=q_lung, score=np.nan, calls_in_layer=0, note="")
        if value == "lag changed by a second intervention":
            d = LAGD.set_index("layer")
            if l in d.index and d.at[l, "lag_changed_call"] == "lag changed":
                rec.update(n_candidates=1, feature_id=l, name=l, call="lag changed", genotype="IFNAR_KO vs WT",
                           stat_name="lag_changed_q", q=float(d.at[l, "lag_changed_q"]), calls_in_layer=1,
                           note=f"change of the lag {d.at[l, 'lag_difference']:.3g} days")
        elif value in VALUE_COL:
            if not TINT_OK[l] and not lifted:
                rec["note"] = "colour rule: full colour below 2:1 with white, tint panels not used"
            else:
                C, note = candidates(value, l)
                rec["note"] = note
                rec["calls_in_layer"] = sig_count(value, l)
                if len(C):
                    row, why = pick(C)
                    rec.update(n_candidates=len(C), feature_id=row.fid, name=row.label, call=row.callraw,
                               genotype=row.genotype, stat_name=row.statname, q=float(row.stat),
                               note="; ".join(x for x in (note, why, "colour rule lifted: the layer has no candidate "
                                                         "value under it" if lifted else "") if x))
                    best[(value, l)] = row
        else:
            rec["note"] = "no significant call in this layer"
        if np.isfinite(rec["q"]):
            rec["score"] = np.log10(max(rec["q"], 1e-300)) - np.log10(q_lung)
        rows.append(rec)
    return rows


FORBID = {("gut_species", "pre-existing difference")}
best = {}
A = pd.DataFrame([r_ for value in values for r_ in layer_rows(value)])
ok_ = A[np.isfinite(A.score) & ~pd.Series([(l_, v_) in FORBID for l_, v_ in zip(A.layer, A.value)], index=A.index)]
LIFTED = [l for l in OTHER if l not in set(ok_.layer) and not TINT_OK[l]]
if LIFTED:
    best = {}
    A = pd.DataFrame([r_ for value in values for r_ in layer_rows(value, LIFTED)])
    print("colour rule lifted for", LIFTED)
# assignment: rows layers, columns values; cost = score, tie-break by more calls then value order
BIG = 1e6
cost = np.full((len(OTHER), len(values)), BIG)
for _, r in A.iterrows():
    if np.isfinite(r.score):
        i, j = OTHER.index(r.layer), values.index(r.value)
        cost[i, j] = r.score - 1e-6 * np.log10(1 + r.calls_in_layer) + 1e-9 * j
for l_, v_ in FORBID:
    cost[OTHER.index(l_), values.index(v_)] = BIG
ri, ci = linear_sum_assignment(cost)
assert (cost[ri, ci] < BIG).all(), "a layer without any candidate value"
A["chosen"] = False
for i, j in zip(ri, ci):
    A.loc[(A.layer == OTHER[i]) & (A.value == values[j]), "chosen"] = True
# information only: the assignment without the pre-existing value in a gut species (set aside
# for a gut species whose difference looks like a cage effect), so the report can show what it would change
cost2 = cost.copy()
cost2[OTHER.index("gut_species"), values.index("pre-existing difference")] = BIG
ri2, ci2 = linear_sum_assignment(cost2)
A["chosen_without_gut_pre_existing"] = False
for i, j in zip(ri2, ci2):
    A.loc[(A.layer == OTHER[i]) & (A.value == values[j]), "chosen_without_gut_pre_existing"] = True
A["forbidden"] = [(l_, v_) in FORBID for l_, v_ in zip(A.layer, A.value)]
A.to_csv(os.path.join(OUT, "layer_assignment.tsv"), sep="\t", index=False)

# the example table after the assignment
EX = EX_LUNG.copy()
for c in ("curve", "later_ratio", "sign_kept"):
    if c not in EX:
        EX[c] = np.nan
EX["moved_from"] = ""
for i, j in zip(ri, ci):
    l, value = OTHER[i], values[j]
    r = A[(A.layer == l) & (A.value == value)].iloc[0]
    k = EX.index[EX.value == value][0]
    moved_from = f"{EX.at[k, 'name']} ({EX.at[k, 'layer']})"
    why = (f"layer assignment: {LNAME[l]} gets this value (score log10 q - log10 q of the lung example = "
           f"{r.score:.2f}; best assignment over the five other layers); {r.note}")
    EX.loc[k, ["layer", "genotype", "feature_id", "name", "call", "stat_name", "stat", "why", "moved_from"]] = [
        l, r.genotype, r.feature_id, r["name"], r.call, r.stat_name, r.q, why, moved_from]
    EX.loc[k, "status"] = "significant"
    EX.loc[k, "named"] = True if value.startswith("lag") else is_named(r.feature_id, r["name"], l)
    EX.loc[k, "other_calls"] = ""
    if value in VALUE_COL and VALUE_COL[value] not in SECOND_COLS:
        G = differences(l, r.genotype).loc[r.feature_id]
        EX.loc[k, "curve"] = "; ".join(f"day {d:g}: {v:.3g}" for d, v in G.items())
    elif value in VALUE_COL:
        EX.loc[k, "curve"] = " | ".join(f"{g}: " + "; ".join(f"day {d:g}: {v:.3g}" for d, v in
                                                          differences(l, g).loc[r.feature_id].items()) for g in GENOS)
# explicit check of the chosen features against the panel rules, recomputed from the difference curves and the calls
CHECK = []
for i, j in zip(ri, ci):
    l, value = OTHER[i], values[j]
    r = A[(A.layer == l) & (A.value == value)].iloc[0]
    if value not in VALUE_COL:
        CHECK.append(f"{l} / {value}: lag panel ({r['name']}), no difference-curve rule")
        continue
    gs = GENOS if VALUE_COL[value] in SECOND_COLS else [r.genotype]
    curves = {g: differences(l, g).loc[r.feature_id] for g in gs}
    srt = {g: np.sort(np.abs(c.to_numpy(float)))[::-1] for g, c in curves.items()}
    spike = {g: float(a_[0] / a_[1]) for g, a_ in srt.items()}
    msg = f"{l} / {value}: {r['name']}; largest/second largest |difference| " + ", ".join(
        f"{g} {v:.2f}" for g, v in spike.items())
    ok = all(v <= SPIKE_MAX for v in spike.values())
    if value == "pre-existing difference":
        c = curves[r.genotype]
        ratio = float(c.iloc[1:].abs().max() / abs(c.iloc[0]))
        same = bool((np.sign(c.iloc[1:]) == np.sign(c.iloc[0])).all())
        msg += f"; later |difference| max / day 1 {ratio:.2f}; sign of day 1 kept on every later day {same}"
        ok &= (0.5 <= ratio <= 2.0) and same
    if value == "time points with a difference":
        tps = [float(t) for t in FIRST[(l, r.genotype)][1]["time_points"]]
        ts = [float(x) for x in str(r.call).split(" at ", 1)[1].split(", ")]
        idx = [tps.index(t_) for t_ in ts]
        contig = idx == list(range(idx[0], idx[0] + len(idx)))
        msg += (f"; confirmed days {', '.join(f'{t:g}' for t in ts)} (contiguous {contig}, "
                f"without day {tps[0]:g} {tps[0] not in ts})")
        ok &= 3 <= len(ts) <= 5 and contig and tps[0] not in ts
    msg += f"; passes {ok}"
    assert ok, msg
    CHECK.append(msg)
open(os.path.join(OUT, "layer_assignment_check.txt"), "w", encoding="utf-8").write("\n".join(CHECK) + "\n")
print("\n".join(CHECK))
EX.to_csv(os.path.join(OUT, "examples_all_layers.tsv"), sep="\t", index=False)


# ---------------------------------------------------------------------------------------------------------------
# The examples drawn in Fig. 5c-q: the selected example of each value (inputs/examples_selected.tsv) when this run
# returns its call (for the divergence time also: on an expressed feature), otherwise the example of the rule above.
def _result(l, g, second):
    stem = f"ind_second_{l}" if second else f"ind_first_{l}_{g}"
    r, _a = load_res(stem)
    qx = pd.read_csv(os.path.join(OUT, f"qextra_second_{l}.tsv" if second else f"qextra_first_{l}_{g}.tsv"), sep="\t",
                     index_col=0)
    r["screen_q" if second else "pre_q"] = qx["screen_q" if second else "pre_q"].reindex(r.index).values
    return r


def selected_now(s):
    """(call of the selected example in this run, name of its statistic, statistic); the call is '' when the feature
    or layer is not in the result."""
    v, l, g, fid = s.value, s.layer, s.genotype, s.feature_id
    if v == "lag between omics layers":
        d = pd.read_pickle(os.path.join(PKL, f"layer_lag_{g}.pkl")).set_index("layer")
        return (str(d.at[l, "lag_call"]), "lag_q", float(d.at[l, "lag_q"])) if l in d.index else ("", "", np.nan)
    if v == "lag changed by a second intervention":
        d = LAGD.set_index("layer")
        return (str(d.at[l, "lag_changed_call"]), "lag_changed_q", float(d.at[l, "lag_changed_q"])) if l in d.index else ("", "", np.nan)
    if v == "order of one feature between layers":
        a_, b_ = fid.split(" / ")
        o = pd.read_pickle(os.path.join(PKL, f"layer_order_{g}.pkl"))
        hit = o[(o.a.astype(str) == a_) & (o.b.astype(str) == b_)]
        if not len(hit):
            return "", "", np.nan
        c = str(hit.layer_order_call.iloc[0])
        sn = "same_sampling_interval_q" if c == "same sampling interval" else "layer_order_q"
        return c, sn, float(hit[sn].iloc[0])
    col = VALUE_COL[v]
    r = _result(l, g, col in SECOND_COLS)
    if fid not in r.index:
        return "", "", np.nan
    c = str(r.at[fid, col])
    sn = STAT[col].get(generic(c), "")
    if not sn and c == "not significant" and len(set(STAT[col].values())) == 1:     # the statistic of the value
        sn = next(iter(STAT[col].values()))
    return c, sn, float(r.at[fid, sn]) if sn else np.nan


SEL = pd.read_csv(os.path.join(flu_paths.INPUTS, "examples_selected.tsv"), sep="\t")
assert list(SEL.value) == list(EX.value)
FINAL, KEPT = EX.copy(), []
for k, s in SEL.iterrows():
    e = EX.loc[k]
    same = (s.layer, s.genotype, str(s.feature_id)) == (e.layer, e.genotype, str(e.feature_id))
    call, sn, stat = selected_now(s)
    holds = bool(call == str(s.call) and sn != "" and np.isfinite(stat))
    is_expr = True
    if holds and s.value == "divergence time":
        is_expr = expressed(s.layer, s.genotype, s.feature_id)
    keep_ = holds and is_expr
    KEPT.append(dict(value=s.value, selected_layer=s.layer, selected_genotype=s.genotype, selected_feature=s.feature_id,
                     selected_name=s["name"], selected_call=s.call, call_in_this_run=call, call_holds=holds,
                     expressed=is_expr if s.value == "divergence time" else "", kept=keep_,
                     example_layer=s.layer if keep_ else e.layer, example_genotype=s.genotype if keep_ else e.genotype,
                     example_feature=s.feature_id if keep_ else e.feature_id, example_name=s["name"] if keep_ else e["name"],
                     example_call=call if keep_ else e.call, stat_name=sn if keep_ else e.stat_name,
                     stat=stat if keep_ else e.stat))
    if not keep_ or same:
        continue
    why = f"selected example kept: this run returns its call; {sn} = {stat:.3g}"
    FINAL.loc[k, ["layer", "genotype", "feature_id", "name", "call", "stat_name", "stat", "why", "moved_from"]] = [
        s.layer, s.genotype, s.feature_id, s["name"], call, sn, stat, why, ""]
    FINAL.loc[k, "status"] = "not significant" if call == "not significant" else "significant"
    FINAL.loc[k, "named"] = bool(s.named)
    FINAL.loc[k, "other_calls"] = ""
    FINAL.loc[k, ["later_ratio", "sign_kept"]] = np.nan
    if s.value in VALUE_COL and VALUE_COL[s.value] not in SECOND_COLS:
        FINAL.loc[k, "curve"] = "; ".join(f"day {d:g}: {v:.3g}" for d, v in differences(s.layer, s.genotype).loc[s.feature_id].items())
    elif s.value in VALUE_COL:
        FINAL.loc[k, "curve"] = " | ".join(f"{g}: " + "; ".join(f"day {d:g}: {v:.3g}" for d, v in
                                                                 differences(s.layer, g).loc[s.feature_id].items()) for g in GENOS)
    else:
        FINAL.loc[k, "curve"] = np.nan
FINAL["replicates_needed"] = np.nan
k_ = FINAL.index[FINAL.value.eq("divergence time")][0]
if FINAL.at[k_, "status"] == "not significant":
    # replicates needed per group and time point to resolve the divergence time: the fit of step s01 for the layer
    # and genotype (test_intervention with the layer fit settings on the features that constant_features.keep retains) with
    # n_needed=True; its calls must equal the stored result
    import fit_omics_layers as _L
    import constant_features as _CF
    l_, g_, f_ = FINAL.at[k_, "layer"], FINAL.at[k_, "genotype"], str(FINAL.at[k_, "feature_id"])
    files_, lab_col_ = [(f, lc) for n, f, lc, _t in _L.LAYERS if n == l_][0]
    V_, m_, _lab_ = _L.load(files_, lab_col_)
    mg_ = m_[m_.genotype == g_]
    kf_ = _CF.keep(V_, [mg_.index], "separate", l_, g_)
    rn_ = _L.test_intervention(V_.loc[kf_, mg_.index], mg_, "dose_str", "Low", "High", **_L.INTERVENTION_KW, n_needed=True)
    r0_ = _result(l_, g_, False)
    for c_ in ("divergence_call", "divergence_time_call", "divergence_change_point", "divergence_time_q"):
        assert str(rn_.at[f_, c_]) == str(r0_.at[f_, c_]), (c_, rn_.at[f_, c_], r0_.at[f_, c_])
    tk_ = int(float(rn_.at[f_, "divergence_change_point"]))
    FINAL.at[k_, "replicates_needed"] = int(float(rn_.at[f_, f"divergence_time_n_needed@{tk_}"]))
    print(f"divergence time example {FINAL.at[k_, 'name']}: not significant, replicates needed "
          f"{int(FINAL.at[k_, 'replicates_needed'])} (interval ending at day {tk_}; normal approximation "
          f"{float(rn_.at[f_, f'divergence_time_n_needed_normal@{tk_}']):.2f})")
KEPT = pd.DataFrame(KEPT)
KEPT.to_csv(os.path.join(OUT, "examples_selected_check.tsv"), sep="\t", index=False)
print(KEPT[["value", "selected_name", "call_in_this_run", "kept", "example_name", "example_layer"]].to_string(index=False))
FINAL.to_csv(os.path.join(OUT, "examples.tsv"), sep="\t", index=False)
layers = set(EX.layer) | ({"lung_rna", "lung_protein"} if (EX.layer == "lung_rna vs lung_protein").any() else set())
print("layers in the examples:", sorted(layers))
assert {"lung_rna", "lung_protein", *OTHER} <= layers
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 50)
print(A[A.chosen][["layer", "value", "name", "call", "genotype", "stat_name", "q", "q_lung_example", "score",
                   "calls_in_layer", "n_candidates"]].to_string(index=False))
