"""processing.tsv, the processing units of every layer and genotype of the influenza experiment with the cells
(dose and day) they hold, and which contrasts each confound touches, with the algebra.

Inputs (read from the deliveries of the providers and the FASTQ headers; analysed samples only, days 1-7):
  inputs/processing_per_sample.tsv            delivery, run unit (MS plate, flowcell lane, metabolomics delivery),
                                                     run order (MS file number) per sample
  inputs/rna_library_qc_per_sample.tsv        library GC of every RNA library (vendor QC table)
  inputs/metabolomics_injection_order.tsv     injection order per metabolomics mode (mzML time stamps)
Model of one feature: y(g, d, t, i) = mu + alpha(g, d, t) + b(g, d, t, i) + e, b the processing effect of sample i.
Dose difference of genotype g at day t: delta_g(t) = [alpha(g,H,t) - alpha(g,L,t)] + [bbar(g,H,t) - bbar(g,L,t)] + noise.
Difference of the differences (effect modification): theta(t) = delta_KO(t) - delta_WT(t).
Writes sensitivity/processing.tsv and sensitivity/processing_by_day.tsv. Usage: python processing.py (through
run_influenza.py)"""
import os

import numpy as np
import pandas as pd

import flu_paths  # noqa: E402
P1 = flu_paths.INPUTS                           # the per-sample processing tables deposited in inputs/
TABLES = flu_paths.SENS
LN = {"lung_rna": "lung RNA", "lung_protein": "lung protein", "blood_rna": "blood RNA", "mln_rna": "lymph node RNA",
      "lung_metab": "lung metabolome", "plasma_metab": "plasma metabolome", "gut_species": "gut species"}
S = pd.read_csv(os.path.join(P1, "processing_per_sample.tsv"), sep="\t")
S = S[S.analysed.astype(bool) & S.day.between(1, 7) & S.dose.isin(["High", "Low"])].copy()
S["day"] = S.day.astype(int)
Q = pd.read_csv(os.path.join(P1, "rna_library_qc_per_sample.tsv"), sep="\t")
Q = Q[Q.analysed.astype(bool) & Q.day.between(1, 7) & Q.dose.isin(["High", "Low"])].copy()
Q["day"] = Q.day.astype(int)
I = pd.read_csv(os.path.join(P1, "metabolomics_injection_order.tsv"), sep="\t")
I = I[~I.is_qc.astype(bool) & I.day.between(1, 7) & I.dose_str.isin(["High", "Low"])].copy()
I["day"] = I.day.astype(int)
_an = set(zip(S.layer, S.genotype, S.sample_id.astype(str)))          # analysed samples only (QC-removed mice out)
I = I[[k in _an for k in zip(I.layer, I.genotype, I["sample_id"].astype(str))]].copy()
DOSE = {"High": "30,000 TCID50", "Low": "300 TCID50"}


def cells(df, dose_col="dose"):
    out = []
    for d in ("High", "Low"):
        x = df[df[dose_col] == d].groupby("day").size()
        if len(x):
            out.append(f"{DOSE[d]}: " + ", ".join(f"d{k}({v})" for k, v in x.items()))
    return "; ".join(out)


def runs(v):
    """positions as compact runs: 1-15, 52-57"""
    v = sorted(int(x) for x in v)
    out, a = [], v[0]
    for x, y in zip(v, v[1:] + [None]):
        if y != x + 1:
            out.append(f"{a}-{x}" if x != a else f"{a}")
            a = y
    return ", ".join(out)


def by_day(df, unit_col):
    """per day: are the run units of the two doses the same, disjoint (dose = unit on that day) or mixed?"""
    res = {}
    for t, x in df.groupby("day"):
        uh, ul = set(x[x.dose == "High"][unit_col]), set(x[x.dose == "Low"][unit_col])
        if not uh or not ul:
            res[t] = "one dose only"
        elif uh.isdisjoint(ul):
            res[t] = "disjoint"
        elif uh == ul and len(uh) == 1:
            res[t] = "same unit"
        else:
            res[t] = "mixed"
    return res


rows, day_rows = [], []
DELIV_ALG = ("constant per genotype: cancels exactly in every dose difference delta_g(t) and, if additive, in theta(t); does not "
             "cancel when the delivery scales the signal (y = c_g x signal + b_g gives theta = c_KO delta*_KO - c_WT "
             "delta*_WT) or interacts with dose; in the joint analysis the z-score over both genotypes makes b_g part of "
             "each feature's scale")
for (layer, g), x in S.groupby(["layer", "genotype"]):
    shared = S[(S.layer == layer) & (S.genotype != g)].delivery.unique().tolist()
    rows.append(dict(layer=layer, genotype=g, factor="delivery", unit="; ".join(sorted(x.delivery.unique())),
                     samples=len(x), cells=cells(x),
                     shared_with_other_genotype=("project shared, no flowcell lane shared" if layer == "gut_species"
                                                 else "no"),
                     days_dose_disjoint="", contrasts_touched=(
                         "every comparison across genotypes: effect modification (difference changed, changed time points, peak "
                         "time, size), lag change, genotype shifts, any cross-genotype comparison of shares; not the "
                         "within-genotype dose contrasts (additive delivery effect)"), algebra=DELIV_ALG))
    units = x.run_unit.astype(str)
    kind = ("MS acquisition (plate)" if layer == "lung_protein" else "metabolomics delivery" if "metab" in layer
            else "flowcell lane (first-read header)")
    bd = by_day(x.assign(run_unit=units), "run_unit")
    disj = [t for t, v in bd.items() if v == "disjoint"]
    for t, v in bd.items():
        day_rows.append(dict(layer=layer, genotype=g, factor=kind, day=t, doses_and_units=v,
                             high_units="; ".join(sorted(set(x[(x.day == t) & (x.dose == "High")].run_unit.astype(str)))),
                             low_units="; ".join(sorted(set(x[(x.day == t) & (x.dose == "Low")].run_unit.astype(str))))))
    for u, xu in x.groupby(units):
        rows.append(dict(layer=layer, genotype=g, factor=kind, unit=u, samples=len(xu), cells=cells(xu),
                         shared_with_other_genotype="no", days_dose_disjoint=", ".join(map(str, disj)),
                         contrasts_touched=("dose difference on the days where the two doses sit on different units "
                                            f"(days {', '.join(map(str, disj))}): divergence and its time points, "
                                            "change points and divergence time, onset, persistence, the lags and the "
                                            "IFNAR-KO side of the effect modification" if disj else
                                            "none within the genotype when every day holds both doses on the same units "
                                            "in balance; otherwise the days listed"),
                         algebra=("a unit effect cancels in delta_g(t) only when bbar(g,H,t) = bbar(g,L,t), that is when "
                                  "both doses of day t sit on the same units in the same proportion; on a day where the "
                                  "doses sit on different units the unit difference enters delta_g(t) and theta(t)")))
    # acquisition order (protein): run order of the doses
    if layer == "lung_protein":
        ro = x.run_order.astype(float)
        hi, lo = ro[x.dose == "High"], ro[x.dose == "Low"]
        rho = float(pd.Series(ro.values).corr(pd.Series((x.dose == "High").astype(float).values), method="spearman"))
        rows.append(dict(layer=layer, genotype=g, factor="acquisition order (MS file number)",
                         unit=f"30,000 TCID50 files {int(hi.min())}-{int(hi.max())}; 300 TCID50 files {int(lo.min())}-{int(lo.max())}",
                         samples=len(x), cells=cells(x), shared_with_other_genotype="no",
                         days_dose_disjoint="1-7 (" + ("every 30,000 TCID50 sample before every 300 TCID50 sample"
                                                       if hi.max() < lo.min() else "doses interleaved") + ")",
                         contrasts_touched=("every dose difference: a drift between the two acquisition blocks adds the same "
                                            "offset to delta_g(t) on every day (pre-existing difference at t1, persistent "
                                            "difference, divergence); a drift within a block moves the differences by day order"),
                         algebra=(f"dose = block (Spearman of file number with high dose {rho:.2f}); bbar(g,H,t) - "
                                  "bbar(g,L,t) = drift between blocks + drift by position within the block; does not "
                                  "cancel in delta_g(t); cancels in theta(t) only if both genotypes' runs drifted alike")))
    if layer in ("lung_metab", "plasma_metab"):
        im = I[(I.layer == layer) & (I.genotype == g)]
        for mode, xm in im.groupby("mode"):
            hi, lo = xm[xm.dose_str == "High"].injection_order, xm[xm.dose_str == "Low"].injection_order
            rho = float(xm.injection_order.corr((xm.dose_str == "High").astype(float), method="spearman"))
            rows.append(dict(layer=layer, genotype=g, factor="injection order (mzML time stamps)",
                             unit=f"{xm.delivery.iloc[0]} {mode}: 30,000 TCID50 positions {runs(hi)}; "
                                  f"300 TCID50 positions {runs(lo)}",
                             samples=len(xm), cells=cells(xm, "dose_str"), shared_with_other_genotype="no",
                             days_dose_disjoint="1-7 (" + ("all 30,000 TCID50 injections before all 300 TCID50 injections"
                                                           if hi.max() < lo.min() else
                                                           "30,000 TCID50 injections before and after the 300 TCID50 block")
                                                + ")",
                             contrasts_touched=("every dose difference of the layer (as for the protein acquisition blocks)"),
                             algebra=(f"Spearman of injection position with high dose {rho:.2f}; a drift between the "
                                      "blocks enters delta_g(t) on every day and does not cancel; in theta(t) it cancels "
                                      "only if both deliveries drifted alike")))
    if layer in ("lung_rna", "blood_rna", "mln_rna"):
        qg = Q[(Q.layer == layer) & (Q.genotype == g)]
        gc = qg.groupby(["day", "dose"]).GC.mean().unstack()
        dif = (gc.get("High") - gc.get("Low")).dropna()
        lowgc = qg.assign(low=qg.GC < 47.5).groupby(["day", "dose"]).low.agg(["sum", "size"]).unstack()
        big = [t for t in dif.index if lowgc.loc[t, ("sum", "High")] != lowgc.loc[t, ("sum", "Low")]]
        rows.append(dict(layer=layer, genotype=g, factor="library GC (vendor QC)",
                         unit=f"GC {qg.GC.min():.2f}-{qg.GC.max():.2f}% (SD {qg.GC.std():.2f}); libraries below 47.5%: "
                              f"{int((qg.GC < 47.5).sum())}",
                         samples=len(qg), cells="by day: mean GC 30,000 minus 300 TCID50; libraries below 47.5% GC at "
                         "30,000 and 300 TCID50: " + "; ".join(
                             f"d{int(t)} {v:+.2f}, {int(lowgc.loc[t, ('sum', 'High')])}/{int(lowgc.loc[t, ('size', 'High')])} "
                             f"and {int(lowgc.loc[t, ('sum', 'Low')])}/{int(lowgc.loc[t, ('size', 'Low')])}"
                             for t, v in dif.items()),
                         shared_with_other_genotype="no",
                         days_dose_disjoint=(", ".join(str(int(t)) for t in big) + " (libraries below 47.5% GC in one "
                                             "dose group only or unequal numbers)") if len(big) else
                         "none (no library below 47.5% GC, or equal numbers in both doses)",
                         contrasts_touched=("the dose differences of the days listed: day-1 change points, pre-existing calls, "
                                            "divergence time, the lags behind lung RNA and the lag changes (lung RNA is the "
                                            "reference), the IFNAR-KO side of the lung RNA effect modification"
                                            if len(big) else "none detected"),
                         algebra=("a gene-specific library-quality effect beta_f x GC_i does not cancel in delta_g(t) "
                                  "when the mean GC differs between the doses of day t: it adds beta_f x (GCbar_H - "
                                  "GCbar_L); it enters theta(t) through the IFNAR-KO difference only")))
for g, x in S[S.layer == "gut_species"].groupby("genotype"):
    pass
P = pd.DataFrame(rows)
general = [
    dict(layer="all", genotype="both", factor="model", unit="y(g,d,t,i) = mu + alpha(g,d,t) + b(g,d,t,i) + e",
         samples=np.nan, cells="", shared_with_other_genotype="", days_dose_disjoint="",
         contrasts_touched="dose difference within a genotype", algebra=(
             "delta_g(t) = [alpha(g,H,t) - alpha(g,L,t)] + [bbar(g,H,t) - bbar(g,L,t)]: a processing effect cancels "
             "exactly when the two dose groups of day t carry the same mean effect (one delivery per genotype, both "
             "doses on the same units in balance); dose-blocked acquisition (protein, metabolites) and dose-specific "
             "flowcells or library quality on a day do not cancel")),
    dict(layer="all", genotype="both", factor="model", unit="theta(t) = delta_KO(t) - delta_WT(t)", samples=np.nan,
         cells="", shared_with_other_genotype="", days_dose_disjoint="", contrasts_touched="difference of two differences "
         "(effect modification)", algebra=(
             "an additive genotype constant b_g cancels in each difference and so in theta(t); a delivery that interacts with "
             "dose ([bbar(KO,H,t) - bbar(KO,L,t)] - [bbar(WT,H,t) - bbar(WT,L,t)] not 0) or scales the signal "
             "(theta = c_KO delta*_KO - c_WT delta*_WT) does not cancel; size changed and the direction of the size "
             "change are the most exposed values, peak times only through dose-dependent processing differences")),
    dict(layer="all", genotype="both", factor="model", unit="L_g and D = L_KO - L_WT", samples=np.nan, cells="",
         shared_with_other_genotype="", days_dose_disjoint="", contrasts_touched="lag behind lung RNA, lag change",
         algebra=("each lag is computed within one genotype, so a genotype constant cancels inside it; a processing "
                  "effect that differs between the doses on a particular day moves that genotype's change points and "
                  "does not cancel in L_g or in D (the IFNAR-KO day-1 library GC imbalance of lung RNA moves IFNAR-KO lung "
                  "RNA change points to day 1)")),
    dict(layer="all", genotype="both", factor="model", unit="genotype confounded with processing", samples=np.nan,
         cells="", shared_with_other_genotype="", days_dose_disjoint="", contrasts_touched="every genotype comparison",
         algebra=("no sample of one genotype shares a delivery, MS run, metabolomics delivery or flowcell lane with the "
                  "other genotype, so batch_col cannot separate genotype from processing (it would be collinear with "
                  "genotype); within a genotype batch_col can model lanes that hold both doses, not acquisition blocks "
                  "that coincide with dose")),
]
P = pd.concat([P, pd.DataFrame(general)], ignore_index=True)
P.to_csv(os.path.join(TABLES, "processing.tsv"), sep="\t", index=False)
D = pd.DataFrame(day_rows)
D.to_csv(os.path.join(TABLES, "processing_by_day.tsv"), sep="\t", index=False)
pd.set_option("display.width", 300); pd.set_option("display.max_colwidth", 120); pd.set_option("display.max_rows", 200)
print(P[["layer", "genotype", "factor", "unit", "samples", "days_dose_disjoint"]].to_string(index=False))
print(D.pivot_table(index=["layer", "genotype"], columns="day", values="doses_and_units", aggfunc="first").to_string())
