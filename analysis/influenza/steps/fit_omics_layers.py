"""Fit the individual layers and the joint matrix. The gut layer uses CLR values.

Individual: each layer on its own scale and its own animals -- first order (dose within each
genotype; persistence margin "sd:2", change-point timing) and second order (dose x genotype; profile test).
Joint: every feature z-scored within its layer, columns keyed to
the animal, only animals measured in every layer, one matrix, one prior, one screen, one FDR. Lymph node RNA
is left out of the joint call (two contaminated day-3 nodes; no WT
day-1 samples) but is run individually and flagged.
Control for the joint-vs-individual comparison: each layer alone on the SAME z-scored rows and the
SAME animals as the joint call, so the only difference is the shared prior and the shared FDR.

Outputs: the tables of layers/.
"""
import os, sys, time, warnings
warnings.filterwarnings("ignore")
import flu_paths
import constant_features as CF
import numpy as np
import pandas as pd
import kudirect
from kudirect import test_intervention
from kudirect import test_second_intervention
from kudirect.second_order import _interaction, _usable_days

DATA = flu_paths.DATA
OUT = flu_paths.LAYERS_DIR
os.makedirs(OUT, exist_ok=True)
DOSES, GENOTYPES, DAYS = ("Low", "High"), ("WT", "IFNAR_KO"), list(range(1, 8))
INTERVENTION_KW = dict(time_col="day", warn_first_time_point=False, persistence_margin="sd:2&peak:0.5", persistence_tail="mean",
           timing="change_point", n_boot=200, seed=0)
LAYERS = [  # name, [(matrix, meta)], label column, molecular type
    ("lung_protein", [("raw_prot.tsv", "sample_meta.tsv"),
                      ("raw_prot_ifnar.tsv", "sample_meta_ifnar.tsv")], "geneSymbol", "protein"),
    ("lung_rna", [("rna_lung_matrix.tsv", "rna_lung_meta.tsv")], "label", "transcript"),
    ("blood_rna", [("rna_pbmc_matrix.tsv", "rna_pbmc_meta.tsv")], "label", "transcript"),
    ("mln_rna", [("rna_mln_matrix.tsv", "rna_mln_meta.tsv")], "label", "transcript"),
    ("lung_metab", [("metab_lung_matrix.tsv", "metab_lung_meta.tsv")], "label", "metabolite"),
    ("plasma_metab", [("metab_plasma_matrix.tsv", "metab_plasma_meta.tsv")], "label", "metabolite"),
    ("gut_species", [("metagenome_species_matrix.tsv", "metagenome_meta.tsv")], "label", "microbe"),
]


def load(files, label_col):
    Vs, Ms, Ls = [], [], []
    for mf, sf in files:
        X = pd.read_csv(os.path.join(DATA, mf), sep="\t", index_col=0, low_memory=False)
        m = pd.read_csv(os.path.join(DATA, sf), sep="\t").set_index("sample_id")
        if "genotype" not in m.columns:
            m["genotype"] = "WT"
        if "is_recovery" in m.columns:
            m = m[~m["is_recovery"].astype(str).str.upper().isin(["TRUE", "T", "1"])]
        m = m[m["day"].isin(DAYS) & m["dose_str"].isin(DOSES)]
        lab = (X[label_col].astype(str) if label_col in X.columns
               else pd.Series(X.index.astype(str), index=X.index))
        V = X[[c for c in X.columns if c in m.index]].apply(pd.to_numeric, errors="coerce")
        if mf == "metagenome_species_matrix.tsv":   # CLR of the gut layer
            A0 = V.to_numpy(dtype=float)
            pc = float(A0[np.isfinite(A0) & (A0 > 0)].min()) / 2
            LG = np.log2(V + pc)
            V = LG.sub(LG.mean(axis=0), axis=1)
        Vs.append(V); Ms.append(m.loc[V.columns]); Ls.append(lab)
    # QC exclusion: two degraded lung RNA libraries (LF4, LF7) are dropped from every layer they occur in
    Vs = [v.drop(columns=[c for c in ("LF4", "LF7") if c in v.columns]) for v in Vs]
    Ms = [mm.loc[[i for i in mm.index if i not in ("LF4", "LF7")]] for mm in Ms]
    if len(Vs) > 1:
        common = sorted(set.intersection(*[set(v.index) for v in Vs]))
        V = pd.concat([v.loc[common] for v in Vs], axis=1)
        lab = Ls[0].reindex(common)
    else:
        V, lab = Vs[0], Ls[0]
    m = pd.concat(Ms)
    return V, m.loc[V.columns], lab.reindex(V.index)


def animal_key(ids, genotypes):
    # trailing animal number as an integer: 'L.09' and 'X_9' are the same animal (the zero-padded form would drop
    # WT lethal day-3 animal 9 from the joint call)
    n = pd.Series(ids).astype(str).str.extract(r"(\d+)$")[0].astype(int).astype(str)
    return pd.Index([f"{g}_{k}" for g, k in zip(pd.Series(list(genotypes)).astype(str), n)])


def first_order_summary(r):
    s = r.divergence_call == "divergence"
    c3 = r.difference_persistence_call[s].value_counts()
    silent = s & r.first_response_time.isna() & r.control_first_response_time.isna()
    fd, cp = r.first_difference_time, r.divergence_change_point
    return dict(features=len(r), diverging=int(s.sum()), diverging_share=round(float(s.mean()), 4),
                first_time_point=r.attrs.get("first_time_point"),
                pre_existing=int(((r.pre_existing_call == "pre-existing") & s).sum()),
                silent=int(silent.sum()),
                difference_transient=int(c3.get("difference transient", 0)),
                difference_persistent=int(c3.get("difference persistent", 0)),
                undetermined=int(c3.get("undetermined", 0)),
                first_difference_time_median=float(np.nanmedian(fd[s])) if s.any() else np.nan,
                divergence_change_point_median=float(np.nanmedian(cp[s])) if s.any() else np.nan,
                divergence_change_point_mean=float(np.nanmean(cp[s])) if s.any() else np.nan,
                first_difference_time_mean=float(np.nanmean(fd[s])) if s.any() else np.nan)


def second_order(V, m):
    r = test_second_intervention(V, m, "dose_str", "genotype", *DOSES, *GENOTYPES, time_col="day",
                                 warn_first_time_point=False)
    md = m.copy(); md["__t"] = md["day"]
    days = _usable_days(md, "dose_str", "genotype", DOSES, GENOTYPES)
    _, _, info = _interaction(V[md.index], md, days, "dose_str", "genotype", DOSES, GENOTYPES,
                              details=True, pool_variance=r.attrs["pool_variance"])
    difference = info["difference"]                                        # 2 x F x T: WT, KO dose differences
    k = np.array([days.index(d) if np.isfinite(d) else 0 for d in r.first_changed_difference_time.to_numpy()])
    gw, gk = difference[0, np.arange(len(r)), k], difference[1, np.arange(len(r)), k]
    r["widens_without_receptor"] = np.where(r.difference_changed_call == "difference changed",
                                            np.abs(gk) > np.abs(gw), np.nan)
    return r


def second_order_summary(r):
    s = r.difference_changed_call == "difference changed"
    w = r.widens_without_receptor[s].astype(float)
    return dict(difference_changed=int(s.sum()), difference_changed_share=round(float(s.mean()), 4),
                widens_share=round(float(w.mean()), 3) if s.any() else np.nan,
                first_changed_difference_time_median=float(np.nanmedian(r.first_changed_difference_time[s])) if s.any() else np.nan,
                profile_changed=int(r.profile_changed.sum()),
                profile_changed_and_difference_changed=int((r.profile_changed & s).sum()))


def hl_sample(a, b, rng, n_pairs=200000):
    return float(np.median(rng.choice(b, n_pairs) - rng.choice(a, n_pairs)))


def hl_sample_ci(a, b, seed=0, n_boot=300, n_pairs=50000):
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) == 0 or len(b) == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    est = hl_sample(a, b, rng)
    bs = [hl_sample(rng.choice(a, len(a)), rng.choice(b, len(b)), rng, n_pairs) for _ in range(n_boot)]
    return est, float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))


def hl_shift(a, b, n_boot=1000, seed=0):
    """Hodges-Lehmann shift b - a with a feature bootstrap 95% interval."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) == 0 or len(b) == 0:
        return np.nan, np.nan, np.nan
    hl = float(np.median(np.subtract.outer(b, a)))
    rng = np.random.default_rng(seed); bs = []
    for _ in range(n_boot):
        aa = rng.choice(a, min(len(a), 3000)); bb = rng.choice(b, len(b))
        bs.append(np.median(np.subtract.outer(bb, aa)))
    return hl, float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))


if __name__ == "__main__":
    t_start = time.time()
    raw, rows1, rows2 = {}, [], []
    cf_log = []                                  # features dropped before each test (constant_features.py)
    print("features constant or unmeasured within a genotype:", CF.MODE)
    # ------------------------------------------------------------------ 1. individual layers
    for name, files, lab_col, mtype in LAYERS:
        V, m, lab = load(files, lab_col)
        raw[name] = (V, m, lab, mtype)
        for g in GENOTYPES:
            mg = m[m.genotype == g]
            if mg.empty:
                continue
            kf = CF.keep(V, [mg.index], "separate", name, g, cf_log)
            r = test_intervention(V.loc[kf, mg.index], mg, "dose_str", "Low", "High", **INTERVENTION_KW)
            r.insert(0, "label", lab.reindex(r.index).values)
            r.to_csv(os.path.join(OUT, f"ind_first_{name}_{g}.tsv"), sep="\t")
            rows1.append(dict(layer=name, type=mtype, genotype=g, animals=len(mg),
                              **first_order_summary(r)))
        if set(GENOTYPES) <= set(m.genotype):
            k2 = CF.keep(V, [m.index[m.genotype == g] for g in GENOTYPES], "effect modification", name,
                         "WT and IFNAR_KO", cf_log)
            r2 = second_order(V.loc[k2], m)
            r2.insert(0, "label", lab.reindex(r2.index).values)
            r2.to_csv(os.path.join(OUT, f"ind_second_{name}.tsv"), sep="\t")
            rows2.append(dict(layer=name, type=mtype, **second_order_summary(r2),
                              note="not interpreted" if name == "mln_rna" else ""))
        print(f"  individual {name}: {V.shape[0]} features, {V.shape[1]} samples")
    T1 = pd.DataFrame(rows1); T2 = pd.DataFrame(rows2)
    T1.to_csv(os.path.join(OUT, "individual_first_order.tsv"), sep="\t", index=False)
    T2.to_csv(os.path.join(OUT, "individual_second_order.tsv"), sep="\t", index=False)

    # ------------------------------------------------------------------ 2. the joint matrix
    Zs, keys, layer_of, labs = [], [], [], []
    for name, (V, m, lab, mtype) in raw.items():
        if name == "mln_rna":
            continue
        Z = V.sub(V.mean(axis=1), axis=0).div(V.std(axis=1).replace(0, np.nan), axis=0)
        Z = Z.loc[Z.notna().sum(axis=1) >= 0.7 * Z.shape[1]]
        kk = animal_key(Z.columns, m.loc[Z.columns, "genotype"])
        Z.columns = kk
        mk = m.loc[V.columns].copy(); mk.index = animal_key(mk.index, mk["genotype"])
        mk = mk[~mk.index.duplicated()]
        Z.index = [f"{name}:{i}" for i in Z.index]
        Zs.append(Z); keys.append(mk); layer_of += [name] * len(Z)
        labs.append(pd.Series(lab.reindex([i.split(":", 1)[1] for i in Z.index]).values, index=Z.index))
    common = sorted(set.intersection(*[set(z.columns) for z in Zs]))
    meta = pd.concat(keys); meta = meta[~meta.index.duplicated()].loc[common]
    J = pd.concat([z[common] for z in Zs]); LAYER = pd.Series(layer_of, index=J.index)
    LAB = pd.concat(labs)
    print(f"  joint matrix: {J.shape[0]} features x {J.shape[1]} animals "
          f"({', '.join(f'{g} {int((meta.genotype == g).sum())}' for g in GENOTYPES)})")

    rowsJ, rowsC, gain = [], [], []
    joint1 = {}
    div = lambda t: t.divergence_call == "divergence"
    for g in GENOTYPES:
        mg = meta[meta.genotype == g]
        kj = CF.keep_by_layer(J, LAYER, [mg.index], "joint", g, cf_log)
        rj = test_intervention(J.loc[kj, mg.index], mg, "dose_str", "Low", "High", **INTERVENTION_KW)
        rj["layer"] = LAYER.reindex(rj.index).values; rj.insert(0, "label", LAB.reindex(rj.index).values)
        rj.to_csv(os.path.join(OUT, f"joint_first_{g}.tsv"), sep="\t"); joint1[g] = rj
        rj.to_pickle(os.path.join(OUT, f"joint_first_{g}.pkl"))
        for name in LAYER.unique():
            sub = rj[rj.layer == name]
            rowsJ.append(dict(layer=name, genotype=g, **first_order_summary(sub)))
            # control: the same rows and animals, called alone
            rc = test_intervention(J.loc[sub.index, mg.index], mg, "dose_str", "Low", "High", **INTERVENTION_KW)
            rowsC.append(dict(layer=name, genotype=g, **first_order_summary(rc)))
            gain.append(dict(layer=name, genotype=g,
                             joint_only=int((div(sub) & ~div(rc)).sum()),
                             alone_only=int((~div(sub) & div(rc)).sum()),
                             both=int((div(sub) & div(rc)).sum())))
    TJ, TC, TG = pd.DataFrame(rowsJ), pd.DataFrame(rowsC), pd.DataFrame(gain)
    TJ.to_csv(os.path.join(OUT, "joint_first_order.tsv"), sep="\t", index=False)
    TC.to_csv(os.path.join(OUT, "alone_on_joint_animals.tsv"), sep="\t", index=False)
    TG.to_csv(os.path.join(OUT, "joint_vs_alone_calls.tsv"), sep="\t", index=False)

    kj2 = CF.keep_by_layer(J, LAYER, [meta.index[meta.genotype == g] for g in GENOTYPES], "joint effect modification",
                           "WT and IFNAR_KO", cf_log)
    rj2 = second_order(J.loc[kj2], meta)
    rj2["layer"] = LAYER.reindex(rj2.index).values; rj2.insert(0, "label", LAB.reindex(rj2.index).values)
    rj2.to_csv(os.path.join(OUT, "joint_second_order.tsv"), sep="\t")
    TF = CF.table(cf_log)
    TF.to_csv(os.path.join(OUT, "constant_features.tsv"), sep="\t", index=False)
    TJ2 = pd.DataFrame([dict(layer=n, **second_order_summary(rj2[rj2.layer == n]))
                        for n in LAYER.unique()])
    TJ2.to_csv(os.path.join(OUT, "joint_second_order_by_layer.tsv"), sep="\t", index=False)

    # ------------------------------------------------------------------ 3. what only the joint call gives
    # Test each layer's lag behind lung RNA using the joint fit.
    lag = []
    DAYS_LAG = np.arange(1, 8)
    for g in GENOTYPES:
        rj = joint1[g]
        s = (rj.divergence_screen_q < 0.05) & rj.half_peak_time.notna()
        ref = rj[s & (rj.layer == "lung_rna")]
        # the lag test of the package with its defaults (half-peak time half_peak_time, matched="auto")
        LL = kudirect.test_lag_between_layers(rj, "lung_rna", layer=rj.layer, n_boot=300, seed=0, fdr=0.05,
                                              times=DAYS_LAG)
        assert LL.attrs["time_estimate"] == "half_peak_time" and not LL.attrs["time_fallback"]
        LL = LL.set_index("layer")
        for name in LAYER.unique():
            if name == "lung_rna":
                continue
            oth = rj[s & (rj.layer == name)]
            for col in ("first_difference_time", "half_peak_time"):
                test = {}
                if col == "half_peak_time":
                    assert int(LL.loc[name, "n_features"]) == len(oth), name
                    est, lo, hi = (float(LL.loc[name, c]) for c in ("lag", "lag_lo", "lag_hi"))
                    test = {c: LL.loc[name, c] for c in ("lag_margin", "lag_p", "lag_q", "lag_call",
                                                         "lag_equivalence_p", "n_reference_features")
                            if c in LL.columns}
                else:
                    est, lo, hi = hl_sample_ci(ref[col], oth[col])
                lag.append(dict(genotype=g, layer=name, time_estimate=col, n_layer=len(oth),
                                median_layer=float(np.nanmedian(oth[col])),
                                median_lung_rna=float(np.nanmedian(ref[col])),
                                hl_days=est, lo95=lo, hi95=hi, **test))
    TL = pd.DataFrame(lag); TL.to_csv(os.path.join(OUT, "joint_lag_vs_lung_rna.tsv"), sep="\t", index=False)

    # gene-level agreement between layers inside the joint second-order call
    agree = []
    so = rj2[rj2.difference_changed_call == "difference changed"].copy(); so["sym"] = so.label.astype(str).str.upper()
    for a_, b_ in (("lung_rna", "lung_protein"), ("lung_rna", "blood_rna"), ("lung_protein", "blood_rna")):
        A = so[so.layer == a_].drop_duplicates("sym").set_index("sym")
        B = so[so.layer == b_].drop_duplicates("sym").set_index("sym")
        sh = A.index.intersection(B.index)
        if len(sh):
            wa, wb = A.loc[sh, "widens_without_receptor"].astype(bool), B.loc[sh, "widens_without_receptor"].astype(bool)
            dd = (B.loc[sh, "first_changed_difference_time"] - A.loc[sh, "first_changed_difference_time"]).astype(float)
            agree.append(dict(pair=f"{a_} vs {b_}", shared_genes=len(sh),
                              direction_agree=round(float((wa == wb).mean()), 3),
                              first_day_diff_median=float(np.nanmedian(dd)),
                              share_b_later=round(float(np.mean(dd > 0)), 3),
                              share_b_earlier=round(float(np.mean(dd < 0)), 3)))
    TA = pd.DataFrame(agree); TA.to_csv(os.path.join(OUT, "joint_cross_layer_agreement.tsv"), sep="\t", index=False)

    for nm, T in (("INDIVIDUAL first order", T1), ("INDIVIDUAL second order", T2),
                  ("JOINT first order by layer", TJ), ("ALONE on the joint rows/animals", TC),
                  ("JOINT vs ALONE calls", TG), ("JOINT second order by layer", TJ2),
                  ("JOINT lag vs lung transcript (HL, days)", TL), ("JOINT cross-layer agreement", TA),
                  ("FEATURES constant or unmeasured within a genotype", TF)):
        print(f"\n== {nm}"); print(T.to_string(index=False))
    print(f"\ndone in {time.time() - t_start:.0f}s")
