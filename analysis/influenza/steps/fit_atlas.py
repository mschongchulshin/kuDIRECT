"""Fit the influenza layers and write the atlas results.

Same inputs, arguments and seeds as the steps that write layers/, through their own functions:
  fit_omics_layers.py   load(), animal_key(), second_order(), INTERVENTION_KW, LAYERS, the joint matrix,
                                             the lags behind lung RNA and the summaries
  joint_lag_difference.py  test_lag_change on the joint_first tables read from disk
  test_lung_layer_order.py test_order_between_layers of lung RNA vs lung protein (WT, IFNAR_KO, receptor)
Every result keeps its kudirect call columns; the full results with attrs (confirmed time points, screened rows) are pickled
to atlas/pkl. Independent runs go through a process pool (one BLAS thread per worker).
Usage: python fit_atlas.py
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"
import sys
import time
import pickle
import warnings
from concurrent.futures import ProcessPoolExecutor

warnings.filterwarnings("ignore")
import flu_paths
import constant_features as CF
import numpy as np
import pandas as pd
import kudirect
from kudirect import test_intervention
from kudirect import test_order_between_layers

OUT = flu_paths.ATLAS_DIR
PKL = os.path.join(OUT, "pkl")
JM = os.path.join(PKL, "_joint_matrix.pkl")
os.makedirs(PKL, exist_ok=True)


def _L():
    import fit_omics_layers as L      # its import only makes layers/ if missing; it writes nothing
    return L


def save(res, stem, index=True):
    p = os.path.join(OUT, stem + ".tsv")
    if os.path.exists(p):
        raise FileExistsError(p)
    res.to_csv(p, sep="\t", index=index)
    with open(os.path.join(PKL, stem + ".pkl"), "wb") as fh:
        pickle.dump(res, fh)


def layer_data(name):
    L = _L()
    for n, files, lab_col, _t in L.LAYERS:
        if n == name:
            return L.load(files, lab_col)
    raise KeyError(name)


# ---------------------------------------------------------------- tasks (each one independent)
def t_ind_first(name, g):
    L = _L()
    V, m, lab = layer_data(name)
    mg = m[m.genotype == g]
    if mg.empty:
        return None
    cf = []
    kf = CF.keep(V, [mg.index], "separate", name, g, cf)
    r = test_intervention(V.loc[kf, mg.index], mg, "dose_str", "Low", "High", **L.INTERVENTION_KW)
    r.insert(0, "label", lab.reindex(r.index).values)
    save(r, f"ind_first_{name}_{g}")
    return ("ind_first", name, g, L.first_order_summary(r), len(mg), cf)


def t_ind_second(name):
    L = _L()
    V, m, lab = layer_data(name)
    if not set(L.GENOTYPES) <= set(m.genotype):
        return None
    cf = []
    k2 = CF.keep(V, [m.index[m.genotype == g] for g in L.GENOTYPES], "effect modification", name, "WT and IFNAR_KO",
                 cf)
    r2 = L.second_order(V.loc[k2], m)
    r2.insert(0, "label", lab.reindex(r2.index).values)
    save(r2, f"ind_second_{name}")
    return ("ind_second", name, None, L.second_order_summary(r2), None, cf)


def _joint():
    with open(JM, "rb") as fh:
        return pickle.load(fh)


def t_joint_first(g):
    L = _L()
    J, meta, LAYER, LAB = _joint()
    mg = meta[meta.genotype == g]
    cf = []
    kj = CF.keep_by_layer(J, LAYER, [mg.index], "joint", g, cf)
    rj = test_intervention(J.loc[kj, mg.index], mg, "dose_str", "Low", "High", **L.INTERVENTION_KW)
    rj["layer"] = LAYER.reindex(rj.index).values
    rj.insert(0, "label", LAB.reindex(rj.index).values)
    save(rj, f"joint_first_{g}")
    return ("joint_first", None, g, None, None, cf)


def t_alone(name, g):
    """Control of fit_omics_layers.py: the layer alone on the joint rows and animals."""
    L = _L()
    J, meta, LAYER, LAB = _joint()
    mg = meta[meta.genotype == g]
    idx = LAYER.index[LAYER.values == name]
    idx = idx[CF.keep(J.loc[idx], [mg.index], "joint", name, g).to_numpy()]      # the rows of the joint analysis
    rc = test_intervention(J.loc[idx, mg.index], mg, "dose_str", "Low", "High", **L.INTERVENTION_KW)
    with open(os.path.join(PKL, f"_alone_{name}_{g}.pkl"), "wb") as fh:
        pickle.dump(rc[["divergence_call"]], fh)
    return ("alone", name, g, L.first_order_summary(rc), None, [])


def t_joint_second():
    L = _L()
    J, meta, LAYER, LAB = _joint()
    cf = []
    kj2 = CF.keep_by_layer(J, LAYER, [meta.index[meta.genotype == g] for g in L.GENOTYPES],
                           "joint effect modification", "WT and IFNAR_KO", cf)
    rj2 = L.second_order(J.loc[kj2], meta)
    rj2["layer"] = LAYER.reindex(rj2.index).values
    rj2.insert(0, "label", LAB.reindex(rj2.index).values)
    save(rj2, "joint_second_order")
    return ("joint_second", None, None, None, None, cf)


def t_layer_order(analysis):
    import test_lung_layer_order as LO
    L = _L()
    raw = {n: layer_data(n) for n in ("lung_rna", "lung_protein")}
    matrices, metadata, labels = {}, [], {}
    for name in ("lung_rna", "lung_protein"):           # as test_lung_layer_order.main()
        V, m, lab = raw[name]
        V = V.copy()
        V.columns = L.animal_key(V.columns, m.loc[V.columns, "genotype"])
        if V.columns.has_duplicates:
            raise ValueError(name)
        mk = m.loc[raw[name][0].columns].copy()
        mk.index = L.animal_key(mk.index, mk["genotype"])
        metadata.append(mk[~mk.index.duplicated()])
        matrices[name], labels[name] = V, lab
    common = sorted(set(matrices["lung_rna"].columns) & set(matrices["lung_protein"].columns))
    fields = ["day", "dose_str", "genotype"]
    if not metadata[0].loc[common, fields].equals(metadata[1].loc[common, fields]):
        raise ValueError("matched animals disagree")
    meta = pd.concat(metadata)
    meta = meta[~meta.index.duplicated()].loc[common]
    A, B = (matrices[name].loc[:, common] for name in ("lung_rna", "lung_protein"))
    rna = LO.symbol_features(labels["lung_rna"])
    protein = LO.symbol_features(labels["lung_protein"])
    protein_by_symbol = pd.Series(protein.index, index=protein.values)
    rna = rna[rna.isin(protein_by_symbol.index)]
    pairs = [(a, protein_by_symbol.loc[s]) for a, s in rna.items()]
    gene_by_pair = {(a, b): rna.loc[a] for a, b in pairs}
    md = meta if analysis == "receptor" else meta.loc[meta.genotype.eq(analysis)]
    second = dict(second_col="genotype", second_control="WT", second_intervention="IFNAR_KO") if analysis == "receptor" else {}
    cf = []
    Aa, Bb, kept = LO.filtered_inputs(A, B, md, pd.DataFrame(pairs, columns=["a", "b"]), analysis, cf)
    result = test_order_between_layers(Aa, Bb, md, kept,
                         group_col="dose_str", control="Low", intervention="High", time_col="day",
                         fdr=0.05, n_boot=2000, seed=0, min_reps=2, **second).copy()
    result.insert(0, "gene", [gene_by_pair[(a, b)] for a, b in result[["a", "b"]].itertuples(index=False, name=None)])
    save(result, f"layer_order_{analysis}", index=False)
    rows = [LO.summary(result, analysis, "all")]
    keep = (np.isfinite(result["change_point_a"]) & np.isfinite(result["change_point_b"])
            & result["change_point_a"].ne(1) & result["change_point_b"].ne(1))
    rows.append(LO.summary(result.loc[keep], analysis, "neither change point on day 1"))
    return ("layer_order", None, analysis, rows, None, cf)


def run(task):
    f, args = task
    t = time.time()
    out = globals()[f](*args)
    return task, out, time.time() - t


def build_joint(L):
    """The joint matrix exactly as fit_omics_layers.py section 2."""
    raw = {}
    for name, files, lab_col, mtype in L.LAYERS:
        V, m, lab = L.load(files, lab_col)
        raw[name] = (V, m, lab, mtype)
    Zs, keys, layer_of, labs = [], [], [], []
    for name, (V, m, lab, mtype) in raw.items():
        if name == "mln_rna":
            continue
        Z = V.sub(V.mean(axis=1), axis=0).div(V.std(axis=1).replace(0, np.nan), axis=0)
        Z = Z.loc[Z.notna().sum(axis=1) >= 0.7 * Z.shape[1]]
        kk = L.animal_key(Z.columns, m.loc[Z.columns, "genotype"])
        Z.columns = kk
        mk = m.loc[V.columns].copy(); mk.index = L.animal_key(mk.index, mk["genotype"])
        mk = mk[~mk.index.duplicated()]
        Z.index = [f"{name}:{i}" for i in Z.index]
        Zs.append(Z); keys.append(mk); layer_of += [name] * len(Z)
        labs.append(pd.Series(lab.reindex([i.split(":", 1)[1] for i in Z.index]).values, index=Z.index))
    common = sorted(set.intersection(*[set(z.columns) for z in Zs]))
    meta = pd.concat(keys); meta = meta[~meta.index.duplicated()].loc[common]
    J = pd.concat([z[common] for z in Zs]); LAYER = pd.Series(layer_of, index=J.index)
    LAB = pd.concat(labs)
    with open(JM, "wb") as fh:
        pickle.dump((J, meta, LAYER, LAB), fh)
    return J, meta, LAYER, LAB


def main():
    t0 = time.time()
    L = _L()
    J, meta, LAYER, LAB = build_joint(L)
    print(f"joint matrix {J.shape} ({', '.join(f'{g} {int((meta.genotype == g).sum())}' for g in L.GENOTYPES)})", flush=True)
    names = [n for n, *_ in L.LAYERS]
    tasks = ([("t_ind_first", (n, g)) for n in names for g in L.GENOTYPES] + [("t_ind_second", (n,)) for n in names]
             + [("t_joint_first", (g,)) for g in L.GENOTYPES] + [("t_joint_second", ())]
             + [("t_alone", (n, g)) for g in L.GENOTYPES for n in LAYER.unique()]
             + [("t_layer_order", (a,)) for a in ("WT", "IFNAR_KO", "receptor")])
    # longest first: the RNA layers and the joint runs
    heavy = lambda t: (0 if ("rna" in str(t[1]) or "joint" in t[0]) else 1)
    tasks.sort(key=heavy)
    results = {}
    with ProcessPoolExecutor(max_workers=min(flu_paths.WORKERS, len(tasks))) as ex:
        for task, out, dt in ex.map(run, tasks):
            results[task] = out
            print(f"  {task[0]}{task[1]} done in {dt:.0f}s", flush=True)

    # ------------------------------------------------ features dropped before each test, in the order of fit_omics_layers.py
    cf_log = []
    for n in names:
        for key in [("t_ind_first", (n, g)) for g in L.GENOTYPES] + [("t_ind_second", (n,))]:
            if results[key] is not None:
                cf_log += results[key][5]
    for g in L.GENOTYPES:
        cf_log += results[("t_joint_first", (g,))][5]
    cf_log += results[("t_joint_second", ())][5]
    CF.table(cf_log).to_csv(os.path.join(OUT, "constant_features.tsv"), sep="\t", index=False)
    CF.table([x for a in ("WT", "IFNAR_KO", "receptor") for x in results[("t_layer_order", (a,))][5]]).to_csv(
        os.path.join(OUT, "layer_order_constant_features.tsv"), sep="\t", index=False)

    # ------------------------------------------------ summaries as fit_omics_layers.py
    rows1, rows2, rowsC = [], [], {}
    for n in names:
        for g in L.GENOTYPES:
            o = results[("t_ind_first", (n, g))]
            if o is not None:
                rows1.append(dict(layer=n, type=dict((a, d) for a, _f, _l, d in L.LAYERS)[n], genotype=g,
                                  animals=o[4], **o[3]))
        o = results[("t_ind_second", (n,))]
        if o is not None:
            rows2.append(dict(layer=n, type=dict((a, d) for a, _f, _l, d in L.LAYERS)[n], **o[3],
                              note="not interpreted" if n == "mln_rna" else ""))
    pd.DataFrame(rows1).to_csv(os.path.join(OUT, "individual_first_order.tsv"), sep="\t", index=False)
    pd.DataFrame(rows2).to_csv(os.path.join(OUT, "individual_second_order.tsv"), sep="\t", index=False)

    joint1 = {g: pd.read_pickle(os.path.join(PKL, f"joint_first_{g}.pkl")) for g in L.GENOTYPES}
    rowsJ, rowsC, gain = [], [], []
    div = lambda t: t.divergence_call == "divergence"
    for g in L.GENOTYPES:
        rj = joint1[g]
        for name in LAYER.unique():
            sub = rj[rj.layer == name]
            rowsJ.append(dict(layer=name, genotype=g, **L.first_order_summary(sub)))
            rowsC.append(dict(layer=name, genotype=g, **results[("t_alone", (name, g))][3]))
            rc = pd.read_pickle(os.path.join(PKL, f"_alone_{name}_{g}.pkl"))
            assert rc.index.equals(sub.index)
            gain.append(dict(layer=name, genotype=g,
                             joint_only=int((div(sub) & ~div(rc)).sum()),
                             alone_only=int((~div(sub) & div(rc)).sum()),
                             both=int((div(sub) & div(rc)).sum())))
    pd.DataFrame(rowsJ).to_csv(os.path.join(OUT, "joint_first_order.tsv"), sep="\t", index=False)
    pd.DataFrame(rowsC).to_csv(os.path.join(OUT, "alone_on_joint_animals.tsv"), sep="\t", index=False)
    pd.DataFrame(gain).to_csv(os.path.join(OUT, "joint_vs_alone_calls.tsv"), sep="\t", index=False)
    rj2 = pd.read_pickle(os.path.join(PKL, "joint_second_order.pkl"))
    pd.DataFrame([dict(layer=n, **L.second_order_summary(rj2[rj2.layer == n])) for n in LAYER.unique()]).to_csv(
        os.path.join(OUT, "joint_second_order_by_layer.tsv"), sep="\t", index=False)
    lo_rows = []
    for a in ("WT", "IFNAR_KO", "receptor"):
        lo_rows += results[("t_layer_order", (a,))][3]
    pd.DataFrame(lo_rows).to_csv(os.path.join(OUT, "layer_order_summary.tsv"), sep="\t", index=False)

    # ------------------------------------------------ lags behind lung RNA (fit_omics_layers.py section 3)
    lag, LLs = [], {}
    DAYS_LAG = np.arange(1, 8)
    for g in L.GENOTYPES:
        rj = joint1[g]
        s = (rj.divergence_screen_q < 0.05) & rj.half_peak_time.notna()
        ref = rj[s & (rj.layer == "lung_rna")]
        # the lag test of the package with its defaults (half-peak time half_peak_time, matched="auto")
        LLfull = kudirect.test_lag_between_layers(rj, "lung_rna", layer=rj.layer, n_boot=300, seed=0, fdr=0.05,
                                                  times=DAYS_LAG)
        assert LLfull.attrs["time_estimate"] == "half_peak_time" and not LLfull.attrs["time_fallback"]
        LLs[g] = LLfull
        LL = LLfull.set_index("layer")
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
                    est, lo, hi = L.hl_sample_ci(ref[col], oth[col])
                lag.append(dict(genotype=g, layer=name, time_estimate=col, n_layer=len(oth),
                                median_layer=float(np.nanmedian(oth[col])),
                                median_lung_rna=float(np.nanmedian(ref[col])),
                                hl_days=est, lo95=lo, hi95=hi, **test))
    pd.DataFrame(lag).to_csv(os.path.join(OUT, "joint_lag_vs_lung_rna.tsv"), sep="\t", index=False)
    for g in L.GENOTYPES:
        save(LLs[g], f"layer_lag_{g}", index=False)       # the full test_lag_between_layers result (lag_call per layer)

    # Lag changes need the retained samples and fitted standard errors.
    Jd = joint1
    T = kudirect.test_lag_change(Jd["WT"], Jd["IFNAR_KO"], "lung_rna", layer_a=Jd["WT"].layer,
                                 layer_b=Jd["IFNAR_KO"].layer, fdr=0.05, n_boot=2000, seed=20261012,
                                 times=np.arange(1, 8))
    assert T.attrs["time_estimate"] == "half_peak_time" and not T.attrs["time_fallback"]
    save(T, "joint_lag_difference", index=False)
    os.remove(JM)
    print(f"done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
