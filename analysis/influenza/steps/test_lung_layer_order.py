"""RNA/protein layer order on matched influenza animals, using native log scales.

Writes layers/layer_order_*.tsv. Call shares use
all pairs in the indicated subset; tested pairs exclude 'not tested'.
The day-1 sensitivity requires two finite change points, neither equal to day 1.
"""
import sys
from pathlib import Path

import flu_paths  # noqa: E402
import constant_features as CF  # noqa: E402

import numpy as np
import pandas as pd

CALLS = (
    "B later", "B earlier", "same sampling interval", "not significant", "not tested"
)
OUT = Path(flu_paths.LAYERS_DIR)


def symbol_features(labels):
    """Use the first feature per nonempty, upper-case symbol."""
    symbols = labels.fillna("").astype(str).str.strip().str.upper()
    symbols = symbols[~symbols.isin(["", "NAN", "NONE", "<NA>"])]
    return symbols[~symbols.duplicated()]


def filtered_inputs(A, B, md, pairs, analysis, log=None):
    """The two layers on the mice of the analysis without the features constant or unmeasured within a genotype of the
    analysis (both genotypes for the dose x genotype interaction), and the rows of `pairs` (a DataFrame with columns a
    and b; its index is the pair id of the random streams) whose two features are kept."""
    genos = ("WT", "IFNAR_KO") if analysis == "receptor" else (analysis,)
    sets = [md.index[md.genotype.eq(g)] for g in genos]
    label = " and ".join(genos)
    ka = CF.keep(A.loc[:, md.index], sets, f"layer order {analysis}", "lung_rna", label, log)
    kb = CF.keep(B.loc[:, md.index], sets, f"layer order {analysis}", "lung_protein", label, log)
    kept = pairs[ka.reindex(pairs.a).to_numpy(bool) & kb.reindex(pairs.b).to_numpy(bool)]
    if log is not None:
        log.append(dict(analysis=f"layer order {analysis}", layer="gene pairs", genotype=label,
                        samples=sum(len(s) for s in sets), features=len(pairs), unmeasured=0, constant=0,
                        dropped=len(pairs) - len(kept), tested=len(kept), filter=CF.MODE))
    return A.loc[ka, md.index], B.loc[kb, md.index], kept


def summary(result, analysis, subset):
    tested = result["layer_order_call"].ne("not tested")
    delta = (result.loc[tested, "change_point_b"] - result.loc[tested, "change_point_a"])
    delta = delta.replace([np.inf, -np.inf], np.nan).dropna()
    row = dict(
        analysis=analysis, subset=subset, pairs=len(result),
        pairs_tested=int(tested.sum()),
        change_point_b_minus_a_mean=delta.mean(),
        change_point_b_minus_a_median=delta.median(),
    )
    for call in CALLS:
        count = int(result["layer_order_call"].eq(call).sum())
        row[f"{call}_count"] = count
        row[f"{call}_share"] = count / len(result) if len(result) else np.nan
    return row


def main():
    from kudirect import test_order_between_layers

    import fit_omics_layers as L

    raw = {}
    for name, files, lab_col, _mtype in L.LAYERS:
        if name in ("lung_rna", "lung_protein"):
            raw[name] = L.load(files, lab_col)

    matrices, metadata, labels = {}, [], {}
    for name in ("lung_rna", "lung_protein"):
        V, m, lab = raw[name]
        V = V.copy()  # L.load supplies the native log scale; do not z-score.
        V.columns = L.animal_key(V.columns, m.loc[V.columns, "genotype"])
        if V.columns.has_duplicates:
            raise ValueError(f"Duplicate animal keys in {name}")
        mk = m.loc[raw[name][0].columns].copy()
        mk.index = L.animal_key(mk.index, mk["genotype"])
        metadata.append(mk[~mk.index.duplicated()])
        matrices[name], labels[name] = V, lab

    common = sorted(set(matrices["lung_rna"].columns) &
                    set(matrices["lung_protein"].columns))
    if not common:
        raise ValueError("No matched lung RNA/protein animals")
    fields = ["day", "dose_str", "genotype"]
    if not metadata[0].loc[common, fields].equals(metadata[1].loc[common, fields]):
        raise ValueError("Matched RNA/protein animals disagree on day, dose, or genotype")
    meta = pd.concat(metadata)
    meta = meta[~meta.index.duplicated()].loc[common]
    A, B = (matrices[name].loc[:, common] for name in ("lung_rna", "lung_protein"))

    rna = symbol_features(labels["lung_rna"])
    protein = symbol_features(labels["lung_protein"])
    protein_by_symbol = pd.Series(protein.index, index=protein.values)
    rna = rna[rna.isin(protein_by_symbol.index)]
    pairs = [(a, protein_by_symbol.loc[symbol]) for a, symbol in rna.items()]
    gene_by_pair = {(a, b): rna.loc[a] for a, b in pairs}
    if not pairs:
        raise ValueError("No shared nonempty RNA/protein gene symbols")

    rows, cf_log = [], []
    for analysis in ("WT", "IFNAR_KO", "receptor"):
        md = meta if analysis == "receptor" else meta.loc[meta.genotype.eq(analysis)]
        second = dict(second_col="genotype", second_control="WT", second_intervention="IFNAR_KO") if analysis == "receptor" else {}
        Aa, Bb, kept = filtered_inputs(A, B, md, pd.DataFrame(pairs, columns=["a", "b"]), analysis, cf_log)
        result = test_order_between_layers(
            Aa, Bb, md, kept,
            group_col="dose_str", control="Low", intervention="High", time_col="day",
            fdr=0.05, n_boot=2000, seed=0, min_reps=2, **second,
        ).copy()
        result.insert(0, "gene", [gene_by_pair[(a, b)] for a, b in
                                  result[["a", "b"]].itertuples(index=False, name=None)])
        result.to_csv(OUT / f"layer_order_{analysis}.tsv", sep="\t", index=False)
        rows.append(summary(result, analysis, "all"))
        keep = (np.isfinite(result["change_point_a"]) & np.isfinite(result["change_point_b"]) &
                result["change_point_a"].ne(1) & result["change_point_b"].ne(1))
        rows.append(summary(result.loc[keep], analysis, "neither change point on day 1"))

    table = pd.DataFrame(rows)
    table.to_csv(OUT / "layer_order_summary.tsv", sep="\t", index=False)
    print(table.round(4).to_string(index=False))
    TF = CF.table(cf_log)
    TF.to_csv(OUT / "layer_order_constant_features.tsv", sep="\t", index=False)
    print(TF.to_string(index=False))


if __name__ == "__main__":
    main()
