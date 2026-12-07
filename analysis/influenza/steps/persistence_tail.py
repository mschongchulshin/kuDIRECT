"""Persistence test with the last usable time point alone: the separate analysis of every layer and
genotype with persistence_tail="last" of the package in place of the default, which pools the last two usable time points.

Each analysis is the separate analysis of the driver (the loader, the settings INTERVENTION_KW and the filter of
constant_features.py) with only persistence_tail changed; its divergence calls must equal those of
layers/ind_first_<layer>_<genotype>.tsv, which give the calls of the default for the comparison.
Writes summary/persistence_tail_last.tsv (per layer and genotype: difference persistent, difference transient and undetermined
under both settings, and the differences called persistent by the default that are not with the last time point alone) and
summary/persistence_tail_last_totals.tsv (per genotype, over all layers and without the separate analysis of
wild-type lymph node RNA, which is not interpreted). Usage: python persistence_tail.py (through run_influenza.py)"""
import os
import sys
import warnings

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import flu_paths  # noqa: E402
import constant_features as CF  # noqa: E402
import pandas as pd  # noqa: E402
from kudirect import test_intervention  # noqa: E402
import fit_omics_layers as L  # noqa: E402

CALLS = ("difference persistent", "difference transient", "undetermined")
rows = []
for name, files, lab_col, _t in L.LAYERS:
    V, m, _lab = L.load(files, lab_col)
    for g in L.GENOTYPES:
        mg = m[m.genotype == g]
        kf = CF.keep(V, [mg.index], "separate", name, g)
        r = test_intervention(V.loc[kf, mg.index], mg, "dose_str", "Low", "High", **dict(L.INTERVENTION_KW, persistence_tail="last"))
        path = os.path.join(flu_paths.LAYERS_DIR, f"ind_first_{name}_{g}.tsv")
        first = pd.read_csv(path, sep="\t", nrows=0).columns[0]
        d = pd.read_csv(path, sep="\t", low_memory=False,
                        usecols=[first, "divergence_call", "difference_persistence_call"]).set_index(first)
        assert list(d.index.astype(str)) == list(r.index.astype(str)), (name, g)
        assert (d.divergence_call.astype(str).values == r.divergence_call.astype(str).values).all(), (name, g)
        a, b = d.difference_persistence_call.astype(str).values, r.difference_persistence_call.astype(str).values
        row = dict(layer=name, genotype=g, interpreted=not (name == "mln_rna" and g == "WT"), tested=len(r),
                   diverging=int((r.divergence_call == "divergence").sum()))
        for tag, x in (("mean", a), ("last", b)):
            for call in CALLS:
                row[f"{call.replace(' ', '_')}_{tag}"] = int((x == call).sum())
        row["persistent_mean_not_persistent_last"] = int(((a == "difference persistent") & (b != "difference persistent")).sum())
        row["persistent_mean_transient_last"] = int(((a == "difference persistent") & (b == "difference transient")).sum())
        row["persistent_last_not_persistent_mean"] = int(((b == "difference persistent") & (a != "difference persistent")).sum())
        rows.append(row)
        print(row, flush=True)
T = pd.DataFrame(rows)
T.to_csv(os.path.join(flu_paths.SUMMARY, "persistence_tail_last.tsv"), sep="\t", index=False)
tot = []
for g in L.GENOTYPES:
    for scope in ("all", "interpreted"):
        s = T[(T.genotype == g) & (T.interpreted | (scope == "all"))]
        row = dict(genotype=g, scope=scope, diverging=int(s.diverging.sum()))
        for tag in ("mean", "last"):
            dec = int(s[f"difference_persistent_{tag}"].sum() + s[f"difference_transient_{tag}"].sum())
            row.update({f"decided_{tag}": dec, f"difference_persistent_{tag}": int(s[f"difference_persistent_{tag}"].sum()),
                        f"difference_transient_{tag}": int(s[f"difference_transient_{tag}"].sum()),
                        f"difference_persistent_share_of_decided_{tag}": s[f"difference_persistent_{tag}"].sum() / dec,
                        f"undetermined_{tag}": int(s[f"undetermined_{tag}"].sum())})
        row["persistent_mean_not_persistent_last"] = int(s.persistent_mean_not_persistent_last.sum())
        row["persistent_mean_transient_last"] = int(s.persistent_mean_transient_last.sum())
        tot.append(row)
TT = pd.DataFrame(tot)
TT.to_csv(os.path.join(flu_paths.SUMMARY, "persistence_tail_last_totals.tsv"), sep="\t", index=False)
pd.set_option("display.width", 250)
print(TT.to_string(index=False))
