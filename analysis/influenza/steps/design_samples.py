"""Sample table of the influenza experiment, used by the driver.

One row per sample of the eight sample tables that the analysis reads: layer, sample table, sample id, genotype, dose,
dose in TCID50, day, the animal key of the joint analysis (genotype and the trailing number of the sample id, animal_key()
of fit_omics_layers.py), whether the sample has a column in the matrix, whether the separate analysis of the layer
uses it (it is among the samples that load() of fit_omics_layers.py returns), why not, and whether the joint analysis
uses it (its animal key is present in all six joined layers; lymph node RNA is not joined). The rules listed in
not_analysed_because restate load(), and the script stops if they disagree with what load() returned.
Writes design/samples.tsv. Usage: python design_samples.py (through run_influenza.py)"""
import os
import sys
import warnings

warnings.filterwarnings("ignore")
import flu_paths  # noqa: E402
import pandas as pd  # noqa: E402
import fit_omics_layers as L  # noqa: E402

QC_DROPPED = ("LF4", "LF7")                      # the columns that load() drops (two IFNAR-KO lung RNA libraries failed QC)
rows, analysed_keys = [], {}
for name, files, lab_col, _type in L.LAYERS:
    V, m, _lab = L.load(files, lab_col)          # the samples of the separate analysis of the layer
    used = set(m.index.astype(str))
    analysed_keys[name] = set(L.animal_key(m.index, m.genotype))
    for mf, sf in files:
        meta = pd.read_csv(os.path.join(L.DATA, sf), sep="\t").reset_index(drop=True)
        cols = set(pd.read_csv(os.path.join(L.DATA, mf), sep="\t", nrows=0, index_col=0).columns.astype(str))
        geno = meta["genotype"].astype(str) if "genotype" in meta.columns else pd.Series("WT", index=meta.index)
        rec = (meta["is_recovery"].astype(str).str.upper().isin(["TRUE", "T", "1"]) if "is_recovery" in meta.columns
               else pd.Series(False, index=meta.index))
        keys = L.animal_key(meta.sample_id.astype(str), geno)
        for i, r in meta.iterrows():
            sid = str(r.sample_id)
            why = []
            if rec.loc[i]:
                why.append("second day-9 group (is_recovery)")
            if r.day not in L.DAYS:
                why.append(f"day {r.day} (outside days 1 to 7)")
            if r.dose_str not in L.DOSES:
                why.append(f"dose {r.dose_str} (not 300 or 30,000 TCID50)")
            if sid not in cols:
                why.append("no column in the matrix")
            if sid in QC_DROPPED:
                why.append("the lung RNA library of this mouse failed quality control (load() drops the column)")
            rows.append(dict(layer=name, sample_table=sf, matrix=mf, sample_id=sid, genotype=geno.loc[i],
                             dose_str=r.dose_str, dose_tcid50=r.dose_num, day=r.day, animal_key=keys[i],
                             in_matrix=sid in cols, analysed=sid in used, not_analysed_because="; ".join(why)))
S = pd.DataFrame(rows)
bad = S[S.analysed != S.not_analysed_because.eq("")]
if len(bad):
    print(bad.to_string(index=False))
    sys.exit("the listed rules disagree with load() for the rows above")
JOINT = [n for n, *_r in L.LAYERS if n != "mln_rna"]
joint_keys = set.intersection(*[analysed_keys[n] for n in JOINT])
S["joint_analysis"] = S.analysed & S.layer.isin(JOINT) & S.animal_key.isin(joint_keys)
S.to_csv(os.path.join(flu_paths.DESIGN, "samples.tsv"), sep="\t", index=False)
pd.set_option("display.width", 200)
print(S.groupby(["layer", "genotype"]).agg(samples=("sample_id", "size"), analysed=("analysed", "sum"),
                                          joint=("joint_analysis", "sum")).to_string())
print("not analysed:")
print(S[~S.analysed].groupby(["layer", "not_analysed_because"]).size().to_string())
print(f"animal keys in the joint analysis: {len(joint_keys)}")
