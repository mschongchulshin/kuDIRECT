# -*- coding: utf-8 -*-
"""External spike-in controls of GSE21659 (GPL10116, two-colour arrays against a common reference) on the arrays that
the return tests of the self-incompatible strain compare.

The series matrix holds the control features of the platform, among them the Agilent two-colour spike-ins
(NAME (+)E1A_r60_*). A spike-in is added to the labelling reactions in a fixed ratio, so its log ratio does not depend
on the strain or the time; a difference of the spike-in log ratios between two sets of arrays is technical (slide,
labelling, scan or normalization).

Per array and spike-in: the median log ratio of the replicate spots. Per spike-in: the mean over the arrays of one
strain at the later time points minus the mean over the arrays of the strain at 0 h. Reported for the
self-incompatible strain at 3 and 4 h (other slides than its 0 h arrays), at 0.5 h (the slides of its 0 h arrays) and
for the wild type.

Inputs: the GEO series matrix of GSE21659, the platform file GPL10116.soft.txt and inputs/designs/GSE21659__SI_vs_WT.tsv
(strain, time and slide of each array).
Outputs in --out: gse21659_slide_layout.tsv, gse21659_spikein_per_array.tsv, gse21659_spikein_shift.tsv,
gse21659_spikein_summary.tsv.

Usage: python gse21659_spikein.py [--matrices DIR] [--annot DIR] [--out DIR]
"""
import sys
sys.dont_write_bytecode = True

import argparse
import gzip
import io
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
CLAIMS = HERE.parent
GSE = "GSE21659"


def matrix_path(root, gse):
    root = Path(root)
    for p in (root / "_field" / gse / f"{gse}_series_matrix.txt.gz", root / gse / f"{gse}_series_matrix.txt.gz",
              root / f"{gse}_series_matrix.txt.gz"):
        if p.exists():
            return p
    raise FileNotFoundError(f"series matrix of {gse} not found under {root}")


def read_series_matrix(path):
    rows, inside = [], False
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if line.startswith("!series_matrix_table_begin"):
                inside = True
                continue
            if line.startswith("!series_matrix_table_end"):
                break
            if inside:
                rows.append(line)
    cols = [c.strip('"') for c in rows[0].split("\t")]
    data = [r.split("\t") for r in rows[1:] if r]
    X = pd.DataFrame([d[1:] for d in data], index=[d[0].strip('"') for d in data], columns=cols[1:])
    return X.apply(pd.to_numeric, errors="coerce")


def platform_table(path):
    with open(path, "rt", encoding="utf-8", errors="replace") as f:
        lines = f.read().splitlines()
    i, j = lines.index("!platform_table_begin"), lines.index("!platform_table_end")
    return pd.read_csv(io.StringIO("\n".join(lines[i + 1:j])), sep="\t", dtype=str).fillna("")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--matrices", default=str(CLAIMS / "data" / "matrices"))
    ap.add_argument("--annot", default=str(CLAIMS / "data" / "annot"))
    ap.add_argument("--design", default=str(CLAIMS / "inputs" / "designs" / "GSE21659__SI_vs_WT.tsv"))
    ap.add_argument("--out", default=str(CLAIMS / "output" / "checks"))
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    D = pd.read_csv(a.design, sep="\t", dtype=str).fillna("")
    D = D[D.used == "yes"].copy()
    D["strain"] = D.group.map({"control": "wild type", "intervention": "self-incompatible"})
    D["time"] = D.time.astype(float)
    D["slide"] = D.batch_or_block.str.extract(r"slide (\d+)")[0]
    if D.slide.isna().any() or D.strain.isna().any():
        raise RuntimeError("design file: slide or strain missing")
    D = D.set_index("gsm")

    # slides by strain and time
    lay = []
    for t in sorted(D.time.unique()):
        s = {st: set(D[(D.strain == st) & (D.time == t)].slide) for st in ("wild type", "self-incompatible")}
        own0 = {st: set(D[(D.strain == st) & (D.time == 0)].slide) for st in s}
        lay.append(dict(time_h=t, slides_wild_type=", ".join(sorted(s["wild type"])),
                        slides_self_incompatible=", ".join(sorted(s["self-incompatible"])),
                        slides_shared_by_the_strains=len(s["wild type"] & s["self-incompatible"]),
                        self_incompatible_slides_shared_with_own_0h=len(s["self-incompatible"] & own0["self-incompatible"]),
                        wild_type_slides_shared_with_own_0h=len(s["wild type"] & own0["wild type"])))
    pd.DataFrame(lay).to_csv(out / "gse21659_slide_layout.tsv", sep="\t", index=False)

    X = read_series_matrix(matrix_path(a.matrices, GSE))[list(D.index)]
    P = platform_table(Path(a.annot) / "GPL10116.soft.txt")
    P = P[P.ID.isin(X.index)]
    spk = P[(P.CONTROL_TYPE != "0") & P.NAME.str.match(r"^\(\+\)E1A_r60")]
    names = sorted(spk.NAME.unique())
    S = pd.DataFrame({n: X.loc[spk.ID[spk.NAME == n]].median(axis=0, skipna=True) for n in names}).T   # spike-in x array
    per = S.T.copy()
    per.insert(0, "slide", D.slide)
    per.insert(0, "time_h", D.time)
    per.insert(0, "strain", D.strain)
    per["mean_offset_from_spikein_means"] = S.sub(S.mean(axis=1), axis=0).mean(axis=0)
    per.sort_values(["strain", "time_h", "slide"]).to_csv(out / "gse21659_spikein_per_array.tsv", sep="\t",
                                                          index_label="gsm")

    def arrays(strain, times):
        return list(D.index[(D.strain == strain) & D.time.isin(times)])

    comparisons = [("self-incompatible, 3 and 4 h minus 0 h", "self-incompatible", (3.0, 4.0)),
                   ("self-incompatible, 0.5 h minus 0 h", "self-incompatible", (0.5,)),
                   ("self-incompatible, 1 and 2 h minus 0 h", "self-incompatible", (1.0, 2.0)),
                   ("wild type, 3 and 4 h minus 0 h", "wild type", (3.0, 4.0)),
                   ("wild type, 0.5 h minus 0 h", "wild type", (0.5,))]
    shift, summ = pd.DataFrame(index=names), []
    shift.insert(0, "spots", [int((spk.NAME == n).sum()) for n in names])
    shift.insert(1, "mean_log_ratio_all_arrays", S.mean(axis=1))
    for label, strain, times in comparisons:
        a1, a0 = arrays(strain, times), arrays(strain, (0.0,))
        d = S[a1].mean(axis=1) - S[a0].mean(axis=1)
        p = pd.Series({n: stats.ttest_ind(S.loc[n, a1], S.loc[n, a0], equal_var=False).pvalue for n in names})
        shift[f"shift: {label}"] = d
        shift[f"Welch P: {label}"] = p
        shared = len(set(D.loc[a1, "slide"]) & set(D.loc[a0, "slide"]))
        summ.append(dict(comparison=label, arrays=len(a1), arrays_at_0h=len(a0), slides=len(set(D.loc[a1, "slide"])),
                         slides_shared_with_the_0h_arrays=shared, spike_ins=len(names), mean_shift=float(d.mean()),
                         median_shift=float(d.median()), min_shift=float(d.min()), max_shift=float(d.max()),
                         spike_ins_with_welch_p_below_0_01=int((p < 0.01).sum()), min_welch_p=float(p.min()),
                         max_welch_p=float(p.max())))
    shift.to_csv(out / "gse21659_spikein_shift.tsv", sep="\t", index_label="spike_in")
    summ = pd.DataFrame(summ)
    summ.to_csv(out / "gse21659_spikein_summary.tsv", sep="\t", index=False)
    pd.set_option("display.width", 250)
    print(pd.DataFrame(lay).to_string(index=False))
    print(summ.to_string(index=False))


if __name__ == "__main__":
    main()
