# -*- coding: utf-8 -*-
"""Data preparation of the influenza analysis: the three RNA matrices of the processed data folder from the raw counts.

Lung RNA, blood RNA and lymph node RNA enter the analysis as log2(CPM + 1), where CPM divides the counts of a library by
its effective library size: the total count of the library times its TMM normalization factor (edgeR calcNormFactors,
method "TMM", default settings, all genes, computed on the analysed libraries of both genotypes of a layer together).
IFNAR-KO lung RNA is then corrected for library GC content: for every gene, the ordinary least squares slope of the value
on the library GC (in percent) within the dose x day cells of the 40 analysed IFNAR-KO lung libraries, and the value of
each library moved to the reference GC of 49.0% (value - slope x (GC - 49.0)).

Order of the operations: counts -> effective library size -> log2(CPM + 1) -> rounded to six significant digits (%.6g,
the precision of the processed matrices) -> GC correction of IFNAR-KO lung RNA (not rounded again).
IFNAR-KO day-0 samples are omitted from all output sample tables and matrices. Retained libraries outside
the analysis (days 8 and 9 and LF4 and LF7) are written as log2(CPM + 1) with the total count as library size,
rounded to %.6g.

Inputs
  --counts   folder with the two vendor count tables wt_gene_count.xls and ifnar_gene_count.xls (tab-separated; gene_id,
             one column of counts per library, gene annotation columns)
  --source   processed data folder with day-0 samples (data/influenza_processed): the 13 files that this step does not
             regenerate retain their original text after removing the IFNAR-KO day-0 rows and columns. Its RNA
             sample tables (rna_*_meta.tsv) give the libraries, their order, genotype, dose and day
  inputs/tmm_factors_edgeR.tsv           the TMM factors of the 235 analysed libraries written by edgeR 4.10.5
                                         (prepare_tmm.R); used for the matrices, and the TMM of this script is checked
                                         against them (largest difference must be below 1e-9)
  inputs/library_qc_ifnar_ko_lung_rna.tsv  library GC of the IFNAR-KO lung libraries (column GC)

Output (--out, a new or empty folder): the 16 files of inputs/data_files.tsv, and prepare_info.tsv (one row per analysed
library: total count, TMM factor, effective library size, GC) and gc_slopes_IFNAR_KO_lung_rna.tsv (slope per gene).

  python analysis/influenza/prepare_data.py --counts RAW --source SOURCE --out data/influenza_processed
  python analysis/influenza/prepare_data.py --counts RAW --source ... --write-counts DIR   # inputs of prepare_tmm.R

The script stops if the total-count log2(CPM + 1) of a library differs from the source matrix (the counts and the
libraries are then not those of the paper), if its TMM differs from the edgeR factors, or if a written file differs
from inputs/data_files.tsv (size and SHA-256).
"""
import argparse
import hashlib
import os
import shutil
import sys
from pathlib import Path

# one BLAS thread: the least-squares fit of the GC correction then gives the same last bits on every machine with the
# same NumPy (with several threads the split of the work moves values by up to 5e-15, and so the SHA-256 of the lung
# matrix)
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
INPUTS = HERE / "inputs"
META_COLS = ['gene_name', 'gene_chr', 'gene_start', 'gene_end', 'gene_strand', 'gene_length', 'gene_biotype',
             'gene_description', 'tf_family']
LAYERS = {"lung_rna": "rna_lung", "blood_rna": "rna_pbmc", "mln_rna": "rna_mln"}
DAYS, DOSES, QC_DROP = list(range(1, 8)), ("Low", "High"), ("LF4", "LF7")
REF_GC = 49.0
N_GC_LIBRARIES = 40
DATA_PAIRS = {
    "metab_lung_meta.tsv": "metab_lung_matrix.tsv",
    "metab_plasma_meta.tsv": "metab_plasma_matrix.tsv",
    "metagenome_meta.tsv": "metagenome_species_matrix.tsv",
    "sample_meta.tsv": "raw_prot.tsv",
    "sample_meta_ifnar.tsv": "raw_prot_ifnar.tsv",
    **{f"{stem}_meta.tsv": f"{stem}_matrix.tsv" for stem in LAYERS.values()},
}


def tsv_cells(line):
    return line.rstrip(b"\r\n").split(b"\t")


def day_zero_samples(data):
    """Return the filtered sample table and the removed metadata rows by sample ID."""
    header, *rows = data.splitlines(keepends=True)
    fields = tsv_cells(header)
    sample_id = fields.index(b"sample_id")
    day = fields.index(b"day")
    genotype = fields.index(b"genotype") if b"genotype" in fields else None  # WT protein table
    removed = {}
    kept = [header]
    for line in rows:
        cells = tsv_cells(line)
        if genotype is not None and cells[genotype] == b"IFNAR_KO" and cells[day] == b"0":
            removed[cells[sample_id]] = dict(zip(fields, cells))
        else:
            kept.append(line)
    return b"".join(kept), removed


def matrix_columns(header, removed):
    """Resolve removed sample IDs to matrix headers, using Run for protein files if needed."""
    columns = tsv_cells(header)
    indices = set()
    for sample_id, row in removed.items():
        matches = [i for i, col in enumerate(columns) if col in (sample_id, row.get(b"Run"))]
        if len(matches) != 1 or matches[0] in indices:
            raise ValueError(f"Expected one matrix column for {sample_id!r}, found {matches}")
        indices.add(matches[0])
    return indices


def without_matrix_columns(lines, indices):
    for line in lines:
        fields = tsv_cells(line)
        ending = line[len(line.rstrip(b"\r\n")):]
        yield b"\t".join(cell for i, cell in enumerate(fields) if i not in indices) + ending


def write_data_tables(src, out, built):
    """Write prepared RNA matrices and copy the other tables with retained text intact."""
    for meta, matrix in DATA_PAIRS.items():
        data, removed = day_zero_samples((src / meta).read_bytes())
        (out / meta).write_bytes(data)
        if matrix in built:
            frame = built[matrix].drop(columns=[sample.decode("utf-8") for sample in removed])
            frame.to_csv(out / matrix, sep="\t", lineterminator="\r\n")
        elif removed:
            with (src / matrix).open("rb") as source, (out / matrix).open("wb") as target:
                header = source.readline()
                indices = matrix_columns(header, removed)
                target.writelines(without_matrix_columns([header], indices))
                target.writelines(without_matrix_columns(source, indices))
        else:
            shutil.copyfile(src / matrix, out / matrix)


def r6(v):
    return float("%.6g" % v)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def tmm(counts, lib_size, logratio_trim=0.3, sum_trim=0.05, a_cutoff=-1e10):
    """TMM factors of edgeR calcNormFactors (method "TMM", doWeighting=TRUE), scaled to a geometric mean of 1."""
    x = np.asarray(counts, float)
    lib = np.asarray(lib_size, float)
    x = x[(x > 0).any(axis=1)]
    y = x / lib
    f75 = np.quantile(y, 0.75, axis=0)
    ref = int(np.argmax(np.sqrt(x).sum(axis=0))) if np.median(f75) < 1e-20 else int(np.argmin(np.abs(f75 - f75.mean())))
    out = np.ones(x.shape[1])
    with np.errstate(divide="ignore", invalid="ignore"):
        for i in range(x.shape[1]):
            obs, rf, n_o, n_r = x[:, i], x[:, ref], lib[i], lib[ref]
            log_r = np.log2((obs / n_o) / (rf / n_r))
            abs_e = (np.log2(obs / n_o) + np.log2(rf / n_r)) / 2
            v = (n_o - obs) / n_o / obs + (n_r - rf) / n_r / rf
            fin = np.isfinite(log_r) & np.isfinite(abs_e) & (abs_e > a_cutoff)
            log_r, abs_e, v = log_r[fin], abs_e[fin], v[fin]
            if np.max(np.abs(log_r)) < 1e-6:
                continue
            n = len(log_r)
            lo_l, lo_s = np.floor(n * logratio_trim) + 1, np.floor(n * sum_trim) + 1
            hi_l, hi_s = n + 1 - lo_l, n + 1 - lo_s
            rk_l = pd.Series(log_r).rank(method="average").to_numpy()
            rk_s = pd.Series(abs_e).rank(method="average").to_numpy()
            keep = (rk_l >= lo_l) & (rk_l <= hi_l) & (rk_s >= lo_s) & (rk_s <= hi_s)
            f = np.nansum(log_r[keep] / v[keep]) / np.nansum(1 / v[keep])
            out[i] = 2 ** (0 if np.isnan(f) else f)
    return out / np.exp(np.mean(np.log(out)))


def read_counts(folder):
    cnt, ann = {}, {}
    for g, f in (("WT", "wt_gene_count.xls"), ("IFNAR_KO", "ifnar_gene_count.xls")):
        df = pd.read_csv(Path(folder) / f, sep="\t", low_memory=False).set_index("gene_id")
        samples = [c for c in df.columns if c not in META_COLS]
        c = df[samples].apply(pd.to_numeric, errors="coerce")
        if c.isna().any().any() or not np.allclose(c.values, np.round(c.values)):
            sys.exit(f"{f}: counts must be whole numbers without missing values")
        cnt[g], ann[g] = c, df
        print(f"{f}: {c.shape[0]} genes x {c.shape[1]} libraries", flush=True)
    return cnt, ann


def gc_adjusted(V, mk, gc):
    """IFNAR-KO lung RNA moved to the reference GC (steps/gc_adjusted.py adjusted(), on the analysed libraries)."""
    cells = (mk.dose_str.astype(str) + "@" + mk.day.astype(str)).to_numpy()
    keys = sorted(set(cells))
    D0 = np.zeros((len(mk), len(keys)))
    for k, c in enumerate(keys):
        D0[cells == c, k] = 1
    x = gc.reindex(mk.index).to_numpy(float)
    Y = V[mk.index].to_numpy(float)
    D = np.column_stack([D0, x - x.mean()])
    B, *_ = np.linalg.lstsq(D, Y.T, rcond=None)
    A = V.copy()
    A.loc[:, mk.index] = Y - np.outer(B[-1], x - REF_GC)
    return A, pd.Series(B[-1], index=V.index, name="slope_per_GC_percent")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--counts", required=True, help="folder with wt_gene_count.xls and ifnar_gene_count.xls")
    ap.add_argument("--source", required=True,
                    help="processed data folder with day-0 samples (source tables with day-0 samples)")
    ap.add_argument("--out", help="output folder (new or empty)")
    ap.add_argument("--write-counts", help="write the counts and library sizes of the analysed libraries for prepare_tmm.R and stop")
    ap.add_argument("--no-hash-check", action="store_true", help="do not compare the written files with inputs/data_files.tsv")
    a = ap.parse_args()
    src = Path(a.source)
    cnt, ann = read_counts(a.counts)
    genes = cnt["WT"].index.intersection(cnt["IFNAR_KO"].index)
    lib = {g: cnt[g].sum(axis=0) for g in cnt}
    print("genes in both deliveries", len(genes), flush=True)

    factors = pd.read_csv(INPUTS / "tmm_factors_edgeR.tsv", sep="\t", dtype={"TMM": str})
    factors["TMM"] = factors.TMM.astype(float)
    gc_table = pd.read_csv(INPUTS / "library_qc_ifnar_ko_lung_rna.tsv", sep="\t", index_col=0).GC

    built, info = {}, []
    for layer, stem in LAYERS.items():
        X = pd.read_csv(src / f"{stem}_matrix.tsv", sep="\t", index_col=0, low_memory=False)
        m = pd.read_csv(src / f"{stem}_meta.tsv", sep="\t").set_index("sample_id")
        cols = [c for c in X.columns if c != "label"]
        if list(X.index) != list(genes) or set(cols) != set(m.index):
            sys.exit(f"{stem}: genes or libraries of the source matrix differ from the counts and the sample table")
        C = pd.concat([cnt[g].loc[genes, [c for c in cols if m.genotype[c] == g]] for g in ("WT", "IFNAR_KO")], axis=1)[cols]
        Lb = pd.Series({c: lib[m.genotype[c]][c] for c in cols})
        total = np.log2(C.div(Lb, axis=1) * 1e6 + 1.0).map(r6)
        if not (total.to_numpy() == X[cols].to_numpy(float)).all():
            sys.exit(f"{stem}: log2(CPM + 1) with the total count differs from the source matrix")
        keep = [c for c in cols if m.day[c] in DAYS and m.dose_str[c] in DOSES and c not in QC_DROP]
        print(f"{layer}: {len(cols)} libraries, {len(keep)} analysed; total-count log2(CPM + 1) equals the source matrix",
              flush=True)
        if a.write_counts:
            d = Path(a.write_counts)
            d.mkdir(parents=True, exist_ok=True)
            C[keep].to_csv(d / f"{layer}_counts.tsv", sep="\t")
            pd.DataFrame({"total_count": Lb[keep].astype(np.int64)}).rename_axis("sample_id").to_csv(
                d / f"{layer}_libs.tsv", sep="\t")
            continue
        f = factors[factors.layer == layer].set_index("sample_id").TMM
        if list(f.index) != keep:
            sys.exit(f"{layer}: the libraries of inputs/tmm_factors_edgeR.tsv differ from the analysed libraries")
        mine = tmm(C[keep].to_numpy(), Lb[keep].to_numpy())
        dmax = float(np.abs(mine - f.to_numpy()).max())
        print(f"   TMM of this script against edgeR: largest difference {dmax:.3g}", flush=True)
        if dmax > 1e-9:
            sys.exit(f"{layer}: TMM differs from inputs/tmm_factors_edgeR.tsv by {dmax}")
        eff = Lb[keep].astype(float) * f
        M = X.copy()
        M[keep] = np.log2(C[keep].div(eff, axis=1) * 1e6 + 1.0).map(r6)
        mm = m.loc[keep]
        if layer == "lung_rna":
            mk = mm[mm.genotype == "IFNAR_KO"]
            if len(mk) != N_GC_LIBRARIES or gc_table.reindex(mk.index).isna().any():
                sys.exit("library GC missing for an analysed IFNAR-KO lung library")
            M, slopes = gc_adjusted(M, mk, gc_table)
            built["slopes"] = slopes
        built[f"{stem}_matrix.tsv"] = M
        for c in keep:
            info.append(dict(layer=layer, sample_id=c, genotype=m.genotype[c], dose=m.dose_str[c], day=int(m.day[c]),
                             total_count=int(Lb[c]), tmm_factor=float(f[c]), effective_library_size=float(eff[c]),
                             gc=float(gc_table[c]) if (layer == "lung_rna" and m.genotype[c] == "IFNAR_KO") else np.nan,
                             gc_corrected=layer == "lung_rna" and m.genotype[c] == "IFNAR_KO"))
    if a.write_counts:
        print("counts written to", a.write_counts)
        return

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        sys.exit(f"{out} is not empty")
    write_data_tables(src, out, built)
    pd.DataFrame(info).to_csv(out / "prepare_info.tsv", sep="\t", index=False)
    built["slopes"].to_csv(out / "gc_slopes_IFNAR_KO_lung_rna.tsv", sep="\t")
    expected = pd.read_csv(INPUTS / "data_files.tsv", sep="\t")
    bad = []
    for r in expected.itertuples():
        p = out / r.file
        ok = p.stat().st_size == r.bytes and sha256(p) == r.sha256
        print(f"{r.file}: {p.stat().st_size} bytes, {'equal to' if ok else 'DIFFERS FROM'} inputs/data_files.tsv")
        bad += [] if ok else [r.file]
    if bad and not a.no_hash_check:
        sys.exit(f"{len(bad)} files differ from inputs/data_files.tsv: {bad}")
    print(f"done: {len(expected)} data files in {out}")


if __name__ == "__main__":
    main()
