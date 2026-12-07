# Influenza experiment (Fig. 1c,d, Fig. 5, Supplementary Fig. 5, Results 5, Methods)

`run_influenza.py` runs steps s00 to s21 on the deposited processed data and writes the tables used for the
figures and text. Separate and joint fits, effect modification, and layer order use pooled variance across time.
Single-time-point contrasts use anchored variance, and candidate order probabilities use independent refinement.
Factorial diagnostics and peak-sign checks use the variance model recorded by the fitted result. Lag tests resample
samples from the full `joint_first_<genotype>.pkl` results, including the sample matrix, design labels and fitted
standard errors. The effect modification size call reads `not tested` when the size-test p value is missing.

For Supplementary Table 9, settings T (TMM alone) and B (GC correction of lung RNA in both genotypes) use steps
s00 to s13 with `--skip-data-check` and their corresponding processed data.

## Command

```
pip install -e .                                   # in the repository root (or put src/ first on PYTHONPATH)
python -c "import zipfile; zipfile.ZipFile('data/kudirect_influenza_data.zip').extractall('data/influenza_processed')"
python analysis/influenza/run_influenza.py --data data/influenza_processed --out analysis/influenza/output --workers 8
python analysis/influenza/run_influenza.py --list   # the steps
```

The second line extracts the 16 files of the archive `data/kudirect_influenza_data.zip` into `data/influenza_processed` (run it
once from the repository root; the files lie at the top level of the archive). `--data` is that folder; the driver checks the sixteen files it reads against
`inputs/data_files.tsv` (size and SHA-256) and stops if one differs. `--out` must be a new or empty folder.
`--workers` sets the worker processes of the three steps that run analyses in parallel; the results do not depend on it.
`--keep-constant` keeps the features that the analysis drops before every test (next section).
The driver stops if the `kudirect` it imports is not the copy of this repository, and every step checks that it
imports the same copy. No step calls R.

Runtime: the run of the paper was made step by step with `--workers 8` on a desktop (Windows 11) that ran other jobs at the same
time, so its records give no total. The logs record 1,132 s for s01, 282 s for s07 and 2,664 s for s15 (`gc_adjusted`; `splice_adjusted`
2,649 s), the longest step. The outputs take 3.6 GB (`atlas/` 2.3 GB with the pickled results, `layers/` 1.3 GB).

## Data preparation: the three RNA matrices from the raw counts

The processed data archive `data/kudirect_influenza_data.zip` of this repository holds lung RNA, blood RNA and lymph node
RNA as log2(CPM + 1) with the TMM effective library size, and IFNAR-KO lung RNA corrected for library GC content.
The archive omits the three IFNAR-KO mice harvested on day 0. The analyses use days 1 to 7.
`prepare_data.py` builds these three matrices from the vendor count tables and copies the 13 other files from a
processed data folder with day-0 samples, removing the IFNAR-KO day-0 sample rows and matrix columns wherever present.

```
python analysis/influenza/prepare_data.py --counts RAW --source SOURCE --out data/influenza_processed
```

- `--counts` holds `wt_gene_count.xls` and `ifnar_gene_count.xls` (one column of counts per library); `--source` is the
  processed data folder with day-0 samples, whose RNA sample tables give the libraries and whose matrices (log2(CPM + 1)
  with the total count of each library) the script checks against the counts. The files copied from this source
  preserve the text of all retained rows and cells.
- Effective library size: the total count of a library times its TMM factor (edgeR `calcNormFactors`, method "TMM",
  default settings, all genes), computed on the analysed libraries (days 1 to 7, both doses, without the two lung
  libraries LF4 and LF7) of both genotypes of a layer together. The factors are read from
  `inputs/tmm_factors_edgeR.tsv` (edgeR 4.10.5, R 4.6.1, written by `prepare_tmm.R`); the script computes TMM itself as
  well and stops if its factors differ from edgeR's by more than 1e-9 (the largest difference is 4e-16).
- log2(CPM + 1) is rounded to six significant digits, the precision of the processed matrices. Libraries that the
  analysis does not read keep log2(CPM + 1) with the total count.
- Library GC correction of IFNAR-KO lung RNA: per gene, the least-squares slope of the value on the library GC (percent,
  `inputs/library_qc_ifnar_ko_lung_rna.tsv`) within the dose x day cells of the 40 analysed libraries, and every value
  moved to the reference GC of 49.0% (value - slope x (GC - 49.0)); not rounded again. The fit runs on one BLAS thread,
  so that the last bits, and the SHA-256 of the lung matrix, do not depend on the number of threads.
- The script writes `prepare_info.tsv` (total count, TMM factor, effective library size and GC of every analysed library)
  and `gc_slopes_IFNAR_KO_lung_rna.tsv`, and stops if a written file differs from `inputs/data_files.tsv`.

To compute the TMM factors again in R: `python analysis/influenza/prepare_data.py --counts RAW --source SRC
--write-counts DIR`, then `Rscript analysis/influenza/prepare_tmm.R DIR inputs/tmm_factors_edgeR.tsv`.

Supplementary Table 9 compares this setting with TMM alone (no GC correction) and with the GC correction of lung RNA in
both genotypes; step s15 applies the GC correction once more to the data of this setting as a check (the refitted slope
is zero up to rounding).

## Features dropped before every test

A feature is dropped before a test when, among the samples of a genotype that are passed to the test, it has no
value (unmeasured) or all its values are equal (constant): an RNA gene without a read in every sample of the genotype,
a metabolite feature never measured in the genotype. Such a feature carries no information on the dose within the
genotype, and left in it enters the false discovery rate of the test with P = 1. The filter reads the values only, not
the dose or the day (`steps/constant_features.py`).

- Separate analysis and joint analysis of a genotype: the samples of that genotype.
- Effect modification test and the order of one feature between layers across genotypes: a feature is dropped when it
  is constant or unmeasured in either genotype.
- The joint matrix is built from all features (z-score within the layer over both genotypes, mice measured
  in all six layers); the filter is applied to its rows per genotype.

`layers/constant_features.tsv` gives, for every analysis, layer and genotype, the features, the unmeasured and the
constant features, the features dropped and the features tested; `layer_order_constant_features.tsv`,
`sensitivity/gc_constant_features.tsv` and `sensitivity/noday1_constant_features.tsv` give the same for the layer order
test and the two sensitivity analyses, and `summary/constant_features.tsv` holds all of them. With `--keep-constant`
nothing is dropped and the tables give the counts that would be dropped.

## Analyses that are not interpreted

Lymph node RNA of wild-type mice was sampled from day 2 at 30,000 TCID50 and from day 3 at 300 TCID50; on day 3 two of the three
300 TCID50 lymph nodes were contaminated with other tissue. The separate analysis of wild-type lymph node RNA and the effect
modification test of lymph node RNA are run and their tables are written, and they are not interpreted:
`atlas/call_counts_long_interpreted.tsv` marks them (column `interpreted`) and leaves them out of the totals,
`atlas/call_counts_interpreted.tsv` leaves their columns (`mln_rna|WT`, `mln_rna|WT vs IFNAR_KO`) empty, the tables of `summary/` give
every range, sum and share with them (`all`) and without them (`interpreted`), and the examples of Fig. 5 never use them.

## Inputs

| file | content |
|---|---|
| the data folder (`data/influenza_processed`, extracted from the archive) | 16 files: the matrices and sample tables of lung RNA, blood RNA, lymph node RNA, lung protein (two files), the lung and plasma metabolomes and the gut species (`inputs/data_files.tsv`) |
| `inputs/data_files.tsv` | those 16 files with size and SHA-256 |
| `inputs/processing_per_sample.tsv` | every sample with its delivery, run unit (mass spectrometry plate, flow cell and lane, metabolomics delivery) and run order (steps s17 and s19) |
| `inputs/rna_library_qc_per_sample.tsv` | library GC, Q30 and reads of every RNA library (step s17) |
| `inputs/metabolomics_injection_order.tsv` | injection order of every metabolomics sample (step s17) |
| `inputs/library_qc_ifnar_ko_lung_rna.tsv` | mapping and library quality of the IFNAR-KO lung RNA libraries (`prepare_data.py` and step s15, the library-GC correction) |
| `inputs/tmm_factors_edgeR.tsv` | TMM factors of the 235 analysed RNA libraries, edgeR 4.10.5 (`prepare_data.py`, `prepare_tmm.R`) |
| `inputs/seeds.tsv` | every seed and number of draws, with the text of the script that sets it (checked before anything runs) |
| `inputs/examples_selected.tsv` | the selected example of each of the 15 values of Fig. 5c-q (step s12) |

The four tables `processing_per_sample.tsv`, `rna_library_qc_per_sample.tsv`, `metabolomics_injection_order.tsv` and
`library_qc_ifnar_ko_lung_rna.tsv` were read from the deliveries of the providers and from the raw sequence files, which are
not in the repository. The tables name the provider and the dates of a delivery, not its order number.

## Steps

| step | script | analysis | writes |
|---|---|---|---|
| s00 | `design_samples.py` | every sample with the animal key and its use in the separate and joint analyses | `design/samples.tsv` |
| s01 | `fit_omics_layers.py` | separate analyses (7 layers x 2 genotypes), effect modification per layer, joint analysis of six layers, each layer alone on the joint rows, lags behind lung RNA | `layers/` (33 tables) |
| s02 | `summarize_cross_layer_agreement.py` | the lag table and the gene-level agreement table in the format of the paper's tables | `layers/joint_lag_vs_lung_rna.tsv`, `joint_cross_layer_agreement.tsv` |
| s03 | `format_effect_modification_summaries.py` | the effect modification summaries in the format of the paper's tables | `layers/individual_second_order.tsv`, `joint_second_order_by_layer.tsv` |
| s04 | `joint_lag_difference.py` | lag change between the genotypes | `layers/joint_lag_difference.tsv` |
| s05 | `joint_genotype_shift.py` | shift of the change points of one layer between the genotypes; lag change without the change points on day 1 | `layers/joint_genotype_shift.tsv` |
| s06 | `test_lung_layer_order.py` | order of one feature between lung RNA and lung protein | `layers/layer_order_*.tsv` |
| s07 | `fit_atlas.py` | the analyses of s01 to s06 again, with the call columns and the pickled results | `atlas/*.tsv`, `atlas/pkl/` |
| s08 | `check_atlas_identity.py` | every column of `layers/` against `atlas/` (stops on a difference) | `atlas/identity_check.tsv` |
| s09 | `extra_q_values.py` | the q values the package uses for the pre-existing and the effect modification screen | `atlas/qextra_first_*`, `qextra_second_*` |
| s10 | `peak_sign.py` | sign of the difference at its peak in each genotype | `atlas/qextra_peaksign_*` |
| s11 | `call_atlas.py` | count of every call of the 15 values per layer and genotype, with and without the analyses that are not interpreted; mice and features per layer | `atlas/call_counts*.tsv`, `design_mice*.tsv`, `layer_features.tsv` |
| s12 | `select_examples.py` | the example of each value (Fig. 5c-q): the selected example when the run returns its call, otherwise an example from the layer assignment | `atlas/examples.tsv`, `examples_selected_check.tsv`, `examples_all_layers.tsv`, `layer_assignment.tsv` |
| s13 | `call_counts_workbook.py` | the call counts as a workbook | `atlas/call_counts_full.xlsx` |
| s14 | `day1_variants.py` | lags and lag changes without the features whose change point, or whose half-peak time, is on day 1 (both layers, lung RNA only, tested layer only) | `sensitivity/lag_day1_variants.tsv`, `lag_change_day1_variants.tsv`, `change_point_days.tsv` |
| s15 | `gc_adjusted.py` | IFNAR-KO lung RNA corrected for library GC (and spliced-read share): separate analysis, effect modification, joint analysis, lags, lag changes | `sensitivity/gc_*.tsv` |
| s16 | `day1_sign.py` | change points on day 1 of the joint analysis and the sign of their day-1 difference on later days | `sensitivity/day1_change_points.tsv`, `day1_difference_sign.tsv` |
| s17 | `processing.py` | processing units of every layer and genotype; days on which the two doses sit on different units | `sensitivity/processing.tsv`, `processing_by_day.tsv` |
| s18 | `noday1.py` | joint analysis, lags and lag changes without the samples of day 1 in every layer | `sensitivity/noday1_*.tsv` |
| s19 | `batch_col.py` | separate analyses of lung RNA, blood RNA and the gut species with the flow cell, or the flow cell and lane, as `batch_col` | `sensitivity/batch_col.tsv`, `batch_col_units.tsv` |
| s20 | `results_tables.py` | the tables behind the numbers of Results 5 and of the Supplementary Fig. 5 text | `summary/*.tsv` |
| s21 | `persistence_tail.py` | the persistence test of the separate analyses with the last usable time point alone (`persistence_tail="last"`) against the default | `summary/persistence_tail_last.tsv`, `persistence_tail_last_totals.tsv` |

`flu_paths.py` holds the folders of a run (set by the driver in the environment) and the package check;
`constant_features.py` the filter; `summarize_effect_modification.py` the summary function that s03 and s08 use; `lag_variants.py`
the lag functions of s14, s15 and s18. Each step writes a log in `logs/`. A complete run writes `run_info.json`, which records the package files, the data files, the
inputs, the step scripts, the seeds, the filter mode, the seconds of every step and every output with its SHA-256; a run with
`--steps` writes `run_info_steps.json` for the steps it ran.

## Lag tests

Every lag and lag change comes from `kudirect.test_lag_between_layers` and `kudirect.test_lag_change` with their
defaults: the time of a feature is the half-peak time of its difference (column `half_peak_time`), and the guard of
matched detectability enters the P value only where the detectability of the two layers differs by more than a factor
of 1.5 (`matched="auto"`; the tables give the ratio and whether the guard was used). `lag_variants.py` adds to the lag
tables of s14, s15 and s18 the same tests with `matched=False` (the lags alone, `*_hl_only`) and with `matched=True`
(`*_with_guard`), and the lag at matched detectability (`matched_*`, `kudirect.extra.matched_layer_lag`). The day-1
variants remove the features whose change point is on the first sampled day, and in three further variants the
features whose half-peak time is on that day.

## Examples of Fig. 5c-q

`inputs/examples_selected.tsv` holds the selected example of each of the 15 values. Step s12 keeps a selected example
when the run returns its call for the same feature, layer and genotype, and for the divergence time also requires an
expressed feature. A selected call may be not significant. The divergence time example, Parp14 in wild-type lung protein, was selected after examining the fitted calls: the example is then drawn
with the statistic of the value and, for the divergence time, the replicates needed per group and time point (column
`replicates_needed`, from a refit of the separate analysis of that layer and genotype with `n_needed=True`, whose calls
must equal the stored result). Where the call is not returned, or the feature is not expressed, the panel takes an example from the layer assignment. `atlas/examples_selected_check.tsv` lists, for each value, the selected example, its call in the run, whether it
was kept, and the example drawn; `atlas/examples.tsv` is the table the figure reads. The analysis keeps 13 of the 15 selected examples. The two lag values are drawn with the call not significant.

Layer assignment (`atlas/examples_all_layers.tsv`, `layer_assignment.tsv`): s11 selects one example per value, from lung RNA
or lung protein where they have a candidate, and s12 moves five values to the five other layers, one each, so that every layer
has an example (the rules are in the docstrings of the two scripts), with two conditions:

- divergence time: expressed features where there are any. A feature is expressed in a genotype when it has a value in every analyzed
  sample of the genotype, no value is shared by more than two of those samples (the feature does not sit at a floor
  such as zero reads or the value filled in for a metabolite below detection) and, in an RNA layer, its mean
  log2(CPM + 1) is at least 1. On the data of the paper none of the five dated divergences of `summary/dated_divergences.tsv`
  is on an expressed feature (`expressed` is False in every row, and `call_after_gc_correction` is empty). The divergence time
  candidate of s11 in `atlas/examples_all_layers.tsv` is then Gefitinib in wild-type lung metabolites, and Fig. 5f uses the
  selected example Parp14, which `atlas/examples_selected_check.tsv` marks as kept;
- a layer that has no candidate value under the color rule takes its candidates without that rule.

## Outputs and where the paper uses them

| paper | output |
|---|---|
| Fig. 1c (Ccdc13) | `layers/ind_first_lung_rna_WT.tsv`, `ind_first_lung_rna_IFNAR_KO.tsv`, `ind_second_lung_rna.tsv` |
| Fig. 1d (Npr2) | `layers/joint_first_WT.tsv`, `joint_first_IFNAR_KO.tsv`, `layer_order_WT.tsv`, `layer_order_IFNAR_KO.tsv` |
| Fig. 5a | `atlas/design_mice.tsv`, `atlas/layer_features.tsv` |
| Fig. 5b | `atlas/call_counts_long_interpreted.tsv` (`call_counts_long.tsv` without the column `interpreted`); the rows of the features testable for both peak time and size, `atlas/call_counts_testable_both.tsv` |
| Fig. 5c-q | `atlas/examples.tsv` and the results in `atlas/pkl/` (`ind_first_*`, `ind_second_*`, `joint_first_*`, `layer_lag_*`, `layer_order_*`) |
| Supplementary Fig. 5 | `atlas/call_counts_interpreted.tsv` (`call_counts.tsv` with the two analyses that are not interpreted), `atlas/call_counts_testable_both.tsv` and `atlas/layer_features.tsv` |
| Results 5: share of tested features with the call divergence, per layer and genotype | `summary/separate_by_layer.tsv` |
| Results 5: share of decided differences that are persistent (93.2%, 97.1%) | `summary/persistence.tsv` (scope `interpreted`) |
| Results 5: share of decided responses that are sustained (99.97%, 99.90%) | `atlas/call_counts_long_interpreted.tsv`, counts of `response sustained` and `response back to baseline` of the separate analyses, summed over the six layers other than lymph node RNA |
| Results 5 and Fig. 5b: size changed (2,480) and peak later or earlier (174) | `summary/effect_modification.tsv` (rows `total, interpreted layers`) |
| Results 5 and Supplementary Table 5: lag behind lung RNA and change of the lag between the genotypes | `summary/lags.tsv`, `summary/lag_changes.tsv` (rows with `variant` analysis) |
| Results 5: replicates needed for the divergence time of Parp14 | `atlas/examples.tsv` (column `replicates_needed`) |
| Supplementary Note 6: mice, days, quality-control exclusion | `design/samples.tsv`, `atlas/design_mice.tsv`, `atlas/design_mice_by_layer.tsv` |
| Supplementary Note 6: features per layer and genotype, features dropped, the 7,950 shared gene symbols of the layer order, joint analysis size | `atlas/layer_features.tsv`, `layers/constant_features.tsv`, `layers/layer_order_constant_features.tsv`, `summary/constant_features.tsv` |
| Supplementary Table 9, setting of the paper (GC correction of IFNAR-KO lung RNA) | `summary/effect_modification.tsv`, `summary/separate_by_layer.tsv`, `summary/lags.tsv`, `summary/lag_changes.tsv`, `sensitivity/gc_separate_lung_rna_ko.tsv` (share of change points on day 1) |
| Supplementary Table 9, TMM alone and correction in both genotypes | the same tables of runs of steps s00 to s13 on the processed data of those two settings (not in the repository) |
| Methods: seeds and draws | `inputs/seeds.tsv` (and `run_info.json` of a complete run) |

`summary/effect_modification_gc.tsv` applies the library-GC correction once more to the data of the paper, which are already
corrected, so its columns `without_correction` and `with_correction` hold the same values; the uncorrected counts of
Supplementary Table 9 come from the run on the processed data of TMM alone. The following tables are not reported in the
paper: `summary/ranges.tsv`, `joint_vs_alone.tsv`, `layer_order.tsv`, `dated_divergences.tsv`, `persistence_tail_last.tsv`,
`persistence_tail_last_totals.tsv`, the lag tables of the variants in `summary/lags.tsv` and `lag_changes.tsv` and in
`sensitivity/` (`lag_day1_variants.tsv`, `lag_change_day1_variants.tsv`, `noday1_*.tsv`, `gc_joint_*.tsv`),
`sensitivity/change_point_days.tsv`, `day1_change_points.tsv`, `day1_difference_sign.tsv`, `batch_col.tsv`,
`batch_col_units.tsv`, `processing.tsv`, `processing_by_day.tsv` and `layers/joint_genotype_shift.tsv`.

## Seeds and draws

| analysis | draws | seed |
|---|---|---|
| separate and joint analyses (change point draws of `test_intervention`) | 200 | 0 |
| effect modification test (package defaults; no permutations) | 200 change point draws | 0 |
| lag behind lung RNA (joint sample resamples) | 300 | 0 |
| lag change between the genotypes (the lags and the lags at matched detectability) | 2,000 each | 20261012 |
| shift of the change points of one layer between the genotypes | 2,000 | 11 |
| order of one feature between lung RNA and lung protein | 2,000 | 0 |
| day-1, day-1-removed and library-GC variants of the lags and lag changes | 300 and 2,000 | 0 and 20261012 |

## Software environment and checks

The analysis uses Python 3.12.10, NumPy 2.5.3, SciPy 1.18.1, pandas 2.3.3 and openpyxl 3.1.5.
Keep the same pandas version when continuing a run with `--steps`, because the result pickles depend on the version.
Step s07 requires a new output folder for a complete run. Step s08 checks that the fits of s07 and the fits of s01 to s06
agree column by column, and validates call columns and pickle attributes.

Two of the three wild-type 300 TCID50 lymph nodes on day 3 were contaminated with other tissue. This information
comes from sample handling records.

## Not covered here

- Further checks of the analysis code that no figure, Source Data table or number of the paper reads.
- The figures and their Source Data, which are made from these tables by the authors' figure pipeline.
- The processed data folder: its 16 files are in `data/kudirect_influenza_data.zip`. `prepare_data.py` builds the three RNA
  matrices from the vendor count tables; the other files come from the deliveries of the providers, which are not in the
  repository.
