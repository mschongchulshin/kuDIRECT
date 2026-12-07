# Simulation benchmark (Fig. 2, Supplementary Figs 1 and 2, Supplementary Table 2)

The benchmark simulates data from fixed seeds, runs kuDIRECT and nine comparison methods, and scores their calls.
The first- and second-intervention fits and layer-order tests use pooled variance across time. The single-time-point
contrasts use anchored variance. Order candidates use independent refinement. Lag scoring needs the full results in
`kudirect.pkl`, including the sample data used for resampling. The kudirect stage fits a lag data set again when its folder
has no `kudirect.pkl`; `--force` also rewrites the simulated data and every kuDIRECT output.

Use `--methods-from DIR` to reuse archived comparison-method results and `--timing-tools none` to measure kuDIRECT
alone. The divergence- and onset-time sensitivity in Supplementary Table 10 can be run separately.

```
python analysis/benchmark/timing_shares_sweep.py --out OUT --work WORK --workers 8
```

## Run

```
pip install -e .            # from the repository root; a clone also works without it (the driver puts src/ first)
python analysis/benchmark/run_benchmark.py --out OUT --workers 12 --rscript PATH/TO/Rscript --rlib RLIB
```

This runs every stage: `simulate`, `kudirect`, `comparators`, `score`, `matched-recall`, `timing`, in this order.
`--stage` runs some of them, for example `--stage simulate kudirect` (the data and every kuDIRECT output, about six
minutes with 12 processes). `--n 3 6 30`, `--families single sec2 lag layer_order`, `--datasets 0 1 ...` (data sets 0 to
9), `--lag-repeats 0 1 ...` (repeats 0 to 33 of the lag simulation), `--lag-sets r0_d2_b ...` and `--tools limma cpam ...`
select a subset. Rscript is taken from `--rscript` or PATH, the R library from `--rlib` (put first through `R_LIBS`) or
the `R_LIBS` of the environment; no path of the authors' machine is used. The package is the kudirect of this repository
(its `src/` is put first on `sys.path`; `KUDIRECT_USE_INSTALLED=1` imports the installed one instead).

`--methods-from DIR` lets the `score` and `matched-recall` stages read an output of an existing method that is missing in `OUT` from
`DIR`, laid out as `OUT` (an archive of the comparison-method outputs), so that the scores can be rebuilt without
rerunning every existing method; kuDIRECT outputs and the simulated data are read from `OUT` only, and `run_info.json` counts
every file read from `DIR`. `--timing-tools` names the R tools of the timing stage (`none` times kuDIRECT alone).
`--detime-subset N` is a quick check: DEtime on N features per data set, written as `detime_subset.tsv` and not scored.
DEtime fits each feature on its own and its full Gaussian process model draws no random number, so these rows can be
compared with those of a full run (equal for a one-intervention data set, and equal up to the last digits of the
log-likelihood ratio for a lag data set). `--prenone` also writes the sensitivity tables without a
truth for the pre-existing features (`*_prenone.tsv`). A stage skips the outputs that exist (`--force` rewrites the
simulated data and the kuDIRECT outputs), so an interrupted run can be resumed with the same command.

```
python analysis/benchmark/tail_simulation.py --out OUT/tail_simulation --workers 8
```

`tail_simulation.py` runs the persistence test on differences that close only at the last time point (its results are not reported in the paper):
two designs (3, 24, 48 and 192 h; days 1 to 7), two sets of difference sizes, 3, 6 and 30 replicates, ten data sets each, with
`persistence_tail` set to `mean`, `each` and `last`. It takes about 20 s with 8 processes and needs no existing method.

Every run adds a record to `OUT/run_info.json` (arguments, the location, version and SHA-256 of the kudirect files used,
Python, numpy, pandas and scipy versions, stage times, files read through `--methods-from`); the R stages write
`OUT/R_session_info.txt` (`sessionInfo()` after loading every R package the workers load) and `OUT/R_session_info.tsv`
(package, version, library, source). Logs are in `OUT/logs/`.

## Run time

Approximate wall times measured for these workloads (32 cores shared with other jobs; wall clock):

| stage | work | processes | time |
|---|---|---:|---|
| simulate | 906 data sets (30 one intervention, 30 second intervention, 816 lag, 30 layer order) | 12 | 70 s |
| kudirect | 906 data sets | 12 | 290 s |
| comparators | every tool on one data set per simulation and replicate setting (DEtime on 100 features at 30 replicates) | 11 | 40 min |
| comparators | limma, edgeR, DESeq2, maSigPro and splineTimeR and the fast second-intervention runs on every data set | 12 | 25 min |
| comparators | every existing method on every data set | 12 | about a day: the paper's runs recorded 925,516 s of R time (wall time of each job with other jobs beside it; no record for a few fast runs), 77% of it DEtime |
| score | every table of the score stage, with `--prenone` | 1 | 161 s |
| matched-recall | 390 kuDIRECT runs at other FDR levels, the curves and the tables | 12 | 716 s |
| timing | kuDIRECT and five fast R tools on the nine data sets | up to 6 | 215 s; with all nine R tools about 3.5 h, then 12.4 h for DEtime on all 2,000 features at 6 and 30 replicates (the paper's run) |

## Inputs

None from outside: every data set is simulated. Deposited in `inputs/`:

| file | content |
|---|---|
| `marks.tsv` | the 150 cells (15 values x 10 methods) of the Fig. 2a mark matrix: `cap_code` (2 returned with error control, 3 returned without error control, 1 built by the user from returned values, 0 not returned) decides which cells are scored; the function and output each value is read from and the rule of its mark are the text of Supplementary Table 2 |
| `simulated_data_sha256.tsv` | SHA-256 of every simulated file of the paper's run that the driver writes (3,644 files; content with CRLF line ends read as LF; `.gz` files decompressed); the simulate stage compares its files with it. The hash list omits `sim_sec2/B_rep*/truth.tsv` at 3 replicates. Scoring reads `truth_days.tsv`, whose hashes are listed |

## Seeds

| simulation | data sets | seed (numpy `default_rng`) |
|---|---|---|
| one intervention (`sim_cascade`, `_n6`, `_n30`) | 10 per replicate setting, 2,000 features | 5000 + k |
| second intervention (`sim_sec2`, `_n6`, `_n30`, `B_rep<k>`) | 10, 2,000 features | 2000 + k |
| lag between two layers (`sim_layer_lag`, `_n6`, `_n30`, `r<rep>_d<d>_<g>`) | 34 repeats x lag d 0 to 3 x genotypes a (lag 0) and b (lag d) = 272, 2 x 200 features | 19000 + 100 rep + 10 d + (g == b) |
| order between layers (`sim_layer_order/n<N>/rep<k>`) | 10, 2,000 pairs | 6000 + k |
| persistence test, difference closing at the last time point (`tail_simulation.py`) | 10 per design, size set and replicate setting, 2,000 features | 731000 + 100000 s + 1000 g + 10 n + k (s = 0, 1 size set; g = 0, 1 design; n replicates; k data set) |

The same seeds are used at 3, 6 and 30 replicates. kuDIRECT: `seed=0` (one intervention, second intervention, layer order;
`test_lag_between_layers` seed 0 and `test_lag_change` seed 20261012, their defaults), `seed=1` (lag simulation). The R workers
`sim_cascade_worker.R`, `values_runs_worker.R` and `cpam_sweep_worker.R` call `set.seed(1)`; the other R workers set no seed. Bootstrap intervals of the scores: 2,000 resamples of the data sets (of the repetitions for
the two lag values), `default_rng(1)`.

## What runs

kuDIRECT (`bench/runs.py`): `test_intervention(n_boot=200, seed=0, time_col="time", warn_first_time_point=False, confirm="stagewise",
persistence_margin="sd:2&peak:0.5", persistence_tail="mean", timing="change_point", min_reps=2)` on the simulation of one
intervention; `test_second_intervention(group_col="dose", second_col="geno", control="Low", intervention="High",
second_control="WT", second_intervention="KO", time_col="time", warn_first_time_point=False, n_boot=50)`;
`test_intervention(time_col="time", warn_first_time_point=False, timing="change_point", n_boot=50, seed=1)` on each lag data set, then
`test_lag_between_layers` and `test_lag_change` with their defaults in the score stage (`matched="auto"`, the guard of
matched detectability for a change of the lag only where the detectability of the two analyses differs by more than the factor 1.5); `test_order_between_layers(fdr=0.05,
n_boot=2000, seed=0)` with the draw rules threshold 2.576 (the rule of the paper), threshold 1.96, penalty 3.84 and
penalty 2, and `test_intervention(fdr=0.05, n_boot=2000, seed=0)` on each layer of the layer order simulation.

Existing methods (`R/`, one R process per tool and data set, single-threaded): limma, edgeR, DESeq2, maSigPro, maSigPro with
time shifted to 0 at the first time point (pre-existing), splineTimeR, ImpulseDE2, cpam (case-control and case-only),
Trendy and DEtime on every data set of one intervention (`sim_cascade_worker.R <dir> <tool> raw`, and
`values_runs_worker.R dir <dir> impulse_full`; DEtime at 30 replicates in four chunks of 500 features, joined); the
dose-by-genotype tests of limma, edgeR, DESeq2 and maSigPro (`sim_tools_worker.R`), the per-time-point interaction and the
per-genotype dose differences with logFC of limma, edgeR and DESeq2 (`sim_interaction_days.R`, `sim_interaction_gapdays_lfc.R`)
and cpam per genotype (`values_runs_worker.R cpam_lvl`) on the second intervention; limma, edgeR, DESeq2, cpam and DEtime
on each lag data set (DEtime at 30 replicates on repeats 0 to 2, as in the paper); limma, edgeR and DESeq2 on each layer of
the layer order simulation. Count tools receive round(2^y): without a constant on the simulation of one intervention
(`raw`) and the second intervention, with the constant that brings the smallest value of a data set to 2 when it is below
2 (`shift`) for ImpulseDE2, the per-genotype cpam runs, the lag and the layer order simulations, as the paper's runs did.

## Outputs (in OUT)

| output | stage | read by | figure panel or text |
|---|---|---|---|
| `sim_cascade*/rep<k>/X.tsv, meta.tsv, truth.tsv`, `sim_sec2*/B_rep<k>/X.tsv, meta.tsv, truth.tsv, truth_days.tsv`, `sim_layer_lag*/r<rep>_d<d>_<g>/X.tsv, meta.tsv, truth.tsv, layer.tsv`, `sim_layer_order/n<N>/rep<k>/A.tsv.gz, B.tsv.gz, meta.tsv, pairs.tsv, truth.tsv, simulation.json`; `simulated_data_sha256.tsv` (the files of the run) | simulate | every later stage | the simulations of Supplementary Note 1; Supplementary Fig. 1 (one example feature per class at 30 replicates, frozen tables `SimExamples_a` to `_c` of the Source Data of Supplementary Fig. 1) |
| `kudirect.tsv` (one intervention, lag), `kudirect_days.tsv` (second intervention), `layer_order_<rule>.tsv` and `paired_feature_times.tsv` (layer order) | kudirect | score, matched-recall | the kuDIRECT values of Fig. 2a and 2b |
| `<tool>.tsv` (one intervention, lag), `limma3.tsv`, `masigpro3.tsv`, `edger3.tsv`, `deseq23.tsv`, `<tool>_days.tsv`, `<tool>_gapdays_lfc.tsv`, `cpam_lvl.tsv` (second intervention), `<tool>_A.tsv`, `<tool>_B.tsv` (layer order) | comparators | score, matched-recall | the values of the existing methods in Fig. 2a and 2b |
| `value_scores.tsv` (also `precision_at_3_replicates.tsv`, `values_pending.tsv`) | score | the frozen tables `Fig2_a`, `Fig2_b`, `Fig2_b_calls` and `Fig2_b_divtime` of the Source Data of Fig. 2 | Fig. 2a (precision at 30 replicates; the marks come from `inputs/marks.tsv`), Fig. 2b (precision at 3, 6 and 30 replicates with their bootstrap intervals, the frozen table adds the Wilson intervals from `made` and `wrong`; the number of calls returned is `Fig2_b_calls`); Results 2 (precision of every value and the values with calls at 3 replicates) |
| `sim_layer_order/scores.tsv`, `scores_summary.md` | score | the score table above (rows of the order between layers) | Fig. 2a and 2b, order of one feature between layers |
| `benchmark_tables/marks_with_scores.tsv` | score | | Supplementary Table 2 (the mark matrix with the function and output each value is read from, the rule of each mark and the scores) |
| `benchmark_tables/point_counts.tsv`, `points_without_wrong_call.tsv`, `time_call_kinds.tsv`, `time_call_kinds_by_class.tsv`, `divergence_time_by_target.tsv`, `value_replicate_combinations.tsv`, `kudirect_only_values_n30.tsv`, `score_summary.tsv` | score | | Fig. 2b legend and Results 2: the points without a wrong call and their Wilson limits, the kinds of divergence and onset time calls (at or before t1, began in), by simulated pattern and target, the combinations where another method was more precise, the nine values only kuDIRECT returns with error control at 30 replicates |
| `benchmark_tables/detime_readings.tsv`, `interval_scores.tsv` | score | | Results 2 and Supplementary Note 4: DEtime's divergence time under four readings of its MAP, its 90% interval beside kuDIRECT's certified interval |
| `benchmark_tables/lag_changed_two_scorings.tsv`, `lag_changed_pairs.tsv` | score | | Supplementary Note 4: the lag changed by a second intervention scored on changed and unchanged pairs (two states, 102 targets) and on changed pairs only (68 targets, the scoring of the paper), every method and replicate setting; kuDIRECT with the package defaults and with `matched=False` |
| `benchmark_tables/matched_recall_curves.tsv` | matched-recall | the frozen tables `MatchedRecall_a` to `_i` of the Source Data of Supplementary Fig. 2 | Supplementary Fig. 2a-i |
| `benchmark_tables/matched_recall_statement.tsv`, `matched_recall_compact.tsv` | matched-recall | | Results 2, the comparison at matched recall |
| `matched_recall/kudirect_fdr_per_dataset.tsv`, `kudirect_fdr_sweep.tsv`, `matched_recall/kudirect_fdr_runs/`, `matched_recall/curves_one_intervention.tsv`, `curves_other_values.tsv` with `checks_one_intervention.tsv`, `checks_other_values.tsv`, `same_features_one_intervention.tsv`, `wrong_calls_one_intervention.tsv` | matched-recall | the tables above | kuDIRECT at FDR 0.001 to 0.2 and the curves of the existing methods |
| `analysis_time.tsv` (with `.json`), `sim_cascade_timing_compute.tsv` | timing | the frozen table `Fig2_c` of the Source Data of Fig. 2 | Fig. 2c; Results 2, analysis time of kuDIRECT |
| `tail_simulation/tail_sim_summary.tsv`, `tail_sim_long.tsv`, `tail_sim_precision.tsv`, `tail_sim_runs.tsv` | `tail_simulation.py` | | not reported in the paper: share of difference persistent and difference transient calls under the three tails |
| `R_session_info.txt`, `R_session_info.tsv` | comparators, timing | | Supplementary Note 4, versions of R and the existing methods |
| `run_info.json`, `logs/` | every stage | | the record of the run |

Every number of Results 2, of the legends of Fig. 2 and Supplementary Fig. 2 and of Supplementary Notes 1 and 4 comes from
one of these tables or from the settings in `bench/` and `R/`, except two parts of Supplementary Note 1: the simulations with a
batch effect come from `analysis/batch_col`, and no script of this repository makes the stress test without a lag
(Supplementary Table 8). The column `source` of `matched_recall_curves.tsv`, the column
`score_source` of `marks_with_scores.tsv` and a few lines of `score_summary.tsv` record the source of a curve or table.

## Software environment

A full run of this driver (Windows 11) used R 4.6.1 (2026-06-24 ucrt) with the packages below
(`R_session_info.tsv`), Python 3.12.10 with numpy 2.5.3, pandas 2.3.3 and scipy 1.18.1, and the kudirect of this
repository.

| R package | version | source |
|---|---|---|
| limma | 3.68.5 | Bioconductor 3.23 |
| edgeR | 4.10.5 | Bioconductor 3.23 |
| DESeq2 | 1.52.0 | bioc-release.r-universe.dev |
| maSigPro | 1.84.0 | bioc-release.r-universe.dev |
| splineTimeR | 1.40.0 | bioc-release.r-universe.dev |
| Biobase | 2.72.0 | bioc-release.r-universe.dev |
| ImpulseDE2 | 0.99.10 | GitHub YosefLab/ImpulseDE2, commit ab5282464d92ea7c06d211e42af1cbdfbe127b73 |
| cpam | 0.2.1 | CRAN |
| dplyr | 1.2.1 | CRAN |
| Trendy | 1.34.0 | bioc-release.r-universe.dev |
| DEtime | 1.0 | source tarball of 2017-01-14 (not on CRAN or Bioconductor) |
| gptk | 1.08 | CRAN |

The simulate stage checks its files against `inputs/simulated_data_sha256.tsv` (the hashes read CRLF line ends as LF, so
that they do not depend on the line ends of the system); another numpy or pandas version can change the random streams
or the text of the numbers, which the check then reports. The outputs of the existing methods depend on the R package versions.
