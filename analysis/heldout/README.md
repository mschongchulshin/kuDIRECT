# Held-out replicates, mock comparisons and the held-out test of effect modification

`run_heldout.py` reproduces the held-out analyses for Fig. 3a–c and Supplementary Fig. 3. The driver reads deposited
designs and GEO series matrices for six time courses and 12 contrasts. It scores the analyzed halves against the
held-out readings, runs mock comparisons on eight control groups, and tests effect modification on GSE71766 and
GSE26600.

In the five contrasts split by participant (GSE124533 CRC305A Stamaril and
Varilrix, CRC305C Agrippal and Fluad, GSE124689 Fluad; `split` = participant in `inputs/contrasts.tsv`) each analyzed half
holds three participants per group, each sampled at every time point. kuDIRECT is fitted on these analyzed halves with the
participant of each sample as `subject_col` (the participant is the column `replicate` of `inputs/designs/<cid>.tsv`):
in the `kudirect` step (`kd_job`, 200 bootstrap draws), in the runs of step `additional` on the analyzed halves (`heldout_B2000`,
`heldout_last`; `additional_kudirect_runs.py`) and in the runs on all replicates of step `timing` (`full_set_runs.py`); `lib/additional_common.with_subject` adds
the column for the lib scripts. The package warns below six individuals per group and returns the calls. The seven
contrasts split within cell, the mock comparisons of control replicates (divided at each time point) and the
participant-level mock comparisons of `participant_level_mock.py` are fitted without `subject_col`; `analysis/subject` fits the
participant-level mock comparisons without and with it.

The independent-cell fits use pooled variance across time and refined order probabilities. The held-out factorial
calculation uses the variance model recorded by the analyzed fit. The prepared designs, limma reference results and
comparison-method results can be reused independently of the kuDIRECT fits.

## Run

```
pip install -e .                      # from the repository root (or put src/ on PYTHONPATH)
python analysis/heldout/run_heldout.py --geo-dir data/geo --out analysis/heldout/output \
       --rscript "<path to Rscript>" --rlib "<R library with the packages below>" --workers 12
```

`--geo-dir` holds the eight series matrices of `inputs/geo_files.tsv` (found as `DIR/<GSE>_series_matrix.txt.gz`,
`DIR/<GSE>/<GSE>_series_matrix.txt.gz` or `DIR/_field/<GSE>/<GSE>_series_matrix.txt.gz`); `--download` fetches missing
ones from the GEO FTP site first and checks their SHA-256 against `inputs/geo_files.tsv`, warning if a hash differs. `--rscript` defaults to `Rscript` on
the PATH; `--rlib` is put in front of the R library path (`R_LIBS`). No path is fixed in the code.

A full run computes every existing method (the `methods` step: 14 tools x 240 analyzed halves, 12 tools x 160 mock
comparisons and 3 tools x 40 analyzed halves of GSE71766, 5,400 R jobs; the slow tools DEtime, cpam, ImpulseDE2 and
Trendy take most of the time, see Runtime). `--method-outputs DIR` lets a run take the outputs of methods it did not run
from an archive with the layout of `--out`.

Steps (`--steps`, default all, in this order): `sessioninfo`, `prepare`, `kudirect`, `limma`, `methods`, `import`,
`score`, `text`, `additional`, `timing`. `--methods` chooses the existing methods (`all`, `fast`, `slow`, `none` or a list of tools);
`--contrasts` and `--draws` restrict the `methods` step to some contrasts and repetitions; `--method-outputs DIR` copies
the comparison-method outputs that were not run from a folder with the layout of `--out` (each copied file is listed in
`<out>/logs/imported_method_outputs.tsv`). A step can be repeated: finished jobs are skipped.

| step | implementation (in `lib/` unless named) | what it writes in `--out` |
|---|---|---|
| prepare | `run_heldout.py` | `heldout/<cid>/X.tsv.gz, meta.tsv, splits.tsv, info.tsv`; `mock/<cid>/...`; `effect_modification/<cid>/X.tsv.gz, meta.tsv, splits.tsv, cells.tsv, info.tsv` |
| kudirect | `run_heldout.py`, `effect_modification_run.py` | `heldout/<cid>/kudirect_d<d>_test.tsv`, `mock/<group>/kudirect_d<d>_test.tsv`, `effect_modification/<cid>/kudirect_d<d>.tsv, heldout_d<d>.tsv` |
| limma | `methods_worker.R` (limma), `effect_modification_limma.R` | `heldout/<cid>/limma_d<d>_truth.tsv`, `effect_modification/<cid>/limma_d<d>.tsv` |
| methods | `methods_worker_divergence.R`, `methods_worker.R`, `methods_worker_segments.R`, `values_runs_worker.R`, `effect_modification_methods.R` | `<tool>_d<d>_test.tsv` of limmaF, limmadays, edger, edgerdays, deseq2, deseq2days, masigpro, masigpro_pre, splinetimer, detime, cpam, cpam_co, impulse2, trendy2 (analyzed halves); the same without cpam_co, trendy2 and with impulse for the mock comparisons; `effect_modification/GSE71766_*/<edger, deseq2, cpam>_d<d>.tsv` |
| score | `base_rates.py`, `score_values.py` (with `values.py`, `heldout_times_table.py`, and the readings of `score_order_transient.py`, `score_divergence.py`, `score_time_points.py`, `score_order_welch.py`, `score_heldout_persistence.py`, `score_times_persistence.py`), `mock_intervals.py`, `persistence_welch_last.py`, `precision_per_dataset.py`, `mock_per_feature.py`, `base_rate_comparison.py`, `effect_modification_score.py`, `effect_modification_score_methods.py` | the tables below |
| text | `text_readings.py`, `text_sign_check.py`, `text_design_facts.py` (with `readings_lib.py`), `text_gse42641_cohorts.py` | `text/*.tsv` |
| additional | `additional_kudirect_runs.py` to `additional_tables.py` (with `additional_common.py`): the additional analyses of Supplementary Note 2 | `additional/runs/<setting>/<cid>/kudirect_d<d>_test.tsv` (analyzed halves with `persistence_tail="last"`, analyzed halves and mock comparisons with 2,000 bootstrap draws), `additional/tables/*.tsv`, and the tables in the layout of the Source Data, `additional/*.tsv` |
| timing | `full_set_runs.py`, `timing_values_table.py` | `additional/runs/full/<cid>__<set>_B<B>.tsv` (all replicates; the 1,000 features and every complete feature), `additional/tables/timing_*.tsv`, `additional/timing_values.tsv` |
| sessioninfo | | `R_sessionInfo.txt` |

## Runtime

Approximate wall times (32-core Windows 11 machine, 12 workers, other jobs running at the same time):

| step | wall time | work |
|---|---|---|
| sessioninfo, prepare | 65 s | the eight series matrices read (GSE124533, 819 MB, in 23 s), 12 contrasts, 12 mock folders, 3 effect modification designs |
| kudirect | 83 s | 400 kuDIRECT runs (240 analyzed halves, 160 mock comparisons) in 17 s; effect_modification_run.py (60 effect modification runs with their held-out reading) 66 s |
| limma | 11 s | 300 R jobs |
| methods, fast tools | 27 min (1,646 s) | 3,680 R jobs: 2,160 on the analyzed halves (899 s), 1,440 on the mock comparisons (595 s), 80 of effect_modification_methods.R on GSE71766 (152 s) (limmaF, limmadays, edgeR, edgerdays, DESeq2, deseq2days, maSigPro, masigpro_pre, splineTimeR; edgeR and DESeq2 of effect_modification_methods.R) |
| methods, slow tools | about 11 h (estimate) | 1,720 R jobs (DEtime, cpam, cpam case-only, ImpulseDE2, Trendy on 240 analyzed halves; DEtime, cpam, ImpulseDE2 on 160 mock comparisons; 40 cpam jobs of effect_modification_methods.R). Measured on 17 of them: DEtime 6.6 to 9.6 min, cpam 0.8 to 3.4 min, Trendy 2.3 to 4.6 min, ImpulseDE2 0.7 to 0.9 min, cpam case-only 0.5 to 1.5 min, cpam of effect_modification_methods.R 15.9 min; from these the 1,680 jobs on the analyzed halves and mock comparisons are estimated at 10.3 h with 12 workers; the 40 effect_modification_methods.R cpam jobs at 15.9 min each add 0.9 h |
| import, score, text | 197 s | import of 1,720 slow-method outputs 55 s; the nine scoring scripts 105 s; the four text scripts 38 s (one process) |

The supplementary fits take several minutes. The full-set timing fits with participant terms took about 14 minutes with three workers.

## Inputs in this folder

| file | content |
|---|---|
| `inputs/contrasts.tsv` | the 12 analyzed contrasts: series, platform, selection rule that admitted it, split (within cell or by participant), control and intervention label, samples, time points, replicates per group and time point, the scored mock control group |
| `inputs/designs/<cid>.tsv` | per sample (in the order of the analysis): GSM, group label (`group`), control or case (`contrast_group`), time (h), replicate (participant for the two vaccine series, else the position in its group x time cell) and `analysed_d0` .. `analysed_d19`, the half of every repetition (1 = analyzed, 0 = held out); the driver regenerates the halves from the seeds and stops if they differ |
| `inputs/truth_candidates.tsv` | candidate contrasts for these data sets; `in_analysis` marks the four GSE47963 contrasts (the GSE5923 row left the analysis) |
| `inputs/excluded_contrasts.tsv` | GSE5923, GSE26400 and GSE120717 and why they left the analysis |
| `inputs/mock_assignment.tsv` | the 3 + 3 control samples of every mock comparison of the 8 control groups (repetition, time point); regenerated from the seeds and checked |
| `timing_values/` | helper scripts that run the claims driver and the first analyses of the influenza driver with 200 and 2,000 bootstrap draws for the table of timing values (`timing_values/README.md`) |
| `inputs/effect_modification/<cid>.tsv`, `inputs/effect_modification/contrasts.tsv` | the designs of the held-out test of effect modification (GSE71766 both directions, GSE26600): the rows of the factor tables used, in their order, with the analyzed half of every repetition |
| `inputs/effect_modification/screen_crossed_designs.tsv` | record of the screen of 38 crossed public designs (replicates per cell); not recomputed by the driver |
| `inputs/method_marks.tsv` | the Fig. 2a marks (which method returns which value), which decide the methods scored for each value |
| `inputs/geo_files.tsv` | the series matrices used, with size and SHA-256 |
| `inputs/R_sessionInfo.txt` | R and package versions of the R library of the runs |

## GEO files (not in the repository)

| series matrix | bytes | SHA-256 | used by |
|---|---|---|---|
| `GSE124533_series_matrix.txt.gz` | 818,599,498 | `9cd0613c718e86c81914f5220a23f861401ffc19947e0f2b750cb9eee6f9b666` | Fig. 3a, 3c, Supplementary Fig. 3 |
| `GSE124689_series_matrix.txt.gz` | 305,665,793 | `8e6fe3ce3dd84e2c172f06e467aa7473ff526add9856ddbb61fe7bd2ef3c5ba0` | Fig. 3a, 3c, Supplementary Fig. 3 |
| `GSE26600_series_matrix.txt.gz` | 23,101,953 | `fc4154fea762d746a5ba1aa6e96adf14d01ce7a481740a17e7438dbe7669fda8` | Fig. 3b |
| `GSE39304_series_matrix.txt.gz` | 14,074,383 | `3422f10f708dd9a10e750c40603d3538987fd4c59d8ec111f59b3af51a2fbafe` | Fig. 3a, 3c, Supplementary Fig. 3 |
| `GSE42641_series_matrix.txt.gz` | 53,336,838 | `aa6374483ba9280a49c87487b84751e675c61d69410492823050cdc9e3cc8f3d` | Fig. 3a, 3c, Supplementary Fig. 3 |
| `GSE47963_series_matrix.txt.gz` | 75,802,180 | `f6069377ec5a71f8de698610ef0c9ec10d1a1b82bfbdb6e8d1fc66accf2eb489` | Fig. 3a, 3c, Supplementary Fig. 3 |
| `GSE71766_series_matrix.txt.gz` | 72,130,743 | `1b6c43e2a97148b6085ba20977930161e1283bcf02147972e152600133996611` | Fig. 3b |
| `GSE72514_series_matrix.txt.gz` | 11,910,020 | `8fa84279eb2ebcddec40204da43b7e9d4391c4bf77649dde7319e2823d7f9242` | Fig. 3a, 3c, Supplementary Fig. 3 |

Platform annotation files are not needed: they serve only the example profiles of Fig. 3a, which this driver
does not rebuild (see below).

## Outputs, figure panels and text

Panels as in the paper.

| figure, text | table in `--out` | written by |
|---|---|---|
| Supplementary Fig. 3, precision per data set (sums over the 20 repetitions, a dot from 10 checked calls per repetition) | `heldout/values_by_contrast.tsv` (read by the recipe), `heldout/precision_per_dataset.tsv` (marks, checked calls per repetition) | score_values.py, precision_per_dataset.py |
| Results 3: kuDIRECT highest or tied in 19 of the 23 cells with a kuDIRECT dot | `heldout/precision_highest_or_tied.tsv` | precision_per_dataset.py |
| Fig. 3b (second intervention, GSE71766), Results 3: 92.5-99.5%, no peak-time or size call on GSE26600 | `effect_modification/results.tsv` (`results_by_split.tsv`) | effect_modification_score.py, effect_modification_score_methods.py |
| Fig. 3c (mock comparisons of the 5 scored control groups, 100 comparisons), Results 3: kuDIRECT 4.0-12.0% of the comparisons with a false positive, the lowest for all five values | `mock/score_mock_summary.tsv`, `score_mock_ci.tsv`, `score_mock_lowest.tsv`; all 8 control groups: `mock/score_mock_draws_all_groups.tsv` | score_values.py, mock_intervals.py, mock_per_feature.py |
| Fig. 3c Source Data, Supplementary Note 2: the mock comparisons per control group (all 8), the vaccine placebo groups, and the participant-level mock comparisons (three against three placebo participants with all days of each; a false divergence call in 311 of 570 (54.6%) divisions) | `additional/mock_by_control_group.tsv`, `additional/mock_participant_level.tsv`, `additional/mock_participant_level_divisions.tsv` (`additional/tables/mock_shares.tsv`, `mock_lowest.tsv`, `mock_participants.tsv`) | participant_level_mock.py, mock_by_control_group.py, additional_tables.py |
| Supplementary Fig. 3 Source Data, Supplementary Note 2: every cell with the interval over the 20 divisions | `additional/precision_division_intervals.tsv` (`additional/tables/precision_kudirect.tsv`, `pooled.tsv`) | precision_division_intervals.py, additional_tables.py |
| Fig. 3a Source Data and its dashed line of the divergence time, Supplementary Note 2: what the analysis tests (4,983 of 5,172 divergence-time calls at or before t1; the base rate of the divergence time like for like; the order calls; the order test with 2,000 draws) | `additional/what_is_tested.tsv`, `additional/divergence_time_base_rates.tsv` (`additional/tables/divergence_time_parts.tsv`, `order.tsv`, `order_B.tsv`) | additional_kudirect_runs.py, what_is_tested.py, additional_tables.py |
| Fig. 3a Source Data, Supplementary Note 2: the persistence calls by closing pattern, with the default tail and with the last usable time point alone | `additional/persistence_last_time_point.tsv` (`additional/tables/persistence_by_contrast.tsv`) | additional_kudirect_runs.py, persistence_tail.py, additional_tables.py |
| Supplementary Note 2: checked calls of Fig. 3b and of GSE26600, per-feature mock rates per control group, pooled precision without GSE42641 | `additional/tables/effect_modification_checked.tsv`, `mock_rates_by_group.tsv`, `without_gse42641.tsv` | smaller_items.py |
| Time values on every real data set | `additional/timing_values.tsv` (`additional/tables/timing_table.tsv`, `timing_by_analysis.tsv`, `influenza_layer_tests.tsv`, `timing_checks.tsv`, `universe_check.tsv`) | full_set_runs.py, timing_values_table.py (step timing) |
| Fig. 3c Source Data and Supplementary Note 2: per-feature false positive rates, their concentration in a few comparisons and their split by control group | `mock/score_mock_per_feature.tsv`, `score_mock_concentration.tsv`, `score_mock_by_group.tsv`, `score_mock_paired.tsv` | mock_per_feature.py |
| Fig. 3a bars and base rates; Results 3: the seven drawn values, 91.1-99.6%; Supplementary Table 13, rows of 2 pooled SD: precision with its 95% interval and the precision of kuDIRECT minus each method | `heldout/precision_pooled_ci.tsv` (`precision_paired_difference.tsv`, `values_draws.tsv`, `base_rate_draws.tsv`) | score_values.py, base_rates.py |
| Fig. 3a Source Data, Results 3: the base rate cleared for four values; the Welch-last reading (96.9%, 96.8%; limma 81.4%, 81.1%) | `heldout/precision_vs_base_rate.tsv`, `heldout/persistence_welch_last.tsv` | base_rate_comparison.py, persistence_welch_last.py |
| Time values on the same features (not a Supplementary Table) | `heldout/heldout_times.tsv`, `times_same_features.tsv`, `markdown/heldout_times.md` | score_values.py (heldout_times_table.py) |
| kuDIRECT files of the example splits that the Fig. 3a recipe reads | `heldout/<cid>/kudirect_d<d>_test.tsv` | kudirect step |
| Results 3, Supplementary Note 2: order calls (9,926 in 240 runs, 9,915 same sampling interval and 11 divergence first), Monte Carlo floor (2/201, smallest q 0.0164), divergence-time calls at or before t1 (4,983 of 5,172), contrasts that never decide absence (10,610 of 41,068 checked divergence calls), pooled readings and the Welch-last reading by answer | `text/order_values.tsv`, `order_floor_summary.tsv`, `wide_intervals_summary.tsv`, `contradiction_possible.tsv`, `readings_pooled.tsv`, `welch_last_by_answer.tsv` | text_readings.py |
| Supplementary Note 2: reproduced calls with the opposite held-out sign (time points with a difference 97.06% to 97.03%, pre-existing difference 47.11% to 46.00%, divergence at any time point 98.59% to 98.31%) | `text/sign_check.tsv` | text_sign_check.py |
| Supplementary Note 2: contrast designs and 1,000 features, mock control groups (6-10 control replicates; 7.9 of 8 and 5.7 of 6 placebo participants in both mock groups), 26 shared arrays, the same 21 comparisons for limma | `text/contrast_design.tsv`, `mock_groups.tsv`, `mock_shared_arrays.tsv`, `mock_positive_overlap.tsv` | text_design_facts.py |
| Results 3, Supplementary Note 2: the three GSE42641 comparisons with 284, 266 and 240 false divergence calls and the two cohorts of sham mice | `text/gse42641_cohorts.tsv` | text_gse42641_cohorts.py |
| Supplementary Note 2: designs of GSE71766 (five arrays per cell, three analyzed and two held out) and GSE26600 | `effect_modification/<cid>/cells.tsv`, `splits.tsv` | prepare step |
| Results 3: GSE26600 is the only crossed design with five or more replicates per cell among the 38 screened | `inputs/effect_modification/screen_crossed_designs.tsv` (record, not recomputed) | not written by this driver |

## Seeds

* Halves: within-cell split `numpy.random.default_rng(d)` per repetition d = 0..19, cells in the sort order of time and
  group label, first 3 samples of each shuffled cell analyzed; participant split `default_rng(d)`, 3 participants per
  group (control first) analyzed; GSE71766 and GSE26600 `default_rng(d)` per time x level x group cell.
* kuDIRECT on an analyzed half and on a mock comparison: `seed=d`, `n_boot=200`, package defaults otherwise.
* Mock comparisons: `default_rng(1000 + d)`, six control samples per time point (first six of a permutation of the sorted
  control samples), 3 against 3.
* R workers: `set.seed(d)`.
* Effect modification: `kudirect.test_second_intervention` with its defaults and `seed=d`; held-out reading: peak-time test (2,000 draws, refined to 40,000 below P = 0.02, the package
  defaults) and its 90% interval (2,000 draws), seed `104729 + d`.
* Pooled intervals: Bayesian cluster bootstrap, 2,000 Dirichlet(1, ..., 1) weightings of the 12 contrasts, `default_rng(20261026)`;
  mock intervals: 5,000 Dirichlet weightings of the 5 scored control groups, `default_rng(0)` for every bar; per-feature rates:
  5,000 Dirichlet weightings, `default_rng(0)`.
* Step additional: the kuDIRECT runs keep `seed=d` (`n_boot=2000`, or `persistence_tail="last"` with `n_boot=200`); a
  participant-level mock comparison uses the seed (index of the division) modulo 20; the interval of a Supplementary Fig. 3 cell over
  the divisions: 2,000 resamples of the 20 divisions, `default_rng(1)` for every cell. Step timing: all replicates,
  `seed=0`, `n_boot` 200 and 2,000.

## R and package versions

R 4.6.1; limma 3.68.5, edgeR 4.10.5, DESeq2 1.52.0, maSigPro 1.84.0, splineTimeR 1.40.0, ImpulseDE2 0.99.10, DEtime 1.0,
cpam 0.2.1, Trendy 1.34.0, Biobase 2.72.0, dplyr 1.2.1 (`inputs/R_sessionInfo.txt`). Python 3.12.10, numpy 2.5.3,
pandas 2.3.3, scipy 1.18.1; kudirect of this repository.

## Excluded series

GSE5923, GSE26400 and GSE120717 were removed after their results were examined, for the design reasons in
`inputs/excluded_contrasts.tsv`.

The three vaccine placebo groups (GSE124533 CRC305A and CRC305C, and GSE124689)
were excluded from the main scores because splitting samples at each time point puts most participants in both
mock groups. The driver runs all eight groups and writes their individual results. The main score includes the
other five groups (`lib/scope.py`, `MOCK_NOT_SCORED`). The analysis in `analysis/subject/` runs placebo mock
comparisons split by participant.

## Not covered by this driver

* The example profiles of Fig. 3a (and the example tables of the Fig. 3a Source Data):
  The profiles are in the Source Data of Fig. 3.
* The screen of crossed public designs behind the selection of GSE71766 and GSE26600 (38 designs of 19 series) needs the factor tables of 18 series besides GSE26600; its result is deposited as a record
  (`inputs/effect_modification/screen_crossed_designs.tsv`).
* GSE5923, GSE26400 and GSE120717 left the analysis (`inputs/excluded_contrasts.tsv`) and are not built; the count of
  GSE120717 participants with samples in both halves (Supplementary Note 2) is not recomputed here.
* Method runs that no table of the paper reads are not run: the held-out halves with cpam, ImpulseDE2, Trendy and DEtime
  (only limma on the held-out half enters the readings), Trendy and the splineTimeR group coefficient on the mock
  comparisons.
