# kuDIRECT

**Kinetic Understanding of Designed-Intervention Responses with Error-Controlled Tests**

kuDIRECT is a Python package for time-course omics with a designed intervention. For a feature measured over time
in an intervention group and a control group, it makes four kinds of statements, each with the error control that the
specification gives it:

- **Divergence test.** Does the difference between the groups depart from zero, at which time points, and is a difference
  already present at the first time point?
- **Change point test.** When did the divergence and the onset begin, in what order, how far does one omics layer
  lag behind another, and does a second intervention change that lag?
- **Persistence test.** Is the difference transient or persistent, and does the response of a group return to baseline or
  is it sustained?
- **Effect modification test.** Does a second intervention change the difference, at which time points, the timing of its
  peak, and its size?

Together these give 15 values. Each value takes one of a fixed set of calls, for example `divergence`,
`not significant` or `not tested`. Every call is returned as its own string column (a call column), so that the
result reads as a table of statements. The criteria, the null and alternative hypotheses and the error control of
every call are those of the specification in the paper (Methods; Supplementary Table 1 lists the 15 values with their calls,
null hypotheses, statistics and error control).

The analyses of the paper are at the tag `v0.9.10`.

## Install

```bash
pip install git+https://github.com/mschongchulshin/kuDIRECT
```

Python 3.12 or newer. numpy (2.0 or newer), pandas (2.2.2 or newer) and scipy (1.18) are installed with it.
From a clone, `pip install .` does the same. The distribution is named kuDIRECT (pip treats the name
case-insensitively), and the import name is `kudirect`: `import kudirect`.

## Quick start

The files `example/example_matrix.tsv` (features x samples, log scale) and `example/example_meta.tsv` (one row per
sample, with `day`, `dose_str` and `genotype`) are in the repository. This compares the high with the low dose in one
genotype and prints the call columns.

```python
import pandas as pd
import kudirect

X = pd.read_csv("example/example_matrix.tsv", sep="\t", index_col=0).drop(columns="geneSymbol")
meta = pd.read_csv("example/example_meta.tsv", sep="\t").set_index("sample_id")
meta = meta[meta["genotype"] == "KO"]          # one genotype: High vs Low dose
X = X[meta.index]

res = kudirect.test_intervention(X, meta, "dose_str", control="Low", intervention="High", time_col="day")
calls = kudirect.calls(res)                    # the call columns of the result
print(calls.head().to_string())
print(calls["divergence_call"].value_counts())
```

On the example this prints 30 features with `divergence` and 270 with `not significant`.

`res` keeps every statistic of the result (q values, change point intervals, margins and so on). `kudirect.calls(res)`
is the part that holds the calls. `kudirect.validate_calls(res)` returns the entries that are not an allowed call
string, and an empty list when all are allowed. The state `not tested` of the persistence call columns is allowed
automatically for a result made with `persistence_margin=None`; `strict=False` allows it in any result. The same works for a second intervention (`test_second_intervention`), for
the lag between layers (`test_lag_between_layers`, `test_lag_change`) and for the order of one feature between layers
(`test_order_between_layers`).

```python
# a second intervention: does the knockout change the dose difference?
X2 = pd.read_csv("example/example_matrix.tsv", sep="\t", index_col=0).drop(columns="geneSymbol")
meta2 = pd.read_csv("example/example_meta.tsv", sep="\t").set_index("sample_id")
res2 = kudirect.test_second_intervention(X2[meta2.index], meta2, group_col="dose_str", second_col="genotype",
                                         control="Low", intervention="High",
                                         second_control="WT", second_intervention="KO", n_perm=0)
print(kudirect.calls(res2).head().to_string())
```

Two layers measured in the same animals: `join_layers` stacks them, `test_intervention` runs once on the stacked matrix,
`test_lag_between_layers` dates each layer against the reference layer and `test_order_between_layers` tests the order of
feature pairs. The simulated layer `taxa` responds two days after `rna`.

```python
import numpy as np

def sim_layer(name, animals, delay, seed):
    rng = np.random.default_rng(seed)
    days = np.repeat(np.arange(1, 8), 6)
    group = np.tile(["Low", "Low", "Low", "High", "High", "High"], 7)
    ids = [f"{name}_{a}" for a in animals]
    L = pd.DataFrame(rng.normal(size=(40, len(ids))), index=[f"f{i}" for i in range(40)], columns=ids)
    L.loc[L.index[:30], np.array(ids)[(group == "High") & (days >= 2 + delay)]] += 4.0
    return L, pd.DataFrame({"day": days, "group": group, "animal": [str(a) for a in animals]}, index=ids)

animals = list(range(42))
J, meta_j = kudirect.join_layers({"rna": sim_layer("rna", animals, 0, 1), "taxa": sim_layer("taxa", animals, 2, 2)},
                                 id_col="animal", check_cols=["group", "day"])
res_j = kudirect.test_intervention(J, meta_j, "group", control="Low", intervention="High", time_col="day")
lag = kudirect.test_lag_between_layers(res_j, reference_layer="rna")
print(lag[["layer", "lag", "lag_lo", "lag_hi", "lag_q", "lag_call"]].to_string())

layer = J.attrs["layer"]
A, B = J[[layer[i] == "rna" for i in J.index]], J[[layer[i] == "taxa" for i in J.index]]
pairs = pd.DataFrame({"a": [f"rna:f{i}" for i in range(6)], "b": [f"taxa:f{i}" for i in range(6)]})
order = kudirect.test_order_between_layers(A, B, meta_j, pairs, "group", control="Low", intervention="High",
                                           time_col="day", n_boot=500)
print(kudirect.calls(order)["layer_order_call"].value_counts().to_string())
```

The lag of `taxa` is about two days (`lag`), and the six pairs are called `B later`.

The notebook `tutorials/kudirect_influenza.ipynb` follows the influenza analysis of the paper with the layers that
you choose in a few form fields (separate analyses, the lag behind lung RNA and its change between the genotypes, the
order of one gene between lung RNA and lung protein, and the effect modification by genotype). It compares the results
with the reference outputs, counts the calls of the 15 values per layer and genotype, draws them as Fig. 5b,
and offers the call tables as one workbook.
It runs in Google Colab and downloads the processed tables (`kudirect_influenza_data.zip`) from the folder data of this repository;
run in a local copy of the repository, it reads the archive there.

## Tutorial

| Notebook | What it does | Open in Colab |
|---|---|---|
| `tutorials/kudirect_influenza.ipynb` | the influenza analysis of the paper with the layers you choose; reads `kudirect_influenza_data.zip` from the folder data, or downloads it | [Colab](https://colab.research.google.com/github/mschongchulshin/kuDIRECT/blob/master/tutorials/kudirect_influenza.ipynb) |

## Command line

`kudirect first` runs `test_intervention()` and `kudirect second` runs `test_second_intervention()`. Both
write the table of the result, with the call columns, to `-o` and print the count of each call. The first column of the TSV of
`first` and `second` is `feature`, the row name of the matrix; the column `label` made from `--label-col` follows it. On the example:

```bash
kudirect first --matrix example/example_matrix.tsv --meta example/example_meta_KO.tsv --group-col dose_str --control Low --intervention High --label-col geneSymbol -o first_KO.tsv
kudirect second --matrix example/example_matrix.tsv --meta example/example_meta.tsv --group-col dose_str --control Low --intervention High --second-col genotype --second-control WT --second-intervention KO --label-col geneSymbol -o second.tsv
```

`kudirect first` uses every sample of the sample table, so the sample table must hold the samples of one comparison.
`example/example_meta_KO.tsv` holds the knockout samples of `example/example_meta.tsv`; with the full table the two
genotypes are pooled as replicates of one group and no feature diverges on this example. The commands print counts of `divergence` and `difference changed` calls for the selected variance model. `kudirect first` also accepts the persistence options
`--persistence-margin`, `--persistence-tail`, `--persistence-peak`, `--margin-test`, `--tail-covariance` and `--baseline-sd`. See `kudirect first --help` and `kudirect second --help`.

`kudirect lag`, `kudirect lag-change` and `kudirect order` run `test_lag_between_layers()`, `test_lag_change()` and
`test_order_between_layers()`. `docs/api_table.md` lists the options of the five commands. An input file that does not
exist ends a command with one line on the standard error and exit code 2.

## The 15 values and their call columns

| Test | Value | Call column | Calls | Source columns |
|---|---|---|---|---|
| Divergence | Divergence at any time point | `divergence_call` | divergence, not significant | `divergence_screen_q`, `attrs["confirmed_time_points"]` |
| Divergence | Time points with a difference | `difference_time_call` | difference at t (the confirmed time points, e.g. `difference at 2, 3, 5`), not significant at every t, not tested | `attrs["confirmed_time_points"]`, `first_difference_time` |
| Divergence | Pre-existing difference | `pre_existing_call` | pre-existing, not significant | `pre_existing_p`, `pre_existing_q` |
| Change point | Divergence time | `divergence_time_call` | began in (t_{k-1}, t_k], at or before t_1, not significant, not tested | `divergence_time_lo`, `divergence_time_hi`, `divergence_time_p`, `divergence_time_q`, `divergence_time_margin`, `divergence_change_point`, `divergence_change_point_lo`, `divergence_change_point_hi` |
| Change point | Onset time | `onset_time_call` | began in (t_{k-1}, t_k], not significant, not tested | `onset_time_lo`, `onset_time_hi`, `onset_time_p`, `onset_time_q`, `onset_time_margin`, `onset_change_point`, `onset_change_point_lo`, `onset_change_point_hi` |
| Change point | Order of onset and divergence | `onset_divergence_order_call` (`test_intervention()`) | onset first, divergence first, same sampling interval, not significant, not tested | `onset_first_p`, `divergence_first_p`, `same_sampling_interval_p`, `onset_divergence_order_p`, `onset_divergence_order_q`, `same_sampling_interval_q` |
| Change point | Lag between omics layers | `lag_call` (`test_lag_between_layers()`) | lag, lead, not significant, not tested | `lag`, `lag_lo`, `lag_hi`, `lag_margin`, `lag_p`, `lag_q`, `lag_detectability_ratio`, `lag_matched`; read from `half_peak_time` of `test_intervention()` |
| Change point | Lag changed by a second intervention | `lag_changed_call` (`test_lag_change()`) | lag changed, lag unchanged*, not significant, not tested | `lag_changed_p`, `lag_changed_q`, `lag_unchanged_p`, `n_features_min`, `lag_detectability_ratio_change`, `lag_matched` |
| Change point | Order of one feature between layers | `layer_order_call` (`test_order_between_layers()`) | B later, B earlier, same sampling interval, not significant, not tested | `b_later_p`, `b_earlier_p`, `layer_order_p`, `layer_order_q`, `same_sampling_interval_p`, `same_sampling_interval_q` |
| Persistence | Difference transient or persistent | `difference_persistence_call` | difference transient, difference persistent, undetermined, divergence not significant | `difference_transient_p`, `difference_persistent_p`, `difference_persistence_level` |
| Persistence | Response back to baseline or sustained | `response_persistence_call` (intervention group), `control_response_persistence_call` (control group) | response back to baseline, response sustained, undetermined, onset not significant | `response_back_to_baseline_p`, `response_sustained_p`, `response_persistence_level`; `control_response_back_to_baseline_p`, `control_response_sustained_p`, `control_response_persistence_level` |
| Effect modification | Difference changed by a second intervention | `difference_changed_call` (`test_second_intervention()`) | difference changed, not significant | `difference_changed_screen_q`, `attrs["confirmed_time_points"]` |
| Effect modification | Time points of the changed difference | `changed_difference_time_call` (`test_second_intervention()`) | changed difference at t (e.g. `changed difference at 3, 4`), not significant at every t, not tested | `attrs["confirmed_time_points"]`, `first_changed_difference_time`, `changed_difference_change_point` |
| Effect modification | Peak time of the difference changed | `peak_time_call` (`test_second_intervention()`) | peak later, peak earlier, not significant, not tested | `peak_time_p`, `peak_time_q`, `peak_later_p`, `peak_earlier_p`, `second_control_peak_time`, `second_intervention_peak_time`, `peak_shift`, `peak_time_margin`, `peak_time_reason` |
| Effect modification | Size of the difference changed | `size_changed_call` (`test_second_intervention()`) | size changed, not significant, not tested | `size_changed_p`, `size_changed_q`, `size_ratio` |

A call column is read from its source columns by the criterion of the specification. Nothing is recomputed and no
other column of the result changes. `lag unchanged*` is an exploratory call (`docs/usage.md`, Column guarantees).
A nonsignificant call does not establish equivalence. `size_changed_call` reads the unaligned size test (`size_changed_p`, `size_changed_q`); the size
test on the time points that overlap after the peaks are aligned (`size_aligned_p`, `size_aligned_q`) feeds
no call column. With `persistence_margin=None` the persistence test does not run: `difference_persistence_call` reads
`not tested` for a feature with the call divergence and `divergence not significant` for every other feature, and
`response_persistence_call` and `control_response_persistence_call` read `not tested` for every feature. The persistence test reads the precision-weighted mean of the last two usable time points
(`persistence_tail="mean"`, the default). A transient or back-to-baseline call also requires that neither individual tail point passes its TREAT test.
Persistence gives 90% of the confirmation level to the mean TREAT test and splits 10% equally among the
individual tail TREAT tests. Both rules apply to the difference and to each group's response relative to baseline. `persistence_tail="last"` tests the last usable time point alone.
With `timing_width=2` or `None` the divergence time and the onset time can span more than one sampling interval, began in (t_j, t_k], and the divergence time can read at or before t_k for a time point after the first. `test_intervention(timing=None)` has no change point and order columns and `test_second_intervention(profile=False)`
has no peak time and size columns, so the corresponding call columns are absent.

`divergence_time_lo` and `divergence_time_hi` (`onset_time_lo` and `onset_time_hi`) are the two ends t_j and t_k of the
called interval (t_j, t_k]. `divergence_change_point` and `onset_change_point` are the change point estimates, and their
columns `_lo` and `_hi` are the interval of the change point estimate, not the called interval. The reason
`onset screen not passed` refers to the screen of the response of the intervention group against its first time point;
this screen has no P or q column (the divergence screen has `divergence_screen_p` and `divergence_screen_q`). The reason
`interaction screen not passed` refers to the screen of the changed difference, `difference_changed_screen_p` and
`difference_changed_screen_q`.

### P values, estimates, intervals, reasons and replicates needed of every value

Every value has the P value it is decided on, the adjusted value or level the call compares it with, a point estimate
with an interval where the value has an estimate, a reason for each "not tested" call, and, with `n_needed=True` (or
"up"/"down"), the replicates per group and time point it would need (`<value>_n_needed`, `_n_needed_normal`,
`_n_needed_reason`; `@t` columns per time point). The columns not in this table are those of the 15-value table above.
Interval levels: per time point the two-sided (1 - fdr) t interval; the largest |difference| or |changed difference| the simultaneous
(1 - fdr) interval (Bonferroni over the K time points); change point differences the `ci` (test_intervention,
0.90) or 5%-95% (test_order_between_layers) percentile interval of the existing paired draws; the peak shift the
(fdr / 2, 1 - fdr / 2) percentiles of its 2,000 first-pass draws; the size ratio the (1 - fdr) Wald interval of the size
test; the pooled tail values the (1 - 2 level) t interval, which lies inside the margin exactly when the two one-sided
tests at `level` pass.

| Value | P | adjusted value or level | estimate and interval | not tested reason | replicates needed |
|---|---|---|---|---|---|
| Divergence at any time point | `divergence_screen_p` | `divergence_screen_q` | `max_abs_difference`, `_lo`, `_hi` | (no not tested call) | `divergence_n_needed`, `divergence_screen_n_needed` |
| Time points with a difference | `difference_p@t` | `difference_p_stepdown@t` against `difference_time_level` | `difference@t`, `difference_lo@t`, `difference_hi@t` | `difference_time_reason` | `difference_time_n_needed@t` |
| Pre-existing difference | `pre_existing_p` | `pre_existing_q` | `difference@t` at the first time point, with `difference_lo@t` and `difference_hi@t` | (no not tested call) | `pre_existing_n_needed` |
| Divergence time | `divergence_time_p` | `divergence_time_q` | `divergence_change_point`, `divergence_change_point_lo`, `divergence_change_point_hi` | `divergence_time_reason` | `divergence_time_n_needed` (and `@t`) |
| Onset time | `onset_time_p` | `onset_time_q` | `onset_change_point`, `onset_change_point_lo`, `onset_change_point_hi` | `onset_time_reason` | `onset_time_n_needed` (and `@t`) |
| Order of onset and divergence | `onset_divergence_order_p`, `same_sampling_interval_p` | `onset_divergence_order_q`, `same_sampling_interval_q` | `onset_minus_divergence`, `_lo`, `_hi` | `onset_divergence_order_reason` | `onset_divergence_order_n_needed` |
| Lag between omics layers | `lag_p` | `lag_q` | `lag`, `lag_lo`, `lag_hi` | `lag_reason` | `lag_n_needed` |
| Lag changed by a second intervention | `lag_changed_p`; `lag_unchanged_p` (lag unchanged*) | `lag_changed_q`; none for lag unchanged* (exploratory, no error control) | `lag_difference`, `lag_difference_lo`, `lag_difference_hi` | `lag_changed_reason` | `lag_changed_n_needed`, `lag_unchanged_n_needed` |
| Order of one feature between layers | `layer_order_p`, `same_sampling_interval_p`; screens `layer_a_screen_p`, `layer_b_screen_p` | `layer_order_q`, `same_sampling_interval_q`; `layer_a_screen_q`, `layer_b_screen_q` | `b_minus_a`, `_lo`, `_hi` | `layer_order_reason` | `layer_order_n_needed` |
| Difference transient or persistent | `difference_transient_p`, `difference_persistent_p` | `difference_persistence_level` | `tail_difference`, `_lo`, `_hi`, `tail_difference_margin` | (divergence not significant) | `difference_persistence_n_needed` |
| Response back to baseline or sustained | `response_back_to_baseline_p`, `response_sustained_p` (`control_response_back_to_baseline_p`, `control_response_sustained_p` for the control group) | `response_persistence_level`, `control_response_persistence_level` | `tail_response`, `control_tail_response` with `_lo`, `_hi`, `_margin` | (onset not significant) | `response_persistence_n_needed`, `control_response_persistence_n_needed` |
| Difference changed by a second intervention | `difference_changed_screen_p` | `difference_changed_screen_q` | `max_abs_changed_difference`, `_lo`, `_hi` | (no not tested call) | `difference_changed_n_needed`, `difference_changed_screen_n_needed` |
| Time points of the changed difference | `changed_difference_p@t` | `changed_difference_p_stepdown@t` against `changed_difference_time_level` | `changed_difference@t`, `changed_difference_lo@t`, `changed_difference_hi@t` | `changed_difference_time_reason` | `changed_difference_time_n_needed@t` |
| Peak time of the difference changed | `peak_time_p` | `peak_time_q` | `peak_shift`, `peak_shift_lo`, `peak_shift_hi` | `peak_time_reason` | `peak_time_n_needed` |
| Size of the difference changed | `size_changed_p` | `size_changed_q` | `size_ratio`, `size_ratio_lo`, `size_ratio_hi` | `size_changed_reason` | `size_changed_n_needed` |

`test_lag_change()` returns three P values of a changed lag. `lag_changed_p` is the test that the change of the lag lies
beyond the margin, with the guard of matched detectability, and its BH q `lag_changed_q` decides the call.
`lag_changed_unguarded_p` is the one-sided P that the change of the lag lies beyond the margin, without the guard.
`lag_difference_p` is the two-sided P of the change of the lag against zero, without a margin and without the guard.

The three timing tests read three times of a feature. `test_intervention()` dates the divergence by the change point
(`divergence_change_point`), the lag tests read the half-peak time (`half_peak_time`) by default, and
`test_order_between_layers()` dates each feature, its interval and its draws by the first time point at which the
difference exceeds the threshold of the draws (`change_point_a`, `change_point_b`, NaN if the fitted difference never
exceeds it), so `b_minus_a` and its interval follow the same rule as the call.

`size_changed_call` reads "not tested" for a feature without a size P (a missing value at a time point). Replicates needed hold the observed effects, the posterior residual variances, the prior degrees of
freedom and the shapes of the draws fixed, shrink every standard error by sqrt(n_obs / n), n_obs the harmonic mean of the
group sizes (the replicates needed equation of the Methods), and let the residual degrees of freedom grow as those of n replicates per cell (`docs/usage.md`, Replicates needed). Where a paired order test needs a P below the resolution of
its draws, the P comes from a normal approximation of the projected draws (the `_n_needed_basis` column says which). The docstrings of
`kudirect._replicates` give the rule of each value and every case that is not reachable.

## Reproducing the paper

### Analyses

Each analysis of the paper has a driver in `analysis/` that reruns the analysis and writes the tables that the figures
and the numbers of the text are drawn from (the example profiles of Fig. 3a excepted). The README of each
folder gives the inputs, the outputs, the seeds, the run time and the validation against the tables of the paper.
`requirements-analysis.txt` pins the Python packages of the runs that the paper reports (Python 3.12.10, numpy 2.5.3,
pandas 2.3.3, scipy 1.18.1, openpyxl 3.1.5, matplotlib 3.11.2); install them with
`python -m pip install -r requirements-analysis.txt` before a driver is run.

| analysis | figures and tables | command | inputs not in the repository |
|---|---|---|---|
| simulation benchmark | Fig. 2, Supplementary Figs 1 and 2, Supplementary Table 2 | `python analysis/benchmark/run_benchmark.py --out OUT --workers 12 --rscript PATH/TO/Rscript --rlib RLIB` | R with the packages of the nine existing methods |
| held-out replicates and mock comparisons | Fig. 3, Supplementary Fig. 3 | `python analysis/heldout/run_heldout.py --geo-dir data/geo --out analysis/heldout/output --rscript PATH/TO/Rscript --rlib RLIB --workers 12` | eight GEO series matrices; R with the packages of the existing methods |
| tests of published claims | Fig. 4, Supplementary Fig. 4, Supplementary Table 4 | `python analysis/claims/run_claims.py --matrices DIR --annot DIR` | GEO series matrices and platform annotations |
| influenza experiment | Fig. 1c,d, Fig. 5, Supplementary Fig. 5, Supplementary Table 9 | `python analysis/influenza/run_influenza.py --data data/influenza_processed --out analysis/influenza/output --workers 8` | none; extract `data/kudirect_influenza_data.zip` into `data/influenza_processed` first (below) |
| first-significance dating in simulated data | Supplementary Table 3 | `python analysis/first_significance/run_first_significance.py --out analysis/first_significance/output` | none |
| the subject term (`subject_col`) in placebo participants and in simulation | Supplementary Tables 6 and 7 | `python analysis/subject/participant_mock.py --geo-dir data/geo --out analysis/subject/output --workers 8 --sizes 3,4` | the series matrices of GSE124533 and GSE124689 (two of the eight of the held-out analysis) |
| null simulations with a batch effect | Supplementary Fig. 6 | `python analysis/batch_col/sim_null.py 8` (then `python analysis/batch_col/batch_null_figure_data.py`) | none |

#### Simulation benchmark

`analysis/benchmark/run_benchmark.py` reruns the simulation benchmark of the paper (Fig. 2, Supplementary Figs 1 and 2 and
Supplementary Table 2): it simulates the data sets from their seeds, runs kuDIRECT and the nine existing methods (R workers in
`analysis/benchmark/R`; Rscript from `--rscript` or PATH, the R library from `--rlib` or `R_LIBS`) and writes the score,
matched-recall and timing tables that the figures and the text read, under the names of the analysis. Stages and subsets
can be run alone. The simulation and the kuDIRECT runs take a few minutes with 12 processes; the full run of the existing methods takes
about a day, most of it DEtime. See `analysis/benchmark/README.md`.

#### Held-out replicates and mock comparisons

`analysis/heldout/run_heldout.py` reruns the held-out analysis of the paper (Fig. 3a-c, Supplementary Fig. 3,
Supplementary Note 2, Held-out replicates and mock comparisons) from the GEO series matrices: the 12 contrasts of six public time courses divided 20 times into
an analysed and a held-out half, kuDIRECT and the existing methods on the analysed halves, the mock comparisons of the
8 control groups and the held-out test of effect modification on GSE71766 and GSE26600. It runs the production scripts
of this analysis (`analysis/heldout/lib`) on the per-sample designs and the half assignment of every repetition in
`analysis/heldout/inputs`, takes Rscript and the R library with the existing methods as arguments (`--rscript`,
`--rlib`), needs the eight series matrices listed in `analysis/heldout/README.md`, which are not in the repository, and
writes the tables the panels and the numbers of the text are drawn from (the example profiles of Fig. 3a
excepted).

#### Tests of published claims

`analysis/claims/run_claims.py` reruns every test of a published timing claim of the paper (Fig. 4, Supplementary
Fig. 4, Supplementary Table 4) from the claim registry, the per-sample designs and the scoring protocol in
`analysis/claims/inputs`, with the package defaults. It needs the GEO series matrices and platform annotation files
listed in `analysis/claims/README.md`, which are not in the repository.

#### Influenza experiment

The public processed-data archive, `data/kudirect_influenza_data.zip`, omits three IFNAR-KO mice harvested on day 0.
The analyses use days 1 to 7. The driver reads the 16 files of the archive from a folder, so extract the archive first (from
the repository root, on Windows and Linux):

```bash
python -c "import zipfile; zipfile.ZipFile('data/kudirect_influenza_data.zip').extractall('data/influenza_processed')"
```

`analysis/influenza/run_influenza.py --data <processed data folder> --out <new folder>` reruns the influenza analysis of the paper (Fig. 1c,d, Fig. 5, Supplementary Fig. 5, Supplementary Note 6) from the processed data folder of the deposit. It covers the separate analyses of the seven layers, the joint analysis of six layers, the lags and lag changes, the order of one feature between lung RNA and lung protein, the call counts and examples of Fig. 5, the day-1 and library-GC sensitivity analyses and the processing tables. Features that are constant or unmeasured within a genotype are dropped before every test (`--keep-constant` keeps them). The driver also runs the joint analysis without the samples of day 1, the separate analyses with the flow cell or the lane as `batch_col`, and the persistence test with the last usable time point alone, and writes the tables behind the numbers of Results 5 (`summary/`). Its steps are the analysis scripts of the paper with their seeds (`analysis/influenza/steps`, `analysis/influenza/inputs/seeds.tsv`). It writes the tables under the names that the figures and the text read. `analysis/influenza/README.md` lists the inputs, the outputs, the run time of its steps and where the paper uses each output.

#### First-significance dating in simulated data

`analysis/first_significance/run_first_significance.py` simulates two-group time courses with a change on day 4, analyzes each
data set with `kudirect.test_intervention` and with a first-significance comparator, and writes Supplementary Table 3
(`supp_table_first_significance.tsv`). It needs no outside input and takes about one minute on one core. See
`analysis/first_significance/README.md`.

#### The subject term

`analysis/subject/participant_mock.py` checks `subject_col` of `kudirect.test_intervention` on the placebo participants of
three vaccine studies (mock comparisons) and on simulated repeated measures, each without and with `subject_col`, and writes
Supplementary Tables 6 and 7 (`participant_table.tsv`, `simulation_table.tsv`). The participant part needs the series matrices of
GSE124533 and GSE124689, which are not in the repository. See `analysis/subject/README.md`.

#### Null simulations with a batch effect

`analysis/batch_col/sim_null.py` simulates the null data sets of Supplementary Fig. 6 and analyses each without and with
`batch_col`; `analysis/batch_col/batch_null_figure_data.py` counts the data sets with a divergence call (the numbers of
Supplementary Fig. 6). The runs the paper reports are in `analysis/batch_col/sim_null_runs.tsv`.

## Tests

```bash
pip install pytest matplotlib
pytest
```

Two tests require R with limma (`RSCRIPT` or `Rscript` on the path). The tutorial tests require matplotlib.
The influenza notebook test also requires `KUDIRECT_INFLUENZA_DATA` to name the processed data folder.
The archived tests of the replicates needed require `KUDIRECT_REPLICATES_ARCHIVE` to name a folder with
the archived claim and lag fits, which is not in the repository. Each of these tests skips when its required inputs are unavailable.

## Further documentation

`docs/usage.md` describes variance models, repeated measures, timing and lag options, and the interpretation
of output columns. `docs/api_table.md` lists the functions, the arguments, the options of the command line, the call
columns and the other columns and attrs of a result.

## Cite

Cite the repository and the version of the package used: kuDIRECT 0.9.10, https://github.com/mschongchulshin/kuDIRECT

## License

MIT, see `LICENSE`.

## Data

`data/kudirect_influenza_data.zip` holds the processed matrices and sample tables of the influenza experiment that the
notebook reads. The raw data are in public repositories.

| Layer | Matrix in the archive | Repository | Accession |
|---|---|---|---|
| lung RNA, blood RNA, lymph node RNA | `rna_lung_matrix.tsv`, `rna_pbmc_matrix.tsv`, `rna_mln_matrix.tsv` | GEO | GSE356615 |
| gut species | `metagenome_species_matrix.tsv` | SRA | PRJNA1570149 |
| lung protein | `raw_prot.tsv` (WT), `raw_prot_ifnar.tsv` (IFNAR-KO) | PRIDE | PXD088213 |
| lung metabolome, plasma metabolome | `metab_lung_matrix.tsv`, `metab_plasma_matrix.tsv` | MetaboLights | MTBLS16687 |

`data/raw_data_files.tsv` gives, for each sample column of these matrices, the repository, the accession and the names
of the deposited raw files (paired FASTQ files, the three mzML files of the HILIC, positive and negative modes, or the
zipped Bruker .d folder).
