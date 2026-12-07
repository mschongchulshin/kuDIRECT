# kuDIRECT usage details

## Defaults

`test_intervention`, `test_second_intervention` and `test_order_between_layers` use
`pool_variance="all"`, which pools the residual variance over the time points. `"weighted"` estimates one variance
multiplier per time point shared across features and `"per_time_point"` moderates each time point separately; both are
options. With `batch_col` or `subject_col`, explicitly requesting one of them raises. Each fitted
result records `attrs["pool_variance"]`.
SD-based timing and persistence margins use the selected model's residual scale. With
`pool_variance="per_time_point"` the screens of `test_intervention` and of `test_order_between_layers` use Simes instead of the pooled F screen.

`order_refine=True` independently redraws candidate order probabilities with at least 40,000
draws, while descriptive intervals retain `n_boot`. Subject layer-order draws use
`subject_draw_variance="matched"` to match the fitted time-specific contrast SEs.

The public lag tests use `resampling="samples"` and require the complete in-memory
`test_intervention` result (`retain_samples=True`, the default). Keep its attrs when saving,
for example with `to_pickle`/`read_pickle`; TSV loses the sample context. Sample draws share
multiplicities across features/layers and resample whole subjects within group for repeated
measures. The screen, fitted SEs and detectability stay fixed; lag-change analyses draw
independently. Memory and runtime increase.

The CLI accepts `--pool-variance {all,weighted,per_time_point}` on `first` and `second`, and
`--no-order-refine` / `--no-retain-samples` on `first`. It reports the variance model;
its TSV output cannot be passed directly to a sample-resampling lag test.

Replicates needed. Pass `n_needed=True` to any of the five test functions (`"up"` or `"down"` fixes the direction of a difference or lag; the two lag tests fill the columns with `resampling="samples"`), or use `--n-needed` on the command line for TSV output. The added columns `*_n_needed`, `*_n_needed_normal` and `*_n_needed_reason` (for example `divergence_screen_n_needed`, `divergence_n_needed`, `difference_time_n_needed@t`, `divergence_time_n_needed@t`, `difference_persistence_n_needed` and `lag_n_needed`) give, for each unresolved call, the smallest number of replicates per group and time point (the harmonic mean when the cells are unequal) at which the test would return the call, at the observed multiple-testing level, or at alpha/G when the family has no discovery. `*_n_needed_normal` is a normal approximation and the reason column explains a call that is not reachable (NaN). Resolved calls have empty cells, and the columns are not part of `kudirect.calls(res)`. The calculation holds the fitted effects, the variance model and the shape of the resampling distribution fixed and shrinks only the standard errors with sqrt(n_obs / n). The replicates needed are a conditional decision boundary, not a power guarantee.

## Limits on combinations of arguments

The functions raise a `ValueError` for these arguments.

- `ci` of `test_intervention` and `test_second_intervention` is 0.9 or 0.95.
- `time_variance="anchored"` cannot be combined with `pool_variance="weighted"` or `"per_time_point"`, nor with `subject_col`.
- `batch_col` of `test_second_intervention` cannot be combined with `n_perm > 0`.
- `subject_col` cannot be combined with `batch_col`.

## Batch

If the samples were processed in batches, give the batch column of the sample table: `kudirect.test_intervention(..., batch_col="batch")`
(also `test_second_intervention()` and `test_order_between_layers()`, and `--batch-col` on the command line). For each feature the cell means
are then the coefficients of the linear model with one coefficient per group x time cell plus batch dummies, evaluated at the
average batch, and every standard error and degree of freedom comes from that fit (the residual df is the number of samples
minus the rank of the design). This is limma's `~ 0 + group:time + batch`, and the moderated t, df and P of the difference at each
time point equal limma's. It works only if the batch is not confounded with the groups and time points, that is, if some
cells hold samples of more than one batch; otherwise the batch cannot be separated from the intervention and a `ValueError` is
raised. The cell means share the estimated batch coefficients, so the differences at separate time points (and of the two levels
of a second intervention) covary unless the batches are balanced over the cells; every test reads that covariance, in
`test_second_intervention()` the size test and the draws of the peak-time test and of the change point interval use it. The default variance model is `"all"` with and without `batch_col`.

## Repeated measures of the same subject

Without further input the package treats the samples of a group at a time point as independent of the samples at every
other time point, which is the case when each animal or culture is sampled once. If the same subjects (participants,
animals, plants, cultures) are sampled at several time points, give the column of the sample table that names the
subject: `kudirect.test_intervention(..., subject_col="participant")` (also `test_second_intervention()` and
`test_order_between_layers()`, and `--subject-col` on the command line). Without it, stable differences between the
subjects of the two groups read as a difference at every time point and give false divergence calls.

With `subject_col` each feature is fitted with a subject effect (`kudirect.subject`). The variance between subjects and
the variance within subjects are estimated per feature and each is moderated across features. The cell means, their
covariance over the time points, and the degrees of freedom of every contrast come from this fit and are
used by the screen, the tests at each time point, the time tests, the persistence tests and the draws of the change
point and order tests. The difference at one time point is tested against the variance between the subjects at that time
point alone, which does not depend on how the measurements of a subject are correlated over time. There is one model:
the functions take `subject_col` and no choice of model.
The degrees of freedom of a contrast are those of the within-subject variance for a change within subjects, those of
the between-subject variance for a difference between subjects, and their harmonic mean weighted by the between-subject share
of the variance for a mixed contrast, which is never above the Satterthwaite value. A group's own variance comes from
the fit of that group; the cell means stay those of the joint fit and their covariance is computed for that estimator.
If subjects are sampled at both levels of the second intervention, the size test and the peak-time draws of
`test_second_intervention()` use the covariance between the two levels. `test_order_between_layers()` follows the same
model in each layer: the difference at one time point against the variance between the subjects at that time point
alone, each group with its own variance. The layer-order draws rescale that covariance to match
the time-specific contrast SEs (`subject_draw_variance="matched"`) while retaining its correlations.

The profile test of `test_second_intervention()` (columns `profile_*`, not a value of the paper) takes the time points as
independent and is not reported with `subject_col`.

The error rate and the power of a difference between groups depend on the number of subjects per group, not the number of
samples. Use `subject_col` whenever subjects are sampled repeatedly. If a group has fewer than six subjects the functions give a
`SubjectWarning` (importable as `kudirect.SubjectWarning`); the calls are returned and are provisional. If no subject is
sampled more than once the option changes nothing (a warning says so). Without `subject_col` the samples are treated as
independent.

## Divergence time and onset time

`test_intervention()` returns the divergence time and the onset time as intervals, "began in (t_j, t_k]" or, for the divergence time,
"at or before t_k". The upper end states that the difference (or the response of the intervention group) departs from zero at
some time point up to t_k. The lower end states that it lay within the margin (`timing_margin`) at every time point up
to t_j. The part of the margin set by the share of the largest value is tested for each window of one or two time points with both signs of the window mean; the P value of a window is twice the smaller of the two fixed-sign P values, capped at one, and Simes combines the windows. Both ends are certified at the level `fdr` across features, and the interval is chosen by the certificate. The
columns `divergence_time_lo`, `divergence_time_hi`, `onset_time_lo` and `onset_time_hi` hold the two ends t_j and t_k of the
called interval (`-inf` as the lower end of "at or before"). `divergence_change_point` and `onset_change_point` are the
change point estimates; their columns `_lo` and `_hi` hold the interval of the change point estimate at the level `ci`,
which is not the called interval.

| Argument | Default | Meaning |
|---|---|---|
| `timing_certificate` | `"interval"` | `"interval"`: the certificate described above. `"point"`: tests the sampling interval that ends at the change point estimate |
| `timing_width` | 1 | largest number of sampling intervals that a reported interval may span. 1: one sampling interval. 2: one or two, so the divergence time can also read "at or before t_2". `None`: any width, including "at or before t_k" for any time point |
| `timing_shares` | divergence time (0.25, 0.75), onset time (0.25, 0.75) | shares of the level given to the upper end and to the lower end; two positive numbers that sum to at most 1, or a dict with the keys `divergence` and `onset` |

## Lag between omics layers

`test_lag_between_layers()` and `test_lag_change()` read one estimated time per screened feature from the result of
`test_intervention()` on a `join_layers()` matrix.

| Argument | Default | Meaning |
|---|---|---|
| `time_estimate` | `"half_peak_time"` | the time that the lag is computed from. `"half_peak_time"`: the half-peak time of the difference, the first time point at which the moderated t of the difference reaches half of its largest value (column `half_peak_time` of `test_intervention()`). `"divergence_change_point"`: the change point estimate. `"first_difference_time"`: the first confirmed time point (needs `resampling="features"`) |
| `matched` | `"auto"` | the guard of matched detectability: the lag (or the change of the lag) at matched detectability must also lie beyond the margin. `"auto"`: only where the detectability of the layers differs by more than the factor `match_ratio`. `True`: always. `False`: never |
| `match_ratio` | 1.5 | the factor of `matched="auto"`, between the medians of `max_abs_difference` / `residual_sd` of the screened features of the layer and of the reference layer (lag test), or between the two analyses for that ratio (lag change test) |
| `p_rule` | `"directional"` | P value of the test against the margin. `"directional"`: the one-sided bootstrap P plus the share of draws more than two margins from the estimate on the far side. `"double"`: twice the one-sided P |

`lag_detectability_ratio` (`test_lag_between_layers()`) and `lag_detectability_ratio_change` (`test_lag_change()`) return the ratio that
`matched="auto"` reads, and `lag_matched` says whether the guard entered the P value. The change point estimate comes later the
weaker a feature is, so a layer of weak features could be dated later for that alone; the half-peak time is read on the
scale of each feature. A result without the column `half_peak_time` takes it from `attrs["difference_stats"]`. A table that was
written to a file without `half_peak_time` falls back to `divergence_change_point` with the guard and gives a warning, so keep `half_peak_time`
when a result is saved.

## API and exploratory functions

[The API table](api_table.md) lists the tests, their arguments, the options of the command line, their call columns and
the other columns and attrs of a result.
Exploratory summaries, resampling diagnostics and empirical Bayes utilities are available in `kudirect.extra`. They are
outside the 15 values of the paper, and their docstrings describe their arguments.

| Function | What it does | What it needs |
|---|---|---|
| `matched_layer_lag` | the lag of each layer at matched detectability | the arguments of `test_lag_between_layers`; its default `time_estimate` is `"divergence_change_point"` |
| `null_floor` | the descriptive null floor of `test_second_intervention` (`attrs["floor"]` with `n_perm` above 0) | `matrix` with sample columns only (no label column), every sample of `meta` among them; `meta` with `group_col`, `second_col` and the column `time_col` (default `"day"`, placed right after `second_intervention` in the arguments) that holds the time point of each sample; `times`, the usable time points; `pool_variance` and `confirm` as in the analysis that the floor is for |
| `persistence_contrast` | compares, between two sets of modules, how often `difference_persistence_ratio` lies below a threshold, with a relabelling P value | a result of `test_intervention` with `divergence_call` and `difference_persistence_ratio`; a module enters with at least `min_members` features and at least `min_divergence` of them with the call divergence |
| `plateau`, `plateau_flags` | descriptive flags of a difference that reaches and holds a steady state | `plateau`: the arguments of `test_intervention`; `plateau_flags`: the differences (features x time points) and the residual SD of each feature. The table that `plateau` returns carries `attrs["time_points"]` and `attrs["definition"]`, the value of its argument `definition` |
| `bh`, `fit_prior`, `moderated_t` | Benjamini-Hochberg adjusted P values, the limma prior of the variances and the moderated t | arrays, one entry per feature |

## Joint matrices

`join_layers()` names each row `layer:feature`, and `test_lag_between_layers()` and `test_lag_change()` read the layer
of a row from the part of its name before the first colon, so a layer name must not contain a colon. With other row
names pass the mapping from row to layer as `layer` (`layer_a`, `layer_b`). The matrix that `join_layers()` returns
also carries this mapping in `matrix.attrs["layer"]`. Two such matrices cannot be passed to `pd.concat` as they are:
pandas compares the attrs of the tables, and the comparison of the two mappings raises a `ValueError`. Empty the attrs
first (`matrix.attrs = {}`); the layer of each row stays in its name. The lag tests with `resampling="samples"` need
the complete result of `test_intervention()` with its attrs (`lag_sample_data`, `time_points`, `difference_stats`); a
result that was written to a TSV file and read back has none of them.

## Package names and the terms of the paper

The argument names and column names of the package follow the terms of the paper. The table states how three
groups of columns relate to the divergence time and the onset time. The divergence time and the onset time themselves are
called as intervals in `divergence_time_call` and `onset_time_call`, with the ends of the called interval in
`divergence_time_lo`, `divergence_time_hi`, `onset_time_lo` and `onset_time_hi`.

| Package name | Where it appears | Term in the paper |
|---|---|---|
| `divergence_change_point`, `divergence_change_point_lo`, `divergence_change_point_hi` | columns of `test_intervention()` | divergence is the event that the difference δ(t) departs from zero; `divergence_change_point` is the change point estimate of the time at which it begins, the divergence time τ_div, and `_lo`, `_hi` are the interval of that estimate |
| `first_difference_time` | column of `test_intervention()` | the first time point at which the step-down rule confirms the difference (first significance; the P value of rank i among the K time points passes when p(i) ≤ α_II/(K − i + 1)), not the divergence time |
| `first_response_time`, `control_first_response_time` | columns of `test_intervention()` | the first time point at which the step-down rule confirms the change of the intervention group or of the control group from its first time point (first significance), not the onset time τ_on (`onset_change_point` is its change point estimate) |

## Column guarantees

The outputs of the last four rows are descriptive and have no error-control guarantee.

| Output | Interpretation |
|---|---|
| response_persistence_call / control_response_persistence_call | Own-baseline persistence certificates read at the stagewise levels `attrs["confirm_level"]["response"]` / `["control_response"]`; shared joint level under confirm="joint". No separate FDR claim for each call. |
| difference_persistence_call | Difference persistence certificates retain the between-group level (`attrs["confirm_level"]["difference"]`). |
| pre_existing_q; profile_q; size_changed_q | All-feature BH includes missing P as 1; reported q remains NaN where P is missing. |
| `same_sampling_interval_q` of `test_order_between_layers()` | BH only among remaining tested pairs with neither feature left-censored (difference at the first time point, or change point estimate at or before the first time point). |
| difference_persistence_ratio; the columns `plateau`, `held`, `flat`, `above`, `reach` and `settled_ratio` of `kudirect.extra.plateau` | Ratio, heuristic or effect-size summaries. |
| the call `lag unchanged*` of `lag_changed_call`; lag_equivalence_p / lag_unchanged_p | The change test decides the call `lag changed`. |
| size_aligned_p/q | For the selection of aligned overlap. |
| change point estimates with their `_lo`/`_hi` (including `test_second_intervention()` and `test_order_between_layers()`); peaks, shifts, directions, sizes, residual_correlation, residual_sd, reliable; lag estimates / intervals | Bootstrap intervals are nominal marginal intervals, not simultaneous certified dates. |

The P value of `kudirect.extra.persistence_contrast` uses (b+1)/(B+1) with Monte Carlo relabelling of the modules and b/B
with exhaustive enumeration.

