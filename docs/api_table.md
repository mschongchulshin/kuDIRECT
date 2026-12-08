# kuDIRECT functions, arguments and call columns

Each test function starts with `test_`. Use `kudirect.calls(res)` to select the call columns
and `kudirect.validate_calls(res)` to check the call strings.

## Functions

| Function | Test | Values of Supplementary Table 1 that it returns (call column) |
|---|---|---|
| `test_intervention` | divergence test, change point test and persistence test of the intervention group against the control group | Divergence at any time point (`divergence_call`); Time points with a difference (`difference_time_call`); Pre-existing difference (`pre_existing_call`); Divergence time (`divergence_time_call`); Onset time (`onset_time_call`); Order of onset and divergence (`onset_divergence_order_call`); Difference transient or persistent (`difference_persistence_call`); Response back to baseline or sustained (`response_persistence_call` for the intervention group, `control_response_persistence_call` for the control group) |
| `test_second_intervention` | effect modification test | Difference changed by a second intervention (`difference_changed_call`); Time points of the changed difference (`changed_difference_time_call`); Peak time of the difference changed (`peak_time_call`); Size of the difference changed (`size_changed_call`) |
| `test_lag_between_layers` | change point test across omics layers | Lag between omics layers (`lag_call`) |
| `test_lag_change` | change point test, second intervention | Lag changed by a second intervention (`lag_changed_call`) |
| `test_order_between_layers` | change point test across omics layers | Order of one feature between layers (`layer_order_call`) |
| `join_layers` | not a test | stacks the layers measured in the same individuals into one matrix for `test_intervention` |
| `calls`, `validate_calls` | not tests | read the call columns of a result and list the entries that are not an allowed call string |

`matched_layer_lag` and the other functions that the paper does not use are in `kudirect.extra`. `kudirect.extra.null_floor` takes `time_col` (default `"day"`), the column of `meta` with the time point of each sample, right after `second_intervention`.

## Arguments

| Argument | Functions | Meaning | Default |
|---|---|---|---|
| `matrix` | `test_intervention`, `test_second_intervention` | features x samples table, log scale | required |
| `meta` | `test_intervention`, `test_second_intervention`, `test_order_between_layers` | sample table, indexed by sample, with the group column, the time column and, where they are used, the columns of the second intervention, the batch and the subject | required |
| `group_col` | `test_intervention`, `test_second_intervention`, `test_order_between_layers` | column of `meta` that holds the group of each sample | required |
| `control` | same | value of `group_col` of the control group | required |
| `intervention` | same | value of `group_col` of the intervention group; a value equal to `control` raises a `ValueError` | required |
| `time_col` | same | column of `meta` that holds the time point of each sample, as numbers | `"day"` |
| `second_col` | `test_second_intervention`, `test_order_between_layers` | column of `meta` with the two levels, second control and second intervention | required in `test_second_intervention`; `None` (the difference itself is compared) in `test_order_between_layers` |
| `second_control` | same | the level of `second_col` that is the reference for the change of the difference | required in `test_second_intervention` |
| `second_intervention` | same | the other level of `second_col`; a value equal to `second_control` raises a `ValueError` | required in `test_second_intervention` |
| `res` | `test_lag_between_layers`; `calls`, `validate_calls` | `test_lag_between_layers`: the result of `test_intervention` on a `join_layers` matrix. `calls`, `validate_calls`: the result of any of the five test functions | required |
| `res_a`, `res_b` | `test_lag_change` | a and b are the two analyses: the results of `test_intervention` on two `join_layers` matrices, `res_a` for the second control and `res_b` for the second intervention | required |
| `reference_layer` | `test_lag_between_layers`, `test_lag_change` | the layer that the other layers are dated against; a label that is not among the layer labels of the result raises a `ValueError` that lists the labels present | required |
| `layer` | `test_lag_between_layers` | maps the rows of `res` to layers (`None`: the part of each row name before the first colon) | `None` |
| `layer_a`, `layer_b` | `test_lag_change` | the same for the two analyses, `layer_a` for the rows of `res_a` and `layer_b` for the rows of `res_b` | `None` |
| `matrix_a`, `matrix_b` | `test_order_between_layers` | A and B are the two layers: `matrix_a` holds layer A and `matrix_b` layer B, features x shared samples | required |
| `pairs` | `test_order_between_layers` | table of feature pairs, one feature of each layer (columns `a` and `b`, the feature of layer A and the feature of layer B) | required |
| `layers` | `join_layers` | dict that maps the name of each layer to its pair (matrix, sample table) | required |
| `id_col` | `join_layers` | column of each sample table that names the individual (animal, participant, plant) a sample came from | required |
| `min_present` | `join_layers` | a feature is kept if it is not missing in at least this share of the samples of its layer | 0.7 |
| `check_cols` | `join_layers` | columns of the sample tables that must agree between the layers for the same individual, for example the group column and the time column; a disagreement raises a `ValueError` | `None` (no check) |
| `kind` | `validate_calls` | the test function whose call strings are allowed, by its name (`"test_intervention"` and so on) | `None` (read from the call columns of `res`) |
| `strict` | `validate_calls` | with `True`, the state `not tested` of the three persistence call columns is accepted automatically for a result made with `persistence_margin=None`; `False` accepts it in any result | `True` |
| `batch_col` | `test_intervention`, `test_second_intervention`, `test_order_between_layers` | column of `meta` that holds the batch of each sample (cell means from `~ 0 + group:time + batch`) | `None` |
| `subject_col` | `test_intervention`, `test_second_intervention`, `test_order_between_layers` | column of `meta` that names the subject (participant, animal, plant) of each sample, for designs in which the same subject is sampled at several time points. Each feature is fitted with a subject effect; standard errors, degrees of freedom, screens and draws use the covariance of the cell means that the repeated measures imply. Not together with `batch_col`; `test_second_intervention` with `pool_variance="all"` and `n_perm=0` only. One model, no choice of model: between-subject and within-subject variances each moderated across features, degrees of freedom of a contrast by the between-subject share of its variance (never above Satterthwaite), the contrast at one time point tested against the variance between the subjects at that time point alone. A `SubjectWarning` (importable as `kudirect.SubjectWarning`) is given if a group has fewer than six subjects; the calls are returned. `test_lag_between_layers` and `test_lag_change` take no such argument, they read results that were made with it | `None` (independent samples) |
| `pool_variance` | `test_intervention`, `test_second_intervention`, `test_order_between_layers` | `"weighted"` uses REML time point multipliers shared across features; `"per_time_point"` moderates each time point separately; `"all"` pools over the time points. Attrs record the model used. An explicit `"weighted"` or `"per_time_point"` together with `batch_col` or `subject_col` raises | `None`: `"all"` |
| `time_variance` | `test_intervention` | variance of the tests of the difference at one time point (time points with a difference, pre-existing difference). `"anchored"`: the variance of that time point moderated towards the variance of the feature at the other time points; `"pooled"`: the variance pooled over the time points. The divergence screen keeps the pooled variance. The fit is in `attrs["anchored_variance"]`. `"anchored"` together with `pool_variance="weighted"` or `"per_time_point"`, or with `subject_col`, raises a `ValueError` | `None`: `"anchored"` with `pool_variance="all"` |
| `time_point_weights`, `weights_prior_n` | `test_second_intervention` | with `pool_variance="weighted"` only: the weights of the time points (`None`: estimated; a mapping from time point to weight, or a sequence: used as given) and the pull of the estimated weights towards 1 | `None`, 10 |
| `baseline_variance` | `test_intervention` | residual variance of the tests of a group against its own first time point. `"own"`: from the cells of that group; `"pooled"`: pooled over both groups | `"own"` |
| `fdr` | the five test functions | `test_intervention`, `test_second_intervention`, `test_order_between_layers`: level of the Benjamini-Hochberg control across features for the screen and the calls. `test_lag_between_layers`, `test_lag_change`: level for screening the features of `res` (not the level of the lag call, which is `alpha`) | 0.05 (`test_lag_between_layers`, `test_lag_change`: `None`, the level of `res`) |
| `screen` | `test_intervention` | screen of the divergence test. `"f"`: the moderated F over the time points; `"simes"`: the Simes combination of the P values of the time points; `"simes_f"`: the Cauchy combination of both; `"union"`: a feature passes when any time point passes its own Benjamini-Hochberg test (no overall FDR guarantee). The screen that ran is in `attrs["screen"]` | `"f"` |
| `confirm` | `test_intervention`, `test_second_intervention` | level at which time points are confirmed in a screened feature. `"stagewise"`: R x `fdr` / G with R screened features of G; `"joint"` (`test_intervention` only): the difference and the response of each group are screened and confirmed together; `"full"`: `fdr` itself (no overall FDR guarantee) | `"stagewise"` |
| `min_reps` | `test_intervention`, `test_second_intervention`, `test_order_between_layers` | smallest number of replicates per group and time point that a time point needs (in `test_second_intervention` in each of the four cells of level and group) | 2 |
| `seed` | the five test functions | seed of the random draws | 0 (`test_lag_change`: 20261012) |
| `n_boot` | the five test functions | number of bootstrap draws, a positive whole number (any other value raises a `ValueError`; `test_intervention` and `test_second_intervention` do not read it with `timing=None`) | `test_intervention` 200, `test_second_intervention` 200, `test_lag_between_layers` 300, `test_lag_change` 2000, `test_order_between_layers` 2000 |
| `ci` | `test_intervention`, `test_second_intervention`, `test_lag_between_layers`, `extra.matched_layer_lag` | level of the change point intervals or of the interval of the lag; `test_intervention` and `test_second_intervention` accept 0.9 or 0.95 only (another value raises a `ValueError`) | 0.90 (`test_intervention`, `test_second_intervention`), 0.95 (lag functions) |
| `label_col` | `test_intervention`, `test_second_intervention` | name of a column of `matrix` (not of `meta`) that holds a label of each feature, for example the gene symbol; returned as the first column `label` of the result, not used in a call; ignored if `matrix` has no such column. In the TSV of `kudirect first` and `kudirect second` the first column is `feature` (the row name of the matrix) and `label` follows it | `None` (no label column) |
| `peak_nan` | `test_intervention`, `test_second_intervention` | `True` gives NaN for the time point, the direction and the size of the largest value of a row without a finite value; `False` reports the first time point with zero direction and size | `True` |
| `warn_first_time_point` | `test_intervention`, `test_second_intervention` | `True` gives a `FirstTimePointWarning` (importable as `kudirect.FirstTimePointWarning`) when the first time point of the analysis (the earliest with `min_reps` samples in every cell) is not the first sampled time point | `True` |
| `n_needed` | the five test functions | replicates needed. `True` adds, for each unresolved call, the smallest number of replicates per group and time point at which the test returns the call under the fitted effects and variance model (columns `*_n_needed`, `*_n_needed_normal`, `*_n_needed_reason`; see the replicates needed below). `"up"` or `"down"` fixes the direction of a difference or lag. In the two lag tests the columns are filled with `resampling="samples"`; with `"features"` every row reads NaN with the reason (`docs/usage.md`) | `False` |
| `timing` | `test_intervention`, `test_second_intervention` | `"change_point"`: `test_intervention` runs the change point test (divergence time, onset time and their order) and `test_second_intervention` adds the change point estimate of the changed difference; `None`: no change point columns | `"change_point"` |
| `timing_margin` | `test_intervention` | margin of the divergence time and the onset time: `"sd:k"` (k residual SD), `"peak:f"` (f times the largest value of the series), `"sd:k&peak:f"` (the smaller of the two) or a positive number on the scale of the data | `"sd:2&peak:0.5"` |
| `timing_certificate` | `test_intervention` | certificate of the divergence time and the onset time. `"interval"`: the upper end of the interval (the series differs from zero at some time point up to t_k) and the lower end (the series lay within the margin at every time point up to t_j) are certified, and the certificate chooses the interval; the two ends of the called interval (t_j, t_k] are returned in `divergence_time_lo`, `divergence_time_hi`, `onset_time_lo`, `onset_time_hi`. `"point"`: certifies the sampling interval that ends at the change point estimate | `"interval"` |
| `timing_width` | `test_intervention` | largest number of sampling intervals that a reported interval may span with `timing_certificate="interval"`. 1: one sampling interval. 2: one or two, so the divergence time can also read "at or before t_2". `None`: any width, including "at or before t_k" for any time point | 1 |
| `timing_shares` | `test_intervention` | shares of the level given to the upper end and to the lower end of a certified interval: two positive numbers that sum to at most 1, or a dict with the keys `divergence` and `onset` | `None`: divergence time (0.25, 0.75), onset time (0.25, 0.75) |
| `onset_first_share` | `test_intervention` | with `timing_certificate="point"` only: the share of the level given to the fixed first interval (t_1, t_2] of the onset time certificate (0 uses the other branch alone) | 0.5 |
| `change_point_penalty` | `test_intervention`, `test_second_intervention`, `test_order_between_layers` | penalty of the change point fit (the same penalty in all three; `None` in the first two means the default penalty; `test_order_between_layers` reads it with `draw_rule="penalty"`) | `None` (`test_order_between_layers`: the default penalty, 3.84) |
| `order_refine` | `test_intervention`, `test_order_between_layers` | independent redraws of candidate order probabilities, at least 40,000 draws; descriptive intervals keep `n_boot` | `True` |
| `retain_samples` | `test_intervention` | retain the analysed samples and their labels in attrs for the sample draws of the lag tests; increases memory use | `True` |
| `reliable_sd` | `test_intervention` | threshold of the column `reliable` (True where `residual_sd` lies below it), on the scale of the data | 0.4 |
| `persistence_margin` | `test_intervention` | margin of the persistence test, in the forms of `timing_margin` with the largest value read before the tail (`None`: the persistence test does not run; the README says what the three persistence call columns then read) | `"sd:2&peak:0.5"` |
| `persistence_tail` | `test_intervention` | `"mean"` uses the precision-weighted mean of the last two usable time points. A transient or back-to-baseline call also requires neither individual tail TREAT test to pass. Persistence gives 90% of the confirmation level to the mean TREAT test and splits 10% equally among the individual tail TREAT tests. `"each"` tests each of the two points and `"last"` tests the last usable time point alone. The peak part of the margin uses the time points before the tail. | `"mean"` |
| `persistence_peak` | `test_intervention` | peak part of the persistence margin. `"bound"`: f times a simultaneous confidence bound on the largest value before the tail; `"se"`: that value shrunk or inflated by one standard error | `"bound"` |
| `tail_covariance` | `test_intervention` | variance of the tail mean of a group against its own first time point. `"shared"`: with the covariance of the shared mean of the first time point; `"independent"`: as independent values | `"shared"` |
| `margin_test` | `test_intervention` | test of the tail against a margin in SD units. `"noncentral"`: the noncentral t; `"shifted"`: the shifted central t | `"noncentral"` |
| `baseline_sd` | `test_intervention` | SD part of the margin of the two response persistence tests. `"own"`: the posterior SD of the group; `"pooled"`: the pooled SD | `"own"` |
| `n_perm`, `null` | `test_second_intervention` | number of null draws for the descriptive null floor in `attrs["floor"]` (0: no floor; not used by any call) and the null that they are drawn from, `"additive"` or `"label_swap"`; `n_perm > 0` together with `batch_col` raises a `ValueError` | 0, `"additive"` |
| `profile` | `test_second_intervention` | `True` adds the peak-time test, the size test and the profile test (`peak_time_call`, `size_changed_call` and their columns); `False` returns the first two call columns only | `True` |
| `time_estimate` | `test_lag_between_layers`, `test_lag_change`, `extra.matched_layer_lag` | the estimated time of each feature that the lag is computed from: `"half_peak_time"` (the half-peak time of the difference, the first time point at which the moderated t of the difference reaches half of its largest value, column `half_peak_time` of `test_intervention`), `"divergence_change_point"` (the change point estimate) or `"first_difference_time"` (first confirmed time point; needs `resampling="features"`). A result without `half_peak_time` takes it from `attrs["difference_stats"]`; a table without both falls back to `"divergence_change_point"` with the guard, with a warning | `"half_peak_time"` (`extra.matched_layer_lag`: `"divergence_change_point"`) |
| `resampling` | `test_lag_between_layers`, `test_lag_change` | `"samples"` jointly resamples samples across features and layers, or whole subjects within a group; the screens, standard errors and detectability stay fixed. The two analyses of `test_lag_change` are drawn independently. Requires complete results with the sample attrs; `"features"` accepts plain tables | `"samples"` |
| `margin`, `alpha`, `min_features`, `times`, `matched`, `k` | `test_lag_between_layers`, `test_lag_change` | margin of the lag test (`None`: one sampling interval); level of the lag call, applied to the BH q across layers (`None`: `fdr`); smallest number of features per layer; the sampled time points (`None`: `attrs["time_points"]` of the result); the guard of matched detectability (the lag, or in `test_lag_change` the change of the lag, at matched detectability must also lie beyond the margin; `"auto"`: only where the detectability of the layers differs by more than the factor `match_ratio`; `True`: always; `False`: the Hodges-Lehmann lags alone); number of matched reference features | `None`, `None`, 10, `None`, `"auto"`, 5 |
| `match_ratio` | `test_lag_between_layers`, `test_lag_change` | the factor of `matched="auto"`: between the medians of `max_abs_difference` / `residual_sd` of the screened features of the layer and of the reference layer (returned as `lag_detectability_ratio`), or in `test_lag_change` between the two analyses for that ratio (returned as `lag_detectability_ratio_change`). `lag_matched` says whether the guard entered the P value | 1.5 |
| `p_rule` | `test_lag_between_layers`, `test_lag_change` | P value of the test against the margin. `"directional"`: the one-sided bootstrap P plus the share of draws more than two margins from the estimate on the far side. `"double"`: twice the one-sided P | `"directional"` |
| `draw_rule`, `draw_threshold` | `test_order_between_layers` | how a change point is drawn in each bootstrap draw (`"threshold"`: threshold on the standardised step; `"penalty"`: the change point fit with penalty `change_point_penalty`) | `"threshold"`, 2.576 |
| `subject_draw_variance` | `test_order_between_layers` | with `subject_col` only. `"matched"` scales the covariance of the draws to the fitted standard errors and keeps its correlations; `"pooled"` uses the unscaled covariance of the group fits | `"matched"` |

The docstring of each function gives the rules behind its arguments.
`alpha` (level of the lag call, defaults to `fdr`) and `fdr` (Benjamini-Hochberg level for screening features) are two
arguments with different meanings, not two names of one argument.

## Command line

`kudirect first` runs `test_intervention`, `kudirect second` runs `test_second_intervention`, `kudirect lag` runs
`test_intervention` and then `test_lag_between_layers`, `kudirect lag-change` runs `test_intervention` on the samples of
the second control and on those of the second intervention and then `test_lag_change`, and `kudirect order` runs
`test_order_between_layers`. Options use hyphens in place of underscores. An argument without an option keeps its
default.

| Option | Commands | Argument |
|---|---|---|
| `--matrix` | `first`, `second`, `lag`, `lag-change` | `matrix` (TSV, features x samples); for `lag` and `lag-change` the joint matrix with rows named `layer:feature` |
| `--matrix-a`, `--matrix-b`, `--pairs` | `order` | `matrix_a`, `matrix_b` (TSV, the same sample names) and `pairs` (TSV with the columns `a` and `b`) |
| `--meta`, `--sample-col` | all five | the sample table (TSV) and its column that holds the sample names (default `sample_id`) |
| `--group-col` | all five | `group_col` |
| `--control`, `--intervention` | all five | `control`, `intervention` |
| `--second-col`, `--second-control`, `--second-intervention` | `second`, `lag-change` (required), `order` (all three or none) | `second_col`, `second_control`, `second_intervention`; `lag-change` refuses two equal levels with a `ValueError` |
| `--time-col`, `--fdr` | all five | `time_col` (default `day`), `fdr` (default 0.05; in `lag` and `lag-change` the `fdr` of `test_intervention`) |
| `--label-col` | `first`, `second` | `label_col` |
| `--batch-col`, `--subject-col` | all five | `batch_col`, `subject_col` (in `lag` and `lag-change` those of `test_intervention`) |
| `--pool-variance` | `first`, `second` | `pool_variance` (`all`, `weighted` or `per_time_point`; unset selects `"all"`) |
| `--min-reps`, `--screen`, `--baseline-variance`, `--time-variance` | `first` | `min_reps`, `screen`, `baseline_variance`, `time_variance` |
| `--persistence-margin`, `--persistence-tail`, `--persistence-peak`, `--margin-test`, `--tail-covariance`, `--baseline-sd` | `first` | the persistence options `persistence_margin` (`none` turns the persistence test off), `persistence_tail`, `persistence_peak`, `margin_test`, `tail_covariance`, `baseline_sd`, with the defaults of `test_intervention` |
| `--order-refine` / `--no-order-refine`, `--retain-samples` / `--no-retain-samples` | `first` | `order_refine`, `retain_samples` (both default on) |
| `--n-perm`, `--null` | `second` | `n_perm` (default 0), `null` |
| `--seed` | `second`, `lag`, `lag-change`, `order` | `seed` (default: that of the function) |
| `--reference-layer`, `--n-boot` | `lag`, `lag-change` | `reference_layer`, `n_boot` of the lag test (default 300 and 2000) |
| `--n-needed` | all five | `n_needed=True`: appends the replicates needed |
| `-o`, `--out` | all five | the table of the result (TSV) |

The first column of the TSV that `kudirect first` and `kudirect second` write is `feature`, the row name of the matrix; with `--label-col` the column `label` follows it. The TSV of `lag`, `lag-change` and `order` has no row numbers. `kudirect --version` prints the version. An input file that does not exist, or an input that the function refuses with a `ValueError`, ends the command with one line on the
standard error and exit code 2. The commands report the variance model; the TSV output does not retain attrs, so a
lag test with sample resampling needs the complete result in memory or saved with its attrs (for example with
`to_pickle`).

## Implementation details

| Rule | Implementation | Effect |
|---|---|---|
| The residual correlation of the two layers of a feature pair is clipped to the range -0.95 to 0.95 before the correlated draws of `test_order_between_layers` | `layerorder.py` | the draws of the two layers always keep an independent part |
| The size test of `test_second_intervention` gives P = 1 to a feature whose noise-corrected sum of squared differences (the sum over time points of the squared difference minus its squared standard error) is zero or negative at either level of the second intervention | `profile.py` | such a feature is never called `size changed` |
| The vertex of the parabola that places the peak of the difference is clipped to half a sampling interval on either side of the sampled maximum | `peaktime.py` (`vertex`) | the peak time stays within the two sampling intervals next to the sampled maximum |
| Features with a residual variance of zero or numerically zero (not above 1e-12 times the median of the positive variances), or without residual degrees of freedom, are left out of the fit of the limma prior | `ebayes.py` (`fit_prior`) | constant features, also those constant up to rounding, do not pull the prior variance toward zero; a feature with a residual variance of zero still gets a positive posterior variance from the prior |
| In `test_lag_between_layers` and `test_lag_change` a time at the first time point is spread over an interval as wide as the first sampling interval | `layers.py` (`_widths`) | a change point at the first time point is not taken as exact |

## Call columns

| Function | Call column | Calls |
|---|---|---|
| `test_intervention` | `divergence_call` | divergence, not significant |
| | `difference_time_call` | difference at t, not significant at every t, not tested |
| | `pre_existing_call` | pre-existing, not significant |
| | `divergence_time_call` | began in (t_{k-1}, t_k], at or before t_1, not significant, not tested (with `timing_width=2` or `None`: began in (t_j, t_k] and at or before t_k) |
| | `onset_time_call` | began in (t_{k-1}, t_k], not significant, not tested (with `timing_width=2` or `None`: began in (t_j, t_k]) |
| | `onset_divergence_order_call` | onset first, divergence first, same sampling interval, not significant, not tested |
| | `difference_persistence_call` | difference transient, difference persistent, undetermined, divergence not significant |
| | `response_persistence_call`, `control_response_persistence_call` | response back to baseline, response sustained, undetermined, onset not significant |
| `test_second_intervention` | `difference_changed_call` | difference changed, not significant |
| | `changed_difference_time_call` | changed difference at t, not significant at every t, not tested |
| | `peak_time_call` | peak later, peak earlier, not significant, not tested |
| | `size_changed_call` | size changed, not significant, not tested |
| `test_lag_between_layers` | `lag_call` | lag, lead, not significant, not tested |
| `test_lag_change` | `lag_changed_call` | lag changed, lag unchanged*, not significant, not tested |
| `test_order_between_layers` | `layer_order_call` | B later, B earlier, same sampling interval, not significant, not tested |

Replicates needed (`n_needed=True`). `divergence_screen_n_needed` is for the screen alone and `divergence_n_needed` also requires a confirmed difference. `difference_time_n_needed@t` is for the difference at one time point and `divergence_time_n_needed@t` for an interval of one sampling interval that ends at t; `divergence_time_n_needed` is the smallest of the `@t` values. `difference_persistence_n_needed` is for either tail decision. `lag_n_needed` belongs to `test_lag_between_layers`. Every such column has a matching `_n_needed_normal` (normal approximation) and `_n_needed_reason` (why a call is not reachable) column. These columns are numeric diagnostics and are not returned by `kudirect.calls()`. The README lists the columns of every value.

## Other columns and attrs

The columns and attrs keys that the tables of the README and the sections above do not describe. An `@t` column exists
once per time point, with the time point in place of t.

| Function | Column or attrs key | Meaning |
|---|---|---|
| `test_intervention`, `test_second_intervention` | `label` | the labels of `label_col`, as the first column (only with `label_col`) |
| `test_intervention` | `max_abs_difference_time`, `difference_direction` | time point and sign of the largest absolute difference, `max_abs_difference` |
| | `max_abs_response`, `max_abs_response_time`, `response_direction` | the largest absolute response of the intervention group against its first time point, its time point and its sign |
| | `control_max_abs_response_time`, `control_response_direction` | time point and sign of the largest absolute response of the control group against its first time point |
| | `residual_sd`, `reliable` | residual SD of the feature; True where `residual_sd` lies below `reliable_sd` |
| | `divergence_time_lo`, `divergence_time_hi`, `onset_time_lo`, `onset_time_hi` | the two ends t_j and t_k of the called interval (t_j, t_k] of the divergence time and of the onset time (`-inf` as the lower end of "at or before") |
| | `divergence_change_point`, `onset_change_point` with `_lo`, `_hi` | the change point estimate and its interval at the level `ci` |
| | attrs `fdr`, `confirm`, `persistence_margin`, `persistence_tail`, `tail_covariance`, `margin_test`, `baseline_sd`, `persistence_peak`, `timing`, `timing_margin`, `timing_certificate`, `timing_width`, `timing_shares`, `reliable_sd`, `baseline_variance`, `batch_col`, `subject_col` | the arguments of the analysis (`batch_col` and `subject_col` only when given) |
| | attrs `pool_variance`, `time_variance`, `change_point_penalty` | the variance model, the variance of the tests at one time point (`None` where it does not apply) and the penalty that were used |
| | attrs `contrast` | "intervention vs control", with the two values of `group_col` |
| | attrs `screen`, `screen_requested` | the screen that ran (`"joint simes"` with `confirm="joint"`; `"simes"` with `pool_variance="per_time_point"` when `"f"` or `"simes_f"` was requested) and the argument `screen` |
| | attrs `confirm_level` | the levels at which time points were confirmed: keys `difference`, `response` and `control_response`, or `joint` with `confirm="joint"` |
| | attrs `time_points`, `first_time_point`, `first_sampled_time_point`, `dropped_time_points`, `n_samples` | the time points of the analysis, the first of them, the first sampled time point, the sampled time points that were not used, and the number of samples |
| | attrs `confirmed_time_points`, `screened` | features x time points, True where the difference is confirmed; True for the features that pass the screen |
| | attrs `difference_stats` | the difference at each time point with the pooled variance: `estimate`, `se`, `t`, `df`, `p` (features x time points), `time_points`, `pool_variance` |
| | attrs `anchored_variance` | the fit of `time_variance="anchored"` (`None` otherwise) |
| | attrs `time_test` | the constants of the tests of the divergence time and the onset time: `shares` and `parts` (the shares of the level and the parts of the certificate that they belong to), `flat`, `difference`, `onset_first_share`, `onset_peak_bound_shares`; `None` with `timing=None` |
| | attrs `persistence_bound_share` | share of the level given to the simultaneous bound on the largest value in the persistence tests (`None` with `persistence_peak="se"`) |
| | attrs `time_point_weights` | the weights of the time points, with `pool_variance="weighted"` |
| | attrs `batch_levels`, `subject_fit` | the batches (with `batch_col`); the summary of the subject fit (with `subject_col`; `None` when no subject is sampled more than once) |
| | attrs `lag_sample_data` | the samples that the lag tests resample, with `retain_samples=True` |
| `test_second_intervention` | `max_abs_changed_difference_time`, `changed_difference_direction` | time point and sign of the largest absolute changed difference, `max_abs_changed_difference` |
| | `changed_difference_change_point` with `_lo`, `_hi` | the change point estimate of the changed difference and its interval at the level `ci`, for features with the call difference changed |
| | `profile_stat`, `scale_ratio`, `profile_p`, `profile_q`, `profile_changed` | the profile test (not a value of the paper; H0: the difference at the second intervention is a scaled copy of the difference at the second control): its statistic, the scale c on the standardised scale, P, BH q and q < `fdr` |
| | attrs `contrast`, `time_points`, `first_time_point`, `first_sampled_time_point`, `dropped_time_points`, `n_samples`, `pool_variance`, `confirm`, `batch_col`, `subject_col`, `subject_fit`, `confirmed_time_points`, `screened` | as for `test_intervention`; `contrast` reads "(intervention-control) in second intervention vs in second control" with the values, and `confirmed_time_points` and `screened` refer to the changed difference |
| | attrs `time_point_weights`, `time_point_weights_fit` | with `pool_variance="weighted"`: the weights of the time points and how they were obtained (`method`, `prior_n`, `n_features`, `iterations`, `status`) |
| | attrs `profile_inflation`, `peak_time_draws` | with `profile=True`: the factor by which the P of the profile test is multiplied; the numbers of draws of the peak-time test (`B` first draws, `B_fine` redraws, `B_screened` redraws of a screened feature) |
| | attrs `floor`, `floor_null`, `floor_n_perm` | with `n_perm` above 0: the descriptive null floor (key `floor`, with `additive_p95` or the two `_swap_p95` values), its null and its number of draws |
| `test_lag_between_layers` | `layer`, `n_features`, `n_reference_features` | the layer of the row and the numbers of screened features with an estimated time in the layer and in the reference layer |
| | `lag_equivalence_p` | the two one-sided tests that the lag lies within the margin; no q value, not read by `lag_call` |
| `test_lag_change` | `layer`, `lag_a`, `lag_b` | the layer of the row and the lags of the two analyses (a from `res_a`, b from `res_b`); `lag_difference` is `lag_b` minus `lag_a`, the change of the lag |
| | `lag_changed_p` | the test that the change of the lag lies beyond the margin, with the guard of matched detectability; its BH q `lag_changed_q` decides the call |
| | `lag_changed_unguarded_p` | the one-sided P that the change of the lag lies beyond the margin, without the guard of matched detectability |
| | `lag_difference_p` | the two-sided P of the change of the lag against zero, without a margin and without the guard |
| | `lag_unchanged_lower_p`, `lag_unchanged_upper_p` | the two one-sided P values that the change of the lag lies within the margin; `lag_unchanged_p` is the larger of the two |
| | `n_features_min`, `lag_margin` | the size of the smallest of the four compared feature sets (layer and reference layer in each analysis); the margin of the test |
| `test_lag_between_layers`, `test_lag_change` | attrs `reference_layer`, `time_estimate`, `margin`, `alpha`, `min_features`, `matched`, `k`, `p_rule`, `match_ratio`, `seed`, `ci` (`test_lag_between_layers` only) | the arguments of the analysis |
| | attrs `time_fallback` | True when the lag was read from `divergence_change_point` because a result had no half-peak time |
| | attrs `pool_variance`, `resampling` | the variance model of the result (in `test_lag_change` of the two results); `"samples"` when samples were resampled (absent with `resampling="features"`) |
| `test_order_between_layers` | `a`, `b` | the feature of layer A and the feature of layer B of the pair |
| | `change_point_a`, `change_point_b` with `_lo`, `_hi` | the time at which the difference of each feature begins, dated by the rule of the draws (`draw_rule="threshold"`: the first time point at which the fitted difference exceeds the threshold, NaN if it never does), with their intervals; not the `divergence_change_point` of `test_intervention` |
| | `residual_correlation` | residual correlation of the two features of the pair, used for the paired draws |
| | attrs `fdr`, `n_boot`, `seed`, `second_col`, `second_control`, `second_intervention`, `draw_rule`, `draw_threshold`, `change_point_penalty`, `pool_variance` | the arguments of the analysis, `pool_variance` as used |
| `join_layers` | attrs `layer` of the returned matrix | maps each row to its layer |
