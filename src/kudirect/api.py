# -*- coding: utf-8 -*-
"""Public functions for time-course intervention and layer tests."""
from . import core as _core
from . import second_order as _so
from . import layers as _layers
from . import layerorder as _lo
from .core import FDR, _shared_attrs


def _need(value, name, func):
    if value is None:
        raise TypeError(f"{func}() missing the required argument {name!r}")
    return value


def test_intervention(matrix, meta, group_col, control=None, intervention=None, time_col="day", label_col=None, min_reps=2, fdr=0.05, screen='f', baseline_variance='own', peak_nan=True, warn_first_time_point=True, confirm='stagewise', persistence_margin='sd:2&peak:0.5', timing='change_point', n_boot=200, ci=0.9, change_point_penalty=None, seed=0, persistence_tail='mean', timing_margin='sd:2&peak:0.5', tail_covariance='shared', margin_test='noncentral', baseline_sd='own', persistence_peak='bound', reliable_sd=0.4, onset_first_share=0.5, batch_col=None, subject_col=None,
        *, timing_certificate="interval", timing_width=1, timing_shares=None, pool_variance=None, order_refine=True, retain_samples=True, n_needed=False, time_variance=None):
    """Divergence test, change point test and persistence test of the intervention group against the control group
    along `time_col`. Returns one row per feature with the call columns of the paper
    (`kudirect.calls(res)`): divergence_call, difference_time_call, pre_existing_call, divergence_time_call, onset_time_call,
    onset_divergence_order_call, difference_persistence_call, response_persistence_call, control_response_persistence_call.

    matrix : DataFrame, features x samples (log scale)
    meta   : DataFrame indexed by sample id with `group_col` and `time_col`
    group_col : name of the column of `meta` with the group of each sample
    time_col : name of the column of `meta` with the time of each sample, as numbers (default "day")
    retain_samples : True retains sample data in result attrs for the lag tests;
        False omits them to reduce memory use and retain only feature resampling.
    control, intervention : values of `group_col` of the control group and the intervention group
    fdr    : level of the Benjamini-Hochberg control across features (the screen of the divergence test and the calls)
    screen : screen of the divergence test. "f" (default): the moderated F over the time points; "simes": the Simes
        combination of the P values of the time points; "simes_f": the Cauchy combination of both; "union": a feature
        passes when any time point passes its own Benjamini-Hochberg test (no overall FDR guarantee)
    confirm : level of the step-down rule that confirms time points within a screened feature. "stagewise" (default):
        R x fdr / G with R screened features of G; "joint": the three families (the difference, the response of
        each group) are screened and confirmed together; "full": fdr itself (no overall FDR guarantee)
    baseline_variance : "own" (default) | "pooled". Residual variance of the tests of a group against its own first
        time point: from that group's own cells, or pooled over both groups
    peak_nan : True (default) gives NaN for the time, the direction and the size of the largest value of a row
        without a finite value; False reports the first time point with zero direction and size
    warn_first_time_point : True (default) gives a FirstTimePointWarning when the first time point of the analysis
        (the earliest with `min_reps` samples in both groups) is not the first sampled time point
    timing : "change_point" (default) runs the change point test (divergence time, onset time and their order);
        None skips it
    timing_margin : margin of the divergence time and the onset time: "sd:k" (k residual SD), "peak:f" (f times the
        largest value of the series), "sd:k&peak:f" (the smaller of the two; default "sd:2&peak:0.5") or a positive
        number on the data scale
    n_boot : number of parametric draws for the change point intervals and the order of onset and divergence
    change_point_penalty : penalty of the change point fit (None: 3.84, the 95% point of chi-square with 1 df)
    seed   : seed of the draws; each feature draws from its own stream, seeded by `seed` and its row name
    order_refine : bool, default True. Redraw candidate order probabilities with independent
        draws; False uses only n_boot draws. Descriptive intervals always use n_boot.
    ci     : level of the change point intervals
    min_reps : the fewest samples in each group at a usable time point (default 2)
    persistence_margin : margin of the persistence test, the grammar of timing_margin with the peak read before the
        tail (default "sd:2&peak:0.5"), or None: the persistence test does not run
    tail_covariance : "shared" (default) | "independent". Variance of the tail mean of a group against its own first
        time point: with the covariance of the shared mean of the first time point, or as independent values
    margin_test : "noncentral" (default) | "shifted". Test of the tail against a margin in SD units: the noncentral
        t, or the shifted central t
    baseline_sd : "own" (default) | "pooled". SD part of the margin of the two response persistence tests: the
        group's own posterior SD, or the pooled SD
    persistence_peak : "bound" (default) | "se". Peak part of the persistence margin: f times a simultaneous
        confidence bound on the largest value before the tail, or that value shrunk or inflated by one standard error
    reliable_sd : threshold of the column `reliable` (True where `residual_sd` lies below it), on the scale of the
        data (default 0.4)
    onset_first_share : with timing_certificate="point" only: the share of the level given to the fixed first
        interval (t_1, t_2] of the onset time certificate (default 0.5; 0 uses the other branch alone)
    label_col : None | name of a column of `matrix` (not of `meta`) that holds a label of each feature, for example the
                gene symbol; it is returned as the first column `label` of the result and is not used in any call
    batch_col : None | name of a column of `meta` with the batch of each sample
    subject_col : None | name of a column of `meta` with the subject (participant, animal, plant) of each sample, for
        designs in which the same subject is sampled at several time points (see kudirect.subject).
        The between-subject and within-subject variances are moderated separately, the degrees of freedom of a
        contrast follow the share of its variance that lies between subjects, and the difference at one time point is tested
        against the variance between the subjects at that time point alone. One model, no further argument. A
        SubjectWarning is given if a group has fewer than six subjects (the calls are returned). With subject_col=None
        the samples of a cell are treated as independent.
    timing_certificate : certificate of the divergence time and the onset time. "interval" (default): the upper
        end of the interval (the series differs from zero at some time point up to t_k) and the lower end (the series
        lay within the margin at every time point up to t_j) are certified and the certificate chooses the interval;
        the ends are returned in divergence_time_lo, divergence_time_hi, onset_time_lo and onset_time_hi. "point": certifies
        the sampling interval that ends at the change point estimate.
    timing_width : largest number of sampling intervals that a reported interval may span, 1 (default), a larger whole
        number, or None (any width, including "at or before t_k" for any time point)
    timing_shares : shares of the level of the upper end and of the lower end of a certified interval, two positive
        numbers that sum to at most 1 or a dict with the keys "divergence" and "onset" (None: divergence time
        (0.25, 0.75), onset time (0.25, 0.75))
    persistence_tail : "mean" (default) tests the precision-weighted mean of the last two usable time points.
        With two points, the mean TREAT test gets 90% of the confirmation level and the point tests
        share 10% equally. "difference transient" requires mean equivalence and neither point TREAT P below the
        confirmation level. "each" tests both points and "last" tests the last usable time point.
        See kudirect.core._test_intervention for the decision rules.
    pool_variance : None selects "all".
        "all" (pool over time), "weighted" (a common variance multiplier of each time point
        across features), or "per_time_point" (separate moderation by time point).
        The latter two require independent cells without batch_col or subject_col.
        See kudirect.core._test_intervention for covariance, degrees of freedom and margin rules.
    time_variance : None (default: "anchored" with pool_variance="all") | "anchored" | "pooled". The variance of
        the tests of the difference at one time point (time points with a difference, pre-existing difference). "anchored": the
        variance of that time point moderated towards the feature's variance at the other time points; "pooled": the
        variance pooled over the time points. The divergence screen keeps the pooled variance. The fit is in
        res.attrs["anchored_variance"]. See kudirect.core._test_intervention.

    n_needed : False (default), True, "up" or "down". Adds the replicates needed for unresolved
        calls. The smallest integer n >= n_obs is reported at which the test
        would return the call with the observed effects, the residual variances,
        the moderated degrees of freedom and the shape of any resampling
        distribution held fixed and only the standard errors shrinking by
        sqrt(n_obs / n). Unequal cells use harmonic n_obs and the integer search
        starts at the largest observed cell count. The level is the largest raw
        P among the observed BH discoveries or alpha/G with zero discoveries.
        Stagewise levels use alpha * max(R, 1) / G and the within-feature
        rules of the test. Zero or opposite effects and, for equivalence, differences at or beyond the
        margin (the smallest effect size of interest, SESOI) are unreachable (NaN with a reason).
        The divergence time and the onset time use the interval
        certificate of the analysis (any timing_width; with
        timing_certificate="point" the point certificate). For a difference by a
        deadline, take the minimum across the eligible time-point columns in the
        requested direction. The degrees of freedom grow with n (prior df
        fixed, residual df of n replicates per cell; fixed with subject_col and
        pool_variance="per_time_point"); every value has its replicates needed (pre-existing
        difference, onset time, order of onset and divergence, response back to
        baseline or sustained of both groups), also with subject_col; the rule
        of each value is in the docstrings of kudirect._replicates.

    The rules behind these arguments are given in `kudirect.core._test_intervention`.
    """
    control = _need(control, "control", "test_intervention")
    intervention = _need(intervention, "intervention", "test_intervention")
    return _shared_attrs(_core._test_intervention(matrix, meta, group_col, control, intervention, time_col, label_col=label_col, min_reps=min_reps, fdr=fdr, screen=screen, baseline_variance=baseline_variance, peak_nan=peak_nan, warn_first_time_point=warn_first_time_point, confirm=confirm, persistence_margin=persistence_margin, timing=timing, n_boot=n_boot, ci=ci, change_point_penalty=change_point_penalty, seed=seed, persistence_tail=persistence_tail, timing_margin=timing_margin, tail_covariance=tail_covariance, margin_test=margin_test, baseline_sd=baseline_sd, persistence_peak=persistence_peak, reliable_sd=reliable_sd, onset_first_share=onset_first_share, batch_col=batch_col, subject_col=subject_col, timing_certificate=timing_certificate, timing_width=timing_width, timing_shares=timing_shares, pool_variance=pool_variance, order_refine=order_refine, retain_samples=retain_samples, n_needed=n_needed, time_variance=time_variance))


def test_second_intervention(matrix, meta, group_col=None, second_col=None, control=None, intervention=None,
        second_control=None, second_intervention=None, time_col="day", label_col=None, fdr=0.05, n_perm=0, seed=0, pool_variance=None, null='additive', peak_nan=True, warn_first_time_point=True, time_point_weights=None, weights_prior_n=10.0, confirm='stagewise', profile=True, timing='change_point', n_boot=200, ci=0.9, change_point_penalty=None, batch_col=None, subject_col=None,
        *, min_reps=2, n_needed=False):
    """Effect modification test: does the second intervention change the difference between the intervention group and the
    control group, at which time points, the timing of its peak and its size? Returns one row per feature with the
    call columns difference_changed_call, changed_difference_time_call, peak_time_call, size_changed_call
    (`kudirect.calls(res)`).

    matrix : DataFrame, features x samples (log scale)
    meta   : DataFrame indexed by sample id with `group_col`, `second_col` and `time_col`
    group_col : column of `meta` with the group of each sample
    second_col : column of `meta` with the two levels, second control and second intervention
    control, intervention : the two groups, values of `group_col`
    second_control, second_intervention : the two levels, values of `second_col`; the changed difference is the
                difference at the second intervention minus the difference at the second control
    time_col : name of the column of `meta` with the time of each sample, as numbers (default "day")
    label_col : None | name of a column of `matrix` (not of `meta`) that holds a label of each feature, for example the
                gene symbol; it is returned as the first column `label` of the result and is not used in any call
    fdr    : level of the Benjamini-Hochberg control across features
    min_reps : the fewest samples in each of the four cells (level x group) at a usable time point (default 2)
    confirm : "stagewise" (default) | "full": level of the step-down rule that confirms time points within a screened
                feature, R x fdr / G or fdr itself
    pool_variance : None ("all") | "all" | "weighted" | "per_time_point", the residual variance model of
                test_intervention; with batch_col or subject_col "all" only
    time_point_weights, weights_prior_n : pool_variance="weighted" only. The weights of the time points (None:
                estimated; a mapping time point -> weight or a sequence: used as given) and the pull of the estimated
                weights towards 1 (default 10)
    profile : True (default) adds the peak-time test, the size test and the profile test (peak_time_call,
                size_changed_call and their columns); False returns the first two call columns only
    timing : "change_point" (default) adds the change point estimate of the changed difference
                (changed_difference_change_point with its interval); None skips it
    n_boot, ci, change_point_penalty : number of draws, level and penalty of that change point estimate and its
                interval (penalty None: 3.84)
    seed   : seed of the draws
    n_perm, null : number of null draws for the descriptive null floor in attrs["floor"] (default 0: no floor; no
                call uses the floor) and the null they are drawn from, "additive" (default) or "label_swap" (see
                kudirect.extra.null_floor)
    peak_nan : True (default) gives NaN for the time and the direction of the largest changed difference of a row
                without a finite value; False reports the first time point with zero direction
    warn_first_time_point : True (default) gives a FirstTimePointWarning when the first time point of the analysis
                is not the first sampled time point
    batch_col : None | name of a column of `meta` with the batch of each sample
    subject_col : None | name of a column of `meta` with the subject of each sample, for designs in which the same
                subject is sampled at several time points
    n_needed : False (default), True, "up" or "down": the replicates needed for the unresolved calls
                (kudirect._replicates.add_second_intervention)

    The rules behind these arguments are given in `kudirect.second_order._test_second_intervention`.
    """
    group_col = _need(group_col, "group_col", "test_second_intervention")
    second_col = _need(second_col, "second_col", "test_second_intervention")
    control = _need(control, "control", "test_second_intervention")
    intervention = _need(intervention, "intervention", "test_second_intervention")
    second_control = _need(second_control, "second_control", "test_second_intervention")
    second_intervention = _need(second_intervention, "second_intervention", "test_second_intervention")
    return _shared_attrs(_so._test_second_intervention(matrix, meta, group_col, second_col, control, intervention, second_control, second_intervention,
                       time_col, label_col=label_col, fdr=fdr, n_perm=n_perm, seed=seed, pool_variance=pool_variance, null=null, peak_nan=peak_nan, warn_first_time_point=warn_first_time_point, time_point_weights=time_point_weights, weights_prior_n=weights_prior_n, confirm=confirm, profile=profile, timing=timing, n_boot=n_boot, ci=ci, change_point_penalty=change_point_penalty, batch_col=batch_col, subject_col=subject_col, min_reps=min_reps, n_needed=n_needed))


def test_lag_between_layers(res, reference_layer=None, layer=None, time_estimate='half_peak_time', n_boot=300, ci=0.95, seed=0, fdr=None, times=None, margin=None, alpha=None, min_features=10, matched="auto", k=5, *, p_rule="directional", match_ratio=1.5, resampling="samples", n_needed=False):
    """Lag of each layer behind the reference layer, from the estimated times of the screened features of the
    result of test_intervention() on a join_layers() matrix. Returns one row per layer with the call column lag_call.

    res    : the result of test_intervention() on a join_layers() matrix
    reference_layer : the layer that the others are dated against
    layer  : Series that maps the rows of `res` to layers (None: the "layer:" prefix of the row names)
    time_estimate : "half_peak_time" (half-peak time of the difference, default), "divergence_change_point" (change point)
        or "first_difference_time" (first confirmed time point; this estimate needs resampling="features").
    matched, match_ratio, k : the guard of matched detectability. "auto" (default) applies the guard when the ratio
        of median detectability exceeds match_ratio. True always applies the guard. False uses unmatched features.
        k is the number of reference features matched to each feature of the layer.
    fdr    : Benjamini-Hochberg level for screening the features of `res` (None: the level of `res`)
    alpha  : level of the lag call, applied to the BH q across layers (None: fdr). It is not a second name of fdr.
    margin : margin of the lag test, in the units of the time column (None: one sampling interval)
    min_features : the fewest screened features with a time in the layer and in the reference for a tested lag
    times  : the sampled time points (None: attrs["time_points"] of `res`)
    n_boot, seed, ci : number of resamples, their seed and the level of the interval of the lag
    p_rule : P value of the test against the margin. "directional" (default): the one-sided bootstrap P plus the
        share of draws more than two margins from the estimate on the far side; "double": twice the one-sided P

    resampling : "samples" (default) draws samples jointly across features and
                 layers; subject_col in the fitted result selects whole subjects.
                 The screen, standard errors and detectability remain fixed.
                 "features" draws feature times only and accepts saved tables.

    n_needed : False (default), True, "up" or "down". Adds the replicates needed for unresolved
        calls. The smallest integer n is reported at which the test would return the
        call with the observed lag held fixed and the resampling draws moved about
        it by sqrt(n_obs / n). The integer search starts at the largest observed
        cell count. The level is the largest raw P among the observed BH discoveries
        or alpha/G with zero discoveries. A zero lag, an opposite direction or an
        observed lag within the margin is unreachable (NaN with a reason). n_obs is
        the harmonic mean of the two group sizes.
        "up" requests lag and "down" requests lead. A "not tested" layer gets NaN
        with its reason (the feature screen is held fixed); with feature
        resampling every row gets NaN with the reason (the spread of feature
        resamples does not shrink with replicates).

    With subject_col, sample resampling draws whole subjects within each group.
    With batch_col, samples are resampled within group x time x batch strata.

    The rules behind these arguments are given in `kudirect.layers._test_lag_between_layers`."""
    reference_layer = _need(reference_layer, "reference_layer", "test_lag_between_layers")
    return _shared_attrs(_layers._test_lag_between_layers(res, reference_layer, layer, time_estimate=time_estimate, n_boot=n_boot, ci=ci, seed=seed, fdr=fdr, times=times, margin=margin, alpha=alpha, min_features=min_features, matched=matched, k=k, p_rule=p_rule, match_ratio=match_ratio, resampling=resampling, n_needed=n_needed))


def test_lag_change(res_a, res_b, reference_layer=None, layer_a=None, layer_b=None, time_estimate='half_peak_time', margin=None, n_boot=2000, alpha=None, seed=20261012, fdr=None, times=None, min_features=10, matched="auto", k=5, *,
        p_rule="directional", match_ratio=1.5, resampling="samples", n_needed=False):
    """Does the second intervention change the lag of a layer behind the reference layer? a and b are the two
    analyses: res_a and res_b are the results of test_intervention() on two join_layers() matrices, res_a for the
    second control and res_b for the second intervention (for example two genotypes). Returns one row per layer
    with the call column lag_changed_call; lag_a and lag_b are the lags of the two analyses and lag_difference
    (lag_b - lag_a) is the change of the lag.

    res_a, res_b : the two results (above)
    reference_layer : the layer that the others are dated against
    layer_a, layer_b : Series that map the rows of res_a and of res_b to layers (None: the "layer:" prefix of the row
                 names)
    time_estimate   : "half_peak_time" (default), "divergence_change_point" or "first_difference_time" (the last
                 needs resampling="features")
    fdr    : Benjamini-Hochberg level for screening the features of the two results (None: the level of the results)
    alpha  : level of the call of the change of the lag (None: fdr). It is not a second name of fdr.
    margin : margin of the test of the change of the lag, in the units of the time column (None: one sampling
                 interval)
    min_features : the fewest screened features with a time in each of the four compared feature sets
    times  : the sampled time points of both analyses, or a pair (those of a, those of b) (None:
                 attrs["time_points"] of each result)
    n_boot, seed : number of resamples and their seed
    p_rule : P value of the test against the margin, "directional" (default) or "double", as in
                 test_lag_between_layers
    matched, k, match_ratio : the guard of matched detectability, as in test_lag_between_layers (k = 5 reference
                 features): the change of the lag at matched detectability must also lie beyond the margin. "auto"
                 (default): only where the detectability ratio of the layer to the reference changes between
                 the two analyses by more than the factor match_ratio; True: always; False: the Hodges-Lehmann
                 lags alone

    resampling : "samples" (default) draws samples jointly across features and
                 layers; subject_col in the fitted result selects whole subjects.
                 The screen, standard errors and detectability remain fixed.
                 "features" draws feature times only and accepts saved tables.

    n_needed : False (default), True, "up" or "down". Appends lag_changed_n_needed and lag_unchanged_n_needed (with
                 _normal and _reason) for layers whose call is "not significant" (kudirect._replicates.add_lag_change).
                 lag unchanged* is an exploratory call and has no q value.

    Three P values of a changed lag are returned: lag_changed_p (the test beyond the margin with the guard of matched
    detectability; its BH q lag_changed_q decides the call), lag_changed_unguarded_p (the one-sided P beyond the margin
    without the guard) and lag_difference_p (the two-sided P value of the change of the lag against zero, without a
    margin and without the guard).

    The rules behind these arguments are given in `kudirect.layers._test_lag_change`."""
    reference_layer = _need(reference_layer, "reference_layer", "test_lag_change")
    return _shared_attrs(_layers._test_lag_change(res_a, res_b, reference_layer, layer_a, layer_b, time_estimate=time_estimate, margin=margin, n_boot=n_boot, alpha=alpha, seed=seed, fdr=fdr, times=times, min_features=min_features, matched=matched, k=k, p_rule=p_rule, match_ratio=match_ratio, resampling=resampling, n_needed=n_needed))


def matched_layer_lag(res, reference_layer=None, layer=None, time_estimate='divergence_change_point', k=5, n_boot=2000, ci=0.95, seed=0, fdr=None, times=None, margin=None, alpha=None, min_features=10):
    """The lag of each layer at matched detectability.

    Arguments (res, reference_layer, layer, time_estimate, k, n_boot, ci, seed, fdr, times, margin, alpha,
    min_features) follow test_lag_between_layers. This exploratory function defaults to
    time_estimate="divergence_change_point".
    """
    reference_layer = _need(reference_layer, "reference_layer", "matched_layer_lag")
    return _shared_attrs(_layers.matched_layer_lag(res, reference_layer, layer, time_estimate=time_estimate, k=k, n_boot=n_boot, ci=ci, seed=seed, fdr=fdr, times=times, margin=margin, alpha=alpha, min_features=min_features))


def test_order_between_layers(matrix_a=None, matrix_b=None, meta=None, pairs=None, group_col=None, control=None,
        intervention=None, time_col="day", second_col=None, second_control=None, second_intervention=None, fdr=0.05, n_boot=2000, seed=0, min_reps=2, *, draw_rule='threshold', draw_threshold=2.576, change_point_penalty=3.841458820694124, batch_col=None, subject_col=None,
        subject_draw_variance="matched", order_refine=True, pool_variance=None, n_needed=False):
    """Order of the change point of one feature between two layers: does B's difference begin later or earlier than A's?
    A and B are the two layers: matrix_a holds layer A, matrix_b layer B, and the returned names with a or b
    (change_point_a, layer_b_screen_p, b_later_p, b_minus_a, the calls "B later" and "B earlier") refer to them.
    `pairs` has the columns a and b (the feature of layer A and the feature of layer B). Returns one row per pair with
    the call column layer_order_call. With second_col, second_control and second_intervention the series compared is
    the changed difference (the difference at the second intervention minus the difference at the second control).

    matrix_a, matrix_b : the two layers, features by shared samples
    meta   : DataFrame indexed by sample id with `group_col` and `time_col` (and `second_col`)
    pairs  : DataFrame with the columns a and b; its index names the pairs
    group_col : column of `meta` with the group of each sample
    control, intervention : values of `group_col`
    time_col : name of the column of `meta` with the time of each sample, as numbers (default "day")
    second_col, second_control, second_intervention : the column of `meta` with the two levels, second control and
        second intervention, and its two values (all three or none)
    fdr    : level of the Benjamini-Hochberg control across pairs and of the screen of each layer
    n_boot, seed : number of paired draws and their seed
    min_reps : the fewest samples in each design cell at a usable time point (default 2)
    draw_rule, draw_threshold : how a draw is dated. "threshold" (default): the first time point at which the
        standardised series exceeds max(draw_threshold, half the fitted step); "penalty": the change point fit
    order_refine : bool, default True. Redraw candidate order and same-interval probabilities
        with independent draws; False uses only n_boot. Descriptive intervals always use n_boot.
    pool_variance : None selects "all". Explicit "weighted" or "per_time_point" requires independent cells (no
        batch_col or subject_col). Attrs record the model used.
    change_point_penalty : penalty of the change point fit when draw_rule="penalty"
    batch_col : None | name of a column of `meta` with the batch of each sample
    subject_col : None | name of a column of `meta` with the subject of each sample, for designs in which the same
        subject is sampled at several time points
    subject_draw_variance : with subject_col only. "matched" (default) scales the covariance of the draws to the
        fitted standard errors; "pooled" uses the unscaled covariance of the group fits
    n_needed : False (default), True, "up" or "down": the replicates needed for the unresolved pairs
        (layer_order_n_needed; see `kudirect._replicates.add_layer_order`)

    The rules behind these arguments are given in `kudirect.layerorder._test_order_between_layers`."""
    matrix_a = _need(matrix_a, "matrix_a", "test_order_between_layers")
    matrix_b = _need(matrix_b, "matrix_b", "test_order_between_layers")
    meta = _need(meta, "meta", "test_order_between_layers")
    pairs = _need(pairs, "pairs", "test_order_between_layers")
    group_col = _need(group_col, "group_col", "test_order_between_layers")
    control = _need(control, "control", "test_order_between_layers")
    intervention = _need(intervention, "intervention", "test_order_between_layers")
    given = [x is not None for x in (second_col, second_control, second_intervention)]
    if any(given) and not all(given):
        raise ValueError("give second_col, second_control and second_intervention together")
    return _shared_attrs(_lo._test_order_between_layers(matrix_a, matrix_b, meta, pairs, group_col, control, intervention, time_col, second_col, second_control, second_intervention, fdr=fdr, n_boot=n_boot, seed=seed, min_reps=min_reps, draw_rule=draw_rule, draw_threshold=draw_threshold, change_point_penalty=change_point_penalty, batch_col=batch_col, subject_col=subject_col, subject_draw_variance=subject_draw_variance, order_refine=order_refine, pool_variance=pool_variance, n_needed=n_needed))
