"""Paired change-point order of intervention differences in two omics layers."""
import numpy as np
import pandas as pd
from scipy import stats

from .core import (_cell_stats, _change_point, _fit_cp, CHANGE_POINT_PENALTY, ORDER_Z,
                   feature_keys, feature_rngs, _check_fdr, _check_columns, _check_samples, _check_time)
from .ebayes import fit_prior, moderated_t, bh
from . import batch as _batch
from . import subject as _subject


def _time_point_stats(X, cells, subject, cell_ids, weights):
    """(se, df, two-sided P) of the contrast sum_j weights[j] * mean(cell_ids[j]) of the cells of one time point against
    the variance between the subjects at that time point alone, moderated across features (the rule of
    test_intervention and test_second_intervention with subject_col, see kudirect.subject). If subjects are sampled in
    several cells of the time point, the contrast is that of the strata fit of the time point alone; otherwise it is the
    contrast of the plain cell means against the pooled variance within the cells of the time point."""
    sel = np.isin(cells, cell_ids)
    if _subject.usable(cells[sel], subject[sel]):
        ft = _subject.fit(X[:, sel], cells[sel], subject[sel], "strata")
        cv = np.zeros(len(ft.col))
        for c, w in zip(cell_ids, weights):
            cv[ft.col[c]] = w
        return ft.contrast_stats(ft.M @ cv, np.einsum("a,pab,b->p", cv, ft.U, cv),
                                 np.einsum("a,pab,b->p", cv, ft.Ub, cv))
    Mt, Nt, s2t, dft, ct = _cell_stats(X[:, sel], cells[sel])
    js = [ct[c] for c in cell_ids]
    with np.errstate(divide="ignore", invalid="ignore"):
        seu = np.sqrt(np.sum(1 / Nt[:, js], axis=1))
    _, p, dtot, _, se = moderated_t(Mt[:, js] @ np.asarray(weights, float), seu, s2t, dft,
                                    *_subject._safe_prior(s2t, dft))
    return se, dtot, p


def _draw_covariance(U, post, idx, weights, se):
    """Match the contrast draw variances to the fitted standard errors.

    All cells at a time point receive the same positive scale, preserving
    correlations and positive semidefiniteness of the fitted covariance.
    The standard errors supply the variance model of the layer fit.
    """
    scale = np.ones_like(post)
    for t in range(idx.shape[1]):
        j = idx[:, t]
        sd = np.sqrt(post[:, j])
        covariance = U[:, j][:, :, j] * sd[:, :, None] * sd[:, None, :]
        variance = np.einsum("a,pab,b->p", weights, covariance, weights)
        ratio = np.ones(len(post))
        valid = np.isfinite(variance) & (variance > 0) & np.isfinite(se[:, t]) & (se[:, t] > 0)
        ratio[valid] = se[valid, t] / np.sqrt(variance[valid])
        scale[:, j] = ratio[:, None]
    return U * scale[:, :, None] * scale[:, None, :]


def _fit_layer(matrix, cells, groups, columns, times, second, draw_threshold=ORDER_Z, batch=None, subject=None,
               _subject_model="strata", subject_draw_variance="matched", pool_variance="all"):
    """Cell fit, difference SE, posterior variance of each group and screen.
    Independent cells use the selected time-variance model; the per_time_point screens use Simes.
    With `batch` the cell means
    are those of the model with one coefficient per cell and the batch dummies, and every standard error, the variance
    weights of the projection onto a zero changed difference and the draws of the cell means use the fitted covariance U
    of the means.
    With `subject` the cell means are those of the mixed
    model of kudirect.subject. The series (the difference, or with `second` the changed difference) at one time point is
    tested and standardised against the variance between the subjects at that time point alone
    (_subject_model="robust"; "strata"
    keeps the pooled variance of the strata fit), each group takes its own variance components from the subject fit of
    that group alone. The screen uses the fitted covariance of the cell means.
    Matched draws retain its correlations and use the variance of the fitted series."""
    X = matrix.to_numpy(float)
    U = None
    sf = None
    Udraw = None                 # unit covariance of the cell means for the draws (each group with its own variance)
    group_U = {}                 # subject_col: the cells of each group and their covariance under its own variance
    if subject is not None:
        # the mixed model of kudirect.subject, one joint fit for the cell means
        sf = _subject.fit(X, cells, subject, _subject_model)
        M, N, s2, df, col, U = sf.M, sf.N, sf.s2, sf.df, sf.col, sf.U
        RES = _subject.residuals(X, sf, cells)
    elif batch is None:
        M, N, s2, df, col = _cell_stats(X, cells)
    else:
        M, N, s2, df, col, U, RES = _batch.cell_fit(X, cells, batch, "batch_col", resid=True)
    prior = fit_prior(s2, df) if sf is None else sf.prior
    P = len(X)
    post = np.empty_like(M)
    for group in np.unique(groups):
        take = groups == group
        if sf is not None:
            # the variance components of the group from the subject fit of its own samples, and the covariance
            # of the joint cell means under them (recovariance), as in test_intervention
            fg = _subject.fit(X[:, take], cells[take], subject[take], _subject_model)
            jg = [col[c] for c in np.unique(cells[take])]
            post[:, jg] = moderated_t(np.zeros(P), np.ones(P), fg.s2, fg.df, *fg.prior)[3][:, None]
            group_U[group] = (jg, sf.recovariance(fg))
            continue
        if batch is None:
            _, _, sg, dg, _ = _cell_stats(X[:, take], cells[take])
        else:
            _, _, sg, dg, _, _ = _batch.cell_fit(X[:, take], cells[take], batch[take], "batch_col",
                                                 where=" within one group")
        sp = moderated_t(np.zeros(P), np.ones(P), sg, dg, *fit_prior(sg, dg))[3]
        js = [col[c] for c in np.unique(cells[take])]
        post[:, js] = sp[:, None]
    # columns has shape (levels, groups, times), control before intervention.
    js = np.vectorize(col.__getitem__)(columns)
    weights = np.array([-1., 1.]) if not second else np.array([1., -1., -1., 1.])
    idx = js.reshape(-1, len(times))
    E = np.sum(M[:, idx] * weights[None, :, None], axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        if U is None:
            seu = np.sqrt(np.sum(1 / N[:, idx], axis=1))
        else:
            seu = np.sqrt(np.stack([np.einsum("a,pab,b->p", weights, U[:, idx[:, t]][:, :, idx[:, t]], weights)
                                    for t in range(idx.shape[1])], axis=1))
    _, p_cell, dft, _, SE = moderated_t(E, seu, s2[:, None], df[:, None], *prior)
    # The default test_intervention(screen="f") screen, including its infinite-df limit.
    with np.errstate(divide="ignore", invalid="ignore"):
        Z = E / SE
        k = np.maximum(np.isfinite(Z).sum(1), 1)
        F = np.nansum(Z ** 2, axis=1) / k
        dd = np.broadcast_to(dft, E.shape)[:, 0]
        p = np.where(np.isfinite(dd), stats.f.sf(F, k, np.where(np.isfinite(dd), dd, 1)),
                     stats.chi2.sf(F * k, k))
    if U is not None and subject is not None:
        # the values of the series share the subjects over the time points; the screen is the quadratic form in
        # their covariance: the strata screen with Satterthwaite df
        Cm = np.zeros((idx.shape[1], M.shape[1]))
        for t in range(idx.shape[1]):
            Cm[t, idx[:, t]] = weights
        Vu = np.einsum("ka,pab,lb->pkl", Cm, U, Cm, optimize=True)
        Vub = np.einsum("ka,pab,lb->pkl", Cm, sf.Ub, Cm, optimize=True)
        SE, dfc, p_cell = sf.contrast_stats(E, np.einsum("pkk->pk", Vu), np.einsum("pkk->pk", Vub))
        p, _ = sf.screen_p(E, Vu, Vub)
        if _subject_model == "robust":
            # the series at one time point against the variance between the subjects at that time point alone
            # (standard error, degrees of freedom and P; the estimate E stays that of the joint fit), which holds
            # whatever the covariance of a subject over time is. The pooled variance of the
            # strata fit here, unlike test_intervention and test_second_intervention.
            SE, p_cell = np.array(SE, float), np.array(p_cell, float)
            for t in range(idx.shape[1]):
                SE[:, t], _, p_cell[:, t] = _time_point_stats(X, cells, subject, idx[:, t], weights)
        with np.errstate(divide="ignore", invalid="ignore"):
            Z = E / SE
        # the draws of the cell means of a group use the covariance under the variance of that group, and the
        # covariance between the groups (subjects sampled in several groups) is that of the joint fit on the scale of
        # the draws, as in test_intervention
        Udraw = U.copy()
        rr = np.arange(P)
        for a, (ja_, fa_) in group_U.items():
            Udraw[np.ix_(rr, ja_, ja_)] = fa_.U[np.ix_(rr, ja_, ja_)]
            for b, (jb_, fb_) in group_U.items():
                if a != b:
                    with np.errstate(divide="ignore", invalid="ignore"):
                        Udraw[np.ix_(rr, ja_, jb_)] = U[np.ix_(rr, ja_, jb_)] * (
                            s2 / np.sqrt(fa_.s2 * fb_.s2))[:, None, None]
    time_point_cov = None
    if pool_variance != "all":
        from . import timevariance as tv
        from .core import _simes
        sample_times = np.asarray(times)[cells % len(times)]
        labels = np.array([f"{a}@{tp}" for a, tp in zip(groups, sample_times)])
        _, _, _, _, tc = _cell_stats(X, labels)
        order = [tc[f"{c // len(times)}@{times[c % len(times)]}"] for c in sorted(col)]
        _, _, covariance, dfs, time_point_weights = tv.fit(X, labels, sample_times, times, pool_variance)
        time_point_cov = covariance[:, order][:, :, order]
        dfs = dfs[:, order]
        SE = np.sqrt(np.sum(time_point_cov[:, idx, idx] * weights[None, :, None] ** 2, axis=1))
        dft = np.min(dfs[:, idx], axis=1)
        SE = np.where(np.isnan(dft) | ~np.isfinite(E), np.nan, SE)
        with np.errstate(divide="ignore", invalid="ignore"):
            Z = E / SE
        p_cell = 2 * stats.t.sf(np.abs(Z), dft)
        if pool_variance == "per_time_point":
            p = _simes(p_cell)
        else:
            k = np.maximum(np.isfinite(Z).sum(1), 1)
            F = np.nansum(Z ** 2, axis=1) / k
            dd = np.max(np.where(np.isnan(dft), -np.inf, dft), axis=1)
            p = np.where(np.isfinite(dd), stats.f.sf(F, k, np.where(np.isfinite(dd), dd, 1)),
                         stats.chi2.sf(F * k, k))
        for group in np.unique(groups):
            take = groups == group
            _, _, ac, _, _ = tv.fit(X[:, take], labels[take], sample_times[take], times,
                                    pool_variance, time_point_weights)
            js_group = [col[c] for c in sorted(set(cells[take]))]
            _, _, _, _, group_cell_col = _cell_stats(X[:, take], labels[take])
            group_order = [group_cell_col[f"{group}@{times[c % len(times)]}"] for c in sorted(set(cells[take]))]
            post[:, js_group] = np.diagonal(ac, axis1=1, axis2=2)[:, group_order] * N[:, js_group]
    q = bh(np.where(np.isfinite(p), p, 1.))
    cp = _change_point(Z, times, CHANGE_POINT_PENALTY)
    fitted = M.copy()
    time_points = np.asarray(times, float)
    # Fit each level exactly as the centres in _change_point_timing.
    # suffixes: c the control group, i the intervention group, b the difference between the two groups
    for jc, ji in js:
        mc, mi, nc, ni = M[:, jc], M[:, ji], N[:, jc], N[:, ji]
        with np.errstate(divide="ignore", invalid="ignore"):
            if U is None:
                vc, vi, vb = 1 / nc[:, 1:] + 1 / nc[:, :1], 1 / ni[:, 1:] + 1 / ni[:, :1], 1 / nc + 1 / ni
            else:
                # with subject_col the series of a group against its first time point reads the covariance under the
                # variance of that group
                Uc = next((f_.U for j_, f_ in group_U.values() if jc[0] in j_), U)
                Ui = next((f_.U for j_, f_ in group_U.values() if ji[0] in j_), U)
                vc = np.stack([_batch.unit_var(Uc, jc[k], jc[0]) for k in range(1, len(jc))], axis=1)
                vi = np.stack([_batch.unit_var(Ui, ji[k], ji[0]) for k in range(1, len(ji))], axis=1)
                vb = np.stack([_batch.unit_var(U, ji[k], jc[k]) for k in range(len(ji))], axis=1)
            sc = np.sqrt(post[:, jc[0], None] * vc)
            si = np.sqrt(post[:, ji[0], None] * vi)
            sb = np.sqrt(moderated_t(np.zeros(P), np.ones(P), s2, df, *prior)[3][:, None] * vb)
            if time_point_cov is not None:
                sc = np.sqrt(post[:, jc[1:]] / nc[:, 1:] + post[:, jc[:1]] / nc[:, :1])
                si = np.sqrt(post[:, ji[1:]] / ni[:, 1:] + post[:, ji[:1]] / ni[:, :1])
                sb = np.sqrt(time_point_cov[:, ji, ji] + time_point_cov[:, jc, jc])
            if sf is not None and _subject_model == "robust" and not second:
                sb = SE                    # the difference of the two groups is the series itself, with its standard errors
            t_ctl = _fit_cp((mc[:, 1:] - mc[:, :1]) / sc, time_points[1:])
            t_int = _fit_cp((mi[:, 1:] - mi[:, :1]) / si, time_points[1:])
            tb = _fit_cp((mi - mc) / sb, time_points)
        pre = lambda t, grid: grid[None, :] < np.where(np.isfinite(t), t, np.inf)[:, None]
        fc = np.where(np.c_[np.ones(P, bool), pre(t_ctl, time_points[1:])], mc[:, :1], mc)
        pb = pre(tb, time_points)
        base = np.where(pb[:, :1], fc[:, :1], mi[:, :1])
        fi = np.where(np.c_[np.ones(P, bool), pre(t_int, time_points[1:])], base, mi)
        fitted[:, jc], fitted[:, ji] = fc, np.where(pb, fc, fi)
    tf = _fit_cp(Z, time_points)
    if second:
        # Preserve the fitted lower-order responses; project the cells before the
        # changed difference begins onto a zero changed difference, with the least-squares cell-size weights.
        before = time_points[None, :] < np.where(np.isfinite(tf), tf, np.inf)[:, None]
        delta = np.sum(fitted[:, idx] * weights[None, :, None], axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            invn = 1 / N[:, idx] if U is None else U[:, idx, idx]
            correction = delta[:, None, :] * weights[None, :, None] * invn / invn.sum(1)[:, None, :]
        for j, row in enumerate(idx):
            fitted[:, row] -= np.where(before, correction[:, j], 0.)
    centre = np.sum(fitted[:, idx] * weights[None, :, None], axis=1) / SE
    j = np.searchsorted(time_points, np.nan_to_num(tf, nan=np.inf))
    step = np.where(j < len(time_points), np.abs(centre[np.arange(P), np.minimum(j, len(time_points) - 1)]), 0.)
    threshold = np.fmax(draw_threshold, np.nan_to_num(step) / 2)
    residual = X - M[:, [col[c] for c in cells]] if U is None else RES      # with a batch, the residuals of the fit
    if Udraw is not None and subject_draw_variance == "matched":
        Udraw = _draw_covariance(Udraw, post, idx, weights, SE)
    screen = dict(kind="simes" if pool_variance == "per_time_point" else "f", df=dd)
    if U is not None and subject is not None:
        screen = dict(kind="subject", fit=sf, Vu=Vu, Vub=Vub)
    return dict(U=U if Udraw is None else Udraw, M=M, N=N, post=post, fit=fitted, idx=idx, weights=weights,
                se=SE, q=q, pre_q=bh(np.where(np.isfinite(p_cell[:, 0]), p_cell[:, 0], 1.)), change_point=cp, threshold=threshold, residual=residual,
                # read by the replicates needed (_replicates.add_layer_order)
                p=p, p_cell=p_cell, dft=np.broadcast_to(dft, E.shape), Z=Z, centre=centre, tf=tf, jf=j, screen=screen,
                df_prior=float(prior[1]) if sf is None and pool_variance == "all" else None)


def _draw_times(Z, threshold, times):
    """Earliest/latest possible threshold crossing, as in the core order test."""
    finite = np.isfinite(Z)
    hit = finite & (np.abs(np.where(finite, Z, 0.)) > threshold)
    K = Z.shape[-1]
    hi = np.where(hit.any(-1), hit.argmax(-1), K)
    within = finite & ~hit & (np.arange(K) < hi[:, None])
    lo = np.where(within.any(-1), K - within[:, ::-1].argmax(-1), 0)
    grid = np.r_[np.asarray(times, float), np.inf]
    return grid[lo], grid[hi]


def _order_counts(fits, ia, ib, corr, rng, count, times, draw_rule, change_point_penalty):
    """Contradictions from paired cell means at one feature pair."""
    from .order_bootstrap import contradictions
    z = rng.standard_normal((count, fits[0]["M"].shape[1]))
    zb = corr * z + np.sqrt(1 - corr ** 2) * rng.standard_normal(z.shape)
    draws = []
    for f, i, noise in ((fits[0], ia, z), (fits[1], ib, zb)):
        with np.errstate(divide="ignore", invalid="ignore"):
            if f["U"] is None:
                means = f["fit"][i] + np.sqrt(f["post"][i] / f["N"][i]) * noise
            else:
                means = f["fit"][i] + np.sqrt(f["post"][i]) * (noise @ _batch.draw_factor(f["U"][i][None])[0].T)
            series = np.sum(means[:, f["idx"]] * f["weights"][None, :, None], axis=1) / f["se"][i]
        if draw_rule == "threshold":
            draws.append(_draw_times(series, f["threshold"][i], times))
        else:
            cp = _change_point(series, times, change_point_penalty)
            cp = np.where(np.isfinite(cp), cp, np.inf)
            draws.append((cp, cp))
    (al, ah), (bl, bh) = draws
    return contradictions(al, ah, bl, bh)


def _test_order_between_layers(matrix_a, matrix_b, meta, pairs, group_col, control, intervention, time_col="day",
                               second_col=None, second_control=None, second_intervention=None,
                fdr=0.05, n_boot=2000, seed=0, min_reps=2, *,
                draw_rule="threshold", draw_threshold=2.576, change_point_penalty=CHANGE_POINT_PENALTY, batch_col=None,
                subject_col=None, _subject_model="robust", subject_draw_variance="matched", order_refine=True,
                pool_variance=None, n_needed=False):
    """Test whether B's intervention difference begins later or earlier than A's. A and B are the two layers:
    `matrix_a` holds layer A and `matrix_b` layer B, and every returned name with a or b (change_point_a,
    layer_b_screen_p, b_later_p, b_minus_a, the calls "B later" and "B earlier") refers to these two layers.

    Matrices are log-scale features by shared samples. The pairs table has columns a and b (the feature of layer A
    and the feature of layer B of each pair), and its index supplies pair IDs. When second_col is supplied, compare
    the changed differences (the difference at second_intervention minus the difference at second_control). Each
    layer screen uses all its features.
    Both differences use the full common sampling grid. Draws with uncertain timing
    count against an order and against a same-interval claim. Returned 90%
    intervals include infinite draws. BH is applied first to tested order P
    values, then to same-interval P values among the remaining tested pairs.
    Pairs in which a difference at the first time point has BH q < fdr or a fitted change point lies
    at or before the first time point are left-censored: they are excluded from the
    same_sampling_interval_p BH family and cannot receive same sampling interval. Order is unchanged.
    change_point_a and change_point_b are dated by the rule of the draws: with draw_rule="threshold" the first time
    point at which the fitted series of the difference exceeds the threshold (NaN if it never does), with
    draw_rule="penalty" the change point of the fitted series at change_point_penalty (NaN if it has none). They are not the divergence_change_point of
    test_intervention, and the change point that decides which pairs are tested and which are left-censored is the
    change point at the default penalty. These times, their nominal intervals and residual_correlation are
    descriptive estimates.
    order_refine=True redraws candidate order and same-interval probabilities
    with at least 40,000 independent draws. False uses only n_boot draws.
    Descriptive timing intervals always use the first n_boot draws.
    As for the core parametric order test, calibration assumes the fitted
    Gaussian cell model and BH's dependence conditions.
    draw_rule="threshold" uses max(draw_threshold, half the fitted step).
    The default 2.576 selects the exact standard normal 99.5th percentile (ORDER_Z).
    draw_rule="penalty" uses the change point at change_point_penalty on the point-estimate grid;
    draws without a change point have infinite timing.
    pool_variance=None selects "all" (pooled over time).
    Explicit "weighted" or "per_time_point" together with batch_col or subject_col raises. Attrs record the model used.
    n_needed : False (default), True, "up" or "down". Appends layer_order_n_needed (with _normal and _reason)
    for pairs whose call is "not significant" or "not tested" (kudirect._replicates.add_layer_order). Also
    returned: `b_minus_a` (change_point_b - change_point_a) with `b_minus_a_lo`, `b_minus_a_hi`, the 5% and 95% points
    of the difference of the two times over the first-pass n_boot paired draws (the level of the change point
    intervals),
    `layer_a_screen_p`, `layer_b_screen_p` and `layer_a_screen_q`, `layer_b_screen_q` (the screen P and BH q of each layer that enter the call)
    and `layer_order_reason` for a "not tested" pair.
    subject_draw_variance="matched" scales the subject covariance used for draws
    so that each difference or changed difference has the variance of its fitted standard
    error, retaining the fitted correlations. "pooled" uses the unscaled
    covariance from the group fits. This option applies only with subject_col.
    batch_col: None, or the name of a column of `meta` with the batch of each sample. Each layer is then fitted with
    the cell coefficients plus batch dummies (limma ~ 0 + group:time + batch; with second_col a cell is level x group x
    time), the cell means are taken at the sample-weighted
    average batch, and the standard errors, the differences' screens and the draws of the cell means use the fitted covariance
    of the cells. A batch that cannot be separated from the design cells raises a ValueError.
    subject_col: None, or the name of a column of `meta` with the subject of each sample, for designs in which the
    same subject is sampled at several time points. Each layer is fitted with the mixed model of kudirect.subject, as
    in test_intervention: the difference (or the changed difference with second_col) at one time point is tested and
    standardised
    against the variance between the subjects at that time point alone, the series of a group against its first time
    point takes the variance of a fit of that group alone. The screens use the fitted covariance of the cells, and
    subject_draw_variance controls the scale of the draws. Not together with batch_col.
    A SubjectWarning is given if a group has fewer than six subjects.
    """
    _check_fdr(fdr)                                                    # checks of the inputs
    from .timevariance import resolve
    pool_variance = resolve(pool_variance, batch_col, subject_col)
    if subject_draw_variance not in ("matched", "pooled"):
        raise ValueError("subject_draw_variance must be 'matched' or 'pooled'")
    if not isinstance(order_refine, (bool, np.bool_)):
        raise ValueError("order_refine must be boolean")
    if draw_rule not in ("threshold", "penalty"):
        raise ValueError("draw_rule must be 'threshold' or 'penalty'")
    for name, value in (("draw_threshold", draw_threshold), ("change_point_penalty", change_point_penalty)):
        if not np.isscalar(value) or not np.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")
    if isinstance(n_boot, bool) or not isinstance(n_boot, (int, np.integer)) or n_boot < 1:
        raise ValueError("n_boot must be a positive integer")
    if not isinstance(min_reps, (int, np.integer)) or min_reps < 2:
        raise ValueError("min_reps must be an integer >= 2")
    second_contrast = None
    if second_col is not None:
        if second_control == second_intervention:
            raise ValueError("second_control and second_intervention must be distinct")
        second_contrast = (second_col, second_control, second_intervention)
    if control == intervention:
        raise ValueError("control and intervention must be distinct")
    if not {"a", "b"} <= set(pairs.columns):
        raise ValueError("pairs must have columns a and b")
    for table in (matrix_a, matrix_b):
        if not table.index.is_unique or not table.columns.is_unique:
            raise ValueError("layer feature and sample IDs must be unique")
    if not meta.index.is_unique or not pairs.index.is_unique:
        raise ValueError("meta sample IDs and pair IDs must be unique")
    if not pairs.a.isin(matrix_a.index).all() or not pairs.b.isin(matrix_b.index).all():
        raise ValueError("pairs contains a feature absent from its layer")
    _check_columns(meta, group_col=group_col, time_col=time_col, **({} if second_contrast is None else {"second_col": second_col}))
    both = matrix_a.columns.intersection(matrix_b.columns, sort=False)
    if not len(both):
        raise ValueError("the two layers share no sample: the columns of the two matrices must be the same sample ids "
                         f"(first matrix, for example {list(matrix_a.columns)[:3]!r}; second, {list(matrix_b.columns)[:3]!r})")
    shared = both.intersection(meta.index, sort=False)
    _check_samples(list(both), meta, len(shared))
    md = meta.loc[shared].copy()
    md = md.loc[md[group_col].isin([control, intervention])]
    levels = [None] if second_contrast is None else list(second_contrast[1:])
    if second_contrast is not None:
        md = md.loc[md[second_contrast[0]].isin(levels)]
    _check_time(md[time_col], time_col)
    # Integer cell IDs avoid collisions between arbitrary group/level labels.
    level_code = np.zeros(len(md), int) if second_contrast is None else (md[second_contrast[0]] == levels[1]).to_numpy(int)
    group = level_code * 2 + (md[group_col] == intervention).to_numpy(int)
    times = [t for t in sorted(md[time_col].dropna().unique())
             if all(np.sum((md[time_col].to_numpy() == t) & (group == g)) >= min_reps
                    for g in range(2 * len(levels)))]
    if len(times) < 3:
        raise ValueError("fewer than three time points have min_reps in every design cell")
    keep = md[time_col].isin(times).to_numpy()
    md, group = md.loc[keep], group[keep]
    ti = pd.Index(times).get_indexer(md[time_col])
    cells = group * len(times) + ti
    columns = np.arange(2 * len(levels) * len(times)).reshape(len(levels), 2, len(times))
    threshold = ORDER_Z if draw_threshold == 2.576 else draw_threshold
    batch = None if batch_col is None else _batch.batch_labels(md, batch_col)
    subject = None
    if subject_col is not None:
        if batch_col is not None:
            raise ValueError("subject_col is not available together with batch_col")
        _subject.check_model(_subject_model)
        subject = _subject.subject_labels(md, subject_col)
        if not _subject.usable(cells, subject):
            _subject.warn_not_repeated(subject_col)
            subject = None
        else:
            _subject.warn_few_subjects(subject_col, _subject.subjects_per_group(subject, group))
    fits = [_fit_layer(V.loc[:, md.index], cells, group, columns, times, second_contrast is not None,
                       threshold, batch, subject, _subject_model, subject_draw_variance, pool_variance) for V in (matrix_a, matrix_b)]
    names = ["change_point_a", "change_point_b", "change_point_a_lo", "change_point_a_hi", "change_point_b_lo", "change_point_b_hi", "residual_correlation",
             "b_later_p", "b_earlier_p", "layer_order_p", "layer_order_q", "same_sampling_interval_p",
             "same_sampling_interval_q"]
    out = pairs[["a", "b"]].copy()
    for name in names:
        out[name] = np.nan
    out["layer_order_call"] = "not tested"
    left_censored = np.zeros(len(pairs), bool)
    diff_lo, diff_hi = np.full(len(pairs), np.nan), np.full(len(pairs), np.nan)
    gens = feature_rngs(seed, feature_keys(pairs.index))
    for row, (a, b) in enumerate(zip(pairs.a, pairs.b)):
        ia, ib = matrix_a.index.get_loc(a), matrix_b.index.get_loc(b)
        fa, fb = fits
        left_censored[row] = any(f["pre_q"][i] < fdr or f["change_point"][i] <= times[0]
                                 for f, i in ((fa, ia), (fb, ib)))
        for label, f, i in (("a", fa, ia), ("b", fb, ib)):
            # the point estimate dates the fitted series by the rule that dates the draws: with "threshold" the first
            # time point at which it exceeds the threshold, with "penalty" its change point at change_point_penalty;
            # NaN when it has none, and NaN for a feature without the change point that admits it to the test
            if f["q"][i] < fdr and np.isfinite(f["change_point"][i]):
                if draw_rule == "threshold":
                    point = _draw_times(f["centre"][i][None], f["threshold"][i], times)[1][0]
                else:
                    point = _change_point(f["centre"][i][None], times, change_point_penalty)[0]
                out.iloc[row, out.columns.get_loc("change_point_" + label)] = point if np.isfinite(point) else np.nan
        ra, rb = fa["residual"][ia], fb["residual"][ib]
        ok = np.isfinite(ra) & np.isfinite(rb)
        corr = (np.corrcoef(ra[ok], rb[ok])[0, 1]
                if ok.sum() >= 2 and np.std(ra[ok]) > 0 and np.std(rb[ok]) > 0 else 0.)
        corr = float(np.clip(corr, -.95, .95))
        out.iloc[row, out.columns.get_loc("residual_correlation")] = corr
        if not all(f["q"][i] < fdr and np.isfinite(f["change_point"][i]) for f, i in ((fa, ia), (fb, ib))):
            continue
        rng = gens[row]
        z = rng.standard_normal((n_boot, fa["M"].shape[1]))
        zb = corr * z + np.sqrt(1 - corr ** 2) * rng.standard_normal(z.shape)
        draws = []
        for label, f, i, noise in (("a", fa, ia, z), ("b", fb, ib, zb)):
            with np.errstate(divide="ignore", invalid="ignore"):
                if f["U"] is None:
                    means = f["fit"][i] + np.sqrt(f["post"][i] / f["N"][i]) * noise
                else:             # draws of the cell means share the batch coefficients: sqrt(post) L z with L L' = U
                    means = f["fit"][i] + np.sqrt(f["post"][i]) * (noise @ _batch.draw_factor(f["U"][i][None])[0].T)
                series = np.sum(means[:, f["idx"]] * f["weights"][None, :, None], axis=1) / f["se"][i]
            if draw_rule == "threshold":
                lo, hi = _draw_times(series, f["threshold"][i], times)
            else:
                # Fixed-penalty timing has a pre-change noise floor: even with
                # many replicates, a zero difference divided by its SE has variance
                # near one. A noisy early suffix can therefore enter the free
                # segment, regardless of the eventual effect size. These early
                # draws count against order; BH across many pairs can leave no
                # ordered calls even when almost all change points are finite.
                cp = _change_point(series, times, change_point_penalty)
                lo = hi = np.where(np.isfinite(cp), cp, np.inf)
            draws.append((lo, hi))
            with np.errstate(invalid="ignore"):
                ci = np.quantile(hi, [.05, .95])
            for suffix, value in zip(("_lo", "_hi"), np.where(np.isnan(ci), np.inf, ci)):
                out.iloc[row, out.columns.get_loc("change_point_" + label + suffix)] = value
        (al, ah), (bl, bh_) = draws
        with np.errstate(invalid="ignore"):
            d_ = np.where(np.isinf(ah) & np.isinf(bh_), np.nan, bh_ - ah)
        ok_ = ~np.isnan(d_)
        if ok_.any():
            diff_lo[row] = np.quantile(d_[ok_], .05, method="lower")
            diff_hi[row] = np.quantile(d_[ok_], .95, method="higher")
        # Count a contradiction wherever the ranges of the missing time points allow it,
        # matching _change_point_timing's conservative order comparisons.
        later = (1 + np.sum(bl <= ah)) / (n_boot + 1)
        earlier = (1 + np.sum(al <= bh_)) / (n_boot + 1)
        same = (ah == bh_) & np.isfinite(ah) & (al == ah) & (bl == bh_)
        for name, value in dict(b_later_p=later, b_earlier_p=earlier,
                                layer_order_p=min(1., 2 * min(later, earlier)),
                                same_sampling_interval_p=(1 + np.sum(~same)) / (n_boot + 1)).items():
            out.iloc[row, out.columns.get_loc(name)] = value
    tested = out.layer_order_p.notna()
    if order_refine:
        from .order_bootstrap import refine_order
        rows = np.flatnonzero(tested)

        def draw(j, rng, count):
            row = rows[j]
            return _order_counts(fits, matrix_a.index.get_loc(pairs.a.iloc[row]), matrix_b.index.get_loc(pairs.b.iloc[row]),
                                 out.residual_correlation.iloc[row], rng, count, times, draw_rule, change_point_penalty)

        names = ["b_later_p", "b_earlier_p", "same_sampling_interval_p"]
        refined = refine_order(out.loc[tested, names].to_numpy(), draw,
                               feature_keys(pairs.index)[rows], seed, fdr, n_boot)
        out.loc[tested, names] = refined
        out.loc[tested, "layer_order_p"] = np.minimum(1., 2 * refined[:, :2].min(axis=1))
    out.loc[tested, "layer_order_q"] = bh(out.loc[tested, "layer_order_p"].to_numpy())
    ordered = tested & (out.layer_order_q < fdr)
    out.loc[tested, "layer_order_call"] = "not significant"
    out.loc[ordered, "layer_order_call"] = np.where(out.loc[ordered, "b_later_p"] < out.loc[ordered, "b_earlier_p"],
                                               "B later", "B earlier")
    remaining = tested & ~ordered & ~left_censored
    out.loc[remaining, "same_sampling_interval_q"] = bh(out.loc[remaining, "same_sampling_interval_p"].to_numpy())
    out.loc[remaining & (out.same_sampling_interval_q < fdr), "layer_order_call"] = "same sampling interval"
    # the difference of the two times with the interval of its paired draws, the screen P and q of
    # each layer, and the reason of each "not tested" pair
    out["b_minus_a"] = out["change_point_b"] - out["change_point_a"]
    out["b_minus_a_lo"], out["b_minus_a_hi"] = diff_lo, diff_hi
    ia_ = [matrix_a.index.get_loc(a) for a in pairs.a]
    ib_ = [matrix_b.index.get_loc(b) for b in pairs.b]
    out["layer_a_screen_p"], out["layer_a_screen_q"] = fits[0]["p"][ia_], fits[0]["q"][ia_]
    out["layer_b_screen_p"], out["layer_b_screen_q"] = fits[1]["p"][ib_], fits[1]["q"][ib_]
    reason = np.full(len(pairs), "", dtype=object)
    for row in range(len(pairs)):
        if out["layer_order_call"].iloc[row] != "not tested":
            continue
        parts = []
        for label, f, i in (("A", fits[0], ia_[row]), ("B", fits[1], ib_[row])):
            if not f["q"][i] < fdr:
                parts.append(f"screen of layer {label} not passed")
            elif not np.isfinite(f["change_point"][i]):
                parts.append(f"no change point in layer {label}")
        if not parts and left_censored[row]:
            parts.append("left-censored (difference at the first time point or a change point at it): the same sampling "
                         "interval is not tested")
        reason[row] = "; ".join(parts)
    out["layer_order_reason"] = reason
    out.attrs.update(fdr=fdr, n_boot=n_boot, seed=seed,
                     **dict(zip(("second_col", "second_control", "second_intervention"),
                                second_contrast or (None, None, None))),
                     draw_rule=draw_rule, draw_threshold=draw_threshold, change_point_penalty=change_point_penalty,
                     pool_variance=pool_variance)
    if n_needed is not False:
        from ._replicates import add_layer_order
        cell_ids = np.unique(cells)
        if subject is None:
            per_cell = {c: float(np.sum(cells == c)) for c in cell_ids}
        else:
            per_cell = {c: float(len(np.unique(subject[cells == c]))) for c in cell_ids}
        idx = fits[0]["idx"]
        n_obs = np.array([idx.shape[0] / sum(1 / per_cell[c] for c in idx[:, t]) for t in range(idx.shape[1])])
        out = add_layer_order(out, n_needed, fits, ia_, ib_, times, n_obs, np.array(list(per_cell.values())), fdr,
                              n_boot, seed, feature_keys(pairs.index), draw_rule, change_point_penalty, threshold,
                              order_refine, left_censored)
    return out
