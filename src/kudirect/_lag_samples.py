"""Joint sample bootstrap for layer timing, conditional on the fitted feature screen."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .core import _nanmean_rows


@dataclass(eq=False)
class SampleData:
    """Sample values and design labels retained for joint lag resampling."""
    values: np.ndarray
    index: pd.Index
    groups: np.ndarray
    times: np.ndarray
    subjects: object
    control: object
    intervention: object
    batches: object = None          # the batch of each sample (batch_col), None without


def _batch_shifts(data, values, present, times, rng_draws):
    """Shifts of the batch-adjusted difference under resampling within group x time x batch.

    The cell means of a fit with batch_col are linear in the samples, mu = A (D'D)^-1 D' y (batch.cell_fit, for each
    pattern of observed samples), and the samples of one stratum (group x time x batch) share their row of D. Resampling
    within the strata therefore moves mu by sum_s L_s n_s (mean*_s - mean_s), L_s the common column of the stratum,
    which keeps the batch composition of every cell and the fitted batch coefficients' estimator. Each stratum mean
    deviation is scaled by sqrt(n_s / (n_s - 1)) as in the other resampling (n_s the observed samples of the feature in
    the stratum); a stratum with one observed sample cannot be resampled and gets a normal deviation with the feature's
    residual SD (`rng_draws`). Returns a function of the bootstrap weights that gives the shift of the difference
    (features x time points)."""
    from .batch import _design
    groups, time_of_sample, batches = data.groups, data.times, np.asarray(data.batches).astype(str)
    use = np.isin(groups, [data.control, data.intervention]) & np.isin(time_of_sample, times)
    idx = np.flatnonzero(use)
    cell_keys = [(grp, t) for grp in (data.control, data.intervention) for t in times]
    cell_of = {k: j for j, k in enumerate(cell_keys)}
    ci = np.array([cell_of[(g, tp)] for g, tp in zip(groups[idx], time_of_sample[idx])])
    levels = sorted(set(batches[idx]))
    bi = np.array([levels.index(b) for b in batches[idx]])
    strata_keys = sorted(set(zip(ci, bi)))
    st = np.array([strata_keys.index((c, b)) for c, b in zip(ci, bi)])
    S, J, K = len(strata_keys), len(cell_keys), len(times)
    member = np.zeros((len(idx), S))
    member[np.arange(len(idx)), st] = 1.0
    vals, pres = values[:, idx], present[:, idx]
    n_s = pres @ member                                            # features x strata
    with np.errstate(invalid="ignore", divide="ignore"):
        base = (vals @ member) / n_s
    scale = np.where(n_s > 1, np.sqrt(n_s / np.maximum(n_s - 1, 1)), 0.0)
    # the map from stratum mean deviations to cell means, per pattern of observed samples
    Lmap = np.full((vals.shape[0], S, J), np.nan)
    pats, inv = np.unique(pres.astype(bool), axis=0, return_inverse=True)
    inv = np.asarray(inv).ravel()
    for pi, pat in enumerate(pats):
        rows = np.flatnonzero(inv == pi)
        Sx = np.flatnonzero(pat)
        if not Sx.size:
            continue
        cp, lp = sorted(set(ci[Sx])), sorted(set(bi[Sx]))
        D = _design(ci[Sx], bi[Sx], cp, lp)
        if np.linalg.matrix_rank(D) < D.shape[1]:
            continue
        G = np.linalg.inv(D.T @ D)
        bbar = np.array([np.mean(bi[Sx] == lv) for lv in lp[1:]])
        A = np.zeros((len(cp), D.shape[1]))
        A[np.arange(len(cp)), np.arange(len(cp))] = 1.0
        if bbar.size:
            A[:, len(cp):] = bbar[None, :]
        L = A @ G @ D.T                                            # cells present x observed samples
        Ls = L @ member[Sx]                                        # cells present x strata: L_s n_s
        full = np.full((J, S), np.nan)
        full[cp] = Ls
        Lmap[rows] = full.T[None]
    intervention_cols = [cell_of[(data.intervention, t)] for t in times]
    control_cols = [cell_of[(data.control, t)] for t in times]

    def shift(weights, noise_sd):
        w = weights[idx]
        with np.errstate(invalid="ignore", divide="ignore"):
            star = (np.where(pres > 0, vals, 0.0) @ (member * w[:, None])) / (pres @ (member * w[:, None]))
        dev = np.where(n_s > 1, (star - base) * scale, 0.0)
        single = n_s == 1
        if single.any():
            dev = np.where(single, np.nan_to_num(noise_sd)[:, None] * rng_draws.standard_normal(dev.shape), dev)
        dev = np.where(n_s > 0, dev, 0.0)
        mu = np.einsum("fs,fsj->fj", dev, np.nan_to_num(Lmap))
        mu = np.where(np.isnan(Lmap).all(axis=1), np.nan, mu)
        return mu[:, intervention_cols] - mu[:, control_cols]

    return shift


def sample_times(res, time_estimate, n_boot, seed):
    """Resample cells or whole subjects with shared weights across features and layers.

    The original screen, standard errors and detectability matches are held fixed.
    Raw shifts of the cell means are added to the fitted difference, preserving any batch
    or subject adjustment of its centre. Features are treated as a fixed panel.
    Each shift is scaled by sqrt(n/(n - 1)), n the non-missing samples of the
    feature in the cell (the subjects of the group with subject_col), so that its variance
    is s^2/n rather than the (n - 1)/n times smaller bootstrap variance.
    A cell (or, with a batch, a group x time x batch stratum) in which the feature has one observed sample
    cannot be resampled; it gets a normal shift with the feature's residual SD (the `residual_sd` column; none for a
    table without it), drawn from a second stream of `seed`. With batch_col retained the
    samples are resampled within group x time x batch and the shift is that of the batch-adjusted cell means
    (_batch_shifts); whole subjects are drawn within each group with subject_col.
    """
    from .core import half_peak_time, _change_point
    data = res.attrs.get("lag_sample_data")
    if not isinstance(data, SampleData):
        raise ValueError("sample resampling needs an in-memory test_intervention result; "
                         "use resampling='features' for a table without sample data")
    if time_estimate not in ("half_peak_time", "divergence_change_point"):
        raise ValueError(f"time_estimate={time_estimate!r} needs resampling='features'; resampling='samples' "
                         "supports 'half_peak_time' and 'divergence_change_point'")
    if not isinstance(n_boot, (int, np.integer)) or n_boot < 2:
        raise ValueError("n_boot must be an integer >= 2 for sample resampling")
    pos = data.index.get_indexer(res.index)
    if (pos < 0).any():
        raise ValueError("result rows do not match retained sample data")
    g = res.attrs["difference_stats"]
    # Restrict work to rows with a time estimate; unselected rows stay missing.
    selected = np.isfinite(res[time_estimate].to_numpy(float))
    pos = pos[selected]
    source = data.values[pos]
    values = np.where(np.isfinite(source), source, 0.0)
    present = np.isfinite(source).astype(float)
    fitpos = data.index.get_indexer(res.index[selected])
    estimate, se = np.asarray(g["estimate"])[fitpos], np.asarray(g["se"])[fitpos]
    times = np.asarray(g["time_points"])
    rng = np.random.default_rng(seed)
    cells = [[np.flatnonzero((data.groups == group) & (data.times == t))
              for t in times] for group in (data.control, data.intervention)]
    if data.subjects is not None:
        strata = []
        for group in (data.control, data.intervention):
            members = np.unique(data.subjects[data.groups == group])
            if len(members) < 2:
                raise ValueError("sample resampling needs at least two subjects per group")
            if any(len(np.unique(data.groups[data.subjects == s])) != 1 for s in members):
                raise ValueError("subjects must be nested within groups for lag resampling")
            strata.append(members)
    result = np.full((n_boot, len(res)), np.nan)
    raw, scale, present_n = [], [], []
    with np.errstate(divide="ignore", invalid="ignore"):
        for k, group_cells in enumerate(cells):
            raw.append(np.column_stack([_nanmean_rows(source[:, c]) for c in group_cells]))   # a cell with no value: NaN
            # the bootstrap variance of a mean of n resampled samples is (n - 1)/n times s^2/n; scaling the
            # shift by sqrt(n/(n - 1)) restores s^2/n (n: non-missing samples of the feature in the cell, or the
            # subjects of the group when whole subjects are drawn); no shift when n <= 1
            n = (np.full((len(pos), len(group_cells)), float(len(strata[k]))) if data.subjects is not None else
                 np.column_stack([present[:, c].sum(1) for c in group_cells]))
            scale.append(np.where(n > 1, np.sqrt(n / (n - 1)), 0.0))
            present_n.append(n)
    noise_sd = (res["residual_sd"].to_numpy(float)[selected] if "residual_sd" in res.columns
                else np.full(len(pos), np.nan))
    if isinstance(seed, np.random.SeedSequence):      # a stream of its own for the one-sample cells
        rng_single = np.random.default_rng(np.random.SeedSequence(seed.entropy,
                                                                  spawn_key=tuple(seed.spawn_key) + (101,)))
    else:
        rng_single = np.random.default_rng(None if seed is None else [int(seed), 101])
    singles = [np.isclose(scale[k], 0.0) & (present_n[k] == 1) for k in (0, 1)]
    batch_shift = None
    if getattr(data, "batches", None) is not None and data.subjects is None:
        batch_shift = _batch_shifts(data, values, present, times, rng_single)
        bt = np.asarray(data.batches).astype(str)
        batch_strata = [np.flatnonzero(c_mask & (bt == lv)) for group_cells in cells for c in group_cells
                        for c_mask in [np.isin(np.arange(len(data.groups)), c)] for lv in sorted(set(bt[c]))]
    for b in range(n_boot):
        weights = np.zeros(len(data.groups))
        if batch_shift is not None:
            # within group x time x batch, so that every stratum keeps its samples
            for c in batch_strata:
                weights[c] = rng.multinomial(len(c), np.full(len(c), 1 / len(c)))
        elif data.subjects is None:
            for group_cells in cells:
                for c in group_cells:
                    weights[c] = rng.multinomial(len(c), np.full(len(c), 1 / len(c)))
        else:
            for members in strata:
                counts = rng.multinomial(len(members), np.full(len(members), 1 / len(members)))
                for s, count in zip(members, counts):
                    weights[data.subjects == s] = count
        means = []
        for group_cells in cells:
            cols = []
            for c in group_cells:
                numerator = values[:, c] @ weights[c]
                denominator = present[:, c] @ weights[c]
                cols.append(np.divide(numerator, denominator, out=np.full(len(pos), np.nan), where=denominator > 0))
            means.append(np.column_stack(cols))
        if batch_shift is not None:
            z = (estimate + batch_shift(weights, noise_sd)) / se
        else:
            shift = [np.where(scale[k] > 0, (means[k] - raw[k]) * scale[k], 0.0) for k in (0, 1)]
            for k in (0, 1):
                if singles[k].any():           # one observed sample: a normal shift with the residual SD
                    draw = np.nan_to_num(noise_sd)[:, None] * rng_single.standard_normal(shift[k].shape)
                    shift[k] = np.where(singles[k], draw, shift[k])
            z = (estimate + shift[1] - shift[0]) / se
        result[b, selected] = (half_peak_time(z, times) if time_estimate == "half_peak_time" else
                               _change_point(z, times, res.attrs["change_point_penalty"]))
    return result


def lag_draws(draw_times, refmask, laymask, grid, widths):
    """Smoothed Hodges-Lehmann lag on each joint sample draw."""
    from .layers import _hl_interval
    counts = [np.stack([(draw_times[:, mask] == t).sum(1) for t in grid], axis=1)
              for mask in (refmask, laymask)]
    return _hl_interval(grid, counts[0], grid, counts[1], widths)


def matched_draws(draw_times, refmask, laymask, det, widths, k):
    """Matched lag using the same sample draw as the unadjusted lag."""
    from .layers import _matched_lag
    result = []
    for row in draw_times:
        rt, lt = row[refmask], row[laymask]
        rf, lf = np.isfinite(rt), np.isfinite(lt)
        result.append(_matched_lag(rt[rf] - widths(rt[rf]) / 2, det[refmask][rf],
                                   lt[lf] - widths(lt[lf]) / 2, det[laymask][lf], k)
                      if rf.any() and lf.any() else np.nan)
    return np.asarray(result)
