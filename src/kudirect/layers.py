"""Join sample-aligned layers and estimate lags from screened features.

The lag tests compare each layer with a reference layer. A lag change compares
the lags from two analyses with test_intervention(). The lag and lag-change tests use a margin
in the units of the time column. Matched detectability can additionally
require the lag or lag change to lie beyond that margin among matched features.
"""
import warnings

import numpy as np
import pandas as pd

from . import callcols as _callcols
from .core import _check_fdr, _check_n_boot

HALF = "half_peak_time"          # the half-peak time of the difference (core.half_peak_time), the time the lag tests read
MATCH_RATIO = 1.5          # matched="auto": the guard is used where the detectability of the layers differs beyond it


def _with_time(res, time_estimate):
    """Resolve the requested feature time and flag a change-point fallback.

    If half_peak_time is absent, derive it from the fitted difference statistics when
    available. Otherwise use divergence_change_point and activate the automatic matching guard.
    """
    if time_estimate != HALF or HALF in res.columns:
        return res, time_estimate, False
    g = res.attrs.get("difference_stats")
    if g is not None and "divergence_change_point" in res.columns and len(np.asarray(g["t"])) == len(res):
        from .core import half_peak_time
        res = res.copy()
        res[HALF] = np.where(np.isfinite(res["divergence_change_point"].to_numpy(float)), half_peak_time(g["t"], g["time_points"]), np.nan)
        return res, HALF, False
    warnings.warn("res has no column 'half_peak_time' and no difference statistics in attrs; "
                  "using divergence_change_point with the detectability guard when matched='auto'",
                  UserWarning, stacklevel=3)
    return res, "divergence_change_point", True


def _match_mode(matched):
    if isinstance(matched, str):
        if matched != "auto":
            raise ValueError('matched must be True, False or "auto"')
        return True, True
    return bool(matched), False


def _det_difference(d_ref, d_lay):
    """median log detectability of the layer minus that of the reference (NaN when a set is empty)"""
    return float(np.median(d_lay) - np.median(d_ref)) if len(d_ref) and len(d_lay) else np.nan


def join_layers(layers, id_col=None, min_present=0.7, check_cols=None):
    """Stack several layers measured in the same individuals into one matrix.

    layers      : dict name -> (matrix, meta). matrix is features x samples on a log scale, meta is
                  indexed by sample id and holds `id_col` and the design columns (group, time, ...).
    id_col      : column of each meta naming the individual (animal, participant, plant) a sample came from.
                  One sample per individual and layer.
    min_present : a feature is kept if it is non-missing in at least this share of its layer's samples.
    check_cols  : design columns that must agree across layers for the same individual (for example the
                  group and time columns). A disagreement raises ValueError. None skips the check.

    Returns (matrix, meta). The matrix has rows "layer:feature" and one column per individual kept; meta is
    indexed by the individual. `matrix.attrs["layer"]` maps each row to its layer.

    A batch column: the joint analysis is one fit of one matrix, so `test_intervention(matrix, meta, ..., batch_col=name)` takes
    the batch of each individual from this meta, which keeps the row of the first layer that lists the individual. Put
    the column in `check_cols` to require that the layers agree on it; a batch that differs between the layers of the
    same individual cannot be expressed in one joint fit, and each layer should then be analysed with its own batch_col.
    test_lag_between_layers, matched_layer_lag and test_lag_change read results of test_intervention() and take no batch_col themselves.
    """
    if id_col is None:
        raise ValueError("join_layers needs id_col, the column naming the individual")
    if len(layers) < 2:
        raise ValueError("join_layers needs at least two layers")
    Zs, metas, layer_of = [], [], []
    for name, (V, m) in layers.items():
        if id_col not in m.columns:
            raise ValueError(f"layer {name!r}: meta has no column {id_col!r}")
        V = V.apply(pd.to_numeric, errors="coerce")
        miss = [c for c in V.columns if c not in m.index]
        if miss:
            raise ValueError(f"layer {name!r}: {len(miss)} samples are missing from its meta, e.g. {miss[:3]}")
        Z = V.sub(V.mean(axis=1), axis=0).div(V.std(axis=1).replace(0, np.nan), axis=0)
        Z = Z.loc[Z.notna().sum(axis=1) >= min_present * Z.shape[1]]
        individuals = pd.Index(m.loc[Z.columns, id_col].astype(str))
        if individuals.has_duplicates:
            dup = individuals[individuals.duplicated()].unique()[:3].tolist()
            raise ValueError(f"layer {name!r}: more than one sample per individual, e.g. {dup}")
        Z.columns = individuals
        mk = m.loc[V.columns].copy()
        mk.index = pd.Index(mk[id_col].astype(str))
        mk = mk[~mk.index.duplicated()]
        Z.index = [f"{name}:{i}" for i in Z.index]
        Zs.append(Z); metas.append(mk); layer_of += [name] * len(Z)
    common = sorted(set.intersection(*[set(z.columns) for z in Zs]))
    if not common:
        raise ValueError("no individual is measured in every layer")
    if check_cols:
        for c in check_cols:
            vals = pd.concat([mk.loc[common, c].rename(i) for i, mk in enumerate(metas)], axis=1)
            bad = vals.index[vals.astype(str).nunique(axis=1) > 1]
            if len(bad):
                raise ValueError(f"column {c!r} disagrees across layers for individuals {list(bad[:3])}")
    meta = pd.concat(metas)
    meta = meta[~meta.index.duplicated()].loc[common]
    J = pd.concat([z[common] for z in Zs])
    J.attrs["layer"] = pd.Series(layer_of, index=J.index)
    return J, meta


def _grid(tables, time_estimate, times):
    """The sampled time points the estimated times sit on: `times`, else attrs["time_points"] of a test_intervention()
    result, else the distinct finite times in the tables, with a warning (a sampled time point no estimated time fell
    on is then missed and the interval before the next one is taken too wide)."""
    if times is not None:
        return np.unique(np.asarray(times, float))
    for r in tables:
        if r.attrs.get("time_points") is not None:
            return np.unique(np.asarray(r.attrs["time_points"], float))
    cols = [c for c in (time_estimate, "divergence_change_point", "onset_change_point", "first_difference_time") if c in tables[0].columns]
    v = np.unique(np.concatenate([r[c].to_numpy(float) for r in tables for c in cols if c in r.columns]))
    warnings.warn("res.attrs has no 'time_points' (a table read back from disk?); the sampling grid is read from the "
                  "change-point times in the table. Pass times= to set it.", stacklevel=3)
    return v[np.isfinite(v)]


def _widths(grid):
    """Width of the sampling interval that ends at each value; the first sampled time point gets the width of the
    first interval."""
    steps = np.diff(grid)
    first = steps[0] if len(steps) else 1.0

    def w(v):
        k = np.searchsorted(grid, np.asarray(v, float))
        return np.where(k <= 0, first, steps[np.clip(k - 1, 0, max(len(steps) - 1, 0))] if len(steps) else first)
    return w


def _sum_unif_cdf(x, a, b):
    """CDF at x of U(0, a) + U(0, b): a trapezoid on [0, a + b], a triangle when a = b."""
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    x = np.clip(x, 0.0, lo + hi)
    return np.where(x <= lo, x * x / (2 * lo * hi),
                    np.where(x <= hi, (2 * x - lo) / (2 * hi), 1 - (lo + hi - x) ** 2 / (2 * lo * hi)))


def _hl_interval(va, CA, vb, CB, w):
    """Hodges-Lehmann shift b - a with each time spread uniformly over the sampling interval that ends at it: the
    median over all pairs of t_b - t_a + U(0, w_a) - U(0, w_b), solved exactly on that smoothed distribution of the
    pairwise differences. CA and CB hold the counts of the values va and vb, one row per resample. Where the
    distribution function stays at one half over a stretch the midpoint of the stretch is returned."""
    va, vb = np.asarray(va, float), np.asarray(vb, float)
    CA, CB = np.atleast_2d(np.asarray(CA, float)), np.atleast_2d(np.asarray(CB, float))
    wa, wb = np.broadcast_arrays(w(va)[:, None], w(vb)[None, :])
    start = (vb[None, :] - va[:, None] - wb).ravel()             # t_b - w_b - t_a, the lower end of each pair
    wa, wb = wa.ravel(), wb.ravel()
    W = (CA[:, :, None] * CB[:, None, :]).reshape(len(CA), -1)
    tot = W.sum(1)
    out = np.full(len(W), np.nan)
    ok = tot > 0
    if not ok.any():
        return out
    W, half = W[ok], 0.5 * tot[ok]
    eps = 1e-9 * half

    def search(up):
        lo = np.full(len(W), start.min()); hi = np.full(len(W), (start + wa + wb).max())
        for _ in range(64):
            m = 0.5 * (lo + hi)
            g = (W * _sum_unif_cdf(m[:, None] - start[None, :], wa, wb)).sum(1)
            right = g <= half + eps if up else g < half - eps
            lo, hi = np.where(right, m, lo), np.where(right, hi, m)
        return 0.5 * (lo + hi)
    out[ok] = 0.5 * (search(False) + search(True))
    return out


def _value_counts(t):
    t = np.asarray(t, float)
    return np.unique(t[np.isfinite(t)], return_counts=True)


def _interval(w, times, margin):
    """The margin of the lag tests: `margin`, or the widest sampling interval that ends at any of the compared
    times `times` (w from _widths). A smoothed lag beyond it implies a positive lag wherever in its interval
    each change began, because each pairwise difference moves by less than the wider of its two intervals."""
    if margin is not None:
        return float(margin)
    t = np.asarray(times, float)
    t = t[np.isfinite(t)]
    return float(np.max(w(t))) if t.size else np.nan


def _directional(draws, m):
    """+1-corrected bootstrap P values of lag > m and of lag < -m, and the TOST P of |lag| < m."""
    d = np.asarray(draws, float)
    d = d[np.isfinite(d)]
    B = d.size
    if B == 0:
        return np.nan, np.nan, np.nan
    # a draw exactly on the margin counts for the null of each test, which includes the margin
    return ((np.sum(d <= m) + 1) / (B + 1), (np.sum(d >= -m) + 1) / (B + 1),
            max((np.sum(d <= -m) + 1) / (B + 1), (np.sum(d >= m) + 1) / (B + 1)))


P_RULES = ("directional", "double")


def _far(draws, est, m):
    """Bootstrap shares of draws more than 2m below and more than 2m above the estimate (p_rule="directional").

    H0 |lag| <= m has two boundaries 2m apart. At the boundary lag = m the test of "lag > m" rejects with probability
    alpha, and the test of "lag < -m" rejects only if the estimate falls more than 2m below the truth; so the union of
    the two one-sided tests has size alpha + P(error beyond 2m), not 2 alpha. The share of draws that far from the
    estimate is added to the one-sided P in place of doubling it (doubling is the bound for an estimate so wide that
    both boundaries are reached with the same probability)."""
    d = np.asarray(draws, float)
    d = d[np.isfinite(d)]
    if d.size == 0 or not np.isfinite(est):
        return 1.0, 1.0
    return float(np.sum(d <= est - 2 * m)) / (d.size + 1), float(np.sum(d >= est + 2 * m)) / (d.size + 1)


def _beyond(parts, m, p_rule):
    """P beyond the margin and its direction from the parts of an intersection-union test. Each part is (one-sided P
    up, one-sided P down, draws, estimate). "double": twice the smaller of the two directions;
    "directional": per part the one-sided P plus the far share of _far, the larger over the parts in each direction,
    then the smaller direction."""
    ups, dns = [], []
    for p_up, p_dn, draws, est in parts:
        if p_rule == "directional" and draws is not None:
            f_up, f_dn = _far(draws, est, m)
            p_up, p_dn = p_up + f_up, p_dn + f_dn
        ups.append(p_up); dns.append(p_dn)
    p_up, p_dn = max(ups), max(dns)
    mult = 2.0 if p_rule == "double" else 1.0
    return float(min(1.0, mult * min(p_up, p_dn))), (1.0 if p_up <= p_dn else -1.0)


def _matched_lag(t_ref, d_ref, t_lay, d_lay, k):
    """Matched lag: mean over layer features of (its time - mean time of its k reference features nearest in
    detectability). The k nearest lie in a window of 2k around the layer feature's place in the sorted reference."""
    o = np.argsort(d_ref, kind="stable")
    ds, ts = d_ref[o], t_ref[o]
    n = len(ds)
    kk = min(k, n)
    if n <= 2 * kk:
        cand = np.broadcast_to(np.arange(n), (len(d_lay), n))
    else:
        pos = np.searchsorted(ds, d_lay)
        s = np.clip(pos - kk, 0, n - 2 * kk)
        cand = s[:, None] + np.arange(2 * kk)[None, :]
    near = np.take_along_axis(cand, np.argsort(np.abs(ds[cand] - d_lay[:, None]), axis=1, kind="stable")[:, :kk],
                              axis=1)
    return float(np.mean(t_lay - ts[near].mean(axis=1)))


def _matched_draws(t_ref, d_ref, t_lay, d_lay, k, n_boot, rng):
    """The matched lag on `n_boot` resamples of BOTH feature sets. Each set is put in the order of its values
    first, so that the resamples do not depend on the order of the rows of `res`."""
    o, u = np.lexsort((d_ref, t_ref)), np.lexsort((d_lay, t_lay))
    t_ref, d_ref, t_lay, d_lay = t_ref[o], d_ref[o], t_lay[u], d_lay[u]
    out = np.empty(n_boot)
    for b in range(n_boot):
        i = rng.integers(0, len(t_ref), len(t_ref))
        j = rng.integers(0, len(t_lay), len(t_lay))
        out[b] = _matched_lag(t_ref[i], d_ref[i], t_lay[j], d_lay[j], k)
    return out


def _lag_calls(out, alpha):
    """BH across layers of the P value beyond the margin, and the call column."""
    from .ebayes import bh
    sign = out.pop("_sign").to_numpy(float)
    out["lag_q"] = bh(out["lag_p"].to_numpy(float)) if len(out) else []
    qb = out["lag_q"].to_numpy(float)
    out["lag_call"] = np.where(~np.isfinite(qb), "not tested",
                      np.where(qb < alpha, np.where(sign > 0, "lag", "lead"), "not significant")).astype(object)
    return out


def _test_lag_between_layers(res, reference_layer, layer=None, time_estimate="half_peak_time", n_boot=300,
                             ci=0.95, seed=0, fdr=None, times=None, margin=None, alpha=None, min_features=10,
              matched="auto", k=5, p_rule="directional", match_ratio=MATCH_RATIO, resampling="features", n_needed=False):
    """Lag of every layer behind `reference_layer` in one joint analysis.

    resampling : "features" resamples feature times; "samples" resamples samples
                 jointly across features and layers, or whole subjects within group
                 when subject_col was supplied. The screen, standard errors and
                 detectability are conditional on the original fit. In-memory
                 sample data are required for "samples".

    res       : output of test_intervention() on a join_layers() matrix.
    reference_layer : the layer the others are dated against (for example "layer_1").
    layer     : Series mapping rows of `res` to layers. None reads the "layer:" prefix of the row names.
    time_estimate : "half_peak_time" (half-peak time, default), "divergence_change_point" (change point), or
                "first_difference_time" (first confirmed time point; this estimate needs resampling="features").
    times     : the sampled time points; None reads res.attrs["time_points"] (see _grid).
    n_boot, seed, ci : number of resamples, seed of the generator of each layer, level of the interval of the lag.
    fdr       : Benjamini-Hochberg level for screening the features of `res` (None: the level of `res`).
    alpha     : level of the lag call, applied to the BH q across layers (None: fdr).
    margin    : margin of the lag test in the units of the time column (None: one sampling interval, see below).
    min_features : the fewest screened features with a time in the layer and in the reference for a tested lag.
    matched, k, match_ratio : the guard of matched detectability (below); k reference features are matched to each
                feature of the layer.
    p_rule    : "directional" or "double", the P value of the test against the margin (below).
    n_needed  : False, True, "up" or "down": the replicates needed for an unresolved lag call (`lag_n_needed` with
                `_normal` and `_reason`, kudirect._replicates.add_lag).

    Time estimates and matched detectability. The change point divergence_change_point begins on a time point whose
    own standardised difference exceeds a fixed value, so it comes later the weaker a feature is, and a
    layer of weaker features can be dated later for that reason. The half-peak time (core.half_peak_time) is read on each
    feature's own scale and does not have this dependence. `matched="auto"` (default) keeps the guard of matched
    detectability only where it can matter: where the medians of max_abs_difference / residual_sd of the two screened
    feature sets differ by more than the factor `match_ratio` (1.5). matched=True always uses the guard, matched=False
    never. `lag_detectability_ratio` returns that ratio (layer over reference) and `lag_matched` whether the guard
    entered the P value. A result without the column half_peak_time takes it from attrs["difference_stats"]; a table
    without both falls back to divergence_change_point with the guard when matched="auto", with a warning.

    The lag is the Hodges-Lehmann shift, the median of (time in the layer - time in the reference) over all
    pairs of screened features, each time spread uniformly over the sampling interval that ends at it. Its `ci`
    interval comes from `n_boot` resamples (of each layer's features with resampling="features", of the samples with
    resampling="samples"). Each layer uses a
    generator seeded with `seed`. Returns one row per layer: layer, n_features, lag, lag_lo, lag_hi (`lag`, `lag_lo` and
    `lag_hi` are in the units of the time column).

    Test of the lag against a margin of one sampling interval (`margin`; None = the widest
    sampling interval that ends at any of the compared times, returned as `lag_margin`, so that a lag beyond it
    is positive wherever in its interval each change began). `lag_p` is a one-sided test that the lag lies beyond the
    margin (H0 |lag| <= margin) in the direction of the smaller P, +1 corrected, a draw on the margin counting for the
    null: with p_rule="directional" that P plus the share of draws more than two margins from the estimate on the
    far side (_far), with p_rule="double" twice that P. With `matched` (default) it is an
    intersection-union test: in each direction the larger of the P of this lag (the resamples above) and the P of the
    lag at matched detectability (matched_layer_lag with `k`, both feature sets resampled `n_boot` times after the
    draws above), so that a layer dated later only because its features are weaker or noisier is not called lagging.
    `lag_q` is its BH q across the layers of the analysis, and `lag_call` reads it at `alpha` (None = the fdr of the
    analysis): "lag" (later than the reference by more than the margin), "lead" (earlier by more than the margin), "not
    significant", or "not tested" when the layer or the reference has fewer than `min_features` screened features with
    a time (with fewer, the resampled lag is too coarse and a few weak features give false calls).
    `lag_equivalence_p` is the two one-sided tests that the lag lies within the margin (H0 |lag| >= margin). It is
    returned without a q value and is not read into `lag_call`: the lag among screened features is shrunk toward zero
    when only part of the later layer is detected (late changes have few sampled time points left), so the two
    one-sided tests can show "no lag" where the true lag is one sampling interval. `n_reference_features` is the
    number of reference features used.
    """
    if resampling not in ("samples", "features"):
        raise ValueError("resampling must be 'samples' or 'features'")
    _check_n_boot(n_boot)
    matched, auto = _match_mode(matched)
    res, time_estimate, fell_back = _with_time(res, time_estimate)
    if fell_back:
        auto = False                      # use the matching guard when matched="auto"
    if time_estimate not in res.columns:
        raise ValueError(f"res has no column {time_estimate!r}; run test_intervention() with timing='change_point'")
    if p_rule not in P_RULES:
        raise ValueError(f"p_rule must be one of {P_RULES}")
    if layer is None:
        layer = pd.Series([str(i).split(":", 1)[0] for i in res.index], index=res.index)
    layer = layer.reindex(res.index)
    grid = _grid([res], time_estimate, times)
    w = _widths(grid)
    for name_, value_ in (("fdr", fdr), ("alpha", alpha)):        # a level is a number between 0 and 1
        if value_ is not None:
            _check_fdr(value_, name_)
    _check_reference_layer(reference_layer, layer)
    if alpha is None:
        alpha = res.attrs.get("fdr", 0.05) if fdr is None else fdr
    screened = _screened(res, time_estimate, fdr)
    va, ca = _value_counts(res.loc[screened & (layer == reference_layer), time_estimate])
    if matched and not {"max_abs_difference", "residual_sd"} <= set(res.columns):
        warnings.warn("res has no max_abs_difference or residual_sd column; the lag test uses the Hodges-Lehmann lag alone",
                      stacklevel=2)
        matched = False
    if matched:
        t_all = res[time_estimate].to_numpy(float)
        mid = np.where(np.isfinite(t_all), t_all - w(np.nan_to_num(t_all)) / 2, np.nan)
        with np.errstate(divide="ignore", invalid="ignore"):
            det = np.log(np.abs(res["max_abs_difference"].to_numpy(float)) / res["residual_sd"].to_numpy(float))
        okd = np.isfinite(det)
        rmask = (screened & (layer == reference_layer)).to_numpy() & okd
    sample_draws = None
    if resampling == "samples":
        from ._lag_samples import sample_times, lag_draws, matched_draws
        sample_draws = sample_times(res, time_estimate, n_boot, seed)

    projection_draws = {}
    nan_tests = dict(lag_p=np.nan, lag_equivalence_p=np.nan, _sign=np.nan)
    rows = []
    for name in pd.unique(layer):
        if name == reference_layer:
            continue
        vb, cb = _value_counts(res.loc[screened & (layer == name), time_estimate])
        difference, use = np.nan, matched
        if matched:
            lmask = (screened & (layer == name)).to_numpy() & okd
            difference = _det_difference(det[rmask], det[lmask])
            # "auto": the guard only where the detectability of the two sets differs beyond match_ratio (or is unknown)
            use = (not auto) or not (abs(difference) <= np.log(match_ratio))
        if ca.sum() == 0 or cb.sum() == 0:     # no screened feature on one side: no lag
            rows.append(dict(layer=name, n_features=int(cb.sum()), lag=np.nan, lag_lo=np.nan, lag_hi=np.nan,
                             n_reference_features=int(ca.sum()), lag_margin=np.nan, lag_detectability_ratio=float(np.exp(difference)),
                             lag_matched=False, **nan_tests))
            continue
        rng = np.random.default_rng(seed)
        est = float(_hl_interval(va, ca, vb, cb, w)[0])
        if sample_draws is None:
            bs = _hl_interval(va, rng.multinomial(int(ca.sum()), ca / ca.sum(), size=n_boot),
                              vb, rng.multinomial(int(cb.sum()), cb / cb.sum(), size=n_boot), w)
        else:
            bs = lag_draws(sample_draws, (screened & (layer == reference_layer)).to_numpy(),
                           (screened & (layer == name)).to_numpy(), res.attrs["difference_stats"]["time_points"], w)
        tests = dict(nan_tests)
        m = _interval(w, np.r_[va, vb], margin)
        if min(ca.sum(), cb.sum()) >= min_features:
            p_up, p_dn, pt_ = _directional(bs, m)
            parts = [(p_up, p_dn, bs, est)]
            if use:
                if rmask.sum() and lmask.sum():
                    if sample_draws is None:
                        mb = _matched_draws(mid[rmask], det[rmask], mid[lmask], det[lmask], k, n_boot, rng)
                    else:
                        mb = matched_draws(sample_draws, rmask, lmask, det, w, k)
                    q_up, q_dn, _ = _directional(mb, m)
                    parts.append((q_up, q_dn, mb, _matched_lag(mid[rmask], det[rmask], mid[lmask], det[lmask], k)))
                else:
                    parts.append((1.0, 1.0, None, np.nan))
            # p_rule "double": twice the smaller one-sided P; "directional": see _far
            pb_, sg_ = _beyond(parts, m, p_rule)
            tests = dict(lag_p=pb_, lag_equivalence_p=float(pt_), _sign=sg_)
            if n_needed is not False:
                projection_draws[len(rows)] = [(draw, centre) for _, _, draw, centre in parts]
        rows.append(dict(layer=name, n_features=int(cb.sum()), lag=est,
                         lag_lo=float(np.quantile(bs, (1 - ci) / 2)), lag_hi=float(np.quantile(bs, (1 + ci) / 2)),
                         n_reference_features=int(ca.sum()), lag_margin=m, lag_detectability_ratio=float(np.exp(difference)),
                         lag_matched=bool(use and min(ca.sum(), cb.sum()) >= min_features), **tests))
    out = pd.DataFrame(rows, columns=["layer", "n_features", "lag", "lag_lo", "lag_hi", "n_reference_features", "lag_margin",
                                      "lag_detectability_ratio", "lag_matched", "lag_p", "lag_equivalence_p", "_sign"])
    out = _lag_calls(out, alpha)
    out.attrs.update(reference_layer=reference_layer, time_estimate=time_estimate, ci=ci, seed=seed, margin=margin, alpha=alpha,
                     min_features=min_features, matched="auto" if auto else matched, k=k, p_rule=p_rule,
                     match_ratio=match_ratio, time_fallback=fell_back)
    out.attrs["pool_variance"] = res.attrs.get("pool_variance", "unknown")
    if resampling == "samples":
        out.attrs["resampling"] = "samples"
    # the reason of a "not tested" layer
    nf, nr = out["n_features"].to_numpy(), out["n_reference_features"].to_numpy()
    out.insert(out.columns.get_loc("lag_call"), "lag_reason", np.where(out["lag_call"] == "not tested", np.where(
        (nf == 0) | (nr == 0), "no screened feature with a time in the layer or the reference",
        np.where(np.minimum(nf, nr) < min_features, f"fewer than {min_features} screened features with a time in the "
                 "layer or the reference", "no lag estimated")), "").astype(object))
    if n_needed is not False:
        from ._replicates import add_lag, design_counts

        if sample_draws is None:
            out = add_lag(out, n_needed, projection_draws, None, p_rule, alpha,
                          unavailable="feature resampling: the spread of the draws comes from the features, not from "
                                      "the replicates, and does not shrink with n")
        else:
            data = res.attrs["lag_sample_data"]
            counts = design_counts(data.groups, data.times, res.attrs["difference_stats"]["time_points"],
                                   data.control, data.intervention, data.subjects)
            out = add_lag(out, n_needed, projection_draws, counts, p_rule, alpha)
    return out


def _check_reference_layer(reference_layer, layer, of="res"):
    """the reference layer is one of the layer labels."""
    present = list(pd.unique(layer.dropna()))
    if not any(reference_layer == x for x in present):
        raise ValueError(f"reference_layer {reference_layer!r} is not among the layer labels of {of} "
                         f"({', '.join(repr(x) for x in present[:12])}{', ...' if len(present) > 12 else ''})")


def _layer_of(res, layer):
    if layer is None:
        layer = pd.Series([str(i).split(":", 1)[0] for i in res.index], index=res.index)
    return layer.reindex(res.index)


def _screened(res, time_estimate, fdr=None):
    """Select screened features with finite estimates of the requested time.

    Use divergence_screen_q at fdr, which defaults to the level in res.attrs. A table without
    divergence_screen_q uses the features with the call "divergence" (divergence_call) and emits a warning.
    """
    t = np.isfinite(res[time_estimate].to_numpy(float))
    if "divergence_screen_q" in res.columns:
        if fdr is None:
            fdr = res.attrs.get("fdr")
            if fdr is None:
                warnings.warn("res.attrs has no 'fdr' (a table read back from disk?); the lag uses "
                              "divergence_screen_q < 0.05. Pass fdr= to set it.", stacklevel=3)
                fdr = 0.05
        q = res["divergence_screen_q"].to_numpy(float)
        return pd.Series((q < float(fdr)) & t, index=res.index)
    warnings.warn("res has no divergence_screen_q column; the lag reads the features whose divergence_call is "
                  "'divergence'", stacklevel=3)
    return pd.Series((res["divergence_call"] == "divergence").to_numpy() & t, index=res.index)


def matched_layer_lag(res, reference_layer, layer=None, time_estimate="divergence_change_point", k=5, n_boot=2000, ci=0.95, seed=0, fdr=None,
                      times=None, margin=None, alpha=None, min_features=10):
    """Lag of every layer behind `reference_layer` at matched detectability, in one joint analysis.

    A layer whose features are weaker or noisier than the reference is dated later for that reason alone.
    Each screened feature of the layer is matched, with replacement, to the `k` screened reference
    features nearest in log detectability, log(max_abs_difference / residual_sd). The matched lag is the mean over the
    layer's features of (its time - the mean time of its matches), and its `ci` interval comes from
    `n_boot` resamples of the layer's features. One generator seeded with `seed` per layer. Each time is the
    midpoint of the sampling interval that ends at it (the mean of the uniform spread of test_lag_between_layers;
    on an even grid the same lag as with the sampled time points themselves).
    Returns one row per layer: layer, n_features, lag, lag_lo, lag_hi (in the units of the time column, as in test_lag_between_layers).

    Test of the matched lag, as in test_lag_between_layers: `lag_p` (H0 |lag| <= margin, one sampling
    interval by default), its BH q `lag_q` across layers, `lag_call` ("lag", "lead", "not significant", "not
    tested" below `min_features` features on either side), `lag_margin` and `lag_equivalence_p` (no q, not read into the
    call; see test_lag_between_layers). The P values come from `n_boot` resamples of BOTH feature sets with the matches
    redone in each, drawn after the resamples of the interval, which resample the layer's features alone; features with
    a non-finite detectability are left out of the test draws. `n_reference_features` is the number of reference features.
    """
    for c in (time_estimate, "max_abs_difference", "residual_sd"):
        if c not in res.columns:
            raise ValueError(f"res has no column {c!r}")
    _check_n_boot(n_boot)
    layer = _layer_of(res, layer)
    grid = _grid([res], time_estimate, times)
    w = _widths(grid)
    for name_, value_ in (("fdr", fdr), ("alpha", alpha)):        # a level is a number between 0 and 1
        if value_ is not None:
            _check_fdr(value_, name_)
    if alpha is None:
        alpha = res.attrs.get("fdr", 0.05) if fdr is None else fdr
    screened = _screened(res, time_estimate, fdr)
    with np.errstate(divide="ignore", invalid="ignore"):
        det = np.log(np.abs(res["max_abs_difference"].to_numpy(float)) / res["residual_sd"].to_numpy(float))
    det = pd.Series(det, index=res.index)
    t_all = res[time_estimate].to_numpy(float)
    mid = pd.Series(np.where(np.isfinite(t_all), t_all - w(np.nan_to_num(t_all)) / 2, np.nan), index=res.index)
    in_reference = screened & (layer == reference_layer)
    rd, rt = det[in_reference].to_numpy(), mid[in_reference].to_numpy(float)
    rows = []
    for name in pd.unique(layer):
        if name == reference_layer:
            continue
        m = screened & (layer == name)
        gd, gt = det[m].to_numpy(), mid[m].to_numpy(float)
        if len(gd) == 0 or len(rd) == 0:        # no screened feature on one side: no lag, as in test_lag_between_layers
            # n_features counts the layer's screened features even when the reference has none (as in test_lag_between_layers)
            rows.append(dict(layer=name, n_features=len(gd), lag=np.nan, lag_lo=np.nan, lag_hi=np.nan, n_reference_features=len(rd),
                             lag_margin=np.nan, lag_p=np.nan, lag_equivalence_p=np.nan, _sign=np.nan))
            continue
        diffs = np.empty(len(gd))
        for i in range(len(gd)):
            nn = np.argsort(np.abs(rd - gd[i]), kind="stable")[:k]
            diffs[i] = gt[i] - rt[nn].mean()
        rng = np.random.default_rng(seed)
        ds_ = np.sort(diffs)                    # in value order, so that the resamples do not depend on the row order
        bs = [ds_[rng.integers(0, len(ds_), len(ds_))].mean() for _ in range(n_boot)]
        tests = dict(lag_p=np.nan, lag_equivalence_p=np.nan, _sign=np.nan)
        mg = _interval(w, np.r_[t_all[in_reference.to_numpy()], t_all[m.to_numpy()]], margin)
        fr, fg = np.isfinite(rd), np.isfinite(gd)
        if min(fr.sum(), fg.sum()) >= max(min_features, 1):
            mb = _matched_draws(rt[fr], rd[fr], gt[fg], gd[fg], k, n_boot, rng)
            p_up, p_dn, pt_ = _directional(mb, mg)
            # twice the smaller one-sided P: a conservative correction of the bootstrap at the margin
            tests = dict(lag_p=float(min(1.0, 2.0 * min(p_up, p_dn))), lag_equivalence_p=float(pt_),
                         _sign=1.0 if p_up <= p_dn else -1.0)
        rows.append(dict(layer=name, n_features=len(gd), lag=float(diffs.mean()),
                         lag_lo=float(np.quantile(bs, (1 - ci) / 2)), lag_hi=float(np.quantile(bs, (1 + ci) / 2)),
                         n_reference_features=len(rd), lag_margin=mg, **tests))
    out = pd.DataFrame(rows, columns=["layer", "n_features", "lag", "lag_lo", "lag_hi", "n_reference_features", "lag_margin",
                                      "lag_p", "lag_equivalence_p", "_sign"])
    out = _lag_calls(out, alpha)
    out.attrs.update(reference_layer=reference_layer, time_estimate=time_estimate, k=k, ci=ci, seed=seed, margin=margin, alpha=alpha,
                     min_features=min_features)
    return out


def _test_lag_change(res_a, res_b, reference_layer, layer_a=None, layer_b=None, time_estimate="half_peak_time", margin=None,
                   n_boot=2000, alpha=None, seed=20261012, fdr=None, times=None, min_features=10, matched="auto", k=5,
                   p_rule="directional", match_ratio=MATCH_RATIO, resampling="features", n_needed=False):
    """Change of the lag behind `reference_layer` between two joint analyses (b minus a), for example two genotypes.

    a and b are the two analyses: `res_a` is the result of test_intervention() on the join_layers() matrix of the
    second control and `res_b` that of the second intervention (the command `kudirect lag-change` passes them in this
    order). `layer_a` and `layer_b` map the rows of `res_a` and `res_b` to layers (None: the "layer:" prefix of the row
    names), `lag_a` and `lag_b` are the lags of the two analyses, and the change of the lag is `lag_difference` =
    lag_b - lag_a.

    n_needed : False (default), True, "up" or "down". Appends `lag_changed_n_needed` (toward "lag changed",
    "up" a larger lag in analysis b) and `lag_unchanged_n_needed` (toward "lag unchanged*"), each with
    `_n_needed_normal` and `_n_needed_reason`, for layers whose lag_changed_call is "not significant"
    (kudirect._replicates.add_lag_change). Each analysis's draws are moved about its own lag as
    L + sqrt(n_obs / n) (D - L), n_obs the harmonic mean of that analysis's group sizes; feature resampling gives NaN
    with the reason (its draws do not shrink with replicates).

    resampling="samples" uses independent sample draws for the two analyses,
    shared across their layers, conditional on the original feature screens,
    standard errors and detectability. Whole subjects are drawn within group
    when subject_col was supplied. "features" resamples feature times only.
    Overlapping subjects between analyses are not treated as paired.

    Each lag is the Hodges-Lehmann shift of test_lag_between_layers, over all pairs of screened features with each time spread
    uniformly over its sampling interval. The reference and layer feature sets of each analysis are resampled
    independently `n_boot` times, both lags recomputed exactly and the change of the lag taken. "lag unchanged*": a
    two-one-sided test against `margin`, both one-sided P values below `alpha`; it has no q value.
    "lag changed": a one-sided test that the change of the lag lies beyond the margin in one direction, its BH q below
    `alpha` (the same level as each of the two one-sided tests). One generator seeded with `seed` per layer.
    Returns one row per layer: layer, lag_a, lag_b, lag_difference, lag_difference_lo, lag_difference_hi (95%
    percentile interval), lag_unchanged_lower_p, lag_unchanged_upper_p (the two one-sided P values that the change of
    the lag lies within the margin), lag_unchanged_p (the larger of the two), and three P values of a changed lag:
    lag_changed_p (the test beyond the margin with the guard of matched detectability; it decides the call through
    lag_changed_q), lag_changed_unguarded_p (the one-sided P beyond the margin in the smaller direction, without the
    guard of matched detectability) and lag_difference_p (the two-sided P value of the change of the lag against zero,
    without a margin and without the guard: twice the smaller share of draws at or beyond zero on either side, +1
    corrected);
    lag_a, lag_b, lag_difference, lag_difference_lo and lag_difference_hi are in the
    units of the time column. `margin` is in the units of the time column; None (default) takes the rule
    of test_lag_between_layers, the widest sampling interval that ends at any time of the four compared feature sets,
    each analysis on its own grid, returned per layer as `lag_margin` (one sampling interval). `alpha` None (default)
    is `fdr`, or else the fdr of the analyses read from res.attrs (the smaller one,
    with a warning, when the two analyses differ; 0.05 when neither has it), as in test_lag_between_layers. `times`: the
    sampled time points shared by both analyses, or a pair (time points of a, time points of b) when the two analyses
    kept different sampled time points; None reads each analysis's attrs["time_points"] (each analysis on its own grid,
    so a time is spread over the interval its own analysis sampled).

    Descriptive outputs: the call "lag unchanged*", lag estimates and nominal
    intervals, and the unadjusted lag_unchanged_p and lag_changed_unguarded_p. The margin test with BH adjustment is
    reported in lag_changed_p, lag_changed_q and the call "lag changed".

    The estimated lags, and with them their change,
    are biased: the change of the lag estimated from the screened features is smaller than the true change, partly
    because of which features are detected and partly because of the error of the estimated times. The bias cannot be
    read from the data, so with many features per layer the two one-sided tests can give "unchanged" for layers whose
    lag changed by the margin.
    The error-controlled call of `lag_changed_call` is "lag changed" when `lag_changed_q` (BH across layers of
    `lag_changed_p`) is below `alpha`, "not significant", or "not tested" when any of the four feature sets has fewer
    than `min_features` features (`n_features_min`, the size of the smallest of the four sets). `lag_changed_p` is the
    smaller one-sided P beyond the margin (H0 |change of the lag| <= margin), a draw on the margin counted for the
    null: with p_rule="directional" (default) plus the share of draws more than two margins from the estimate on the
    far side, with p_rule="double" twice that P. The unadjusted lag_changed_unguarded_p counts a draw
    on the margin against the null and has no guard of matched detectability, so it can lie below `alpha` where the
    call, which reads the BH q, is not "lag changed".

    Matched detectability. With `matched` (default) `lag_changed_p` is an intersection-union test, the guard
    of test_lag_between_layers: in each direction it is the larger of the P of the change of the lag (the resamples
    above) and the P of the change of the lag at matched detectability, each lag as in matched_layer_lag (the mean
    over the screened layer features of the time minus the mean time of the `k` screened reference features nearest
    in log(max_abs_difference / residual_sd), each time at the middle of the sampling interval that ends at it; features
    with a non-finite detectability left out), with both feature sets of each analysis resampled `n_boot` times after
    the draws above. A change of the lag that comes only from features of the layer that are weaker or noisier, against
    those of the reference, in one analysis than in the other is then not called. The test does not ask that either
    lag be called by test_lag_between_layers: two lags within the margin whose change lies beyond it can give
    "lag changed".
    matched=False gives the test of the Hodges-Lehmann lags alone, and a result without the columns max_abs_difference
    and residual_sd falls back to it with a warning. Only `lag_changed_p` and the columns read from it (`lag_changed_q`,
    `lag_changed_call`) depend on `matched`.

    The call "lag unchanged*" shows the two one-sided tests as their own call: only when the test of a changed lag
    is "not significant" and `lag_unchanged_p` is below
    `alpha` (strict). The asterisk marks an exploratory call. The lag of the detected features
    shrinks toward zero (above), so the two one-sided tests give "unchanged" too often when the lag did change. It
    has no q value; it is read only where the change of the lag was tested, so it follows the feature-count rule of
    that test (`min_features`).

    The time and matching guard follow test_lag_between_layers. `time_estimate` is "half_peak_time" by default, the
    half-peak time of the difference, which does not come later for weaker features as the change point
    divergence_change_point does. `matched="auto"` (default) uses the
    guard only where the detectability of the layer against the reference changes between the two
    analyses: where the ratio of the medians of max_abs_difference / residual_sd (layer over reference) differs between
    the analyses by more than the factor `match_ratio` (1.5); matched=True always, matched=False never.
    `lag_detectability_ratio_change` returns
    that factor (analysis b over a) and `lag_matched` whether the guard entered `lag_changed_p`. A result without the
    column half_peak_time takes it from attrs["difference_stats"]; when either table has neither, both analyses fall
    back to divergence_change_point with the guard when matched="auto", with a warning.

    `lag_changed_call` holds the four calls of the paper's table: "lag changed" and "not tested" from the test of a
    changed lag, "lag unchanged*" from the two one-sided tests, and "not significant" otherwise.
    """
    if resampling not in ("samples", "features"):
        raise ValueError("resampling must be 'samples' or 'features'")
    _check_n_boot(n_boot)
    matched, auto = _match_mode(matched)
    wa, wb = _with_time(res_a, time_estimate), _with_time(res_b, time_estimate)
    fell_back = wa[2] or wb[2]
    if fell_back:
        time_estimate, auto = "divergence_change_point", False   # use the matching guard when matched="auto"
    else:
        res_a, res_b = wa[0], wb[0]
    tables = [res_a, res_b]
    if p_rule not in P_RULES:
        raise ValueError(f"p_rule must be one of {P_RULES}")
    for tag, res in zip("ab", tables):
        if time_estimate not in res.columns:
            raise ValueError(f"res_{tag} has no column {time_estimate!r}")
    if matched and not all({"max_abs_difference", "residual_sd"} <= set(r.columns) for r in tables):
        warnings.warn("res_a or res_b has no max_abs_difference or residual_sd column; the lag change test uses the "
                      "Hodges-Lehmann lags alone", stacklevel=2)
        matched = False
    for name_, value_ in (("fdr", fdr), ("alpha", alpha)):        # a level is a number between 0 and 1
        if value_ is not None:
            _check_fdr(value_, name_)
    for tag, res, lay in (("a", res_a, layer_a), ("b", res_b, layer_b)):
        _check_reference_layer(reference_layer, _layer_of(res, lay), f"res_{tag}")
    if alpha is None:
        alpha = fdr
        if alpha is None:
            levels = [r.attrs["fdr"] for r in tables if r.attrs.get("fdr") is not None]
            if len(set(levels)) > 1:
                warnings.warn(f"test_lag_change: the two analyses were made at different fdr {levels}; alpha is the "
                              "smaller. Pass alpha= or fdr= to set it.", UserWarning, stacklevel=2)
            alpha = float(min(levels)) if levels else 0.05
    pair = times is not None and len(times) == 2 and all(np.ndim(g) == 1 for g in times)
    ws = {tag: _widths(_grid([res], time_estimate, g))
          for tag, res, g in zip("ab", tables, times if pair else (times, times))}
    sample_draws, sample_masks, sample_det, sample_grids = {}, {}, {}, {}
    if resampling == "samples":
        from ._lag_samples import sample_times, lag_draws, matched_draws
        child_seeds = np.random.SeedSequence(seed).spawn(2)
        for tag, res in zip("ab", tables):
            sample_draws[tag] = sample_times(res, time_estimate, n_boot, child_seeds["ab".index(tag)])
    sets, match = {}, {}
    for tag, res, lay in (("a", res_a, layer_a), ("b", res_b, layer_b)):
        lay = _layer_of(res, lay)
        s = _screened(res, time_estimate, fdr)
        t = res[time_estimate].to_numpy(float)
        if sample_draws:
            sample_masks[tag] = {name: (s & (lay == name)).to_numpy() for name in pd.unique(lay)}
            sample_grids[tag] = res.attrs["difference_stats"]["time_points"]
        sets[tag] = {name: _value_counts(t[(s & (lay == name)).to_numpy()]) for name in pd.unique(lay)}
        if matched:
            # the matched part, as in test_lag_between_layers: each time at the middle of the sampling interval that ends at it, and
            # the detectability log(max_abs_difference / residual_sd) of the screened features with a finite detectability
            mid = np.where(np.isfinite(t), t - ws[tag](np.nan_to_num(t)) / 2, np.nan)
            with np.errstate(divide="ignore", invalid="ignore"):
                det = np.log(np.abs(res["max_abs_difference"].to_numpy(float)) / res["residual_sd"].to_numpy(float))
            sample_det[tag] = det
            keep = s.to_numpy() & np.isfinite(det)
            match[tag] = {name: (mid[keep & (lay == name).to_numpy()], det[keep & (lay == name).to_numpy()])
                          for name in pd.unique(lay)}
    rows, projection = [], {}
    for name in [n for n in sets["a"] if n != reference_layer and n in sets["b"]]:
        vc = {tag: (sets[tag][reference_layer], sets[tag][name]) for tag in ("a", "b")}
        point = {tag: (float(_hl_interval(va, ca, vb, cb, ws[tag])[0]) if ca.sum() and cb.sum() else np.nan)
                 for tag, ((va, ca), (vb, cb)) in vc.items()}
        if any(c.sum() == 0 for (r, l) in vc.values() for c in (r[1], l[1])):
            # a layer or the reference without a screened feature in one analysis: no lag to compare
            rows.append(dict(layer=name, lag_a=point["a"], lag_b=point["b"], lag_difference=np.nan, lag_difference_lo=np.nan,
                             lag_difference_hi=np.nan, lag_unchanged_lower_p=np.nan, lag_unchanged_upper_p=np.nan, lag_unchanged_p=np.nan, lag_changed_unguarded_p=np.nan,
                             lag_difference_p=np.nan, lag_margin=np.nan,
                             n_features_min=int(min(c.sum() for (r, l) in vc.values() for c in (r[1], l[1]))),
                             lag_changed_p=np.nan, lag_detectability_ratio_change=np.nan, lag_matched=False))
            continue
        rng = np.random.default_rng(seed)
        lags = {}
        for tag in ("a", "b"):
            (va, ca), (vb, cb) = vc[tag]
            if sample_draws:
                lags[tag] = lag_draws(sample_draws[tag], sample_masks[tag][reference_layer],
                                      sample_masks[tag][name], sample_grids[tag], ws[tag])
            else:
                lags[tag] = _hl_interval(va, rng.multinomial(int(ca.sum()), ca / ca.sum(), size=n_boot),
                                         vb, rng.multinomial(int(cb.sum()), cb / cb.sum(), size=n_boot), ws[tag])
        # the margin: `margin`, or the widest interval ending at a compared time of either analysis
        mg = max(_interval(ws[tag], np.r_[vc[tag][0][0], vc[tag][1][0]], margin) for tag in ("a", "b"))
        draws = lags["b"] - lags["a"]
        draws = draws[np.isfinite(draws)]
        B = draws.size
        d_lo, d_hi = (float(x) for x in np.quantile(draws, [0.025, 0.975]))
        lag_unchanged_lower_p = (np.sum(draws <= -mg) + 1) / (B + 1)
        lag_unchanged_upper_p = (np.sum(draws >= mg) + 1) / (B + 1)
        lag_changed_unguarded_p = min((np.sum(draws < mg) + 1) / (B + 1), (np.sum(draws > -mg) + 1) / (B + 1))
        p_two = min(1.0, 2.0 * min((np.sum(draws <= 0) + 1) / (B + 1), (np.sum(draws >= 0) + 1) / (B + 1)))
        n_features_min = int(min(c.sum() for (r, l) in vc.values() for c in (r[1], l[1])))
        p_up, p_dn = (np.sum(draws <= mg) + 1) / (B + 1), (np.sum(draws >= -mg) + 1) / (B + 1)
        parts = [(p_up, p_dn, draws, point["b"] - point["a"])]
        difference, use = np.nan, matched
        if matched:
            difference = (_det_difference(match["b"][reference_layer][1], match["b"][name][1])
                   - _det_difference(match["a"][reference_layer][1], match["a"][name][1]))
            # "auto": the guard only where the detectability difference between the layers changes between the two
            # analyses beyond match_ratio (or is unknown)
            use = (not auto) or not (abs(difference) <= np.log(match_ratio))
        if use and n_features_min >= min_features:
            # the guard of test_lag_between_layers: in each direction the larger of the P of this change of the lag and
            # the P of the change of the lag at matched detectability, both feature sets of each analysis resampled
            # n_boot times after the draws above (an intersection-union test)
            mb = {}
            for tag in ("a", "b"):
                (rt, rd), (lt, ld) = match[tag][reference_layer], match[tag][name]
                if sample_draws:
                    finite = np.isfinite(sample_det[tag])
                    mb[tag] = matched_draws(sample_draws[tag], sample_masks[tag][reference_layer] & finite,
                                            sample_masks[tag][name] & finite, sample_det[tag], ws[tag], k)
                else:
                    mb[tag] = _matched_draws(rt, rd, lt, ld, k, n_boot, rng) if len(rt) and len(lt) else None
            if mb["a"] is None or mb["b"] is None:
                parts.append((1.0, 1.0, None, np.nan))
            else:
                q_up, q_dn, _ = _directional(mb["b"] - mb["a"], mg)
                em = {tag: _matched_lag(match[tag][reference_layer][0], match[tag][reference_layer][1], match[tag][name][0],
                                        match[tag][name][1], k) for tag in ("a", "b")}
                parts.append((q_up, q_dn, mb["b"] - mb["a"], em["b"] - em["a"]))
        # p_rule "double": twice the smaller one-sided P; "directional": see _far
        p_change, _ = _beyond(parts, mg, p_rule)
        if n_needed is not False:
            raw = [(lags["a"], lags["b"], point["a"], point["b"])]
            if len(parts) > 1:
                raw.append((mb["a"], mb["b"], em["a"], em["b"]) if parts[1][2] is not None else None)
            projection[len(rows)] = (raw, mg)
        rows.append(dict(layer=name, lag_a=point["a"], lag_b=point["b"], lag_difference=point["b"] - point["a"],
                         lag_difference_lo=d_lo, lag_difference_hi=d_hi, lag_unchanged_lower_p=float(lag_unchanged_lower_p), lag_unchanged_upper_p=float(lag_unchanged_upper_p),
                         lag_unchanged_p=float(max(lag_unchanged_lower_p, lag_unchanged_upper_p)), lag_changed_unguarded_p=float(lag_changed_unguarded_p), lag_difference_p=float(p_two),
                         lag_margin=mg, n_features_min=n_features_min,
                         lag_changed_p=float(p_change) if n_features_min >= min_features else np.nan,
                         lag_detectability_ratio_change=float(np.exp(difference)), lag_matched=bool(use and n_features_min >= min_features)))
    out = pd.DataFrame(rows, columns=["layer", "lag_a", "lag_b", "lag_difference", "lag_difference_lo", "lag_difference_hi", "lag_unchanged_lower_p", "lag_unchanged_upper_p",
                                      "lag_unchanged_p", "lag_changed_unguarded_p", "lag_difference_p", "n_features_min", "lag_changed_p",
                                      "lag_margin", "lag_detectability_ratio_change", "lag_matched"])
    from .ebayes import bh
    out["lag_changed_q"] = bh(out["lag_changed_p"].to_numpy(float)) if len(out) else []
    q = out["lag_changed_q"].to_numpy(float)
    changed = np.where(~np.isfinite(q), "not tested",
                       np.where(q < alpha, "lag changed", "not significant")).astype(object)
    # the two one-sided tests as their own call (see the docstring)
    pt = out["lag_unchanged_p"].to_numpy(float)
    unchanged = np.isfinite(pt) & (pt < alpha) & (changed == "not significant")
    # the reason of a "not tested" layer (before the call column)
    out["lag_changed_reason"] = np.where(changed == "not tested", np.where(
        out["n_features_min"] < min_features, f"fewer than {min_features} screened features with a time in a compared set",
        "no difference estimated"), "").astype(object)
    out = _callcols.add_lag_change_calls(out, changed, unchanged)
    out.attrs.update(reference_layer=reference_layer, time_estimate=time_estimate, margin=margin, seed=seed, min_features=min_features,
                     alpha=alpha, matched="auto" if auto else matched, k=k, p_rule=p_rule, match_ratio=match_ratio,
                     time_fallback=fell_back)
    out.attrs["pool_variance"] = (res_a.attrs.get("pool_variance", "unknown"),
                                  res_b.attrs.get("pool_variance", "unknown"))
    if resampling == "samples":
        out.attrs["resampling"] = "samples"
    if n_needed is not False:
        from ._replicates import add_lag_change, design_counts
        counts = []
        for res in tables:
            data = res.attrs.get("lag_sample_data")
            counts.append(None if data is None else design_counts(data.groups, data.times, res.attrs["difference_stats"]["time_points"],
                                                                 data.control, data.intervention, data.subjects))
        out = add_lag_change(out, n_needed, projection, counts, p_rule, alpha,
                             None if resampling == "samples" else "feature resampling: the spread of the draws comes "
                             "from the features, not from the replicates, and does not shrink with n")
    return out
