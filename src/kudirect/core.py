# -*- coding: utf-8 -*-
"""kudirect core: the divergence test, the change point test and the persistence test of one intervention.

`test_intervention()` is the implementation behind `kudirect.test_intervention()`. It takes a feature x sample matrix, a sample
table and two groups (control and intervention) sampled over time, fits one mean per group and time point with a
moderated variance, and returns, per feature, the values of the three tests with their call columns
(`kudirect.calls`, Supplementary Table 1 of the paper): divergence at any time point, the time points with a difference, a
pre-existing difference, the divergence time, the onset time, the order of onset and divergence, and whether the difference
and the response persist. The specification is in the Methods of the paper.
"""
import hashlib
import warnings

from . import callcols as _callcols

import numpy as np
import pandas as pd
from scipy import stats

from .ebayes import fit_prior, moderated_t, bh
from . import batch as _batch
from . import subject as _subject

FDR = 0.05
TIMING_CI = (0.90, 0.95)   # change-point interval levels; 0.90 matches the one-sided 5% order and tail tests


def _same(a, b):
    """Equality of two attrs values with one truth value: arrays by shape and entries (NaN equal to NaN), dicts, lists
    and tuples entry by entry."""
    if a is b:
        return True
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        a, b = np.asarray(a), np.asarray(b)
        try:
            return bool(np.array_equal(a, b, equal_nan=True))
        except TypeError:                       # entries that cannot be NaN
            return bool(np.array_equal(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    try:
        return bool(a == b) or bool(a != a and b != b)
    except (TypeError, ValueError):
        return False


class _AttrArray(np.ndarray):
    """An array of the attrs of a result. pandas copies the attrs into every part of a frame and compares the attrs of
    the parts when it joins them, as print() does; the deep copy of this array is the array itself, so the comparison
    holds by identity. Indexing and arithmetic return plain arrays."""

    def __deepcopy__(self, memo):
        return self

    def __array_wrap__(self, obj, context=None, return_scalar=False):
        obj = np.asarray(obj)
        return obj[()] if return_scalar else obj

    def __getitem__(self, key):
        return np.asarray(self)[key]

    def __repr__(self):
        return repr(np.asarray(self))

    def __str__(self):
        return str(np.asarray(self))


class _AttrDict(dict):
    """A dict of the attrs of a result that holds arrays, compared entry by entry (see _same)."""

    def __eq__(self, other):
        return _same(self, other) if isinstance(other, dict) else NotImplemented

    def __ne__(self, other):
        equal = self.__eq__(other)
        return equal if equal is NotImplemented else not equal


def _holds_array(value):
    if isinstance(value, np.ndarray):
        return True
    if isinstance(value, dict):
        return any(_holds_array(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return any(_holds_array(v) for v in value)
    return False


def _shared_attrs(res):
    """`res` with the arrays of its attrs as _AttrArray and the dicts that hold arrays as _AttrDict, so that print()
    and pd.concat() of parts of the result compare the attrs without an elementwise truth value. Returns `res`."""
    if isinstance(res, pd.DataFrame):
        for key, value in list(res.attrs.items()):
            if isinstance(value, np.ndarray) and not isinstance(value, _AttrArray):
                res.attrs[key] = value.view(_AttrArray)
            elif isinstance(value, dict) and not isinstance(value, _AttrDict) and _holds_array(value):
                res.attrs[key] = _AttrDict(value)
    return res


def _nanmean_rows(x, keepdims=False):
    """np.nanmean along axis 1 by the same sums, NaN for a row with no value and no warning (a warnings filter is not
    thread-safe)."""
    mask = np.isnan(x)
    arr = np.array(x, copy=True)
    np.copyto(arr, 0, where=mask)
    count = np.sum(~mask, axis=1, dtype=np.intp, keepdims=keepdims)
    total = np.sum(arr, axis=1, keepdims=keepdims)
    with np.errstate(invalid="ignore", divide="ignore"):
        return total / count


class FirstTimePointWarning(UserWarning):
    """The first time point of the analysis is not the first sampled time point, so every own-baseline quantity
    moved its origin."""


def _peak_of(E, times, nan_if_empty=True):
    """Time point, sign and size of the largest |E| per row.

    A row without a finite entry has no peak. When the caller opts out of NaN peak outputs,
    the first column is returned with zero direction and amplitude.
    """
    E = np.asarray(E, float)
    fin = np.isfinite(E)
    k = np.argmax(np.where(fin, np.abs(E), -1.0), axis=1)
    rows = np.arange(E.shape[0])
    peak_time = np.array(times, float)[k]
    sgn = np.sign(np.nan_to_num(E[rows, k]))
    amp = np.abs(np.nan_to_num(E))[rows, k]
    if nan_if_empty:
        dead = ~fin.any(axis=1)
        peak_time[dead] = np.nan
        sgn[dead] = np.nan
        amp[dead] = np.nan
    return peak_time, sgn, amp, k


def _check_fdr(value, name="fdr"):
    """the level of a test is a number strictly between 0 and 1."""
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating))
            or not 0 < float(value) < 1):
        raise ValueError(f"{name} must be a number greater than 0 and smaller than 1 (for example 0.05), not {value!r}")


def _check_columns(meta, **columns):
    """the named columns of the sample table exist (argument name = column name)."""
    for arg, name in columns.items():
        if name not in meta.columns:
            raise ValueError(f"{arg} {name!r} is not a column of meta (columns of meta: "
                             f"{', '.join(repr(c) for c in list(meta.columns)[:12])})")


def _check_distinct(first, second, names="control and intervention"):
    """the two levels of a contrast are two different values."""
    if first == second:
        raise ValueError(f"{names} must be distinct (both are {first!r})")


def _check_n_boot(n_boot):
    """the number of bootstrap draws is a positive whole number."""
    if isinstance(n_boot, (bool, np.bool_)) or not isinstance(n_boot, (int, np.integer)) or n_boot < 1:
        raise ValueError(f"n_boot must be a positive integer, not {n_boot!r}")


def _check_samples(sample_ids, meta, n_shared):
    """meta is indexed by the sample ids that name the columns of the matrix."""
    if n_shared == 0:
        raise ValueError(
            "meta is not indexed by the sample ids: no column of the matrix is a row label of meta (columns of the "
            f"matrix, for example {list(sample_ids)[:3]!r}; row labels of meta, for example {list(meta.index)[:3]!r}). "
            "Set the index of meta to the sample ids, for example meta = meta.set_index('sample').")


def _check_time(values, time_col):
    """the time column holds numbers. Text is not sorted as time and is refused, also text that reads as a
    number ('10' sorts before '2')."""
    bad = [v for v in pd.unique(pd.Series(values).dropna())
           if isinstance(v, (str, bytes, bool, np.bool_)) or not isinstance(v, (int, float, np.integer, np.floating))]
    if bad:
        raise ValueError(
            f"time_col {time_col!r} must hold numbers (the time points, for example 1, 2, 3 for days), but it holds "
            f"other values, for example {bad[:3]!r}. Convert the column before the analysis, for example "
            f"meta[{time_col!r}] = pd.to_numeric(meta[{time_col!r}]) for numbers stored as text.")


def _first_time_points(times_all, usable, what, min_reps, warn):
    """Return the first sampled time point and the first time point of the analysis; if the two differ, say so
    instead of moving silently."""
    first = min(times_all)
    first_time_point = usable[0]
    dropped_before = [t for t in sorted(times_all) if t < first_time_point]
    if warn and dropped_before:
        warnings.warn(
            f"first_time_point = {first_time_point} is not the first sampled time point ({first}): {dropped_before} "
            f"{'has' if len(dropped_before) == 1 else 'have'} fewer than {min_reps} replicates "
            f"in {what}, so the baseline every own-baseline quantity is measured from moved to "
            f"{first_time_point}. See res.attrs['first_time_point'] and ['dropped_time_points'].",
            FirstTimePointWarning, stacklevel=3)
    return first, first_time_point


def _simes(Pm):
    """Simes combination across the columns of Pm. Valid under positive dependence."""
    S = np.sort(np.where(np.isfinite(Pm), Pm, 1.0), axis=1)
    K = S.shape[1]
    return np.nanmin(S * K / np.arange(1, K + 1)[None, :], axis=1).clip(0, 1)


def _holm(Pm, alpha):
    """Boolean matrix: which columns survive the step-down rule at alpha, within each row."""
    P_ = np.where(np.isfinite(Pm), Pm, 1.0)
    K = P_.shape[1]
    order = np.argsort(P_, axis=1)
    srt = np.take_along_axis(P_, order, axis=1)
    ok = np.cumprod(srt <= alpha / (K - np.arange(K))[None, :], axis=1).astype(bool)
    out = np.zeros_like(ok)
    np.put_along_axis(out, order, ok, axis=1)
    return out


TIME_SHARES = (0.25, 0.5, 0.25)      # shares of the level of the three ways a certified interval can be wrong
                                     # (difference, flat, margin) when the margin has a peak part; (0.5, 0.5) without one
TIME_FLAT = "joint"                  # the flat part as one joint test of the earlier time points ("joint") or as
                                     # the largest of their two-one-sided-test P values ("tost"; conservative)
_TAIL_MEAN_WEIGHT = 0.9
_TAIL_POINTS_WEIGHT = 0.1
PERSISTENCE_BOUND_SHARE = 0.25           # share of the level of the simultaneous peak bound of the persistence tests
                                     # (persistence_peak="bound"); equal to TIME_SHARES[2] but its own constant
SCREENS = ("f", "simes", "simes_f", "union")


def _flat_joint(E, SE, DF, kk, delta, base_n=None, n=None, vu=None, s2v=None):
    """P that every one of the first kk values of each row lies within delta: one joint test.

    S = e' V^-1 e of the first kk estimates e with covariance V (diagonal SE^2 for the between-group differences, which use
    different samples at each time point; for a group against its own first time point the time points share the mean
    of the first time point, V =
    s^2 (diag(1/n_j) + 1/n_1), with s^2 read from SE). If some |g_m| >= delta, the noncentrality g' V^-1 g is at least
    g_m^2 / V_mm >= delta^2 / max_m V_mm = lambda0 (Cauchy-Schwarz), and P(S <= s) falls as the noncentrality grows,
    so P = F(S / kk; kk, df, lambda0) of the noncentral F (chi-square for an infinite df) is valid for that null. With
    one value it is the uniformly most powerful invariant equivalence test of |g| < delta.

    With batch_col, `vu` (rows x K x K) is the unit covariance of the series and `s2v` the posterior variance, so that
    V = s2v * vu[:kk, :kk] is the covariance of the first kk values (shared batch coefficients correlate them) and
    S = e' V^-1 e; the bound on the noncentrality holds for any positive definite V.

    An infinite delta (timing_margin='peak:f', a margin without an SD part) gives P = 0 where the values are known,
    the limit of the test as the noncentrality grows: that claim cannot be wrong. No other margin is infinite."""
    e, se, df = E[:, :kk], SE[:, :kk], DF[:, :kk]
    delta = np.broadcast_to(np.asarray(delta, float), (len(e),))
    unbounded = np.isposinf(delta)
    ok = np.isfinite(e).all(1) & np.isfinite(se).all(1) & (se > 0).all(1) & (np.isfinite(delta) | unbounded)
    with np.errstate(invalid="ignore", divide="ignore"):
        if vu is not None:
            V = s2v[:, None, None] * vu[:, :kk, :kk]
            ok = ok & np.isfinite(V).all(axis=(1, 2))
            S = np.full(len(e), np.nan)
            if ok.any():
                S[ok] = np.einsum("pk,pk->p", e[ok], np.linalg.solve(V[ok], e[ok][..., None])[..., 0])
        elif base_n is None:
            S = np.sum((e / se) ** 2, axis=1)
        else:
            nj, n1 = n[:, :kk], base_n
            s2 = se[:, 0] ** 2 / (1.0 / nj[:, 0] + 1.0 / n1)
            S = (np.sum(nj * e * e, axis=1) - np.sum(nj * e, axis=1) ** 2 / (n1 + np.sum(nj, axis=1))) / s2
        lam = np.where(unbounded, 0.0, delta) ** 2 / np.max(se * se, axis=1)
        d2 = np.min(df, axis=1)
        fin = np.isfinite(d2)
        p = np.where(fin, stats.ncf.cdf(S / kk, kk, np.where(fin, d2, 1.0), lam), stats.ncx2.cdf(S, kk, lam))
        p = np.where(unbounded, 0.0, p)
    return np.where(ok & np.isfinite(p), np.clip(p, 0, 1), 1.0)


def _flat_part(E, SE, DF, k, delta, base_n=None, n=None, vu=None, s2v=None):
    """P of the flat part at change-point index k: the largest P over the prefixes of 1..k earlier values.

    The running maximum makes the flat P grow with k, so a claim made at any time point later than the first time point
    m at which the series reaches the margin needs the test of the prefix 1..m+1 to pass, one event whatever time point
    the change point picks (without it the joint tests of different prefixes are separate chances). With
    TIME_FLAT = "tost" the largest two-one-sided-test P of the earlier time points, which already grows with k."""
    G, K = E.shape
    if TIME_FLAT != "joint":
        with np.errstate(invalid="ignore", divide="ignore"):
            dl = delta[:, None]
            pj = np.maximum(_t_sf((E + dl) / SE, DF), _t_sf((dl - E) / SE, DF))
        pj = np.where(np.isfinite(pj), pj, 1.0)
        return np.where(np.arange(K)[None, :] < k[:, None], pj, 0.0).max(axis=1)
    out = np.zeros(G)
    kmax = int(k.max()) if G else 0
    for kk in range(1, kmax + 1):
        r = np.where(k >= kk)[0]
        if r.size == 0:
            continue
        pj = _flat_joint(E[r], SE[r], DF[r], kk, delta[r], None if base_n is None else base_n[r],
                         None if n is None else n[r], None if vu is None else vu[r], None if s2v is None else s2v[r])
        out[r] = np.maximum(out[r], pj)
    return out


def _stepdown_p(Pm):
    """step-down-adjusted P values within each row (step-down, monotone)."""
    P_ = np.where(np.isfinite(Pm), Pm, 1.0)
    K = P_.shape[1]
    order = np.argsort(P_, axis=1, kind="stable")
    srt = np.take_along_axis(P_, order, axis=1)
    adj = np.minimum(1.0, np.maximum.accumulate(srt * (K - np.arange(K))[None, :], axis=1))
    out = np.empty_like(adj)
    np.put_along_axis(out, order, adj, axis=1)
    return out


def _margin_parts(spec):
    """The one grammar of the margins timing_margin and persistence_margin: 'sd:k', 'peak:f' or 'sd:k&peak:f' (either
    order, each part at most once, k > 0 and finite, 0 < f <= 1) -> (k or None, f or None, None); a positive finite
    number -> (None, None, value). None for anything else."""
    if isinstance(spec, str):
        parts = {}
        for part in spec.split("&"):
            kind, sep, val = part.partition(":")
            try:
                v = float(val)
            except ValueError:
                return None
            if not sep or kind in parts or not np.isfinite(v) or not (
                    (kind == "sd" and v > 0) or (kind == "peak" and 0 < v <= 1)):
                return None
            parts[kind] = v
        return parts.get("sd"), parts.get("peak"), None
    if isinstance(spec, (int, float)) and not isinstance(spec, bool) and np.isfinite(spec) and spec > 0:
        return None, None, float(spec)
    return None


def _parse_margin(spec):
    """timing_margin: 'sd:k', 'peak:f', 'sd:k&peak:f' -> (k or None, f or None, None); a positive number -> (None,
    None, value). The grammar is that of persistence_margin (_margin_parts): a repeated part ('sd:1&sd:2') or 'sd:inf'
    raises. With 'peak:f' alone the margin has no SD part (an infinite SD margin, see _flat_joint)."""
    parts = _margin_parts(spec)
    if parts is None:
        raise ValueError("timing_margin must be a positive number, 'sd:k', 'peak:f' or 'sd:k&peak:f' with k > 0 "
                         "and 0 < f <= 1")
    return parts


def _parse_persistence_margin(spec):
    """Check persistence_margin: None, a positive number, or 'sd:k', 'peak:f', 'sd:k&peak:f' with k > 0 and
    0 < f <= 1, each part at most once (the rule of timing_margin, _margin_parts). With f > 1 a response that stays at
    its peak could be called transient, and with k <= 0 the margin is empty."""
    if spec is not None and _margin_parts(spec) is None:
        raise ValueError("persistence_margin must be None, a positive number, 'sd:k', 'peak:f' or 'sd:k&peak:f' with "
                         "k > 0 and 0 < f <= 1")


def _sd_margin(margin, sd, G):
    """The SD part of a parsed margin for G features: the number of a numeric margin, k residual SD, or infinite
    where the margin has no SD part ('peak:f' alone)."""
    sd_k, _, fixed = margin
    if fixed is not None:
        return np.full(G, float(fixed))
    if sd_k is None:
        return np.full(G, np.inf)
    return sd_k * np.asarray(sd, float)


def _time_test(E, SE, DF, Pm, cp, times, screen_p, sd, margin, base_n=None, n=None, alpha_ref=0.05,
               _onset_calibrated=False, vu=None, margin_only=False):
    """P value that a change point at cp = times[k] began in the sampling interval (times[k-1], times[k]]: the
    series differs from zero at times[k] and lay within the margin delta at every earlier sampled time point.

    delta is sd_k residual SD of the series ('sd:k'), optionally capped by peak_f times the largest |value| of the
    series ('sd:k&peak:f'), that peak part alone ('peak:f'), or a number on the data scale. A certified interval can be
    wrong in these ways, each with a fixed share of the level:
      difference  too early, the series is zero at times[k]: the step-down-adjusted P of that time point over all time
              points (Pm, the moderated t P values), so that the chance of any null time point passing is at most its
              share whatever time point the change point picks;
      flat    too late, an earlier time point already lay at or beyond delta: one joint equivalence test of the earlier
              time points (_flat_joint) and its running maximum over prefixes (_flat_part), so that a claim at any time
              point after the first time point m at which the series reaches the margin needs the test of the prefix up
              to m to pass, one event whatever time point the change point picks;
      margin  (peak part only) the estimated margin exceeds the true one: the peak is a simultaneous lower confidence
              bound, the largest over the K time points of |E_j| - c SE_j with c the t quantile at
              1 - share * alpha / (2K).
    The shares are (0.5, 0.5) without the peak part, so P = max(screen P, 2 max(difference P, flat P)); with it they are
    TIME_SHARES, the margin depends on alpha, and P is the smallest alpha at which the feature is certified (screen
    P <= alpha, difference P <= share alpha, flat P at the margin for alpha <= share alpha), found by bisection; certification
    is monotone in alpha because the margin grows with it. Either way the chance of certifying a wrong interval at
    level alpha is at most alpha. With delta a multiple of the residual SD the flat part is exact (its noncentrality
    does not depend on the estimated variance). The screen P enters by max, so the BH q over all features is never
    below the screen q. Returns (P, delta at alpha_ref), NaN where cp is NaN.
    With _onset_calibrated the SD part and the peak part of the margin are calibrated separately and the peak bound is
    split, as documented in _onset_time_test.
    With batch_col, `vu` is the unit covariance (rows x K x K) of the series, in place of base_n and n; the variance
    scale is sd**2 (the posterior variance of the series).
    margin_only: return (None, delta at alpha_ref) without the P value. The interval certificate
    (timing_certificate="interval") replaces the P value and reports this margin as a diagnostic column only, so
    the flat parts and the bisection behind the P value are not computed there."""
    G, K = E.shape
    d = np.asarray(times, float)
    fin = np.isfinite(cp)
    k = np.where(fin, np.searchsorted(d, np.where(fin, cp, d[0])), 0)
    k = np.minimum(k, K - 1)
    rows = np.arange(G)
    scr = np.where(np.isfinite(screen_p), screen_p, 1.0)
    sd_k, pk_f, fixed = margin
    d_sd = _sd_margin(margin, sd, G)
    peak = fixed is None and pk_f is not None
    if margin_only and not peak:
        return None, np.where(fin, d_sd, np.nan)
    p_difference = _stepdown_p(Pm)[rows, k]
    s2v = None if vu is None else np.asarray(sd, float) ** 2
    if not peak:
        p_flat = _flat_part(E, SE, DF, np.where(fin, k, 0), d_sd, base_n, n, vu, s2v)
        p_int = np.minimum(1.0, 2.0 * np.maximum(p_difference, p_flat))
        return np.where(fin, np.maximum(scr, p_int), np.nan), np.where(fin, d_sd, np.nan)
    w_g, w_f, w_m = TIME_SHARES
    df_row = np.min(np.where(np.isfinite(DF), DF, np.inf), axis=1)
    absE = np.where(np.isfinite(E), np.abs(E), -np.inf)
    SE_ = np.where(np.isfinite(SE), SE, np.inf)

    def delta_at(a):
        q = 1.0 - (0.5 if _onset_calibrated else 1.0) * w_m * a / (2.0 * K)
        with np.errstate(invalid="ignore", divide="ignore"):
            c = np.where(np.isfinite(df_row), stats.t.ppf(q, np.where(np.isfinite(df_row), df_row, 1.0)),
                         stats.norm.ppf(q))
            lcb = np.max(absE - c[:, None] * SE_, axis=1)
            if _onset_calibrated:
                L = min(3, K)
                if vu is not None:
                    seavg = np.sqrt(s2v * np.sum(vu[:, -L:, -L:], axis=(1, 2))) / L
                elif base_n is None:
                    seavg = np.sqrt(np.sum(SE[:, -L:] ** 2, axis=1)) / L
                else:
                    s2 = SE[:, 0] ** 2 / (1 / n[:, 0] + 1 / base_n)
                    seavg = np.sqrt(s2 * (np.sum(1 / n[:, -L:], axis=1) / L ** 2 + 1 / base_n))
                cavg = stats.t.ppf(1 - (0.5 * w_m * a) / 2, np.min(DF[:, -L:], axis=1))
                lcb = np.maximum(lcb, np.abs(np.mean(E[:, -L:], axis=1)) - cavg * seavg)
        return np.minimum(d_sd, pk_f * np.clip(np.nan_to_num(lcb, nan=0.0, neginf=0.0), 0, None))

    if margin_only:
        return None, np.where(fin, delta_at(np.full(G, float(alpha_ref))), np.nan)

    def certified(a, r):
        if _onset_calibrated:
            # Separate calibration for the SD cap and the peak cap; both must pass.
            pf_sd = _flat_marginal(E[r], SE[r], DF[r], k[r], d_sd[r])
            dl = delta_at(a)[r, None]
            pj = np.maximum(_t_sf((E[r] + dl) / SE[r], DF[r]),
                            _t_sf((dl - E[r]) / SE[r], DF[r]))
            pj = np.where(np.isfinite(pj), pj, 1.0)
            pf_pk = np.where(np.arange(K)[None, :] < k[r, None], pj, 0).max(1)
            pf = np.maximum(pf_sd, pf_pk)
        else:
            pf = _flat_part(E[r], SE[r], DF[r], k[r], delta_at(a)[r], None if base_n is None else base_n[r],
                            None if n is None else n[r], None if vu is None else vu[r], None if s2v is None else s2v[r])
        return (scr[r] <= a[r]) & (p_difference[r] <= w_g * a[r]) & (pf <= w_f * a[r])

    P = np.full(G, np.nan)
    first = fin & (k == 0)                                    # no earlier time point: the difference part alone
    P[first] = np.minimum(1.0, np.maximum(scr[first], p_difference[first] / w_g))
    r = np.where(fin & (k > 0))[0]
    if r.size:
        lo = np.minimum(1.0, np.maximum(scr[r], p_difference[r] / w_g))      # P cannot lie below this
        a_lo = np.ones(G); a_lo[r] = lo
        ok_lo, ok_hi = certified(a_lo, r), certified(np.ones(G), r)
        P[r[ok_lo]] = lo[ok_lo]
        P[r[~ok_hi & ~ok_lo]] = 1.0
        todo = r[ok_hi & ~ok_lo]
        if todo.size:
            lg_lo = np.log(np.maximum(a_lo[todo], 1e-300)); lg_hi = np.zeros(todo.size)
            for _ in range(40):
                mid = 0.5 * (lg_lo + lg_hi)
                a = np.ones(G); a[todo] = np.exp(mid)
                ok = certified(a, todo)
                lg_hi = np.where(ok, mid, lg_hi); lg_lo = np.where(ok, lg_lo, mid)
            P[todo] = np.exp(lg_hi)
    return np.where(fin, P, np.nan), np.where(fin, delta_at(np.full(G, float(alpha_ref))), np.nan)


def _flat_marginal(E, SE, DF, k, delta):
    """Running maximum of exact univariate SD-cap equivalence P values."""
    G, K = E.shape
    pj = _flat_joint(E.reshape(-1, 1), SE.reshape(-1, 1), DF.reshape(-1, 1),
                     1, np.repeat(delta, K)).reshape(G, K)
    return np.where(np.arange(K)[None, :] < k[:, None], pj, 0).max(1)


def _onset_time_test(E, SE, DF, Pm, cp, times, screen_p, sd, margin,
                     base_n=None, n=None, alpha_ref=0.05, first_share=0.5, vu=None):
    """Onset certificate with two branches.

    H0 for a reported interval: its endpoint is zero OR an earlier sampled effect
    reaches the margin. This is a margin-defined onset, not the first nonzero
    biological signal. P0=max(screen P, raw P of the fixed first time point); PB is the best
    calibrated certificate over all intervals (ties earliest). Return the winning
    interval and min(1, P0/w, PB/(1-w)). The union bound spends w alpha on the fixed
    first interval and (1-w) alpha on PB. PB retains the step-down rule over endpoint tests and
    running-prefix equivalence protection against selecting a late interval.
    Its peak bound splits the margin budget equally between the simultaneous bounds
    of the time points and the prespecified mean of the last three time points
    (shared-baseline covariance).
    SD-cap noncentral-F and peak-cap TOST must both pass. Optimisation thus retains
    the uniform protections; BH still uses every feature, untested P=1. Control
    assumes calibrated Gaussian/moderated-t components and BH feature dependence
    conditions. w=0 bypasses this variant exactly.
    """
    if first_share == 0:
        p, _ = _time_test(E, SE, DF, Pm, cp, times, screen_p, sd, margin,
                          base_n=base_n, n=n, alpha_ref=alpha_ref, vu=vu)
        return p, cp
    G, K = E.shape
    pp = []
    for j in range(K):
        p, _ = _time_test(E, SE, DF, Pm, np.full(G, times[j]), times, screen_p, sd, margin,
                          base_n=base_n, n=n, alpha_ref=alpha_ref, _onset_calibrated=True, vu=vu)
        pp.append(p)
    pp = np.column_stack(pp)
    k = np.argmin(pp, axis=1)
    pb = pp[np.arange(G), k]
    p0 = np.maximum(screen_p, Pm[:, 0])
    first = p0 / first_share <= np.nan_to_num(pb, nan=1) / (1 - first_share)
    p = np.minimum(p0 / first_share, pb / (1 - first_share)).clip(0, 1)
    selected = np.where(first, times[0], np.asarray(times)[k])
    finite = np.isfinite(cp)
    return np.where(finite, p, np.nan), np.where(finite, selected, np.nan)


TIMING_CERTIFICATES = ("interval", "point")
# Both interval certificates allocate 25% of the level to the upper endpoint
# and 75% to the lower endpoint.
INTERVAL_SHARES = {"divergence": (0.25, 0.75), "onset": (0.25, 0.75)}


def _simes_rows(Pm):
    """Simes combination over the finite entries of each row of Pm (1 where a row has none)."""
    fin = np.isfinite(Pm)
    r = fin.sum(axis=1)
    S = np.sort(np.where(fin, Pm, np.inf), axis=1)
    rank = np.arange(1, Pm.shape[1] + 1)[None, :]
    with np.errstate(invalid="ignore", divide="ignore"):
        v = np.where(np.isfinite(S), S * r[:, None] / rank, np.inf)
    return np.where(r > 0, np.minimum(1.0, v.min(axis=1)), 1.0)


def _series_cov(SE, sd, base_n=None, n=None, vu=None):
    """Covariance (rows x K x K) of a series of K values: diagonal SE^2 for the between-group differences, s^2 (diag(1 / n_j)
    + 1 / n_1) for a group against its own first time point, sd^2 x the unit covariance with a batch."""
    G, K = SE.shape
    if vu is not None:
        return (np.asarray(sd, float) ** 2)[:, None, None] * vu
    V = np.zeros((G, K, K))
    idx = np.arange(K)
    V[:, idx, idx] = SE * SE
    if base_n is not None:
        with np.errstate(invalid="ignore", divide="ignore"):
            s2 = SE[:, 0] ** 2 / (1.0 / n[:, 0] + 1.0 / base_n)
            off = s2 / base_n
        V += np.where(np.eye(K, dtype=bool)[None], 0.0, off[:, None, None])
    return V


def _ratio_window_p(E, V, df_row, f):
    """For each window W, test H0 |g_i| >= f |mean_W g|.

    Under H0, both fixed-sign P values are valid by intersection-union:
    at least one of f s mean_W(g) +/- g_i is nonpositive for either sign.
    Twice the smaller P, capped at one, is valid by the union bound over signs.
    """
    G, K = E.shape
    wins = [(l,) for l in range(K)] + [(l, l + 1) for l in range(K - 1)]
    P = np.full((G, K, len(wins)), np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        for w, W in enumerate(wins):
            W = list(W)
            m = E[:, W].mean(axis=1)
            vww = V[:, W][:, :, W].mean(axis=(1, 2))
            for i in range(K):
                if i in W:
                    continue
                vwi = V[:, W, i].mean(axis=1)
                a = f * m
                b = E[:, i]
                variance = f * f * vww + V[:, i, i]
                se_minus = np.sqrt(variance - 2 * f * vwi)
                se_plus = np.sqrt(variance + 2 * f * vwi)
                p_pos = np.maximum(_t_sf((a - b) / se_minus, df_row), _t_sf((a + b) / se_plus, df_row))
                p_neg = np.maximum(_t_sf((-a - b) / se_plus, df_row), _t_sf((-a + b) / se_minus, df_row))
                p = np.minimum(1.0, 2 * np.minimum(p_pos, p_neg))
                P[:, i, w] = np.where(np.isfinite(p), p, np.nan)
    return P


def _ratio_flat_p(E, V, df_row, f):
    """Test H0 |g_i| >= f max_l |g_l| for each series value i.

    Every singleton or adjacent pair W excluding i has |mean_W g| <= max_l |g_l|.
    Thus H0 implies each window null in _ratio_window_p. Simes combines
    the available window P values; the windows overlap, so these P values
    are dependent.
    """
    windows = _ratio_window_p(E, V, df_row, f)
    out = np.column_stack([_simes_rows(windows[:, i, :]) for i in range(E.shape[1])])
    return np.where(np.isfinite(E), out, 1.0)


def _interval_upper(Pm, screen_p):
    scr = np.where(np.isfinite(screen_p), screen_p, 1.0)
    pre = np.zeros(Pm.shape)
    for k in range(Pm.shape[1] - 1):
        pre[:, k] = _simes_rows(Pm[:, :k + 1])
    return np.maximum(scr[:, None], np.maximum.accumulate(pre[:, ::-1], axis=1)[:, ::-1])


def _interval_certificate(E, SE, DF, Pm, screen_p, sd, margin, base_n=None, n=None, vu=None):
    """Simultaneous certificates of the two ends of the interval in which a series left zero.

    Upper end. "The series differs from zero at some time point up to t_k" is the rejection of the prefix hypothesis
    H_k: g_1 = ... = g_k = 0. The H_k are nested, so they are tested in the fixed order K, K-1, ..., 1, each at the full
    level: the first true hypothesis met is tested once, so the chance of any false upper end is at most the level.
    H_K is tested by the screen P, H_k (k < K) by Simes over the first k P values of the series. P_up[:, k-1] is the
    largest P met down to H_k.
    Lower end. "The series lay within the margin at every time point up to t_j" (margin: sd_k residual SD, and with a
    peak part also the share f of the largest value of the series). The SD part is the joint noncentral test of
    _flat_joint on the first j values; the peak part is the largest ratio-test P of the first j values
    (_ratio_flat_p); both must pass (intersection-union) and the P is the running maximum over prefixes, so a false
    lower end at any j needs the test of the prefix up to the first time point at the margin to pass, one event.
    P_low[:, j] for j = 0 .. K-1 (j = 0: no lower end, P 0).
    Returns (P_up, P_low), each rows x K. An interval (t_j, t_k] is certified at level a when
    max(P_up[:, k-1] / share_up, P_low[:, j] / share_low) <= a, all intervals simultaneously."""
    G, K = E.shape
    P_up = _interval_upper(Pm, screen_p)
    sd_k, pk_f, fixed = margin
    d_sd = _sd_margin(margin, sd, G)
    s2v = None if vu is None else np.asarray(sd, float) ** 2
    P_low = np.zeros((G, K))
    if fixed is None and pk_f is not None:
        df_row = np.min(np.where(np.isfinite(DF), DF, np.inf), axis=1)
        p_peak = _ratio_flat_p(E, _series_cov(SE, sd, base_n, n, vu), df_row, pk_f)
    else:
        p_peak = np.zeros((G, K))
    for j in range(1, K):
        p_sd = _flat_joint(E, SE, DF, j, d_sd, base_n, n, vu, s2v)
        P_low[:, j] = np.maximum(P_low[:, j - 1], np.maximum(p_sd, p_peak[:, j - 1]))
    return P_up, P_low


def _interval_select(P_up, P_low, tested, fdr, width=1, shares=(0.5, 0.5)):
    """BH over features and the reported interval of each certified feature.

    `width`: the largest number of sampling intervals a reported interval may span (1: one sampling interval;
    None: any, including no lower end). The P of a feature is the smallest level at which an admissible
    interval is certified, min_k max(P_up[k] / share_up, P_low[max(k + 1 - width, 0)] / share_low); BH over all features
    (a feature that is not `tested` counts as P = 1). The ends are then read at the BH level a = R x fdr / G (R
    certified features of G), the selection-adjusted level of Benjamini and Yekutieli (2005), which the stagewise
    confirmation of the divergence test uses too: the upper end is the earliest k with an admissible interval at a, the
    lower end the latest j < k whose flat part passes at a.
    Returns (P, q, j, k): k the 1-based position of the upper end, j the number of certified flat values (0 = no lower
    end); j and k are -1 where no interval is certified."""
    G, K = P_up.shape
    w_g, w_f = shares
    ks = np.arange(K)
    jmin = np.zeros(K, int) if width is None else np.maximum(ks + 1 - int(width), 0)
    A = np.minimum(1.0, np.maximum(P_up / w_g, P_low[:, jmin] / w_f))
    P = np.where(tested, A.min(axis=1), np.nan)
    q = _bh_all(P)
    sig = np.isfinite(q) & (q < fdr)
    R = int(sig.sum())
    j_out, k_out = np.full(G, -1), np.full(G, -1)
    if R:
        a = fdr * R / G
        ok = A <= a
        k0 = np.where(ok.any(axis=1), ok.argmax(axis=1), -1)
        flat_ok = (P_low / w_f <= a) & (ks[None, :] <= k0[:, None])
        j0 = np.where(flat_ok.any(axis=1), K - 1 - flat_ok[:, ::-1].argmax(axis=1), 0)
        good = sig & (k0 >= 0)
        k_out[good] = k0[good] + 1
        j_out[good] = j0[good]
    return P, q, j_out, k_out


def _interval_value_labels(j, k, q, tested, alpha, lower_times, upper_times, first_label):
    """Value column of a certified interval: "began in (lower end, upper_times[k - 1]]". The divergence time
    (`first_label`): the series starts at the first sampled time point, the lower end after j flat values is
    lower_times[j - 1], and with no lower end (j = 0) the value is "at or before upper_times[k - 1]". The onset time:
    the series starts at the second sampled time point, lower_times[0] is the first sampled time point and the lower
    end after j flat values is lower_times[j]. "not significant" where q >= alpha, "not tested" outside the screen.
    Returns (labels, lower end, upper end)."""
    lt, ut = np.asarray(lower_times, float), np.asarray(upper_times, float)
    out = np.full(len(q), "not tested", dtype=object)
    lo, hi = np.full(len(q), np.nan), np.full(len(q), np.nan)
    out[np.asarray(tested, bool) & np.isfinite(q)] = "not significant"
    for i in np.where((k > 0) & np.isfinite(q) & (q < alpha))[0]:
        hi[i] = ut[k[i] - 1]
        if j[i] == 0 and first_label:
            lo[i] = -np.inf
            out[i] = f"at or before {hi[i]:g}"
        else:
            lo[i] = lt[j[i] - 1] if first_label else lt[j[i]]
            out[i] = f"began in ({lo[i]:g}, {hi[i]:g}]"
    return out, lo, hi


def _bh_all(p):
    """BH over all features, a feature without a P value counted as P = 1; q is NaN where P is."""
    q = bh(np.where(np.isfinite(p), p, 1.0))
    return np.where(np.isfinite(p), q, np.nan)


def _interval_labels(cp, q, alpha, times):
    """Value column of a change point: "began in (t_{k-1}, t_k]" where q < alpha and k >= 2, "at or before t_1"
    (with the first sampled time point written out) where q < alpha and k = 1, "not significant" where q >= alpha,
    "not tested" outside the screen or where no change point is estimated."""
    t = np.asarray(times, float)
    out = np.full(len(cp), "not tested", dtype=object)
    fin = np.isfinite(cp) & np.isfinite(q)
    out[fin] = "not significant"
    ok = fin & (q < alpha)
    for i in np.where(ok)[0]:
        k = int(np.searchsorted(t, cp[i]))
        out[i] = f"at or before {t[0]:g}" if k == 0 else f"began in ({t[k - 1]:g}, {t[k]:g}]"
    return out


CONFIRM = ("stagewise", "joint", "full")


def _t_sf(x, df):
    df = np.broadcast_to(np.asarray(df, float), np.shape(x))
    fin = np.isfinite(df)
    return np.where(fin, stats.t.sf(x, np.where(fin, df, 1.0)), stats.norm.sf(x))


ORDER_PENALTY = 3.841458820694124   # chi-square(1) 95% point; penalty of the order-test draws
CHANGE_POINT_PENALTY = ORDER_PENALTY           # penalty of the reported change points: a null time point joins
                                     # the free segment of a standardised series with probability 0.05
FIT_PENALTY = 2.0                    # penalty of the fitted zero-then-free means the order test draws around;
                                     # the floor of a penalty that grows with the series
FIT_SCALE = 4.0                      # fitted means: penalty max(FIT_PENALTY, (largest |z| of the series / 4)^2)
ORDER_Z = 2.5758293035489            # order-test draws: a change begins at the first time point beyond
                                     # max(ORDER_Z, half the centre's standardised step at its fitted first time point)


def _fit_cp(Z, times):
    """Change point of the fitted means the order test draws around: zero-then-free with
    a penalty that grows with the largest standardised value of the series, max(2, (max|z| / 4)^2). Under a fixed
    penalty of 2 an unchanged time point next to a large step enters the free segment, so the centre itself would begin
    early."""
    A = np.abs(np.where(np.isfinite(Z), Z, 0.0))
    return _change_point(Z, times, np.fmax(FIT_PENALTY, (A.max(-1) / FIT_SCALE) ** 2)[..., None])


def _change_point(Z, times, penalty):
    """Zero-then-free change point on standardised series Z (..., K): the first time point of the free
    segment minimising sum_{j<k} z_j^2 + penalty * (observed time points from k on). NaN when the series never leaves
    zero. A missing time point (NaN) is missing, not a zero value: it adds nothing to either segment, so a run of
    missing time points just before the first observed time point of the free segment ties with that time point and the
    change point is placed on the earliest tied time point, the first time point after the last observed time point of
    the zero segment (np.argmin takes the first minimum; a conservative rule that can date a change early); a free
    segment needs one observed time point."""
    fin = np.isfinite(Z)
    Z2 = np.where(fin, Z * Z, 0.0)
    K = Z.shape[-1]
    zero = np.zeros(Z.shape[:-1] + (1,))
    cs = np.concatenate([zero, np.cumsum(Z2, axis=-1)], axis=-1)
    nf = np.concatenate([zero, np.cumsum(fin, axis=-1)], axis=-1)    # observed time points before k
    n_free = nf[..., -1:] - nf
    cost = cs + penalty * n_free
    cost[..., :K] = np.where(n_free[..., :K] > 0, cost[..., :K], np.inf)
    k = np.argmin(cost, axis=-1)
    d = np.asarray(times, float)
    return np.where(k < K, d[np.minimum(k, K - 1)], np.nan)


def feature_keys(ids):
    """Stable 64-bit key of each feature id: the first 8 bytes of the BLAKE2b digest of str(id). Python's
    hash() is salted per process, so it is not used. A repeated id gets its occurrence number appended, so that two
    rows with one id still draw from two streams."""
    seen, out = {}, np.empty(len(ids), dtype=np.uint64)
    for i, f in enumerate(ids):
        s = str(f)
        k = seen.get(s, 0)
        seen[s] = k + 1
        if k:
            s = f"{s}\x00{k}"
        out[i] = int.from_bytes(hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest(), "little")
    return out


def feature_rngs(seed, keys, tag=None):
    """One generator per feature, seeded by SeedSequence([seed, key]) or ([seed, key, tag]). Every draw of a
    feature comes from its own stream, so it does not depend on the row of the feature or on which other features
    were screened (with one generator used up row by row it would depend on both). `seed=None` takes fresh entropy,
    as default_rng."""
    if seed is None:
        seed = np.random.SeedSequence().entropy
    head = [int(seed)]
    tail = [] if tag is None else [int(tag)]
    return [np.random.Generator(np.random.PCG64(np.random.SeedSequence(head + [int(k)] + tail))) for k in keys]


def _stack_draws(gens, draw):
    """draw(g) for each feature's generator, stacked along a first axis (features)."""
    return np.stack([draw(g) for g in gens])


def half_peak_time(Z, times):
    """Half-peak time of standardised series Z (features x time points): the first sampled time point at which the
    series, taken with the sign it has at its largest absolute value, reaches half of that largest value. NaN for a
    series without a finite non-zero value. The rule is the same for every series after division by its own peak, so two
    series with the same course and different size get the same time when noise is small; a change point that needs a
    fixed standardised value (divergence_change_point: a first free time point beyond sqrt(change_point_penalty)) comes later the weaker the
    series is. The lag tests read this time (column `half_peak_time`)."""
    Z = np.asarray(Z, float)
    A = np.where(np.isfinite(Z), np.abs(Z), -np.inf)
    j = A.argmax(1)
    r = np.arange(len(Z))
    peak = A[r, j]
    sg = np.sign(np.where(np.isfinite(Z[r, j]), Z[r, j], 0.0))
    hit = np.where(np.isfinite(Z), sg[:, None] * Z, -np.inf) >= (peak / 2.0)[:, None]
    t = np.asarray(times, float)
    return np.where(hit.any(1) & np.isfinite(peak) & (peak > 0), t[hit.argmax(1)], np.nan)


def _group_posterior(group_var, groups, P_):
    """Each group's posterior variance, for the draws of the change points and of the order test."""
    s2p = {}
    for grp in groups:
        s2g, dfg, pr = group_var[grp]
        s2p[grp] = moderated_t(np.zeros(P_), np.ones(P_), s2g, dfg, *pr)[3]
    return s2p


def _order_frame(M, N, col, times, control, intervention, SEB, s2p, U, ix):
    """Standard errors, draw scales and fitted centres of the change point draws and of the order test for the rows
    `ix` (shared by _change_point_timing and the replicates needed of the order test, which read the same centres;
    no random numbers are drawn here). Returns a dict of arrays (rows ix)."""
    T = len(times)
    ji = [col[f"{intervention}@{t}"] for t in times]; jc = [col[f"{control}@{t}"] for t in times]
    Mi, Mc = M[ix][:, ji], M[ix][:, jc]
    Ni, Nc = N[ix][:, ji], N[ix][:, jc]
    seB = SEB[ix]
    Lf = Dh = Ui = None
    if U is None:
        with np.errstate(divide="ignore", invalid="ignore"):
            seI = np.sqrt(s2p[intervention][ix])[:, None] * np.sqrt(1 / Ni[:, 1:] + 1 / Ni[:, [0]])
            sdi, sdc = np.sqrt(s2p[intervention][ix][:, None] / Ni), np.sqrt(s2p[control][ix][:, None] / Nc)
    else:
        # With batch_col, the standard errors come from the unit covariance U of the fitted cell means, and the
        # draws of the cell means share the batch coefficients, so they are drawn jointly: D^1/2 L z with
        # L L' = U[intervention and control cells] and D the posterior variances of the two groups
        Ui = U[ix]
        with np.errstate(divide="ignore", invalid="ignore"):
            seI = np.sqrt(s2p[intervention][ix])[:, None] * np.sqrt(
                np.stack([_batch.unit_var(Ui, ji[k], ji[0]) for k in range(1, T)], axis=1))
            sdi = np.sqrt(s2p[intervention][ix])[:, None] * np.sqrt(Ui[:, ji, ji])
            sdc = np.sqrt(s2p[control][ix])[:, None] * np.sqrt(Ui[:, jc, jc])
        Lf = _batch.draw_factor(Ui[:, ji + jc][:, :, ji + jc])
        Dh = np.concatenate([np.repeat(np.sqrt(s2p[intervention][ix])[:, None], T, axis=1),
                             np.repeat(np.sqrt(s2p[control][ix])[:, None], T, axis=1)], axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        if U is None:
            seC = np.sqrt(s2p[control][ix])[:, None] * np.sqrt(1 / Nc[:, 1:] + 1 / Nc[:, [0]])
        else:
            seC = np.sqrt(s2p[control][ix])[:, None] * np.sqrt(
                np.stack([_batch.unit_var(Ui, jc[k], jc[0]) for k in range(1, T)], axis=1))
        tb_f = _fit_cp((Mi - Mc) / seB, times)
        ti_f = _fit_cp((Mi[..., 1:] - Mi[..., :1]) / seI, times[1:])
        tc_f = _fit_cp((Mc[..., 1:] - Mc[..., :1]) / seC, times[1:])
    dd = np.asarray(times, float)
    pre_b = dd[None, :] < np.where(np.isnan(tb_f), np.inf, tb_f)[:, None]
    pre_i = np.concatenate([np.ones((len(ix), 1), bool),
                            dd[None, 1:] < np.where(np.isnan(ti_f), np.inf, ti_f)[:, None]], axis=1)
    pre_c = np.concatenate([np.ones((len(ix), 1), bool),
                            dd[None, 1:] < np.where(np.isnan(tc_f), np.inf, tc_f)[:, None]], axis=1)
    fc = np.where(pre_c, Mc[:, :1], Mc)            # control at its first value before its own change point
    base = np.where(pre_b[:, :1], fc[:, :1], Mi[:, :1])   # the intervention group's first value as the draws see it
    fi = np.where(pre_i, base, Mi)                 # the intervention group at that one baseline before onset
    fi = np.where(pre_b, fc, fi)                   # and on the control before divergence
    g1 = dd[1:]
    r_ = np.arange(len(ix))
    with np.errstate(divide="ignore", invalid="ignore"):
        Zb = ((fi - fc) / seB)[:, 1:]               # the centres of the two series at time points 2..K
        Zi = (fi[:, 1:] - fi[:, :1]) / seI
    jb = np.searchsorted(g1, np.fmax(np.nan_to_num(tb_f, nan=np.inf), g1[0]))
    jI = np.searchsorted(g1, np.nan_to_num(ti_f, nan=np.inf))
    zb = np.where(jb < len(g1), np.abs(Zb[r_, np.minimum(jb, len(g1) - 1)]), 0.0)
    zi = np.where(jI < len(g1), np.abs(Zi[r_, np.minimum(jI, len(g1) - 1)]), 0.0)
    thr_b = np.fmax(ORDER_Z, np.nan_to_num(zb) / 2)[:, None, None]
    thr_i = np.fmax(ORDER_Z, np.nan_to_num(zi) / 2)[:, None, None]
    return dict(Mi=Mi, Mc=Mc, seB=seB, seI=seI, sdi=sdi, sdc=sdc, Lf=Lf, Dh=Dh, fi=fi, fc=fc, Zb=Zb, Zi=Zi,
                jb=jb, jI=jI, zb=zb, zi=zi, thr_b=thr_b, thr_i=thr_i, gx=np.append(g1, np.inf))


def _change_point_timing(M, N, col, times, control, intervention, SEB, group_var, screened_B, screened_I, n_boot, ci,
                        penalty, seed, chunk=1000, keys=None, U=None, order_refine=True, fdr=0.05):
    P_, T = M.shape[0], len(times)
    s2p = _group_posterior(group_var, (control, intervention), P_)
    out = {k: np.full(P_, np.nan) for k in
           ("divergence_change_point", "divergence_change_point_lo", "divergence_change_point_hi", "onset_change_point", "onset_change_point_lo", "onset_change_point_hi",
            "onset_first_p", "divergence_first_p", "same_sampling_interval_p", "_order_diff", "_order_diff_lo", "_order_diff_hi")}
    sel = np.where(screened_B | screened_I)[0]
    if sel.size == 0:
        return out
    if keys is None:
        keys = feature_keys(range(P_))            # row positions: free of the other rows, not of the row order
    lo_q, hi_q = (1 - ci) / 2, (1 + ci) / 2
    order_models = {}
    for c0 in range(0, sel.size, chunk):
        ix = sel[c0:c0 + chunk]
        gens = feature_rngs(seed, keys[ix])       # each feature's own stream
        frame = _order_frame(M, N, col, times, control, intervention, SEB, s2p, U, ix)   # no random numbers drawn
        Mi, Mc, seB, seI, sdi, sdc = (frame[k] for k in ("Mi", "Mc", "seB", "seI", "sdi", "sdc"))
        Lf, Dh = frame["Lf"], frame["Dh"]

        def draw_pair(centre_i, centre_c, gens):
            """draws of the intervention and control cell means around the centres centre_i, centre_c (rows x T)"""
            zi = _stack_draws(gens, lambda g: g.standard_normal((n_boot, T)))
            zc = _stack_draws(gens, lambda g: g.standard_normal((n_boot, T)))
            if Lf is None:
                return (centre_i[:, None, :] + sdi[:, None, :] * zi, centre_c[:, None, :] + sdc[:, None, :] * zc)
            z = np.concatenate([zi, zc], axis=2)                          # rows x n_boot x 2T
            w = Dh[:, None, :] * np.einsum("pij,pbj->pbi", Lf, z)
            return centre_i[:, None, :] + w[..., :T], centre_c[:, None, :] + w[..., T:]

        def change_points(m_int, m_ctl, sB, sI):
            return (_change_point((m_int - m_ctl) / sB, times, penalty),
                    _change_point((m_int[..., 1:] - m_int[..., :1]) / sI, times[1:], penalty))

        # point estimates. A screened series whose standardised values never justify a free time point under
        # `penalty` keeps NaN (no change point) and stays out of the lag functions; forcing a non-empty free segment
        # would put such change points on the last time point, so it is not done.
        tb = _change_point((Mi - Mc) / seB, times, penalty)
        ti = _change_point((Mi[..., 1:] - Mi[..., :1]) / seI, times[1:], penalty)
        di, dc = draw_pair(Mi, Mc, gens)
        tb_s, ti_s = change_points(di, dc, seB[:, None, :], seI[:, None, :])
        tb_s = np.where(np.isnan(tb_s), np.inf, tb_s); ti_s = np.where(np.isnan(ti_s), np.inf, ti_s)
        # Compare divergence and onset on the common grid excluding the first time point.
        # Draw from the fitted cell means so noise at the null time points is sampled once.
        # The onset fit uses a common baseline before divergence. The fitted change
        # points use a penalty that grows with the series. A draw crosses at the
        # first standardised step above max(ORDER_Z, half the fitted step).
        # the fitted centres, their first time points and the thresholds of the draws (_order_frame)
        fi, fc, thr_b, thr_i = frame["fi"], frame["fc"], frame["thr_b"], frame["thr_i"]
        di2, dc2 = draw_pair(fi, fc, gens)

        gx = frame["gx"]
        if order_refine:
            for j, row in enumerate(ix):
                if screened_B[row] and screened_I[row]:
                    order_models[row] = (fi[j], fc[j], sdi[j], sdc[j],
                                         None if Lf is None else Lf[j],
                                         None if Lf is None else Dh[j], seB[j], seI[j],
                                         thr_b[j, 0, 0], thr_i[j, 0, 0], gx)

        def first_beyond(Z, c):
            """(earliest, latest) time point of a draw's change point: the first observed time point beyond c, and the
            first time point after the last observed time point within c before it. A missing time point (NaN) may be
            the first time point beyond c, so the change point of the draw is only known to lie between the two;
            without missing time points they are equal."""
            fin = np.isfinite(Z)
            hit = fin & (np.abs(np.where(fin, Z, 0.0)) > c)
            Kg = Z.shape[-1]
            j_hi = np.where(hit.any(-1), hit.argmax(-1), Kg)
            within = fin & ~hit & (np.arange(Kg) < j_hi[..., None])
            j_lo = np.where(within.any(-1), Kg - within[..., ::-1].argmax(-1), 0)
            return gx[j_lo], gx[j_hi]
        with np.errstate(divide="ignore", invalid="ignore"):
            tb_lo, tb_o = first_beyond(((di2 - dc2) / seB[:, None, :])[..., 1:], thr_b)
            ti_lo, ti_o = first_beyond((di2[..., 1:] - di2[..., :1]) / seI[:, None, :], thr_i)
        gb, gi = screened_B[ix], screened_I[ix]
        out["divergence_change_point"][ix] = np.where(gb, tb, np.nan)
        out["onset_change_point"][ix] = np.where(gi, ti, np.nan)
        for key, ts, g in (("divergence", tb_s, gb), ("onset", ti_s, gi)):
            with np.errstate(invalid="ignore"):
                lo_, hi_ = np.quantile(ts, lo_q, axis=1), np.quantile(ts, hi_q, axis=1)
            # a quantile interpolated between two draws outside the window (inf) is inf, not nan
            lo_, hi_ = np.where(np.isnan(lo_), np.inf, lo_), np.where(np.isnan(hi_), np.inf, hi_)
            out[f"{key}_change_point_lo"][ix] = np.where(g, lo_, np.nan)
            out[f"{key}_change_point_hi"][ix] = np.where(g, hi_, np.nan)
        both = gb & gi
        # a draw contradicts an order when the order can fail anywhere within the two change points' ranges (a
        # missing time point leaves a range; without missing time points each range is one time point)
        out["onset_first_p"][ix] = np.where(
            both, (1 + (ti_o >= tb_lo).sum(axis=1)) / (n_boot + 1), np.nan)
        out["divergence_first_p"][ix] = np.where(
            both, (1 + (tb_o >= ti_lo).sum(axis=1)) / (n_boot + 1), np.nan)
        # same sampling interval: the share of draws that put both change points on the same sampled
        # time point, which on a sampled grid means both changes began in the same sampling interval (both times are
        # interval-censored). A draw with no change point in either series is not counted as the same interval, nor
        # is a draw whose change point a missing time point leaves undetermined.
        same = (ti_o == tb_o) & np.isfinite(ti_o) & (ti_lo == ti_o) & (tb_lo == tb_o)
        out["same_sampling_interval_p"][ix] = np.where(both, (1 + (~same).sum(axis=1)) / (n_boot + 1), np.nan)
        # onset minus divergence time on the common grid, the fitted centres' first time points and the `ci`
        # percentile interval of the paired order draws (a draw without a change point in a series counts as
        # infinite; no change point in either gives no difference)
        with np.errstate(invalid="ignore"):
            dd_ = np.where(np.isinf(ti_o) & np.isinf(tb_o), np.nan, ti_o - tb_o)
            point_ = gx[frame["jI"]] - gx[frame["jb"]]
            some = ~np.all(np.isnan(dd_), axis=1)                    # a row without a difference gives NaN
            qs_ = (np.full(len(dd_), np.nan), np.full(len(dd_), np.nan))
            if some.any():
                qs_[0][some] = np.nanquantile(dd_[some], lo_q, axis=1, method="lower")
                qs_[1][some] = np.nanquantile(dd_[some], hi_q, axis=1, method="higher")
        out["_order_diff"][ix] = np.where(both, np.where(np.isinf(gx[frame["jI"]]) & np.isinf(gx[frame["jb"]]), np.nan,
                                                         point_), np.nan)
        out["_order_diff_lo"][ix] = np.where(both, qs_[0], np.nan)
        out["_order_diff_hi"][ix] = np.where(both, qs_[1], np.nan)
    if order_refine:
        from .order_bootstrap import refine_order, core_counts
        rows = np.flatnonzero(np.isfinite(out["onset_first_p"]))
        names = ("onset_first_p", "divergence_first_p", "same_sampling_interval_p")
        p = np.column_stack([out[name][rows] for name in names])
        refined = refine_order(p, lambda j, rng, n: core_counts(order_models[rows[j]], rng, n),
                               keys[rows], seed, fdr, n_boot)
        for j, name in enumerate(names):
            out[name][rows] = refined[:, j]
    return out


FAR_DF, FAR_Z = 100.0, 25.0      # see _nct_tail


def _nct_tail(x, df, nc, upper):
    """cdf (upper=False) or survival function (upper=True) of the noncentral t, normal for an infinite df. Where scipy
    returns NaN (far in a tail) the reflection cdf(x; df, nc) = sf(-x; df, -nc) is used, and where that also fails the
    normal approximation of Abramowitz and Stegun 26.7.10 (z below). With df of at least FAR_DF and |z| above FAR_Z,
    where the value is 1 or below 1e-137, it is taken from this approximation: scipy's series does not converge there
    (it warns) or gives values above the true one by many orders of magnitude. The reflection and the approximation are
    computed only at the cells that need them, which gives the same values."""
    x, df, nc = np.broadcast_arrays(np.asarray(x, float), np.asarray(df, float), np.asarray(nc, float))
    fin = np.isfinite(df)
    d1 = np.where(fin, df, 1.0)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        z = np.where(fin, (x * (1 - 1 / (4 * d1)) - nc) / np.sqrt(1 + x * x / (2 * d1)), x - nc)
        far = fin & (d1 >= FAR_DF) & (np.abs(z) > FAR_Z)
        out = np.full(x.shape, np.nan)
        near = ~far
        if near.any():
            out[near] = (stats.nct.sf if upper else stats.nct.cdf)(x[near], d1[near], nc[near])
        # the reflection cdf(x; df, nc) = sf(-x; df, -nc) is exact and finite where scipy's lower tail is not
        bad = near & ~np.isfinite(out)
        if bad.any():
            out[bad] = (stats.nct.cdf if upper else stats.nct.sf)(-x[bad], d1[bad], -nc[bad])
        bad = far | ~(fin & np.isfinite(out))
        if bad.any():
            out[bad] = stats.norm.sf(z[bad]) if upper else stats.norm.cdf(z[bad])
    return np.clip(out, 0.0, 1.0)


def _nct_cdf(x, df, nc):
    return _nct_tail(x, df, nc, False)


def _nct_sf(x, df, nc):
    return _nct_tail(x, df, nc, True)


def _persistence_tests_bound(b, se, df, d_sd, pk, sk, f, df_row, noncentral, share, *, persistent_only=False):
    """Persistence tests whose margin has a peak part estimated from the data (persistence_peak="bound").

    The margin of each claim is min(d_sd, f * a simultaneous confidence bound on the largest |value| before the tail):
    the lower bound max_j(|E_j| - c SE_j) for "transient" (equivalence), the upper bound max_j(|E_j| + c SE_j) for
    "persistent" (TREAT), with c the t quantile at 1 - share * alpha / (2L) over the L time points before the tail, so
    that the margin is at most (transient) or at least (persistent) the true one except with probability share * alpha.
    The test itself then runs at (1 - share) * alpha. "transient" is the intersection-union test of the two parts of the
    margin (the larger of the P value at k SD, noncentral, and the P value at f x the lower bound, shifted), which is
    monotone in alpha; "persistent"
    tests at the smaller of the two parts. The margin depends on alpha and certification is monotone in alpha, so each P value is the
    smallest alpha at which the claim is certified. The search bisects on log alpha.
    With persistence_peak="se", use the pre-tail values adjusted by one standard error.
    """
    P_, L = pk.shape
    q_fin = np.isfinite(df_row)
    b, se, df = np.broadcast_arrays(np.asarray(b, float), np.asarray(se, float), np.asarray(df, float))
    has_sd = np.isfinite(d_sd)

    # Bisect only rows that can pass at the current bound.
    def bound(a, ix, sign):
        """the lower (sign -1) or upper (sign +1) simultaneous bound of the peak at level share * a, rows ix"""
        q = 1.0 - share * a / (2.0 * L)
        with np.errstate(invalid="ignore"):
            c = np.where(q_fin[ix], stats.t.ppf(q, np.where(q_fin[ix], df_row[ix], 1.0)), stats.norm.ppf(q))[:, None]
            return np.nanmax(np.where(np.isfinite(pk[ix]), pk[ix] + sign * c * sk[ix], -np.inf), axis=1)

    # "transient" as an intersection-union test of the two parts of the margin: |value| < k SD (noncentral test at
    # the SD part) and |value| < f x peak (shifted test at f x the lower bound), P = the larger. A switch between
    # the two tests where f x LCB(alpha) crosses k SD would make the certification non-monotone in alpha.
    # The SD part does not depend on alpha.
    d_inf = np.where(has_sd, d_sd, np.inf)
    if not persistent_only:
        p_sd = _transient_of(_cell_p(b, se, df, d_inf, has_sd if noncentral else None, "eq"))

    def difference_transient_p(a, ix):
        lo = (f * np.clip(np.nan_to_num(bound(a, ix, -1), nan=0.0, neginf=0.0), 0, None))[:, None]
        p_peak = _transient_of(_cell_p(b[ix], se[ix], df[ix], lo, None, "eq"))
        return np.where(has_sd[ix, 0], np.fmax(p_sd[ix], p_peak), p_peak)

    def difference_persistent_p(a, ix):
        hi = bound(a, ix, 1)
        tr = np.minimum(d_sd[ix, 0], f * np.where(np.isfinite(hi), hi, np.inf))[:, None]
        mask = (has_sd[ix] & (d_sd[ix] <= tr)) if noncentral else None
        return _persistent_of(_cell_p(b[ix], se[ix], df[ix], tr, mask, "tr"))

    out = []
    every = np.arange(P_)
    for test in ((difference_persistent_p,) if persistent_only else (difference_transient_p, difference_persistent_p)):
        p1 = test(np.ones(P_), every)
        ix = np.where(np.isfinite(p1) & (p1 <= (1 - share)))[0]
        lg_lo, lg_hi = np.full(ix.size, np.log(1e-300)), np.zeros(ix.size)
        if ix.size:
            for _ in range(45):
                mid = 0.5 * (lg_lo + lg_hi)
                a = np.exp(mid)
                pm = test(a, ix)
                ok = np.isfinite(pm) & (pm <= (1 - share) * a)
                lg_hi = np.where(ok, mid, lg_hi); lg_lo = np.where(ok, lg_lo, mid)
        P = np.ones(P_)
        P[ix] = np.exp(lg_hi)
        out.append(np.where(np.isfinite(p1), P, np.nan))
    return out[0] if persistent_only else (out[0], out[1])


def _cell_p(b, se, df, d, m, kind):
    """Per-cell P of the equivalence part |difference| < d (kind "eq") or the TREAT part |difference| > d (kind "tr") of
    _persistence_tests: the noncentral t where the boolean mask `m` is True (a margin in SD units), else the shifted
    central t. Each test is computed only at its own cells."""
    b, se, df, d = np.broadcast_arrays(np.asarray(b, float), np.asarray(se, float), np.asarray(df, float),
                                       np.asarray(d, float))
    m = np.zeros(b.shape, bool) if m is None else np.broadcast_to(np.asarray(m, bool), b.shape)
    p = np.empty(b.shape)
    with np.errstate(invalid="ignore", divide="ignore"):
        c = ~m
        if c.any():
            bc, sc, dc, mc = b[c], se[c], df[c], d[c]
            if kind == "eq":
                p[c] = np.maximum(_t_sf((bc + mc) / sc, dc), _t_sf((mc - bc) / sc, dc))
            else:
                a = np.abs(bc)
                p[c] = _t_sf((a - mc) / sc, dc) + _t_sf((a + mc) / sc, dc)
        if m.any():
            bn, sn, dn, mn = b[m], se[m], df[m], d[m]
            t, psi = bn / sn, mn / sn
            if kind == "eq":
                p[m] = np.maximum(_nct_cdf(t, dn, psi), _nct_sf(t, dn, -psi))
            else:
                p[m] = _nct_sf(np.abs(t), dn, psi) + _nct_cdf(-np.abs(t), dn, psi)
    return p


def _transient_of(p_eq):
    """transient P of the per-cell equivalence P values: the largest (intersection-union), NaN if any cell is NaN"""
    return np.where(np.isfinite(p_eq).all(axis=1), np.max(p_eq, axis=1), np.nan)


def _persistent_of(p_tr):
    """persistent P of the per-cell TREAT P values: k times the smallest finite one (Bonferroni), NaN if none is finite"""
    k = p_tr.shape[1]
    persistent = np.clip(k * np.nanmin(np.where(np.isfinite(p_tr), p_tr, np.inf), axis=1), 0, 1)
    return np.where(np.isfinite(p_tr).any(axis=1), persistent, np.nan)


def _persistence_tests(b, se, df, delta, sd_unit=None):
    """Per feature, over the tail columns: equivalence |difference| < delta at every column (TOST,
    intersection-union, p = max) and TREAT |difference| > delta at some column (Bonferroni, p = k * min).
    `delta` is one margin, or a pair (margin for equivalence, margin for TREAT).
    `sd_unit`: None, or a pair of boolean (P, 1) masks marking the features whose equivalence / TREAT margin is
    a multiple of the residual SD. For those the statistic t = b / se is referred to the noncentral t with
    noncentrality delta / se. For the between-group differences this is exact, because the margin and the standard error carry
    the same pooled SD. For a group against its own first time point the margin carries the pooled SD and the standard
    error the group's own SD, so the test is close to exact when the two groups have similar variances and rejects
    slightly more often than the nominal level when the tested group has a smaller SD than the other group;
    the shift (b -/+ delta) / se against the central t, used for a margin on the data scale, leaves out the error of
    an estimated margin and is anticonservative at a margin in SD units."""
    d_eq, d_tr = delta if isinstance(delta, tuple) else (delta, delta)
    m_eq, m_tr = sd_unit if sd_unit is not None else (None, None)
    return _transient_of(_cell_p(b, se, df, d_eq, m_eq, "eq")), _persistent_of(_cell_p(b, se, df, d_tr, m_tr, "tr"))


def _combine_screen_p(p_simes, p_f):
    pc = [np.clip(x, 1e-15, 1 - 1e-15) for x in (p_simes, p_f)]
    tc = 0.5 * np.tan((0.5 - pc[0]) * np.pi) + 0.5 * np.tan((0.5 - pc[1]) * np.pi)
    p = np.clip(0.5 - np.arctan(tc) / np.pi, 0, 1)
    p[~np.isfinite(p_f)] = p_simes[~np.isfinite(p_f)]
    return p


def _stagewise(Pm, alpha, confirm="stagewise", screen_p=None):
    """Screen, then confirm. Returns (screen q, screened rows, confirmed cells, step-down level).

    Screen: Simes across the columns of each row, BH across rows. Confirm: the step-down rule across the
    columns of each screened row, at alpha_II = R * alpha / G for confirm="stagewise" (R rows
    screened out of G), or at the full alpha for confirm="full". alpha_II is the
    confirmation level of Heller et al. 2009 and stageR (Van den Berge et al. 2017), under which
    the overall FDR -- a screened row counts as a false discovery if it is null or if any of its
    confirmed cells is null -- is controlled at alpha. At the full alpha it is not.
    """
    q = _bh_all(_simes(Pm) if screen_p is None else screen_p)
    screened = q < alpha
    R, G = int(screened.sum()), Pm.shape[0]
    level = alpha * R / G if confirm != "full" else alpha
    H = (_holm(Pm, level) & screened[:, None]) if R > 0 else np.zeros(Pm.shape, dtype=bool)
    return q, screened, H, level


def max_abs_interval(E, SE, DF, alpha):
    """Largest absolute value of a series over its time points with a simultaneous (1 - alpha) interval: each value
    gets the two-sided t interval at alpha / K (Bonferroni over the K finite values), so that every interval holds
    with probability at least 1 - alpha, and the largest |value| lies between max_t (|E_t| - c_t SE_t), floored at
    zero, and max_t (|E_t| + c_t SE_t). Returns (estimate, lower, upper); NaN for a row without a finite value."""
    E, SE, DF = (np.asarray(x, float) for x in (E, SE, DF))
    fin = np.isfinite(E) & np.isfinite(SE)
    K = np.maximum(fin.sum(axis=1), 1)[:, None]
    with np.errstate(invalid="ignore", divide="ignore"):
        c = np.where(np.isfinite(DF), stats.t.isf(alpha / (2 * K), np.where(np.isfinite(DF), DF, 1.0)),
                     stats.norm.isf(alpha / (2 * K)))
        a = np.where(fin, np.abs(E), -np.inf)
        est = a.max(axis=1)
        lo = np.where(fin, np.abs(E) - c * SE, -np.inf).max(axis=1)
        hi = np.where(fin, np.abs(E) + c * SE, -np.inf).max(axis=1)
    any_ = fin.any(axis=1)
    return np.where(any_, est, np.nan), np.where(any_, np.maximum(lo, 0.0), np.nan), np.where(any_, hi, np.nan)


def _cell_stats(X, cells):
    """Group means, counts, and a pooled within-cell variance with eBayes moderation."""
    P = X.shape[0]
    keys = sorted(set(cells))
    col = {k: j for j, k in enumerate(keys)}
    M = np.full((P, len(keys)), np.nan)
    N = np.zeros((P, len(keys)))
    for k in keys:
        idx = np.where(cells == k)[0]
        sub = X[:, idx]
        N[:, col[k]] = np.sum(~np.isnan(sub), axis=1)
        M[:, col[k]] = _nanmean_rows(sub)      # a cell with no value is NaN
    SS = np.zeros(P)
    for k in keys:
        idx = np.where(cells == k)[0]
        d = X[:, idx] - M[:, [col[k]]]
        SS += np.nansum(d * d, axis=1)
    df = np.sum(~np.isnan(X), axis=1) - np.sum(N > 0, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        s2 = SS / df
    s2[df <= 0] = np.nan
    return M, N, s2, df, col


def _test_intervention(matrix, meta, group_col, control, intervention, time_col="day", label_col=None,
         min_reps=2, fdr=FDR, screen="f", baseline_variance="own",
         peak_nan=True, warn_first_time_point=True, confirm="stagewise",
         persistence_margin="sd:2&peak:0.5", timing="change_point", n_boot=200, ci=0.90, change_point_penalty=None,
         seed=0, persistence_tail="mean", timing_margin="sd:2&peak:0.5", tail_covariance="shared", margin_test="noncentral",
         baseline_sd="own", persistence_peak="bound", reliable_sd=0.40, onset_first_share=0.5, batch_col=None,
         subject_col=None, _subject_model="robust", timing_certificate="interval", timing_width=1,
         timing_shares=None, pool_variance=None, order_refine=True, retain_samples=True, n_needed=False,
         time_variance=None):
    """The divergence test, the change point test and the persistence test of the intervention group
    (`intervention`) against the control group (`control`) along `time_col`.

    matrix : DataFrame, features x samples
    retain_samples : retain sample values and design labels in result attrs for
        joint sample resampling by the layer lag tests. False omits these data
        and leaves only feature resampling available.
    meta   : DataFrame indexed by sample id, must contain group_col and time_col
    pool_variance : None ("all") | "all" | "weighted" | "per_time_point"
        "all" pools residual variance over time. "weighted" estimates a common
        multiplier of each time point across features and pools weighted residuals. "per_time_point"
        moderates the residual variance of each time point separately and uses the smallest
        component degrees of freedom for contrasts. Its divergence screen uses
        Simes rather than a shared-denominator F test. The prior of a time point is
        fitted to the features of that time point, with its degrees of freedom limited by
        those of the pooled variances (timevariance.fit); with correlated features
        and few replicates per time point "per_time_point" is less well calibrated than
        "all". The SD for margins is the
        RMS posterior residual SD over time points for "per_time_point" and the weighted
        residual SD for "weighted". Both alternatives propagate cell
        covariance through timing and persistence and require independent cells
        without batch_col or subject_col.
    time_variance : None ("anchored" with pool_variance="all") | "anchored" | "pooled". The variance of the
        single-time-point tests of the difference (the time points with a difference, attrs["confirmed_time_points"], and
        `pre_existing_call`; the same P values enter the Simes screen of screen="simes" and confirm="joint"). The
        divergence screen of screen="f" and the divergence-time certificate keep the variance pooled over the time points.
        "anchored": the residual variance of the feature at that time point, moderated towards the feature's own
        variance pooled over the other time points (itself moderated across features), with one prior df nu and one
        scale c for all features and time points (the scaled F fit of limma's fitFDist on the log ratios, nu at most
        the df of the anchor); the difference is tested by the moderated t on nu + d_k df (kudirect.timevariance). When the
        variance does not change over time nu is large and the test is that of "pooled". "pooled": the moderated t on
        the variance pooled over the time points. With batch_col the
        residual df of a time point are those left after its batch coefficients. Not with subject_col (the difference at a
        time point is then tested against the variance between the subjects at that time point alone) or with
        pool_variance "weighted" or "per_time_point" (None keeps their variance). The fit is in
        `.attrs["anchored_variance"]` (s2_post, df_total, nu, scale, the anchor and the variance of each time point,
        and se, t, p of each difference); `.attrs["difference_stats"]` keeps the pooled contrasts of the screen.
    control : the control group's value in group_col (e.g. "control")
    intervention : the group compared against it (e.g. "intervention")
    order_refine : bool, default True
        Redraw order probabilities near the rejection threshold with at least
        40,000 independent draws per candidate. False uses n_boot draws only.
        The descriptive timing intervals always use n_boot draws.
    batch_col : None (default) | name of a column of `meta` holding the batch of each sample. With a batch, each
        feature is fitted by the linear model with one coefficient per group x time cell plus treatment-coded batch
        dummies (limma: ~ 0 + group:time + batch). The residual variance and its df, n - rank(X), go into the same
        empirical Bayes prior fit. The cell means are the cell coefficients at the sample-weighted average batch (so
        they stay on the data scale) and every standard error is the moderated variance times the quadratic form of
        the fitted covariance of the cell means (a batch shared by cells correlates them), in every test (the
        divergence F, the time tests, the persistence tests and the change-point draws). A batch that is constant
        within each cell it occurs in, or otherwise confounded with the cells, cannot be separated from the groups
        and time points and raises a ValueError.
    subject_col : None (default) | name of a column of `meta` holding the subject (participant, animal, plant) of each
        sample, for designs in which the same subject is sampled at several time points. Each feature is fitted
        by the mixed model cell mean + subject effect + residual (see kudirect.subject):
        the between-subject and the within-subject mean squares are each moderated by their own prior, the
        cell means are the generalised least squares estimates, and every standard error, the divergence screen, the
        flat parts of the time tests, the tails of the persistence tests and the change point draws use the fitted
        covariance of the cell means; the degrees of freedom of a contrast are nu_w within subjects, nu_b between
        subjects and their share-weighted harmonic mean for a mixed contrast (never above Satterthwaite).
        The difference at each time point is tested against the variance between the subjects at that time point alone
        (valid whatever the covariance of a subject over time is). There is one model and no choice of model.
        A group's own variance (baseline_variance="own") comes from the subject fit of that group alone; the cell
        means stay those of the joint fit and their covariance is that of this estimator under the group's variance
        components.
        Not available together with batch_col. If no subject is sampled more than once a SubjectWarning is given and
        the analysis runs without it. If a group has fewer than six subjects a SubjectWarning is given and the calls
        are returned.
        With subject_col=None the samples of a cell are treated as independent.
    timing_certificate : "interval" (default) | "point". The certificate of the divergence time and the onset
        time. "interval": the two ends of the interval are certified (_interval_certificate), the certificate chooses
        the interval (_interval_select), and the ends are returned in divergence_time_lo, divergence_time_hi, onset_time_lo and
        onset_time_hi; divergence_change_point and onset_change_point stay the change point estimates. "point": the certificate on
        the sampling interval that ends at the change point estimate (onset_first_share acts with "point" only).
    timing_width : 1 (default) | whole number | None. The largest number of sampling intervals that a reported
        interval may span (None: any width, including "at or before t_k" for any time point).
    timing_shares : None (default) | two numbers | dict with the keys "divergence" and "onset". The shares of the
        level of the upper end and of the lower end of a certified interval (None: INTERVAL_SHARES).
    screen : "f" (default) two-stage discovery by the moderated F of the divergences at
             all time points with BH across features, then within-feature step-down localisation;
             "simes" screens by the Simes combination of the per-time-point
             P values instead, which needs one strong time point and so misses small differences spread over
             many time points at few replicates (the F screen equals limma's F test); "simes_f" the Cauchy
             combination of both. "union" calls a feature when any time point passes its own
             BH test and has no overall FDR guarantee. With confirm="joint" the screen is the Simes combination of
             the three families whatever `screen` is ("f", "simes" or "simes_f"), and "union" is refused; the screen
             that ran is in `.attrs["screen"]` and the argument in `.attrs["screen_requested"]`.
    reliable_sd : 0.40 (default) | positive number. `reliable` is True where the residual SD (`residual_sd`) lies below
             it. The threshold is on the scale of the input data. It is recorded in
             attrs["reliable_sd"] and determines the `reliable` flag.

    baseline_variance : "own" (default) | "pooled"
        Residual variance used for the two OWN-BASELINE families (each group at a time point against the same group at
        the first time point: first_response_time, control_first_response_time and the onset and response
        columns). "own" estimates it, and its empirical
        Bayes prior, from that group's own cells only; "pooled" uses the variance pooled
        over both groups. An own-baseline contrast involves one group's cells only, so its
        variance is that group's. Pooling is appropriate when the groups share a residual
        variance. The between-group family uses the pooled residual model.
    peak_nan : bool, default True
        A row with no finite effect at any time point gets NaN for the time, the direction and the size of its
        largest value (max_abs_response_time, control_max_abs_response_time, response_direction,
        control_response_direction, max_abs_response, max_abs_difference_time, difference_direction).
        False reports the first sampled time point with zero direction and size.
    warn_first_time_point : bool, default True
        The first time point of the analysis is the earliest time point with `min_reps` in BOTH groups. When that is
        not the first sampled time point a `FirstTimePointWarning` is emitted. It is always recorded in
        `res.attrs["first_time_point"]` whatever this is set to.

    confirm : "stagewise" (default) | "joint" | "full"
        The level at which the step-down rule localises time points within a feature that passed the screen (the P value
        of rank i among the K time points passes when p(i) <= alpha_II / (K - i + 1)).
        "stagewise" uses alpha_II = R * fdr / G per family (Heller 2009; stageR), which controls
        the overall FDR of "this feature diverges, and at these time points". "full" uses fdr
        itself and does not. "joint" screens and confirms the three families together (between-
        group, intervention against its first time point, control against its first time point), so a statement that
        combines them, such as
        onset before divergence, is controlled as one unit. The levels used are in
        `res.attrs["confirm_level"]`.
    persistence_margin : "sd:2&peak:0.5" (default) | None | float | "sd:k" |
        "peak:f" | "sd:k&peak:f"
        At the
        tail of the persistence tests (persistence_tail), the between-group difference is tested two ways
        against one margin: equivalence, |difference| < margin (two one-sided tests, Schuirmann
        1987; inside limma as Derycke et al. 2018), and TREAT, |difference| > margin (McCarthy & Smyth
        2009). `difference_persistence_call` is "difference transient", "difference persistent" or "undetermined"
        according to the persistence_tail rule, at the between-group confirmation level, for features with the call
        "divergence" only.
        The margin: a float on the data scale;
        "sd:k", k times the feature's posterior residual sd; "peak:f", f times the feature's
        largest difference BEFORE the tail, with each claim given the margin least favourable to it:
        with persistence_peak="bound" (the default) a simultaneous lower confidence bound on that peak for
        "difference transient" and an upper one for "difference persistent" (see persistence_peak); with
        persistence_peak="se" the pre-tail differences shrunk by one standard error for "difference transient" and
        inflated by one for "difference persistent", so a noisy peak can make neither claim easier (with one shared
        margin a noisy peak makes "difference persistent" too easy at few replicates).
        k > 0 and 0 < f <= 1, each part at most once, and a number must be positive; anything else raises a
        ValueError. With three independent replicates per group, the standard error of a
        difference is about 0.82 residual SD, limiting how small a margin can be certified.
        "sd:k&peak:f" (the default) takes, for each claim, the smaller of the two margins, so
        "difference transient" needs the difference within k sd AND below f of its peak, and a difference that stays at
        its peak is never called transient however small it is.
        Columns `difference_transient_p`, `difference_persistent_p`, `difference_persistence_call`; the margin used is in
        `.attrs["persistence_margin"]`.
    persistence_tail : "mean" (default) | "each" | "last". The tail of the persistence tests. "mean" tests the
        precision-weighted mean of the last two usable time points. "difference transient" requires mean equivalence
        and no individual tail TREAT P below the same confirmation level. "difference persistent" tests the
        joint null that every tail value is within the margin. `difference_transient_p` reports the mean
        equivalence P before the individual checks. With more than one tail point, `difference_persistent_p` is
        a weighted Bonferroni P value. The mean TREAT test gets 90% of the confirmation level
        and the individual tests share the remaining 10% equally. The rule is valid under any
        dependence because every component P is valid under the joint null. "each" tests each of the last two
        ("difference transient" needs equivalence at both, "difference persistent" needs TREAT at one of
        them, Bonferroni over the two). "last" tests the last usable time point alone. The peak part of the
        margin is read from the time points before the tail: with "mean" and "each" it leaves out the second-to-last
        usable time point, with "last" it reads every time point before the last. With "mean", a difference that peaks at the
        second-to-last usable time point and is back within the margin at the last can therefore be called "difference persistent": the mean
        of the two lies beyond a margin that the peak does not enter. This is more likely when the last sampling
        interval is long against the time scale of the response, and the same holds for the responses of
        `response_persistence_call` and `control_response_persistence_call`. "last" tests only what the last time point
        shows, so a difference that is back within the margin there is not called persistent, at the price of the replicates of the second-to-last time point (fewer persistent calls
        for differences that do persist, at small replicate numbers).
        The same two tests on the response of the intervention group (its change from its own first time point) at
        the tail give `response_back_to_baseline_p`, `response_sustained_p` and `response_persistence_call`:
        is the intervention response back at its own first time point ("response back to baseline"), "response
        sustained", "undetermined", or "onset not significant" if the feature fails the onset screen.
        `control_response_back_to_baseline_p`, `control_response_sustained_p` and `control_response_persistence_call`
        are the same call for the control group.
        `difference_persistence_call` reads "divergence not significant" for a feature whose difference did not pass
        the divergence screen or has no confirmed difference time. The response persistence test requires only the
        onset screen.
    tail_covariance : "shared" (default) | "independent". The tail values of a group against its own
        first time point share the mean of the first time point, so their precision-weighted mean has variance
        (sum_i sum_j w_i w_j C_ij) / (sum w)^2 with C_jj = SE_j^2 and C_ij = s^2 / n_1 off the diagonal.
        "independent" uses 1 / sum w. At equal replication this is two thirds of the shared-baseline
        variance. The between-group differences use separate samples at each time point.
    margin_test : "noncentral" (default) | "shifted". The tail tests of the three persistence calls
        against a margin that is a multiple of the residual SD (the "sd:k" part when it is the smaller part)
        refer t = value / se to the noncentral t with noncentrality margin / se, exact for the between-group differences and
        close to exact for a group against its own first time point (see _persistence_tests). "shifted" compares
        (value -/+ margin) / se with the central t, which treats the estimated margin as known and is anticonservative
        at the margin. A margin from the "peak:f" part or a number keeps the shifted test.
    baseline_sd : "own" (default) | "pooled". The "sd:k" part of the margin of the two response
        persistence tests is k times that group's own posterior SD, the SD its standard errors carry (as the onset-time test
        does), so the noncentral tests are exact. "pooled" uses the pooled between-group SD, under which "response back
        to baseline" is called slightly more often than the nominal level when the tested group has a smaller SD than
        the other.
    persistence_peak : "bound" (default) | "se". The "peak:f" part of the margins of the three
        persistence tests as f times a simultaneous confidence bound on the largest |value| before the tail, with a
        quarter of the level for the bound (kudirect.core.PERSISTENCE_BOUND_SHARE; see _persistence_tests_bound); "se" shrinks
        or inflates the peak by one standard error, which is anticonservative when the peak part binds.
    ci : 0.90 (default) | 0.95
        Level of the change-point intervals. 0.90 is the two-sided interval whose tails are the
        one-sided 5% levels of the order test and the tail tests; 0.95 widens the intervals.
    timing : "change_point" (default) | None
        Onset and divergence as ESTIMATES with intervals, not as "the first time point that survived
        correction". Reading the first significant time point as the onset accepts
        the null at the earlier time points, treats separate tests as a pattern and never tests the
        difference between a significant and a non-significant time point (Rousselet 2025, Eur J
        Neurosci), so an order of onset and divergence read from first significant time points can be
        wrong. Here each standardised series (between-group difference; intervention group vs its
        own baseline) is fitted by a zero-then-free change-point model, the start of the free
        segment minimising sum_{j<k} z_j^2 + change_point_penalty * (K - k + 1), that is change_point_penalty times the number of observed
        time points from the k-th on (k = 1..K; as `_change_point` and the Methods; default CHANGE_POINT_PENALTY = 3.84, the 95%
        point of chi-square(1)), and its uncertainty comes from `n_boot` parametric draws of the cell means from the
        fitted means and each group's posterior variance (independent samples per cell).
        The SAME draws give both series, so their order is tested on the paired
        difference. The order test draws around the fitted zero-then-free means (the control group
        around its own fitted means; fits at penalty max(FIT_PENALTY, (largest |z| of the series /
        FIT_SCALE)^2)), evaluates both change points on the common grid of time points 2..K (the onset series
        cannot start before time point 2), places a draw's change point on the first time point beyond
        max(ORDER_Z, half the centre's standardised step at its fitted first time point), and is otherwise the
        same paired comparison. Columns `divergence_change_point`, `divergence_change_point_lo`,
        `divergence_change_point_hi`, `onset_change_point`, `onset_change_point_lo`,
        `onset_change_point_hi` (a `ci` percentile interval; inf = not within the window) and
        `onset_first_p` / `divergence_first_p`, the bootstrap proportion of draws contradicting each order
        (+1 corrected), and `same_sampling_interval_p`, the proportion of draws that do not put both change points in the same
        sampling interval (+1 corrected; a draw without a change point in either series counts against).
        Features outside the respective screen get NaN. `onset_divergence_order_p` is min(1, 2 * min(onset_first_p,
        divergence_first_p)); `onset_divergence_order_q` applies BH across features with finite onset_first_p (both
        screens). `onset_divergence_order_call` is directional when onset_divergence_order_q < fdr, choosing the smaller
        directional P (ties: divergence first).
        Among remaining tested, non-pre-existing features, `same_sampling_interval_q` applies BH to same_sampling_interval_p; same_sampling_interval_q < fdr
        gives "same sampling interval". Other calls are "not significant", or "not tested" for a
        feature outside either screen or a pre-existing feature that is neither onset first nor
        divergence first, whose start the draws (from the second sampled time point) cannot place in one sampling
        interval;
        its onset_first_p and divergence_first_p are still reported. `seed` fixes the draws: each feature
        draws from its own stream, seeded by `seed` and a stable hash of its row name, so its values do not
        depend on the order of the rows or on which other features were screened.
        The change point estimate is less biased than the first significant time point, and when
        onset and divergence are truly simultaneous an order is rarely claimed. The price: with few
        replicates a true order is almost never certified for a single feature; layer-level orders,
        which pool features, carry that weight. The order test draws around means fitted with a penalty that grows
        with the series and has a floor of FIT_PENALTY = 2. The reported change point uses CHANGE_POINT_PENALTY = 3.84,
        the 95% quantile of chi-square(1), unless change_point_penalty is supplied.

    timing_margin : "sd:2&peak:0.5" (default) | "sd:k" | "peak:f" | "sd:k&peak:f" | float
        With timing="change_point" each change point gets a P and a BH q value. `divergence_time_p` / `divergence_time_q`
        test the claim that the divergence began in the sampling interval (t_{k-1}, t_k] that ends at divergence_change_point = t_k:
        the difference departs from zero at t_k and lay within the margin at every earlier sampled time point. At the
        first sampled time point t_1 the claim is that the divergence began at or before t_1 (the difference departs
        from zero at t_1), with P =
        max(screen P, step-down P of t_1 / its share); this is a time value, and "pre-existing" is only the call
        `pre_existing_call` of the divergence test. `onset_time_p` / `onset_time_q` test the same claim for the intervention
        group against its own first time point (with onset_first_share=0; otherwise see below). The margin is the
        smaller of k residual SD and f times the largest |value| of
        the series, the latter estimated by a simultaneous lower confidence bound over the time points; "sd:k" uses k
        residual SD alone (a claim that lets earlier values up to k SD pass, so a response smaller than that can be
        dated late), "peak:f" the peak part alone, and a number is a margin on the data scale. k > 0 and 0 < f <= 1, each
        part at most once, as for persistence_margin; anything else raises a ValueError. The P value is the smallest level at which the feature is
        certified, with the level split over the ways a certified interval can be wrong (kudirect.core.TIME_SHARES:
        difference, flat, margin); q is BH over all features (no change point counts as P = 1), never below the screen q.
        The FDR is controlled for the column divergence_time_call as a whole, the "began in" and "at or before t_1" values together;
        the "began in" values alone carry no separate guarantee, because the BH threshold depends on all rejections.
        `divergence_time_call` and `onset_time_call` read q at `fdr`: "began in (t_{k-1}, t_k]", "at or before t_1" (`divergence_time_call` only,
        the first sampled time point written out), "not significant", "not tested" (outside the screen, or no change
        point estimated); `divergence_time_margin` and `onset_time_margin` give the margin at `fdr` (NaN where no
        earlier time point is tested, at t_1 and at the first possible onset). See _time_test. The shares and the form
        of the flat part are recorded in `.attrs["time_test"]`.

    onset_first_share : float in [0, 1), default 0.5
        Onset only: the two-branch certificate.
        Split alpha between a fixed (t_1, t_2] test and the optimised calibrated interval
        certificate: P=min(1, P0/share, PB/(1-share)). H0 is a zero endpoint OR an
        earlier effect at or beyond the margin. The union bound combines the branches;
        the step-down rule and running-prefix protections permit interval selection within PB.
        Its peak allowance is split equally over the bounds of the time points and the bound of the
        mean of the last three time points;
        SD-cap noncentral-F and peak-cap TOST both must pass. See _onset_time_test for
        its assumptions. BH uses all features.
        Zero uses only the calibrated interval branch. The certificate interval
        can differ from the fitted onset_change_point. The fit, nominal interval, margin
        at fdr and order test are computed independently of this split.
        The split is recorded in res.attrs["time_test"].

    Missing values: a cell with no value for a feature gives a missing (NaN) difference or onset value at
    that time point, never a zero one. The change points skip it (a change point is placed on the first time point after
    the last observed time point of the zero segment, which can be the missing one: among tied time points the earliest
    is taken, a conservative rule that can date a change early), and the order draws count a draw against an
    order wherever the missing time point leaves it possible. A time test whose own time point is missing or whose
    earlier time points include a missing one is not certified (P = 1, the difference or flat part cannot be shown). The
    persistence tests use the observed tail time points: with persistence_tail="mean" the weighted mean of the observed
    ones, with "each" no "difference transient" (equivalence is needed at every tail time point) while "difference
    persistent" can still hold at an observed one, with
    "last" neither call when the last time point is missing (undetermined).

    Response persistence uses the screening family's own confirmation level:
    response_persistence_call uses attrs["confirm_level"]["response"], control_response_persistence_call uses
    ["control_response"]; joint confirmation uses its shared joint level. difference_persistence_call uses the
    between-group level (["difference"]).
    All-feature BH families retain missing P values as P=1 (reported q stays NaN).

    Descriptive outputs: difference_persistence_ratio, fitted change points
    and nominal bootstrap intervals, the times, directions and sizes of the largest values, residual_sd and reliable.

    Returns a DataFrame with one row per feature. The `difference_persistence_ratio` is the
    signed between-group difference at the last time point divided by the difference at its largest, for
    features with the call "divergence" (NaN otherwise) -- an effect-size ratio whose expectation does not
    depend on the replicate count.

    Call columns (decided by the
    criteria of the paper's table; `kudirect.calls(res)` returns them):
    `divergence_call` ("divergence" | "not significant"); `difference_time_call` ("difference at 2, 3, 5" with the
    time points of attrs["confirmed_time_points"], "not significant at every t" for a feature that passes the screen with no
    confirmed time point, "not tested" for a feature outside the screen); `pre_existing_call` ("pre-existing" |
    "not significant"); `divergence_time_call`, `onset_time_call` and `onset_divergence_order_call` (present when
    timing="change_point"); `difference_persistence_call` ("difference transient", "difference persistent",
    "undetermined", "divergence not significant");
    `response_persistence_call` and `control_response_persistence_call` ("response back to
    baseline", "response sustained", "undetermined", "onset not significant"). With persistence_margin=None the
    persistence test does not run: `difference_persistence_call` reads "not tested" for a feature with the call
    "divergence" and "divergence not significant" for every other feature, and `response_persistence_call` and
    `control_response_persistence_call` read "not tested" for every feature. The result also
    carries attrs["screened"], the rows that pass the screen.
    """
    _check_fdr(fdr)                                                    # checks of the inputs
    from .timevariance import resolve
    pool_variance = resolve(pool_variance, batch_col, subject_col)
    from .timevariance import resolve_time_variance
    time_variance = resolve_time_variance(time_variance, pool_variance, subject_col)
    if not isinstance(order_refine, (bool, np.bool_)):
        raise ValueError("order_refine must be boolean")
    _check_columns(meta, group_col=group_col, time_col=time_col)
    _check_distinct(control, intervention)
    if timing == "change_point":
        _check_n_boot(n_boot)
    if baseline_variance not in ("own", "pooled"):
        raise ValueError("baseline_variance must be 'own' or 'pooled'")
    if confirm not in CONFIRM:
        raise ValueError(f"confirm must be one of {CONFIRM}")
    if not any(np.isclose(ci, c) for c in TIMING_CI):
        raise ValueError(f"ci must be one of {TIMING_CI}")
    if screen not in SCREENS:
        raise ValueError(f"screen must be one of {SCREENS} (lower case), not {screen!r}")
    if confirm == "joint" and screen == "union":
        raise ValueError("screen='union' cannot be combined with confirm='joint', which screens the three families "
                         "together by Simes")
    if isinstance(onset_first_share, bool) or not isinstance(onset_first_share, (int, float)) or not (
            np.isfinite(onset_first_share) and 0 <= onset_first_share < 1):
        raise ValueError("onset_first_share must be a number in [0, 1)")
    _parse_persistence_margin(persistence_margin)
    if isinstance(reliable_sd, bool) or not isinstance(reliable_sd, (int, float)) or not (
            np.isfinite(reliable_sd) and reliable_sd > 0):
        raise ValueError("reliable_sd must be a positive number")
    if persistence_tail not in ("mean", "each", "last"):
        raise ValueError("persistence_tail must be 'mean', 'each' or 'last'")
    if tail_covariance not in ("shared", "independent"):
        raise ValueError("tail_covariance must be 'shared' or 'independent'")
    if margin_test not in ("noncentral", "shifted"):
        raise ValueError("margin_test must be 'noncentral' or 'shifted'")
    if baseline_sd not in ("own", "pooled"):
        raise ValueError("baseline_sd must be 'own' or 'pooled'")
    if persistence_peak not in ("bound", "se"):
        raise ValueError("persistence_peak must be 'bound' or 'se'")
    if timing == "change_point":
        _parse_margin(timing_margin)               # raises on a bad margin before any work
    if timing_certificate not in TIMING_CERTIFICATES:
        raise ValueError(f"timing_certificate must be one of {TIMING_CERTIFICATES}")
    if timing_width is not None and (isinstance(timing_width, bool) or not isinstance(timing_width, (int, np.integer))
                                     or timing_width < 1):
        raise ValueError("timing_width must be a positive whole number or None")
    if timing_shares is None:
        timing_shares = dict(INTERVAL_SHARES)
    elif not isinstance(timing_shares, dict):
        timing_shares = {"divergence": tuple(timing_shares), "onset": tuple(timing_shares)}
    timing_shares = {k_: tuple(float(x) for x in timing_shares[k_]) for k_ in ("divergence", "onset")}
    for v_ in timing_shares.values():
        if len(v_) != 2 or min(v_) <= 0 or sum(v_) > 1 + 1e-12:
            raise ValueError("timing_shares must be two positive numbers that sum to at most 1 (or a dict with the "
                             "keys 'divergence' and 'onset')")
    # pull the label column BEFORE subsetting to sample columns, or it gets dropped
    labels = matrix[label_col].astype(str) if (label_col and label_col in matrix.columns) else None
    sample_cols = [s for s in matrix.columns if s in meta.index]
    _check_samples([c for c in matrix.columns if c != label_col], meta, len(sample_cols))
    meta = meta.loc[sample_cols]
    X0 = matrix[meta.index]

    keep = meta[group_col].isin([control, intervention])
    meta, X0 = meta[keep], X0.loc[:, keep.values]
    _check_time(meta[time_col], time_col)

    # only time points where BOTH groups have enough replicates are comparable
    counts = meta.groupby([time_col, group_col]).size().unstack(fill_value=0)
    usable = [t for t in counts.index
              if counts.loc[t].get(control, 0) >= min_reps and counts.loc[t].get(intervention, 0) >= min_reps]
    if len(usable) < 3:
        raise ValueError(f"only {len(usable)} time points have >={min_reps} replicates in both "
                         f"'{control}' and '{intervention}' — not enough for a time-resolved contrast")
    times_all = sorted(counts.index)
    first_sampled, _ = _first_time_points(times_all, sorted(usable),
                                             f"both '{control}' and '{intervention}'", min_reps, warn_first_time_point)
    meta = meta[meta[time_col].isin(usable)]
    X = X0.loc[:, meta.index].to_numpy(float)
    times = sorted(usable)
    first_time_point = times[0]

    cells = (meta[group_col].astype(str) + "@" + meta[time_col].astype(str)).to_numpy()
    U = None                                   # unit covariance of the cell means; None = independent cells
    sfit, subj, group_fit = None, None, {}       # the subject fit, the subjects, each group's own fit
    if subject_col is not None:
        if batch_col is not None:
            raise ValueError("subject_col is not available together with batch_col")
        _subject.check_model(_subject_model)
        subj = _subject.subject_labels(meta, subject_col)
        if not _subject.usable(cells, subj):
            _subject.warn_not_repeated(subject_col)
            subj = None
    if subj is not None:
        time_variance = None                   # the subject model keeps its own single-time-point variance
        sfit = _subject.fit(X, cells, subj, _subject_model)
        _subject.warn_few_subjects(subject_col, _subject.subjects_per_group(subj, meta[group_col].astype(str).to_numpy()))
        M, N, s2, df, col, U = sfit.M, sfit.N, sfit.s2, sfit.df, sfit.col, sfit.U
    elif batch_col is None:
        M, N, s2, df, col = _cell_stats(X, cells)
    else:
        batch = _batch.batch_labels(meta, batch_col)
        M, N, s2, df, col, U = _batch.cell_fit(X, cells, batch, batch_col)
    prior = fit_prior(s2, df) if sfit is None else sfit.prior
    strata = sfit is not None              # per-contrast degrees of freedom and the strata screen
    P = X.shape[0]

    # own-baseline variance: each group's own cells (default), or the pool of both groups
    group_var = {}
    for grp in (control, intervention):
        if baseline_variance == "own":
            sel = (meta[group_col] == grp).to_numpy()
            if sfit is not None:               # the group's own subject fit
                # the group's variance components from its own samples; the covariance of the joint cell means under
                # them (recovariance), so that estimate and standard error belong to the same estimator
                fg = _subject.fit(X[:, sel], cells[sel], subj[sel], _subject_model)
                group_var[grp] = (fg.s2, fg.df, fg.prior)
                group_fit[grp] = sfit.recovariance(fg)
                continue
            if batch_col is None:
                _, _, s2g, dfg, _ = _cell_stats(X[:, sel], cells[sel])
            else:                              # the group's own fit with the batch
                _, _, s2g, dfg, _, _ = _batch.cell_fit(X[:, sel], cells[sel], batch[sel], batch_col,
                                                       where=f" within the group {grp!r}")
            group_var[grp] = (s2g, dfg, fit_prior(s2g, dfg))
        else:
            group_var[grp] = (s2, df, prior)
            group_fit[grp] = sfit

    time_fit = {}
    if pool_variance != "all":
        from . import timevariance as _tv
        sample_times = meta[time_col].to_numpy()
        var, scale, cov, cdf, weights = _tv.fit(X, cells, sample_times, times, pool_variance)
        s2, df, prior = var
        time_fit[None] = (scale, cov, cdf)
        U = cov / scale[:, None, None]
        for grp in (control, intervention):
            if baseline_variance == "pooled":
                group_var[grp] = var
                time_fit[grp] = time_fit[None]
            else:
                sel = (meta[group_col] == grp).to_numpy()
                vg, sg, cg, dg, _ = _tv.fit(X[:, sel], cells[sel], sample_times[sel], times,
                                           pool_variance, weights)
                group_var[grp] = vg
                js = [col[k] for k in sorted(set(cells[sel]))]
                full_cov = np.zeros_like(cov)
                full_df = np.full_like(cdf, np.inf)
                full_cov[np.ix_(np.arange(P), js, js)] = cg
                full_df[:, js] = dg
                time_fit[grp] = (sg, full_cov, full_df)

    def contrast(a_key, b_key, var=None, sf=None):
        s2_, df_, prior_ = var if var is not None else (s2, df, prior)
        ja, jb = col[a_key], col[b_key]
        e = M[:, ja] - M[:, jb]
        if time_fit:
            grp = next(g for g in (control, intervention) if a_key.startswith(f"{g}@")) if var is not None else None
            scale_, cov_, dfs_ = time_fit[grp]
            p, se, dft = _tv.contrast(e, cov_, dfs_, ja, jb)
            return e, p, _bh_all(p), se, dft, scale_
        if strata:                             # standard error and df from the subject fit
            f_ = sfit if sf is None else sf
            se, dft, p = f_.contrast_stats(e, _batch.unit_var(f_.U, ja, jb), _batch.unit_var(f_.Ub, ja, jb))
            return e, p, _bh_all(p), se, dft, f_.s2
        with np.errstate(divide="ignore", invalid="ignore"):
            if U is None:
                seu = np.sqrt(1 / N[:, ja] + 1 / N[:, jb])
            else:
                seu = np.sqrt(_batch.unit_var(U, ja, jb))
        _, p, dft, s2p, se = moderated_t(e, seu, s2_, df_, *prior_)
        return e, p, _bh_all(p), se, dft, s2p

    def group_series(grp, with_se=False):
        E, P_, Q, SE_, DF_ = [], [], [], [], []
        for t in times[1:]:
            e, p_, q, se_, dft_ = contrast(f"{grp}@{t}", f"{grp}@{first_time_point}", group_var[grp],
                                           group_fit.get(grp))[:5]
            E.append(e); P_.append(p_); Q.append(q); SE_.append(se_); DF_.append(dft_)
        out = (np.column_stack(E), np.column_stack(P_), np.column_stack(Q))
        return out + (np.column_stack(SE_), np.column_stack(DF_)) if with_se else out

    EB, PB, QB, SEB, DFB = [], [], [], [], []
    for t in times:
        e, p_, q, se_, dft_, s2p_b = contrast(f"{intervention}@{t}", f"{control}@{t}")
        EB.append(e); PB.append(p_); QB.append(q); SEB.append(se_); DFB.append(dft_)
    EB, PB, QB = np.column_stack(EB), np.column_stack(PB), np.column_stack(QB)
    SEB, DFB = np.column_stack(SEB), np.column_stack(DFB)
    if sfit is not None and sfit.model == "robust":
        # the difference at one time point against the variance between the subjects at that
        # time point alone (its own prior), which holds whatever the covariance of a subject over time is
        for k_, t in enumerate(times):
            ji, jc = col[f"{intervention}@{t}"], col[f"{control}@{t}"]
            selt = np.isin(cells, [f"{intervention}@{t}", f"{control}@{t}"])
            if _subject.usable(cells[selt], subj[selt]):
                # subjects sampled in both groups at this time point: the strata fit of this time point alone
                # (the difference is then a within-subject contrast of that fit)
                ft = _subject.fit(X[:, selt], cells[selt], subj[selt], "strata")
                j1, j0 = ft.col[f"{intervention}@{t}"], ft.col[f"{control}@{t}"]
                se_, dtot, p_ = ft.contrast_stats(ft.M[:, j1] - ft.M[:, j0], _batch.unit_var(ft.U, j1, j0),
                                                  _batch.unit_var(ft.Ub, j1, j0))
                PB[:, k_], QB[:, k_], SEB[:, k_], DFB[:, k_] = p_, _bh_all(p_), se_, dtot
                continue
            # the test statistic is the difference of the plain means of this time point (with missing values the
            # generalised least squares difference EB also draws on the other time points; EB itself is kept as the estimate)
            Mt, Nt, s2t, dft_t, ct = _cell_stats(X[:, selt], cells[selt])
            j1, j0 = ct[f"{intervention}@{t}"], ct[f"{control}@{t}"]
            with np.errstate(divide="ignore", invalid="ignore"):
                seu = np.sqrt(1 / Nt[:, j1] + 1 / Nt[:, j0])
            _, p_, dtot, _, se_ = moderated_t(Mt[:, j1] - Mt[:, j0], seu, s2t, dft_t, *_subject._safe_prior(s2t, dft_t))
            PB[:, k_], QB[:, k_], SEB[:, k_], DFB[:, k_] = p_, _bh_all(p_), se_, dtot
    PB_pooled, anchored = PB, None
    if time_variance == "anchored":
        # the single-time-point tests against the anchored variance (kudirect.timevariance); the screen keeps
        # EB / SEB on the pooled variance
        from . import timevariance as _tvar
        with np.errstate(divide="ignore", invalid="ignore"):
            seu_b = np.column_stack([np.sqrt(1 / N[:, col[f"{intervention}@{t}"]] + 1 / N[:, col[f"{control}@{t}"]]) if U is None
                                     else np.sqrt(_batch.unit_var(U, col[f"{intervention}@{t}"], col[f"{control}@{t}"]))
                                     for t in times])
        anchored = _tvar.anchored_differences(X, cells, meta[time_col].to_numpy(), times, EB, seu_b,
                                       batch if batch_col is not None else None)
        PB = anchored["p"]
        QB = np.column_stack([_bh_all(p_) for p_ in PB.T])
    EI, PI, QI, SEI, DFI = group_series(intervention, with_se=True)
    EC, PC, QC, SEC, DFC = group_series(control, with_se=True)
    VuB = VuI = VuC = None
    if U is not None:        # unit covariance of each series of contrasts (the shared batch correlates them)
        ji_, jc_ = [col[f"{intervention}@{t}"] for t in times], [col[f"{control}@{t}"] for t in times]
        VuB = _batch.unit_cov(U, ji_, jc_)
        VuI, VuC = _batch.unit_cov(U, ji_[1:], ji_[0]), _batch.unit_cov(U, jc_[1:], jc_[0])
    VubB = VubI = VubC = None
    if time_fit:
        VuI = _batch.unit_cov(time_fit[intervention][1], ji_[1:], ji_[0]) / time_fit[intervention][0][:, None, None]
        VuC = _batch.unit_cov(time_fit[control][1], jc_[1:], jc_[0]) / time_fit[control][0][:, None, None]
    if strata:               # each group's own covariance for its own series, and the between-subject parts
        VuI = _batch.unit_cov(group_fit[intervention].U, ji_[1:], ji_[0])
        VuC = _batch.unit_cov(group_fit[control].U, jc_[1:], jc_[0])
        VubB = _batch.unit_cov(sfit.Ub, ji_, jc_)
        VubI = _batch.unit_cov(group_fit[intervention].Ub, ji_[1:], ji_[0])
        VubC = _batch.unit_cov(group_fit[control].Ub, jc_[1:], jc_[0])

    # ---------------------------------------------------------------- the screen and the confirmation
    #
    # Two stages (stagewise testing; Methods of the paper, Divergence test):
    #   1  SCREEN. One P value per feature for "the difference departs from zero at some time point", then the
    #      Benjamini-Hochberg procedure across the features. screen="f" (the default) takes the moderated
    #      F test of the differences at all time points; screen="simes" the Simes combination of the
    #      per-time-point P values.
    #   2  CONFIRMATION. Within each screened feature the time points are confirmed by a step-down rule at the
    #      stagewise level alpha_II = R * fdr / G (R screened features of G; Heller et al. 2009, stageR), which
    #      extends the control to the overall false discovery rate over the screened features and their confirmed
    #      time points. confirm="full" runs the step-down rule at the full fdr and does not
    #      carry that guarantee.
    # screen="union" is the rule q < fdr at any time point, with the Benjamini-Hochberg procedure
    # within each time point. A union of K separately controlled tests is not controlled, so it is kept for
    # comparison only.
    # The order of onset and divergence is not read from the first confirmed time points of the two series; it is
    # tested on paired change point draws (_change_point_timing).
    if confirm == "joint":
        kb, ki = PB.shape[1], PI.shape[1]
        screen_q_B, screened_B, H, lvl = _stagewise(np.hstack([PB, PI, PC]), fdr, "stagewise")
        scr_B = scr_I = _simes(np.hstack([PB, PI, PC]))      # the screen P of the timing tests
        HB, HI, HC = H[:, :kb], H[:, kb:kb + ki], H[:, kb + ki:]
        screened_I = screened_B
        screened_C = HC.any(axis=1)
        confirm_level = {"joint": lvl}
    else:
        screen_p = None
        if screen in ("simes_f", "f"):
            # "f" (default): the moderated F of the divergences at all time points as the screen,
            # so that small differences spread over many time points pass it; "simes_f": its Cauchy combination with
            # the Simes P (exploratory)
            with np.errstate(invalid="ignore", divide="ignore"):
                Tm = EB / SEB
                k_ = np.sum(np.isfinite(Tm), axis=1)
                Fst = np.nansum(Tm ** 2, axis=1) / np.maximum(k_, 1)
                if U is not None:
                    # the differences share the batch coefficients, so the F is the quadratic form of the differences in their
                    # covariance (limma's F of the contrasts), not the sum of squared independent t values
                    Fst, k_ = _batch.quad_form(EB, VuB, s2p_b)
                k1, dfd = np.maximum(k_, 1), np.nanmedian(DFB, axis=1)
                # infinite residual degrees of freedom (a prior with d0 = inf): the chi-square limit of the F
                pF = np.where(np.isfinite(dfd), stats.f.sf(Fst, k1, np.where(np.isfinite(dfd), dfd, 1.0)),
                              stats.chi2.sf(Fst * k1, k1))
                if strata:
                    # the between-subject and the within-subject directions of the differences have different
                    # degrees of freedom; one F each, combined on the chi-square scale (subject.screen_p)
                    pF, _ = sfit.screen_p(EB, VuB, VubB)
            pS = _simes(PB)
            screen_p = _combine_screen_p(pS, pF)
            if screen == "f":
                screen_p = np.where(np.isfinite(pF), pF, 1.0)
            if pool_variance == "per_time_point":
                screen_p = pS
        screen_q_B, screened_B, HB, lB = _stagewise(PB, fdr, confirm, screen_p=screen_p)
        scr_B, scr_I = (_simes(PB) if screen_p is None else screen_p), _simes(PI)   # timing tests
        _, screened_I, HI, lI = _stagewise(PI, fdr, confirm)
        _, screened_C, HC, lC = _stagewise(PC, fdr, confirm)
        confirm_level = {"difference": lB, "response": lI, "control_response": lC}
    if screen == "union":
        HB, HI, HC = (QB < fdr), (QI < fdr), (QC < fdr)
        screened_B = HB.any(axis=1)
        screened_C = HC.any(axis=1)

    def first_time(H, ts):
        out = np.full(H.shape[0], np.nan)
        for k, d in enumerate(ts):
            h = H[:, k] & np.isnan(out)
            out[h] = d
        return out

    first_difference_time = first_time(HB, times)
    first_response_time = first_time(HI, times[1:])
    control_first_response_time = first_time(HC, times[1:])
    max_abs_response_time, response_direction, max_abs_response, _ = _peak_of(EI, times[1:], peak_nan)
    control_max_abs_response_time, control_response_direction, _, _ = _peak_of(EC, times[1:], peak_nan)
    max_abs_difference_time, difference_direction, _, kb = _peak_of(EB, times, peak_nan)

    diverged = screened_B & np.isfinite(first_difference_time)       # the call "divergence"

    # The persistence of the difference as a RATIO, not a test: its expectation does not depend on the number of
    # replicates. Signed: difference at the last time point over the difference at
    # its largest, so +1 is "still at its peak", 0 is "back at zero", and a negative value means the
    # groups crossed over. |ratio| <= 1 by construction. Features with the call "divergence" only.
    with np.errstate(divide="ignore", invalid="ignore"):
        gpk = EB[np.arange(P), kb]
        difference_persistence_ratio = np.where(np.isfinite(gpk) & (gpk != 0), EB[:, -1] / gpk, np.nan)
    difference_persistence_ratio = np.where(diverged, difference_persistence_ratio, np.nan)
    tail = max(1, min(2, len(times) - 1))
    # the tail of the three persistence tests: the last two usable time points with
    # persistence_tail="mean" or "each", the last usable time point alone with "last"; the peak part of the margin
    # reads the time points before it
    ctail = 1 if persistence_tail == "last" else tail

    # difference transient / difference persistent / undetermined at the tail, against one margin
    difference_transient_p = np.full(P, np.nan); difference_persistent_p = np.full(P, np.nan)
    response_back_to_baseline_p = np.full(P, np.nan); response_sustained_p = np.full(P, np.nan)
    response_persistence = np.full(P, "not tested", dtype=object)
    control_response_back_to_baseline_p = np.full(P, np.nan); control_response_sustained_p = np.full(P, np.nan)
    control_response_persistence = np.full(P, "not tested", dtype=object)
    difference_persistence = np.where(diverged, "not tested", "divergence not significant").astype(object)
    tails = {}                                 # (tail value, its SE, df, margin at the point estimate, level)
    if persistence_margin is not None:
        lvl = confirm_level.get("difference", confirm_level.get("joint", fdr))
        lvl_i = confirm_level.get("response", confirm_level.get("joint", fdr))
        lvl_c = confirm_level.get("control_response", confirm_level.get("joint", fdr))

        class _Margin(tuple):
            """(equivalence margin, TREAT margin) with .masks, the features whose margin is the SD part"""

        def margin(E_, SE_, s2=None):
            """(equivalence margin, TREAT margin) per feature for one series, with .masks marking the features whose
            margin is the SD part (for the noncentral tests). `s2`: the variance of the SD part (default the
            pooled between-group posterior variance). The peak uses the one-SE adjustment."""
            if not isinstance(persistence_margin, str):
                d = np.full((P, 1), float(persistence_margin))
                out_ = _Margin((d, d))
                out_.masks = (np.zeros((P, 1), bool), np.zeros((P, 1), bool))
                return out_
            eq, tr = np.full((P, 1), np.inf), np.full((P, 1), np.inf)
            d_sd = np.full((P, 1), np.inf)
            for part in persistence_margin.split("&"):
                kind, val = part.split(":")
                if kind == "sd":
                    d_sd = float(val) * np.sqrt(s2p_b if s2 is None else s2)[:, None]
                    eq, tr = np.minimum(eq, d_sd), np.minimum(tr, d_sd)
                else:
                    pk, sk = np.abs(E_[:, :-ctail]), SE_[:, :-ctail]
                    if pk.shape[1] == 0:        # no time point before the tail (three sampled time points and the
                        continue                # own-baseline series): the margin keeps its other part
                    with np.errstate(all="ignore"):                         # a row with no value: NaN margin
                        eq = np.minimum(eq, float(val) * np.clip(np.fmax.reduce(pk - sk, axis=1), 0, None)[:, None])
                        tr = np.minimum(tr, float(val) * np.fmax.reduce(pk + sk, axis=1)[:, None])
            out_ = _Margin((eq, tr))
            out_.masks = (np.isfinite(d_sd) & (d_sd <= eq), np.isfinite(d_sd) & (d_sd <= tr))
            return out_

        def masks_of(dl):
            if margin_test != "noncentral":
                return None
            if isinstance(dl, _Margin):
                return dl.masks
            return (np.ones((P, 1), bool), np.ones((P, 1), bool)) if isinstance(persistence_margin, str) else None

        def point_margin(E_, s2):
            """The margin of the persistence tests at the point estimate of the peak (the margin equation of the
            persistence test in the Methods of the paper, with the observed largest earlier value): min(k SD,
            f max |value before the tail|), or the number."""
            if not isinstance(persistence_margin, str):
                return np.full(P, float(persistence_margin))
            k_, f_ = peak_part()
            d_ = np.full(P, np.inf) if k_ is None else k_ * np.sqrt(s2)
            if f_ is not None and E_.shape[1] > ctail:
                with np.errstate(all="ignore"):                             # a row with no value: NaN
                    d_ = np.minimum(d_, f_ * np.fmax.reduce(np.abs(E_[:, :-ctail]), axis=1))
            return d_

        def peak_part():
            """(k of the sd part or None, f of the peak part or None) of a string margin"""
            k_, f_ = None, None
            for part in persistence_margin.split("&"):
                kind, val = part.split(":")
                if kind == "sd":
                    k_ = float(val)
                else:
                    f_ = float(val)
            return k_, f_

        def run_tests(tl, E_, SE_, DF_, dl, s2, level):
            """Tail equivalence P, TREAT P and eligibility for the transient (back to baseline) call at level.

            With the mean tail, that call also requires that no individual tail TREAT P
            passes level. Weighted Bonferroni gives 90% of the level to the mean TREAT
            test and splits 10% equally among the point tests. Each P is valid under
            the joint null that all tail points are within the margin.
            """
            bound_args = None
            if isinstance(persistence_margin, str) and persistence_peak == "bound":
                k_, f_ = peak_part()
                if f_ is not None and E_.shape[1] > ctail:
                    d_sd = (k_ * np.sqrt(s2)[:, None]) if k_ is not None else np.full((P, 1), np.inf)
                    df_row = np.min(np.where(np.isfinite(DF_), DF_, np.inf), axis=1)
                    bound_args = (d_sd, np.abs(E_[:, :-ctail]), SE_[:, :-ctail], f_, df_row,
                                  margin_test == "noncentral", PERSISTENCE_BOUND_SHARE)
            masks = masks_of(dl)
            if bound_args is None:
                eq, persistent = _persistence_tests(*tl, dl, masks)
            else:
                eq, persistent = _persistence_tests_bound(*tl, *bound_args)
            transient = eq < level
            if persistence_tail == "mean" and ctail > 1:
                if bound_args is None:
                    d_tr = dl[1] if isinstance(dl, tuple) else dl
                    points = _cell_p(E_[:, -ctail:], SE_[:, -ctail:], DF_[:, -ctail:], d_tr,
                                     masks[1] if masks is not None else None, "tr")
                else:
                    points = np.column_stack([
                        _persistence_tests_bound(E_[:, j:j+1], SE_[:, j:j+1], DF_[:, j:j+1], *bound_args,
                                             persistent_only=True)
                        for j in range(E_.shape[1] - ctail, E_.shape[1])
                    ])
                transient &= ~(points < level).any(axis=1)
                point_p = np.where(np.isfinite(points), points, 1.0).min(axis=1)
                persistent = np.minimum(1.0, np.fmin(persistent / _TAIL_MEAN_WEIGHT,
                                                point_p / (_TAIL_POINTS_WEIGHT / ctail)))
            return eq, persistent, transient

        def tail_of(E_, SE_, DF_, n_times=None, n_base=None, vu=None, s2v=None, vub=None, sf=None):
            """Tail values of a series; with persistence_tail="mean" their precision-weighted mean. n_times (replicate
            counts at the series' time points) and n_base (counts at the first time point) mark a series against its own
            first time point, whose tail values share the mean of the first time point (tail_covariance="shared").
            vu / s2v (batch_col): the unit covariance of the series and its posterior variance; the covariance of the
            tail values is s2v * vu, which holds the shared mean of the first time point and the shared batch
            coefficients (tail_covariance="independent" drops the first-time-point part of an own-baseline series and
            keeps the between-group part)."""
            b_, s_, d_ = E_[:, -ctail:], SE_[:, -ctail:], DF_[:, -ctail:]
            if persistence_tail == "mean":
                with np.errstate(all="ignore"):                              # missing tail values
                    w = 1.0 / s_ ** 2
                    W = np.nansum(w, axis=1)
                    b_ = (np.nansum(w * b_, axis=1) / W)[:, None]
                    se_ = 1.0 / np.sqrt(W)                                    # independent values
                    if vu is not None and ctail > 1 and (n_times is None or tail_covariance == "shared"):
                        wf = np.where(np.isfinite(w), w, 0.0)
                        Cv = s2v[:, None, None] * vu[:, -ctail:, -ctail:]
                        Cv = np.where(np.isfinite(Cv), Cv, 0.0)
                        se_ = np.sqrt(np.einsum("pi,pij,pj->p", wf, Cv, wf)) / W
                        if vub is not None:    # the df of the tail mean itself
                            Cb_ = np.where(np.isfinite(vub[:, -ctail:, -ctail:]), vub[:, -ctail:, -ctail:], 0.0)
                            d_sat = sf.sat_df(se_ ** 2 / s2v, np.einsum("pi,pij,pj->p", wf, Cb_, wf) / W ** 2)
                    elif vu is None and n_times is not None and tail_covariance == "shared" and ctail > 1:
                        nj = n_times[:, -ctail:]
                        s2 = s_ ** 2 / (1.0 / nj + 1.0 / n_base[:, None])     # the group's variance, per time point
                        c = _nanmean_rows(s2) / n_base     # covariance through the mean of the first time point
                        wf = np.where(np.isfinite(w), w, 0.0)
                        cross = wf.sum(axis=1) ** 2 - (wf ** 2).sum(axis=1)   # sum over i != j of w_i w_j
                        se_ = np.sqrt((1.0 / W) + cross * c / W ** 2)
                    s_ = se_[:, None]
                    d_ = np.fmin.reduce(d_, axis=1)[:, None]
                    if vub is not None and vu is not None and ctail > 1 and (
                            n_times is None or tail_covariance == "shared"):
                        d_ = np.where(np.isfinite(d_sat), d_sat, d_[:, 0])[:, None]
            return b_, s_, d_

        combined = isinstance(persistence_margin, str) and "&" in persistence_margin
        own = baseline_sd == "own" and isinstance(persistence_margin, str)
        with np.errstate(invalid="ignore"):
            s2_own = {grp: moderated_t(np.zeros(P), np.ones(P), group_var[grp][0], group_var[grp][1],
                                       *group_var[grp][2])[3]
                      for grp in (control, intervention)}
        delta = margin(EB, SEB)
        if isinstance(persistence_margin, str) and persistence_margin.startswith("sd:") and not combined:
            delta = delta[0]                             # one margin for both tests
        tails["difference"] = tail_of(EB, SEB, DFB, vu=VuB, s2v=s2p_b, vub=VubB, sf=sfit)
        difference_transient_p, difference_persistent_p, transient = run_tests(tails["difference"], EB, SEB, DFB, delta, s2p_b, lvl)
        difference_persistence = np.where(~diverged, "divergence not significant",
                                 np.where(transient, "difference transient",
                                 np.where(difference_persistent_p < lvl, "difference persistent", "undetermined"))).astype(object)
        # the same two tests on the onset: is the intervention response back at its own baseline (first time point)?
        # with baseline_sd="own" the SD part of the margin is the group's own posterior SD
        moved = np.asarray(screened_I, bool)
        s2_i = s2_own[intervention] if own else s2p_b
        delta_i = margin(EI, SEI, s2_i) if (combined or own) else delta   # the response's own peak for its own return
        n_int = np.column_stack([N[:, col[f"{intervention}@{t}"]] for t in times])
        tails["response"] = tail_of(EI, SEI, DFI, n_int[:, 1:], n_int[:, 0], VuI, s2_own[intervention], VubI, group_fit.get(intervention))
        response_back_to_baseline_p, response_sustained_p, returned_i = run_tests(tails["response"], EI, SEI, DFI, delta_i, s2_i, lvl_i)
        response_persistence = np.where(~moved, "onset not significant",
                               np.where(returned_i, "response back to baseline",
                               np.where(response_sustained_p < lvl_i, "response sustained", "undetermined"))).astype(object)
        # and on the control group's own change from its first time point
        s2_c = s2_own[control] if own else s2p_b
        delta_c = margin(EC, SEC, s2_c) if (combined or own) else delta
        n_con = np.column_stack([N[:, col[f"{control}@{t}"]] for t in times])
        tails["control_response"] = tail_of(EC, SEC, DFC, n_con[:, 1:], n_con[:, 0], VuC, s2_own[control], VubC,
                                            group_fit.get(control))
        control_response_back_to_baseline_p, control_response_sustained_p, returned_c = run_tests(
            tails["control_response"], EC, SEC, DFC, delta_c, s2_c, lvl_c)
        # the pooled tail value of each series, the margin at its point estimate and the level of the tests
        for key, E_, s2_, lv_ in (("difference", EB, s2p_b, lvl), ("response", EI, s2_i, lvl_i),
                                  ("control_response", EC, s2_c, lvl_c)):
            tails[key] = tails[key] + (point_margin(E_, s2_), lv_)
        control_response_persistence = np.where(~np.asarray(screened_C, bool), "onset not significant",
                                       np.where(returned_c, "response back to baseline",
                                       np.where(control_response_sustained_p < lvl_c, "response sustained", "undetermined"))).astype(object)

    # onset and divergence as change points with intervals, and their paired order
    timing_cols = {}
    Ucp = U
    if time_fit:
        Ucp = U.copy()
        for grp, js in ((intervention, ji_), (control, jc_)):
            sg, cg, _ = time_fit[grp]
            Ucp[np.ix_(np.arange(P), js, js)] = cg[np.ix_(np.arange(P), js, js)] / sg[:, None, None]
    if strata:
        # the draws of a group's cell means use that group's own covariance (as its standard errors do); the
        # covariance between the groups (subjects sampled in both) is that of the joint fit on the scale of the draws
        Ucp = U.copy()
        rr_ = np.arange(P)
        for grp, js_ in ((intervention, ji_), (control, jc_)):
            Ucp[np.ix_(rr_, js_, js_)] = group_fit[grp].U[np.ix_(rr_, js_, js_)]
        with np.errstate(invalid="ignore", divide="ignore"):
            cross = U[np.ix_(rr_, ji_, jc_)] * (
                s2 / np.sqrt(group_fit[intervention].s2 * group_fit[control].s2))[:, None, None]
        Ucp[np.ix_(rr_, ji_, jc_)] = cross
        Ucp[np.ix_(rr_, jc_, ji_)] = np.transpose(cross, (0, 2, 1))
    if timing == "change_point":
        timing_cols = _change_point_timing(
            M, N, col, times, control, intervention, SEB, group_var, screened_B, screened_I, n_boot, ci,
            CHANGE_POINT_PENALTY if change_point_penalty is None else float(change_point_penalty), seed, keys=feature_keys(matrix.index), U=Ucp,
            order_refine=order_refine, fdr=fdr)
    elif timing is not None:
        raise ValueError("timing must be None or 'change_point'")

    # Pre-existing difference: a difference already present at the first sampled time point (batch, cage or baseline,
    # or a divergence that began at or before t_1). Profile analysis calls the absence of this
    # "coincidence"; no omics taxonomy names it. The call is read from its own BH across all features at
    # the first time point: the screen-and-confirm level controls the error of a feature as a
    # whole, not of one time point, and features screened in for a later divergence would give false calls
    # at the first time point.
    with np.errstate(invalid="ignore"):
        pre_existing = np.nan_to_num(QB[:, 0], nan=1.0) < fdr

    # a P and a BH q value for each change point. The claim at divergence_change_point = t_k is that the
    # divergence began in (t_{k-1}, t_k]: the difference departs from zero at t_k and lay within the margin at every
    # earlier sampled time point (see _time_test); at the first sampled time point, that it began at or before t_1 (see
    # below). The same for onset_change_point on the intervention group against its own first time point. BH over all
    # features (a feature without a change point counts as P = 1); the screen P enters each P by max, so a q below fdr
    # implies divergence_screen_q below fdr.
    time_test_cols = {}
    time_calls = None                          # the call strings of the divergence time, the onset time and their order
    if timing == "change_point":
        mspec = _parse_margin(timing_margin)
        with np.errstate(invalid="ignore"):
            sd_b = np.sqrt(s2p_b)
            sd_i = np.sqrt(moderated_t(np.zeros(P), np.ones(P), group_var[intervention][0], group_var[intervention][1],
                                       *group_var[intervention][2])[3])
        # with the interval certificate the P values of the point certificate are replaced below, so only its
        # margins (the diagnostic columns divergence_time_margin and onset_time_margin) are computed
        point = timing_certificate != "interval"
        # the divergence-time certificate keeps the pooled single-time-point P values (time_variance does not
        # change the divergence time)
        pb_, db_ = _time_test(EB, SEB, DFB, PB_pooled, timing_cols["divergence_change_point"], times, scr_B, sd_b, mspec, alpha_ref=fdr,
                              vu=VuB, margin_only=not point)
        # a change point at the first sampled time point: the value "at or before t_1" (the difference departs from zero
        # at t_1; P = max(screen P, step-down P of t_1 / difference share), _time_test). It is a time value and stays in
        # the BH family; "pre-existing" is only the call pre_existing_call of the divergence test
        at_first = timing_cols["divergence_change_point"] == times[0]
        db_ = np.where(at_first, np.nan, db_)
        n_int = np.column_stack([N[:, col[f"{intervention}@{t}"]] for t in times])
        pi_, di_ = _time_test(EI, SEI, DFI, PI, timing_cols["onset_change_point"], times[1:], scr_I, sd_i, mspec,
                              base_n=n_int[:, 0], n=n_int[:, 1:], alpha_ref=fdr, vu=VuI, margin_only=not point)
        di_ = np.where(timing_cols["onset_change_point"] == times[1], np.nan, di_)   # (t_1, t_2]: the difference part alone
        if point:
            onset_date = timing_cols["onset_change_point"]
            if onset_first_share:
                pi_, onset_date = _onset_time_test(
                    EI, SEI, DFI, PI, onset_date, times[1:], scr_I, sd_i, mspec,
                    base_n=n_int[:, 0], n=n_int[:, 1:], alpha_ref=fdr, first_share=onset_first_share, vu=VuI)
            qb_, qi_ = _bh_all(pb_), _bh_all(pi_)
            time_test_cols = {
                "divergence_time_p": pb_, "divergence_time_q": qb_,
                "onset_time_p": pi_, "onset_time_q": qi_,
                "divergence_time_margin": db_, "onset_time_margin": di_}
            lab_b = _interval_labels(timing_cols["divergence_change_point"], qb_, fdr, times)
            lab_i = _interval_labels(onset_date, qi_, fdr, times)
        else:                       # the four columns before the margins are set by the interval certificate below
            time_test_cols = {"divergence_time_p": None, "divergence_time_q": None, "onset_time_p": None,
                              "onset_time_q": None, "divergence_time_margin": db_, "onset_time_margin": di_}
        if timing_certificate == "interval":
            # the interval certificate (see _interval_certificate and _interval_select). The certificate picks
            # the interval; divergence_change_point and onset_change_point stay the change point estimates, and the margin columns stay the
            # point certificate diagnostic margins.
            tested_b, tested_i = np.asarray(screened_B, bool), np.asarray(screened_I, bool)
            ub, lb_ = _interval_certificate(EB, SEB, DFB, PB_pooled, scr_B, sd_b, mspec, vu=VuB)
            pb_, qb_, jb_, kb_ = _interval_select(ub, lb_, tested_b, fdr, timing_width, timing_shares["divergence"])
            ui, li_ = _interval_certificate(EI, SEI, DFI, PI, scr_I, sd_i, mspec, base_n=n_int[:, 0], n=n_int[:, 1:],
                                            vu=VuI)
            pi_, qi_, j_onset, k_onset = _interval_select(ui, li_, tested_i, fdr, timing_width,
                                                         timing_shares["onset"])
            lab_b, lo_b, hi_b = _interval_value_labels(jb_, kb_, qb_, tested_b, fdr, times, times, True)
            lab_i, lo_i, hi_i = _interval_value_labels(j_onset, k_onset, qi_, tested_i, fdr, times, times[1:], False)
            time_test_cols.update({
                "divergence_time_p": pb_, "divergence_time_q": qb_, "onset_time_p": pi_, "onset_time_q": qi_,
                "divergence_time_lo": lo_b, "divergence_time_hi": hi_b, "onset_time_lo": lo_i,
                "onset_time_hi": hi_i})
        # the half-peak time of the difference for the features with a change point; the time the lag tests read
        with np.errstate(divide="ignore", invalid="ignore"):
            time_test_cols["half_peak_time"] = np.where(np.isfinite(timing_cols["divergence_change_point"]),
                                                  half_peak_time(EB / SEB, times), np.nan)

    # the order call (read here because "same sampling interval" needs the pre-existing call): a pre-existing
    # feature has a difference at the first sampled time point, which the common grid of the order test (time points
    # 2..K) cannot see, so it cannot be called "same sampling interval"
    if timing == "change_point":
        po, pb, ps = timing_cols["onset_first_p"], timing_cols["divergence_first_p"], timing_cols["same_sampling_interval_p"]
        tested = np.isfinite(po)
        order_p = np.where(tested, np.minimum(1., 2 * np.minimum(po, pb)), np.nan)
        order_q = np.full(P, np.nan)
        order_q[tested] = bh(order_p[tested])
        ordered = tested & (order_q < fdr)
        remaining = tested & ~ordered & ~pre_existing
        same_sampling_interval_q = np.full(P, np.nan)
        same_sampling_interval_q[remaining] = bh(ps[remaining])
        # Keep the diagnostics beside the bootstrap P columns.
        timing_cols.update(onset_divergence_order_p=order_p, onset_divergence_order_q=order_q,
                           same_sampling_interval_q=same_sampling_interval_q)
        order_extra = {k_[1:]: timing_cols.pop(k_) for k_ in ("_order_diff", "_order_diff_lo", "_order_diff_hi")}
        order_lab = np.where(~tested, "not tested",
                     np.where(ordered, np.where(po < pb, "onset first", "divergence first"),
                     np.where(remaining & (same_sampling_interval_q < fdr), "same sampling interval",
                     np.where(pre_existing, "not tested", "not significant")))).astype(object)
        time_calls = (lab_b, lab_i, order_lab)


    out = pd.DataFrame({
        "first_difference_time": first_difference_time, "first_response_time": first_response_time, "max_abs_response_time": max_abs_response_time,
        "control_first_response_time": control_first_response_time, "control_max_abs_response_time": control_max_abs_response_time,
        "response_direction": response_direction, "control_response_direction": control_response_direction, "difference_direction": difference_direction,
        "max_abs_difference_time": max_abs_difference_time, "max_abs_response": max_abs_response,
        "divergence_screen_q": screen_q_B,
        "difference_persistence_ratio": difference_persistence_ratio,
        "difference_transient_p": difference_transient_p, "difference_persistent_p": difference_persistent_p,
        "response_back_to_baseline_p": response_back_to_baseline_p, "response_sustained_p": response_sustained_p,
        "control_response_back_to_baseline_p": control_response_back_to_baseline_p, "control_response_sustained_p": control_response_sustained_p,
        **timing_cols,
        "residual_sd": np.sqrt(s2),
        # whether the feature passes the residual SD threshold
        "reliable": np.sqrt(s2) < reliable_sd,
        **time_test_cols,
    }, index=matrix.index)
    if labels is not None:
        out.insert(0, "label", labels.values)
    out.attrs["contrast"] = f"{intervention} vs {control}"
    out.attrs["fdr"] = fdr
    out.attrs["change_point_penalty"] = CHANGE_POINT_PENALTY if change_point_penalty is None else float(change_point_penalty)
    out.attrs["screen_requested"] = screen
    out.attrs["screen"] = "joint simes" if confirm == "joint" else screen      # the screen that ran
    if pool_variance == "per_time_point" and confirm != "joint" and screen in ("f", "simes_f"):
        out.attrs["screen"] = "simes"
    out.attrs["confirm"] = confirm
    out.attrs["confirm_level"] = confirm_level
    out.attrs["persistence_margin"] = persistence_margin
    out.attrs["persistence_tail"] = persistence_tail
    out.attrs["tail_covariance"] = tail_covariance
    out.attrs["margin_test"] = margin_test
    out.attrs["baseline_sd"] = baseline_sd
    out.attrs["persistence_peak"] = persistence_peak
    out.attrs["persistence_bound_share"] = PERSISTENCE_BOUND_SHARE if persistence_peak == "bound" else None
    out.attrs["timing"] = timing
    out.attrs["timing_margin"] = timing_margin
    out.attrs["timing_certificate"] = timing_certificate
    out.attrs["timing_width"] = timing_width
    out.attrs["timing_shares"] = timing_shares
    # the constants of the time tests: the shares of the level of the difference, flat and margin parts, and
    # the form of the flat part ((0.5, 0.5) of the difference and flat parts when the margin has no peak part)
    if timing == "change_point":
        has_peak = mspec[2] is None and mspec[1] is not None
        out.attrs["time_test"] = {"shares": tuple(float(x) for x in (TIME_SHARES if has_peak else (0.5, 0.5))),
                                  "parts": ("difference", "flat", "margin") if has_peak else ("difference", "flat"),
                                  "flat": TIME_FLAT, "difference": "zero",
                                  "onset_first_share": float(onset_first_share),
                                  "onset_peak_bound_shares": (0.5, 0.5) if onset_first_share and has_peak else None}
    else:
        out.attrs["time_test"] = None
    out.attrs["reliable_sd"] = float(reliable_sd)
    out.attrs["time_points"] = times             # the sampling grid, read by the lag functions
    out.attrs["n_samples"] = len(meta)
    out.attrs["first_time_point"] = first_time_point
    out.attrs["first_sampled_time_point"] = first_sampled
    out.attrs["dropped_time_points"] = [t for t in times_all if t not in usable]
    out.attrs["baseline_variance"] = baseline_variance
    out.attrs["pool_variance"] = pool_variance
    if pool_variance == "weighted":
        out.attrs["time_point_weights"] = dict(zip(times, weights))
    # the moderated difference contrasts intervention - control at each time point: estimate, standard error, moderated t, total df and
    # two-sided P, features x time points, in the order of attrs["time_points"]
    with np.errstate(divide="ignore", invalid="ignore"):
        out.attrs["difference_stats"] = dict(pool_variance=pool_variance, time_points=list(times), estimate=EB, se=SEB, t=EB / SEB, df=DFB,
                                      p=PB_pooled)
    out.attrs["time_variance"] = time_variance                      # None where it does not apply
    out.attrs["anchored_variance"] = anchored
    if batch_col is not None:
        out.attrs["batch_col"] = batch_col
        out.attrs["batch_levels"] = sorted(set(batch))
    if subject_col is not None:
        out.attrs["subject_col"] = subject_col
        out.attrs["subject_fit"] = dict(sfit.info) if sfit is not None else None      # None: ran without it
    # time points at which the difference is confirmed (rows as `out`, columns as attrs["time_points"])
    out.attrs["confirmed_time_points"] = np.asarray(HB, bool)
    out.attrs["screened"] = np.asarray(screened_B, bool)    # rows that pass the screen (read by the call columns)
    if retain_samples:
        from ._lag_samples import SampleData
        out.attrs["lag_sample_data"] = SampleData(
            X.copy(), out.index.copy(), meta[group_col].to_numpy().copy(),
            meta[time_col].to_numpy().copy(),
            None if subject_col is None else meta[subject_col].astype(str).to_numpy().copy(), control, intervention,
            None if batch_col is None else meta[batch_col].astype(str).to_numpy().copy())
    # the P values and adjusted values behind the calls, estimates with intervals, the levels of the
    # persistence tests and the reason of each "not tested" call
    out["divergence_screen_p"] = scr_B if confirm != "joint" else _simes(np.hstack([PB, PI, PC]))
    if confirm == "joint":
        adj_B = _stepdown_p(np.hstack([PB, PI, PC]))[:, :PB.shape[1]]
        lvl_B = confirm_level["joint"]
    elif screen == "union":
        adj_B, lvl_B = QB, fdr
    else:
        adj_B, lvl_B = _stepdown_p(PB), confirm_level["difference"] if confirm != "full" else fdr
    # the single-time-point variance of the tests of the time points (anchored with time_variance="anchored")
    SE1, DF1 = (SEB, DFB) if anchored is None else (anchored["se"], anchored["df_total"])
    with np.errstate(invalid="ignore"):
        cB = np.where(np.isfinite(DF1), stats.t.isf(fdr / 2, np.where(np.isfinite(DF1), DF1, 1.0)),
                      stats.norm.isf(fdr / 2))
    for k_, t in enumerate(times):
        out[f"difference@{t:g}"] = EB[:, k_]
        out[f"difference_lo@{t:g}"] = EB[:, k_] - cB[:, k_] * SE1[:, k_]
        out[f"difference_hi@{t:g}"] = EB[:, k_] + cB[:, k_] * SE1[:, k_]
        out[f"difference_p@{t:g}"] = PB[:, k_]
        out[f"difference_p_stepdown@{t:g}"] = adj_B[:, k_]
    out["difference_time_level"] = lvl_B
    out["difference_time_reason"] = np.where(np.asarray(screened_B, bool), "", "divergence screen not passed").astype(object)
    out["pre_existing_p"] = PB[:, 0]
    out["pre_existing_q"] = QB[:, 0]
    with np.errstate(invalid="ignore"):
        out["max_abs_difference"], out["max_abs_difference_lo"], out["max_abs_difference_hi"] = max_abs_interval(EB, SE1, DF1, fdr)
    for key, name_ in (("difference", "tail_difference"), ("response", "tail_response"),
                       ("control_response", "control_tail_response")):
        lvl_col = f"{key}_persistence_level"
        if key not in tails:
            continue
        b_, s_, d_, m_, lv_ = tails[key]
        one = b_.shape[1] == 1
        with np.errstate(invalid="ignore"):
            c_ = stats.t.isf(lv_, np.where(np.isfinite(d_[:, 0]), d_[:, 0], 1e12)) if lv_ > 0 else np.inf
            out[name_] = b_[:, 0] if one else np.nan
            out[f"{name_}_lo"] = b_[:, 0] - c_ * s_[:, 0] if one else np.nan
            out[f"{name_}_hi"] = b_[:, 0] + c_ * s_[:, 0] if one else np.nan
        out[f"{name_}_margin"] = m_
        out[lvl_col] = lv_
    if timing == "change_point":
        no_cp = np.isnan(timing_cols["divergence_change_point"]) & np.asarray(screened_B, bool)
        out["divergence_time_reason"] = np.where(~np.asarray(screened_B, bool), "divergence screen not passed",
                                                 np.where(no_cp, "no change point estimated", "")).astype(object)
        out["onset_time_reason"] = np.where(~np.asarray(screened_I, bool), "onset screen not passed",
                                            np.where(np.isnan(timing_cols["onset_change_point"]) & np.asarray(screened_I, bool),
                                                     "no change point estimated", "")).astype(object)
        out["onset_minus_divergence"] = order_extra["order_diff"]
        out["onset_minus_divergence_lo"] = order_extra["order_diff_lo"]
        out["onset_minus_divergence_hi"] = order_extra["order_diff_hi"]
        tested_o = np.isfinite(timing_cols["onset_first_p"])
        out["onset_divergence_order_reason"] = np.where(
            ~np.asarray(screened_B, bool), "divergence screen not passed",
            np.where(~np.asarray(screened_I, bool), "onset screen not passed",
                     np.where(tested_o & pre_existing & (order_lab == "not tested"),
                              "pre-existing difference: the same sampling interval is not tested", ""))).astype(object)
    _callcols.add_intervention_calls(out, diverged, pre_existing, time_calls, difference_persistence,
                                     response_persistence, control_response_persistence)
    if n_needed is not False:
        from ._replicates import add_intervention, design_counts

        nc = design_counts(meta[group_col].to_numpy(), meta[time_col].to_numpy(), times, control, intervention, subj)
        kind = "simes" if confirm == "joint" or pool_variance == "per_time_point" or screen == "union" else screen
        # with subject_col the screen of the replicates needed is the subject-model screen
        subject_screen = (sfit, VuB, VubB) if strata and kind in ("f", "simes_f") else None

        def tail_df(key):
            """df of the tail mean of the persistence test of a series, held fixed for the replicates needed"""
            if key not in tails or persistence_tail != "mean" or ctail < 2:
                return None
            return tails[key][2][:, 0]
        joint = None
        if confirm == "joint":
            with np.errstate(invalid="ignore", divide="ignore"):
                group_t = np.column_stack([np.where(np.isfinite(p), np.abs(e / se), np.nan)
                                         for e, se, p in ((EI, SEI, PI), (EC, SEC, PC))])
            group_n = 2 / (1 / nc[:, :1] + 1 / nc[:, 1:])
            joint = (group_t, np.column_stack([DFI, DFC]), group_n[[1, 0]].ravel())
        persistence = None if persistence_margin is None else (
            persistence_margin, persistence_tail, persistence_peak, margin_test, True)
        # the series of each group against its first time point (onset time, response persistence), each with its own
        # family: the own-baseline screen, its step-down level and its confirmed time points
        s2_group = _group_posterior(group_var, (control, intervention), P)
        own = {"tail_n": ctail, "tail_covariance": tail_covariance, "first_share": float(onset_first_share)}
        # the degrees of freedom of each test grow with n (prior df fixed, residual df of n replicates per cell);
        # with subject_col and pool_variance="per_time_point" they are held fixed (their prior df is not one number per test)
        grow = sfit is None and pool_variance != "per_time_point"
        df_grow = dict(df_prior=float(prior[1]) if grow else None, resid_n=float(np.mean(nc)))
        if anchored is not None:
            df_grow.update(point_df_prior=anchored["nu_used"], point_resid_n=np.mean(nc, axis=0))
        # also with confirm="joint" (the joint screen and the step-down rule over the three families at the
        # joint level: the other two series enter the family of each series) and with screen="union" (the time
        # points of a group confirmed by BH at each time point, the screen of the group as by default)
        with np.errstate(invalid="ignore", divide="ignore"):
            tB_ = np.abs(EB / SEB) if anchored is None else np.abs(EB / anchored["se"])
            dB_ = DFB if anchored is None else anchored["df_total"]
            tI_, tC_ = np.abs(EI / SEI), np.abs(EC / SEC)
        nB_ = 2 / (1 / nc[0] + 1 / nc[1])
        nI_ = 2 / (1 / nc[1, 1:] + 1 / nc[1, 0])
        nC_ = 2 / (1 / nc[0, 1:] + 1 / nc[0, 0])
        joint_of = {"response": (np.column_stack([tB_, tC_]), np.column_stack([dB_, DFC]), np.r_[nB_, nC_]),
                    "control_response": (np.column_stack([tB_, tI_]), np.column_stack([dB_, DFI]), np.r_[nB_, nI_])}
        for key, grp, row, E_, SE_, DF_, P_, H_, screened_, Vu_ in (
                ("response", intervention, 1, EI, SEI, DFI, PI, HI, screened_I, VuI),
                ("control_response", control, 0, EC, SEC, DFC, PC, HC, screened_C, VuC)):
            sd_g = np.sqrt(s2_group[grp])
            if Vu_ is None:
                n_g = np.column_stack([N[:, col[f"{grp}@{t}"]] for t in times])
                with np.errstate(invalid="ignore", divide="ignore"):
                    Vu_ = _series_cov(SE_, sd_g, base_n=n_g[:, 0], n=n_g[:, 1:]) / s2_group[grp][:, None, None]
            margin_own = baseline_sd == "own" and isinstance(persistence_margin, str)
            is_joint = confirm == "joint"
            own[key] = dict(e=E_, se=SE_, df=DF_, p=P_, screen_p=scr_B if is_joint else _simes(P_), sd=sd_g, vu=Vu_,
                            counts=np.vstack([np.full(len(times) - 1, nc[row, 0]), nc[row, 1:]]),
                            screened=np.asarray(screened_B if is_joint else screened_, bool),
                            confirmed=np.asarray(H_, bool),
                            level=confirm_level["joint" if is_joint else key],
                            joint=joint_of[key] if is_joint else None, union_confirm=screen == "union",
                            margin_sd=sd_g if margin_own else np.sqrt(s2p_b),
                            df_prior=float(group_var[grp][2][1]) if grow else None,
                            resid_n=float(np.mean(nc[row])),
                            tail_df=tail_df(key))
        order = None
        if timing == "change_point":
            order = dict(frame=lambda ix: _order_frame(M, N, col, times, control, intervention, SEB, s2_group, Ucp, ix),
                         keys=feature_keys(matrix.index), seed=seed, n_boot=n_boot, counts=nc,
                         refine=order_refine, screened_i=np.asarray(screened_I, bool), joint=confirm == "joint")
        out = add_intervention(out, n_needed, EB, SEB, DFB, PB, scr_B, np.sqrt(s2p_b), VuB, nc, kind, joint,
                               persistence, marginal_from_p=sfit is not None and sfit.model == "robust", own=own,
                               order=order, subject=subject_screen, tail_df=tail_df("difference"),
                               point=None if anchored is None else (anchored["se"], anchored["df_total"]), **df_grow)
    return out
