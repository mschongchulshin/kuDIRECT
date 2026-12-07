"""Replicates needed (`n_needed`) with the fitted signal held fixed, for the tests of the intervention, of the second
intervention and of the layers."""
from functools import lru_cache, wraps
from math import ceil

import numpy as np
import pandas as pd
from scipy import special, stats

from . import core


# Floats above this value cannot distinguish neighbouring integer sample sizes.
_MAX_N = 2 ** 53 - 1
_NO_EFFECT = "zero effect or opposite direction"
_NO_DATA = "insufficient fitted data"
_OUTSIDE = "observed difference at or beyond the equivalence margin"
_NO_CROSSING = "fixed reference distribution cannot reach the cutoff"


def direction(value):
    if value is True:
        return 0
    if value in ("up", "down"):
        return 1 if value == "up" else -1
    raise ValueError("n_needed must be False, True, 'up' or 'down'")


def _cutoff(p, q, alpha, size, *, strict_first=False):
    passing = np.asarray(p)[np.asarray(q) < alpha]
    if passing.size:
        return float(passing.max())
    cutoff = alpha / max(size, 1)
    return np.nextafter(cutoff, 0) if strict_first else cutoff


def _normal_n(p, cutoff, n_obs):
    """One-sided normal score matched to a raw P value, for an omnibus or empirical test."""
    score = stats.norm.isf(p)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(score > 0, n_obs * (stats.norm.isf(cutoff) / score) ** 2, np.nan)


def _crossing(rows, start, passes, possible=None):
    """Find the first passing integer for each monotone predicate, evaluating rows in batches."""
    if not len(rows):
        return np.empty(0)
    lo = np.broadcast_to(np.asarray(start, dtype=np.int64) - 1, (len(rows),)).copy()
    hi = lo + 1
    active = np.arange(len(rows))
    while active.size:
        pending = active[~passes(rows[active], hi[active])]
        lo[pending] = hi[pending]
        active = pending[hi[pending] < _MAX_N]
        if possible is not None and active.size:
            active = active[possible(rows[active], hi[active])]
        hi[active] = np.minimum(2 * hi[active], _MAX_N)
    reachable = lo < hi
    active = np.flatnonzero(reachable & (hi - lo > 1))
    while active.size:
        mid = (lo[active] + hi[active]) // 2
        ok = passes(rows[active], mid)
        hi[active[ok]], lo[active[~ok]] = mid[ok], mid[~ok]
        active = active[hi[active] - lo[active] > 1]
    return np.where(reachable, hi, np.nan)


def _normal_crossing(rows, exact, passes):
    """Continuous analogue of _crossing using normal tails."""
    out = np.full(len(rows), np.nan)
    if not len(rows):
        return out
    ok = passes(rows, exact)
    rows, upper = rows[ok], exact[ok].copy()
    lower = np.zeros(len(rows))
    for _ in range(32):
        mid = (lower + upper) / 2
        good = passes(rows, mid)
        upper[good], lower[~good] = mid[good], mid[~good]
    out[ok] = upper
    return out


@lru_cache(maxsize=None)
def _noncentral_nodes(k):
    z, wz = special.roots_hermitenorm(24)
    wz /= wz.sum()
    if k == 1:
        return z, wz, np.array([0.]), np.array([1.])
    y, wy = special.roots_genlaguerre(16, (k - 1) / 2 - 1)
    return z, wz, 2 * y, wy / wy.sum()


def _flat_p(s, df, k, nc):
    # For large noncentrality, integrate over the normal coordinate in the
    # noncentral direction and the central chi-square in its orthogonal
    # complement. This avoids a long Poisson-series sum at large n.
    finite = np.isfinite(df)
    regular = nc < 20000
    p = np.empty(s.shape)
    ix = regular & finite
    p[ix] = stats.ncf.cdf(s[ix] / k[ix], k[ix], df[ix], nc[ix])
    ix = regular & ~finite
    p[ix] = stats.ncx2.cdf(s[ix], k[ix], nc[ix])
    for dof in np.unique(k[~regular]):
        z, wz, y, wy = _noncentral_nodes(int(dof))
        ix = (k == dof) & ~regular & finite & (s > 0)
        ncp = np.sqrt(nc[ix, None])
        numerator = (ncp[..., None] + z[None, :, None]) ** 2 + y
        half_df = df[ix, None, None] / 2
        p[ix] = np.sum(special.gammaincc(half_df, numerator * (half_df / s[ix, None, None]))
                       * wz[:, None] * wy, axis=(1, 2))
        ix = (k == dof) & ~regular & ~finite
        root = np.sqrt(np.maximum(s[ix, None] - y, 0))
        mean = np.sqrt(nc[ix, None])
        p[ix] = (special.ndtr(root - mean) - special.ndtr(-root - mean)) @ wy
    p[s <= 0] = 0
    return p


def _persistence_cell_p(b, se, df, margin, sd_margin, kind):
    b, se, df, margin, sd_margin = np.broadcast_arrays(b, se, df, margin, sd_margin)
    with np.errstate(divide="ignore", invalid="ignore"):
        t, nc = np.abs(b) / se, margin / se
    sd_margin = sd_margin & np.isfinite(df)
    large = sd_margin & np.isfinite(nc) & (nc >= np.sqrt(20000)) & np.isfinite(t)
    p = np.empty(b.shape)
    regular = ~large
    p[regular] = core._cell_p(b[regular], se[regular], df[regular], margin[regular], sd_margin[regular], kind)
    if large.any():
        z, weight, _, _ = _noncentral_nodes(1)
        with np.errstate(divide="ignore", invalid="ignore"):
            numerator = nc[large, None] + z
            half_df = df[large, None] / 2
            x = half_df * (numerator / t[large, None]) ** 2
            if kind == "eq":
                p[large] = np.where(numerator <= 0, 1, special.gammaincc(half_df, x)) @ weight
            else:
                p[large] = special.gammainc(half_df, x) @ weight
    return p


def _columns(out, name, n, normal, reason, suffix=""):
    out[name + "_n_needed" + suffix] = n
    out[name + "_n_needed_normal" + suffix] = normal
    out[name + "_n_needed_reason" + suffix] = reason


class _Columns:
    """The result while the columns of the replicates needed are added. New columns are kept aside and joined to the
    result in one step (`frame`), since pandas slows down when many columns are inserted one at a time; reads see the
    result and the new columns alike."""

    def __init__(self, frame):
        self._frame, self._new = frame, {}
        self.attrs, self.index = frame.attrs, frame.index

    def __len__(self):
        return len(self._frame)

    def __contains__(self, key):
        return key in self._new or key in self._frame

    def __getitem__(self, key):
        if key in self._new:
            return pd.Series(self._new[key], index=self.index, name=key)
        return self._frame[key]

    def __setitem__(self, key, value):
        if key in self._frame:
            self._frame[key] = value
        else:
            self._new[key] = value

    def itertuples(self, *args, **kwargs):
        return self.frame().itertuples(*args, **kwargs)

    def frame(self):
        if not self._new:
            return self._frame
        out = pd.concat([self._frame, pd.DataFrame(self._new, index=self.index)], axis=1)
        out.attrs = self._frame.attrs
        return out


def _joined(add):
    """Run `add` on a _Columns view of the result; return the result with the new columns joined."""
    @wraps(add)
    def run(out, *args, **kwargs):
        view = _Columns(out)
        add(view, *args, **kwargs)
        return view.frame()
    return run


def _minimum(values):
    best = np.min(np.where(np.isfinite(values), values, np.inf), axis=1)
    return np.where(np.isfinite(best), best, np.nan)


def _requested(e, sign):
    return np.isfinite(e) & ((e != 0) if sign == 0 else (sign * e > 0))


def _finish(n, normal, reason, missing, fallback=_NO_CROSSING):
    n[~missing] = np.nan
    normal[~missing] = np.nan
    reason = np.where(missing & ~np.isfinite(n), reason, "")
    reason[missing & ~np.isfinite(n) & (reason == "")] = fallback
    return n, normal, reason


class _DifferenceProjection:
    """Replicates needed of one family of a series (the difference, a group against its first time point, or the changed
    difference of the effect modification test): its screen, its step-down confirmation and the values read from them.

    counts : cells x time points, the independent samples (subjects with subject_col) of the cells whose means enter
        each value of the series (two cells for a difference or a group against its first time point, four for a changed
        difference); n_obs of a time point is their harmonic mean. The keyword arguments give the family of a series
        other than the difference of test_intervention (default: read from `out`): alpha, the BH q of the screen P
        values (screen_q), the screened rows, the step-down level (stepdown_level), whether the screen is the union
        rule and the confirmed time points (confirmed).
    The degrees of freedom of every test at n (df_at): the prior df (`df_prior`; nu of the anchored variance for the
    single-time-point tests) stay fixed and the residual df grow as those of n replicates per cell, df_resid (n - 1) /
    (n_bar - 1), n_bar the mean count of the cells the variance pools (`resid_n`); the posterior variance stays at its
    observed value. df_prior None (subject_col, pool_variance="per_time_point"): the df stay fixed."""

    def __init__(self, out, estimate, se, df, p, screen_p, sd, vu, counts, screen_kind, joint=None, marginal_from_p=False,
                 *, alpha=None, screen_q=None, screened=None, stepdown_level=None, union=None, confirmed=None,
                 subject=None, tail_df=None, point=None, df_prior=None, resid_n=None, point_df_prior=None,
                 point_resid_n=None, union_confirm=False):
        self.out = out
        self.e, self.se, self.df, self.p = estimate, se, df, p
        self.screen_p, self.sd, self.kind = screen_p, sd, screen_kind
        self.g, self.k = estimate.shape
        self.start = int(counts.max())
        self.n_obs = counts.shape[0] / np.sum(1 / counts, axis=0)
        self.n_series = counts.size / np.sum(1 / counts)
        self.se_n = se * np.sqrt(self.n_obs)
        self.vu_n = None if vu is None else vu * np.sqrt(self.n_obs[:, None] * self.n_obs)
        self.alpha = out.attrs["fdr"] if alpha is None else alpha
        self.cutoff = _cutoff(screen_p, out["divergence_screen_q"] if screen_q is None else screen_q, self.alpha, self.g,
                              strict_first=True)
        self.screened = np.asarray(out.attrs["screened"] if screened is None else screened, bool)
        if stepdown_level is None:
            level = out.attrs["confirm_level"]
            stepdown_level = level.get("difference", level.get("joint")) or self.alpha / self.g
        self.stepdown_level = stepdown_level
        self.joint = joint
        self.union = out.attrs["screen_requested"] == "union" if union is None else union
        self.confirmed = np.asarray(out.attrs["confirmed_time_points"] if confirmed is None else confirmed, bool)
        self.subject = subject          # (subject fit, unit covariance, its between-subject part): subject screen
        # screen="union" for a group against its first time point: the screen as by default, the time points confirmed
        # by BH at each time point
        self.union_confirm = union_confirm
        if union_confirm:
            q_ = np.column_stack([core._bh_all(p_) for p_ in p.T])
            self.union_cutoff = np.array([_cutoff(p_, qq, self.alpha, self.g, strict_first=True)
                                          for p_, qq in zip(p.T, q_.T)])
        self.tail_df = tail_df          # df of the tail mean of the persistence test (the test's own, held fixed)
        # degrees of freedom at n: the prior df of the moderated variance stays, the residual df grow as the
        # residual df of n replicates per cell, df_resid (n - 1) / (n_bar - 1), n_bar the mean count of the cells that
        # the variance pools (`resid_n`; per time point for the single-time-point tests). df_prior None: df fixed.
        self.df_prior, self.resid_n = df_prior, resid_n
        self.point_df_prior = df_prior if point is None else point_df_prior
        self.point_resid_n = resid_n if point is None else point_resid_n
        with np.errstate(invalid="ignore", divide="ignore"):
            self.t = np.abs(estimate / se)
        if marginal_from_p:
            finite = np.isfinite(df)
            fitted_t = np.where(finite, stats.t.isf(p / 2, df), stats.norm.isf(p / 2))
            self.t = np.where(p > 0, fitted_t, self.t)
        self.t = np.where(np.isfinite(p), self.t, np.nan)
        self.valid = np.isfinite(self.t) | (np.isinf(self.t) & np.isfinite(p))
        # the single-time-point tests (confirmed time points, pre-existing difference, the Simes and union screens):
        # with time_variance="anchored" their own standard errors and df (`point` = (se, df)); the F screen, the
        # interval certificates and the persistence tests keep the pooled variance
        if point is None:
            self.t_point, self.df_point = self.t, self.df
        else:
            with np.errstate(invalid="ignore", divide="ignore"):
                self.t_point = np.where(np.isfinite(p), np.abs(estimate / point[0]), np.nan)
            self.df_point = point[1]
        if self.kind in ("f", "simes_f"):
            k = np.sum(np.isfinite(self.t), axis=1)
            f = np.nansum((estimate / self.se_n) ** 2, axis=1) / np.maximum(k, 1)
            if self.vu_n is not None:
                from .batch import quad_form
                f, k = quad_form(estimate, self.vu_n, sd ** 2)
            self.f, self.f_k = f, np.maximum(k, 1)
            self.f_df = np.nanmedian(df, axis=1)

    def df_at(self, rows, n, point=False):
        """degrees of freedom of the tests of the series at n (rows x time points): prior df + residual df at n"""
        df = (self.df_point if point else self.df)[rows]
        prior = self.point_df_prior if point else self.df_prior
        if prior is None:
            return df
        rn = np.asarray(self.point_resid_n if point else self.resid_n, float)
        prior = np.asarray(prior, float)
        prior = prior if prior.ndim == 0 else (prior[rows][:, None] if prior.ndim == 1 else prior[rows])
        with np.errstate(invalid="ignore", divide="ignore"):
            g = (np.asarray(n, float).reshape(-1, 1) - 1) / np.maximum(rn - 1, 1e-12)
            out = prior + (df - prior) * g
        return np.where(np.isinf(prior), np.inf, out) * np.ones_like(df)

    def marginal(self, rows, n, normal, point=False):
        """two-sided P of each value of the series at n: of the pooled test, or of the single-time-point test"""
        t = (self.t_point if point else self.t)[rows] * np.sqrt(n[:, None] / self.n_obs)
        return 2 * (stats.norm.sf(t) if normal else core._t_sf(t, self.df_at(rows, n, point)))

    def family(self, rows, n, p, normal):
        if self.joint is None:
            return p
        t, df, n_obs = self.joint
        u = t[rows] * np.sqrt(n[:, None] / n_obs)
        joint_p = 2 * (stats.norm.sf(u) if normal else core._t_sf(u, df[rows]))
        return np.column_stack([p, joint_p])

    def _subject_screen(self, rows, n):
        """The subject-model screen (subject.SubjectFit.screen_p) at n: the differences fixed, their covariance and its
        between-subject part multiplied by sqrt(n_obs_i n_obs_j) / n (the shares and degrees of freedom of its
        directions do not change)."""
        from . import subject as _subject
        fit, vu, vub = self.subject
        sub = _subject.SubjectFit(s2=fit.s2[rows], nu_w=fit.nu_w[rows], nu_b=fit.nu_b[rows])
        c = np.sqrt(self.n_obs[None, :] / np.asarray(n, float)[:, None])
        cc = c[:, :, None] * c[:, None, :]
        return sub.screen_p(self.e[rows], vu[rows] * cc, vub[rows] * cc)[0]

    def screen(self, rows, n, p, normal):
        if self.kind == "simes":
            return core._simes(self.family(rows, n, self.marginal(rows, n, normal, point=True), normal))
        if self.kind == "unsupported":
            return np.full(len(rows), np.nan)
        if normal:
            score = stats.norm.isf(self.screen_p[rows] / 2)
            return 2 * stats.norm.sf(score * np.sqrt(n / self.n_series))
        if self.subject is not None:
            pf = self._subject_screen(rows, n)
        else:
            f, k = self.f[rows] * n, self.f_k[rows]
            df = self.f_df[rows] if self.df_prior is None else np.nanmedian(self.df_at(rows, n), axis=1)
            finite = np.isfinite(df)
            pf = np.where(finite, stats.f.sf(f, k, np.where(finite, df, 1)), stats.chi2.sf(f * k, k))
        if self.kind == "f":
            return np.where(np.isfinite(pf), pf, 1)
        return core._combine_screen_p(core._simes(p), pf)

    def difference(self, eligible, normal=False, exact=None):
        rows = np.flatnonzero(eligible.any(axis=1))

        def passes(ix, n):
            p = self.marginal(ix, n, normal, point=True)
            if self.union:
                confirmed_at_n = p <= self.union_cutoff
                screened = np.ones(len(ix), bool)
            elif self.union_confirm:
                confirmed_at_n = p <= self.union_cutoff
                screened = self.screened[ix] | (self.screen(ix, n, p, normal) <= self.cutoff)
            else:
                confirmed_at_n = core._holm(self.family(ix, n, p, normal), self.stepdown_level)[:, :self.k]
                screened = self.screened[ix] | (self.screen(ix, n, p, normal) <= self.cutoff)
            return screened & (confirmed_at_n & eligible[ix]).any(axis=1)

        out = np.full(self.g, np.nan)
        if normal:
            rows = rows[np.isfinite(exact[rows])]
            # The Gaussian approximation can cross beyond the exact boundary.
            upper = _crossing(rows, self.start, passes)
            rows = rows[np.isfinite(upper)]
            out[rows] = _normal_crossing(rows, upper[np.isfinite(upper)], passes)
        else:
            out[rows] = _crossing(rows, self.start, passes)
        return out

    def target(self, sign):
        """(rows x time points with an effect in the requested direction, the reason of each other cell)"""
        dat = self.valid
        return _requested(self.e, sign) & dat, np.where(dat, _NO_EFFECT, _NO_DATA)

    def screen_n(self, target, missing):
        """Smallest n at which the screen passes, rows `missing` (NaN elsewhere), with its normal analogue and the
        reason of a row that cannot pass."""
        dat = self.valid
        ns, approx = np.full(self.g, np.nan), np.full(self.g, np.nan)
        rows = np.flatnonzero(missing & target.any(axis=1))
        if self.kind != "unsupported":
            def screen_passes(ix, n, normal=False):
                p = self.marginal(ix, n, normal, point=True)
                if self.union:
                    return ((p <= self.union_cutoff) & target[ix]).any(axis=1)
                return self.screen(ix, n, p, normal) <= self.cutoff

            ns[rows] = _crossing(rows, self.start, screen_passes)
            upper = _crossing(rows, self.start, lambda ix, n: screen_passes(ix, n, True))
            finite = np.isfinite(upper)
            approx[rows[finite]] = _normal_crossing(rows[finite], upper[finite],
                                                    lambda ix, n: screen_passes(ix, n, True))
        why = np.where(dat.any(axis=1), np.where(target.any(axis=1), "", _NO_EFFECT), _NO_DATA).astype(object)
        if self.kind == "unsupported":
            why[target.any(axis=1)] = "subject-model screen projection unavailable"
        return ns, approx, why

    def time_n(self, target, reason, write=None):
        """Smallest n at which the screen passes and time point k is confirmed, for every k whose time point is not
        confirmed; `write` = (column prefix, times) writes the columns of each time point."""
        difference_n, difference_norm = np.full_like(self.e, np.nan), np.full_like(self.e, np.nan)
        for k in range(self.k):
            missing = ~self.confirmed[:, k]
            eligible = np.zeros_like(target)
            eligible[:, k] = target[:, k] & missing
            g = self.difference(eligible)
            a = self.difference(eligible, normal=True, exact=g)
            why_k = np.where(target[:, k], "", reason[:, k]).astype(object)
            if self.kind == "unsupported":
                why_k[~self.screened & eligible[:, k]] = "subject-model screen projection unavailable"
            values = _finish(g, a, why_k, missing)
            difference_n[:, k], difference_norm[:, k] = values[:2]
            if write is not None:
                _columns(self.out, write[0], *values, suffix=f"@{write[1][k]:g}")
        return difference_n, difference_norm

    def add(self, sign, persistence=None, names=("divergence_screen", "difference_time", "divergence")):
        """Screen, time points and call of the series; `names`: the stems of the screen, of the time points and of the
        call (the call column `<stem>_call` reads the stem with spaces where the call is made)."""
        out = self.out
        target, reason = self.target(sign)

        if self.union:
            q = np.column_stack([core._bh_all(p) for p in self.p.T])
            self.union_cutoff = np.array([_cutoff(p, q_, self.alpha, self.g, strict_first=True)
                                          for p, q_ in zip(self.p.T, q.T)])

        missing = ~self.screened
        ns, approx, why = self.screen_n(target, missing)
        self.screen_crossing = np.where(self.screened, self.start, ns)
        _columns(out, names[0], *_finish(ns, approx, why, missing))

        confirmed = self.confirmed
        difference_n, difference_norm = self.time_n(target, reason, write=(names[1], out.attrs["time_points"]))

        called = (out[f"{names[2]}_call"] == names[2].replace("_", " ")).to_numpy()
        missing = ~called
        _columns(out, names[2], *_finish(_minimum(difference_n), _minimum(difference_norm), why.copy(), missing))
        if names[2] == "divergence" and "divergence_time_call" in out:
            self.timing(target, reason, np.where(confirmed, self.start, difference_n))
        if persistence is not None:
            self.persistence(persistence, np.where(called, self.start, _minimum(difference_n)),
                             np.where(called, 0, _minimum(difference_norm)), sign=sign)
        return difference_n

    def pre_existing(self, sign, missing, name="pre_existing"):
        """The difference at the first time point against BH over all features (the pre-existing difference): one moderated
        t test, its cutoff the largest raw P among the observed discoveries (alpha / G with none)."""
        p0 = self.p[:, 0]
        cutoff = _cutoff(p0, core._bh_all(p0), self.alpha, self.g, strict_first=True)
        target, reason = self.target(sign)

        def passes(ix, n, normal=False):
            t = self.t_point[ix, 0] * np.sqrt(n / self.n_obs[0])
            p = 2 * (stats.norm.sf(t) if normal else core._t_sf(t, self.df_at(ix, n, point=True)[:, 0]))
            return p <= cutoff

        rows = np.flatnonzero(missing & target[:, 0])
        n, normal = np.full(self.g, np.nan), np.full(self.g, np.nan)
        n[rows] = _crossing(rows, self.start, passes)
        upper = _crossing(rows, self.start, lambda ix, size: passes(ix, size, True))
        ok = np.isfinite(upper)
        normal[rows[ok]] = _normal_crossing(rows[ok], upper[ok], lambda ix, size: passes(ix, size, True))
        why = np.where(target[:, 0], "", reason[:, 0]).astype(object)
        values = _finish(n, normal, why, missing)
        _columns(self.out, name, *values)
        return values[0]

    def timing(self, target, reason, difference_n, name="divergence_time", shares="divergence", times=None,
               point=None):
        """Interval certificate of the time value `name` (divergence time, or with the series of the intervention
        group against its first time point the onset time): the upper end at t_k and the lower end over the flat prefix
        the width admits (t_(k-1) for width one, t_(k-width) for a wider interval, none for timing_width=None) must
        pass at n, with the confirmed time point t_k (difference_n) and the step-down rule of the upper ends. With
        timing_certificate="point" see timing_point (`point`: its settings)."""
        out = self.out
        times = out.attrs["time_points"] if times is None else times
        if out.attrs["timing_certificate"] != "interval":
            return self.timing_point(target, reason, difference_n, name, times, point or {})
        missing = out[f"{name}_call"].isin(["not significant", "not tested"]).to_numpy()
        width = out.attrs["timing_width"]
        supported = self.kind != "unsupported"

        def flat_len(k):
            """number of earlier values the lower end of an admissible interval ending at index k must hold flat"""
            return k if width == 1 else (0 if width is None else max(k + 1 - int(width), 0))
        n, normal = np.full_like(self.e, np.nan), np.full_like(self.e, np.nan)
        why = np.full(self.e.shape, "width-one interval projection unavailable", dtype=object)
        if supported:
            margin = core._parse_margin(out.attrs["timing_margin"])
            scale, peak_share, fixed = margin
            d = core._sd_margin(margin, self.sd, self.g)      # infinite without an SD part ('peak:f' alone)
            peak = np.max(np.where(np.isfinite(self.e), np.abs(self.e), 0), axis=1)
            margin_obs = d if peak_share is None or fixed is not None else np.minimum(d, peak_share * peak)
            cutoff = _cutoff(out[f"{name}_p"], out[f"{name}_q"], self.alpha, self.g, strict_first=True)
            selection = self.alpha * max(1, (out[f"{name}_q"] < self.alpha).sum()) / self.g
            shares = out.attrs["timing_shares"][shares]
            flat = np.isfinite(self.e) & (np.abs(self.e) < margin_obs[:, None]) & self.valid
            flat = np.column_stack([np.ones(self.g, bool), np.logical_and.accumulate(flat, axis=1)[:, :-1]])
            why = np.where(target, "", reason).astype(object)
            estimable = np.logical_and.accumulate(self.valid, axis=1)
            estimable = np.column_stack([np.ones(self.g, bool), estimable[:, :-1]])
            why[target & ~flat & estimable] = _OUTSIDE
            why[target & ~estimable] = _NO_DATA

            def upper_p(ix, size, gaussian):
                p = self.marginal(ix, size, gaussian)
                return core._interval_upper(p, self.screen(ix, size, p, gaussian))

            level = min(cutoff, selection)
            for k in range(self.k):
                jf = flat_len(k)
                rows = np.flatnonzero(missing & target[:, k] & flat[:, jf] & np.isfinite(difference_n[:, k]))

                def upper_passes(ix, size, gaussian=False):
                    return upper_p(ix, size, gaussian)[:, k] <= level * shares[0]

                crossing = _crossing(rows, self.start, upper_passes)
                found = np.isfinite(crossing)
                rows = rows[found]
                crossing = np.maximum(crossing[found], difference_n[rows, k])
                if k and rows.size:
                    # When the target lower end passes, all earlier lower ends
                    # pass too. A prior upper end then preempts this interval.
                    def earlier_passes(ix, size):
                        return upper_p(ix, size, False)[:, k - 1] <= selection * shares[0]

                    earlier = _crossing(rows, self.start, earlier_passes)
                    limit = np.where(np.isfinite(earlier), earlier - 1, _MAX_N)
                    if jf:
                        crossing = self._flat_crossing(rows, crossing, limit, jf, d,
                                                       peak_share if fixed is None else None, level * shares[1])
                    else:
                        crossing = np.where(crossing <= limit, crossing, np.nan)
                    why[rows[np.isfinite(earlier) & ~np.isfinite(crossing)], k] = "an earlier interval blocks dating"
                n[rows, k] = crossing
                rows = rows[np.isfinite(crossing)]
                gaussian_passes = lambda ix, size: upper_passes(ix, size, True)
                upper = _crossing(rows, self.start, gaussian_passes)
                ok = np.isfinite(upper)
                normal[rows[ok], k] = _normal_crossing(rows[ok], upper[ok], gaussian_passes)
                g = self.difference((np.arange(self.k) == k) & target & missing[:, None],
                             normal=True, exact=n[:, k])
                normal[:, k] = np.fmax(normal[:, k], g)
                if jf and rows.size:
                    # The Gaussian condition uses the distance to the fixed SD margin.
                    score = (d[rows, None] - np.abs(self.e[rows, :jf])) / self.se_n[rows, :jf]
                    a = np.max((stats.norm.isf(level * shares[1]) / score) ** 2, axis=1)
                    normal[rows, k] = np.fmax(normal[rows, k], a)
                    if fixed is None and peak_share is not None:
                        def peak_passes(ix, size):
                            se = self.se_n[ix] / np.sqrt(size[:, None])
                            vu = None if self.vu_n is None else self.vu_n[ix] / size[:, None, None]
                            v = core._series_cov(se, self.sd[ix], vu=vu)
                            pp = core._ratio_flat_p(self.e[ix], v, np.full(len(ix), np.inf), peak_share)
                            return (pp[:, :jf] <= level * shares[1]).all(axis=1)

                        hi = _crossing(rows, self.start, peak_passes)
                        ok = np.isfinite(hi)
                        peak_n = _normal_crossing(rows[ok], hi[ok], peak_passes)
                        normal[rows[ok], k] = np.fmax(normal[rows[ok], k], peak_n)

        for k, time in enumerate(times):
            _columns(out, name, *_finish(n[:, k], normal[:, k], why[:, k], missing),
                     suffix=f"@{time:g}")
        why_all = np.where(target.any(axis=1), _NO_CROSSING, _NO_EFFECT)
        why_all = np.where((why == _OUTSIDE).any(axis=1), _OUTSIDE, why_all)
        if not supported:
            why_all[:] = "interval projection unavailable"
        _columns(out, name, *_finish(_minimum(n), _minimum(normal), why_all, missing))

    def timing_point(self, target, reason, difference_n, name, times, point):
        """Point certificate (timing_certificate="point"): the claim that the change began in the sampling interval
        that ends at the fitted change point. At n the change point is refitted on the standardised series
        (core._change_point at the penalty of the analysis; it moves earlier as n grows) and the certificate is the
        package's own (core._time_test, or core._onset_time_test with onset_first_share > 0) on the projected
        statistics. n_needed@t_k: the smallest n at which the certificate at t_k passes (its P at most the largest raw
        P among the observed calls, alpha / G with none), the confirmed time point t_k (difference_n) holds and the refitted
        change point is t_k; not reachable when the change point has already moved earlier by then. The search assumes
        that the P of the certificate at a fixed t_k falls with n. No normal column (NaN)."""
        out = self.out
        missing = out[f"{name}_call"].isin(["not significant", "not tested"]).to_numpy()
        margin = core._parse_margin(out.attrs["timing_margin"])
        cutoff = _cutoff(out[f"{name}_p"], out[f"{name}_q"], self.alpha, self.g, strict_first=True)
        penalty = out.attrs["change_point_penalty"]
        first_share = point.get("first_share", 0.)
        time_points = np.asarray(times, float)
        n = np.full_like(self.e, np.nan)
        normal = np.full_like(self.e, np.nan)
        why = np.where(target, "", reason).astype(object)

        def stats_at(ix, size):
            size = np.asarray(size, float)
            se = self.se_n[ix] / np.sqrt(size)[:, None]
            p = self.marginal(ix, size, False)
            scr = self.screen(ix, size, p, False)
            vu = None if self.vu_n is None else self.vu_n[ix] / size[:, None, None]
            with np.errstate(invalid="ignore", divide="ignore"):
                cp = core._change_point(self.e[ix] / se, time_points, penalty)
            return se, p, scr, vu, cp

        sd_k, pk_f, fixed = margin
        has_peak = fixed is None and pk_f is not None
        K = len(time_points)

        def certified(ix, size, k):
            """the certificate of core._time_test at level `cutoff`: P <= cutoff exactly when it certifies at the
            cutoff (P is the smallest level that certifies), so the bisection of the test is not needed here"""
            se, p, scr, vu, _ = stats_at(ix, size)
            e, df, sd = self.e[ix], self.df_at(ix, size), self.sd[ix]
            with np.errstate(invalid="ignore", divide="ignore"):
                if first_share:
                    tk = np.full(len(ix), time_points[k])
                    P, selected = core._onset_time_test(e, se, df, p, tk, time_points, scr, sd, margin,
                                                        alpha_ref=self.alpha, first_share=first_share, vu=vu)
                    return (P <= cutoff) & (selected == time_points[k])
                scr = np.where(np.isfinite(scr), scr, 1.0)
                difference = core._stepdown_p(p)[:, k]
                d_sd = core._sd_margin(margin, sd, len(ix))
                s2v = None if vu is None else np.asarray(sd, float) ** 2
                kk = np.full(len(ix), k)
                if not has_peak:
                    flat = core._flat_part(e, se, df, kk, d_sd, None, None, vu, s2v) if k else np.zeros(len(ix))
                    return np.maximum(scr, np.minimum(1.0, 2.0 * np.maximum(difference, flat))) <= cutoff
                w_g, w_f, w_m = core.TIME_SHARES
                ok = (scr <= cutoff) & (difference <= w_g * cutoff)
                if k:
                    df_row = np.min(np.where(np.isfinite(df), df, np.inf), axis=1)
                    q = 1.0 - w_m * cutoff / (2.0 * K)
                    c = np.where(np.isfinite(df_row), stats.t.ppf(q, np.where(np.isfinite(df_row), df_row, 1.0)),
                                 stats.norm.ppf(q))
                    absE = np.where(np.isfinite(e), np.abs(e), -np.inf)
                    lcb = np.max(absE - c[:, None] * np.where(np.isfinite(se), se, np.inf), axis=1)
                    delta = np.minimum(d_sd, pk_f * np.clip(np.nan_to_num(lcb, nan=0.0, neginf=0.0), 0, None))
                    ok &= core._flat_part(e, se, df, kk, delta, None, None, vu, s2v) <= w_f * cutoff
                return ok

        # the point certificate has no bound over all larger n: the search stops at 2^20 replicates
        def possible(ix, size):
            return np.asarray(size) <= 2 ** 20

        for k in range(self.k):
            rows = np.flatnonzero(missing & target[:, k] & np.isfinite(difference_n[:, k]))
            if not rows.size:
                continue
            found = _crossing(rows, self.start, lambda ix, size, k=k: certified(ix, size, k), possible=possible)
            reach = _crossing(rows, self.start, lambda ix, size, k=k: stats_at(ix, size)[4] <= time_points[k],
                              possible=possible)
            cand = np.fmax(np.fmax(found, reach), difference_n[rows, k])
            cand = np.where(np.isfinite(found) & np.isfinite(reach), cand, np.nan)
            ok = np.isfinite(cand)
            if ok.any():
                cp = stats_at(rows[ok], cand[ok])[4]
                good = cp == time_points[k]
                cand[np.flatnonzero(ok)[~good]] = np.nan
                why[rows[ok][~good], k] = "the change point is earlier than t at that n"
            n[rows, k] = cand
        for k, time in enumerate(times):
            _columns(out, name, *_finish(n[:, k], normal[:, k], why[:, k], missing), suffix=f"@{time:g}")
        why_all = np.where(target.any(axis=1), _NO_CROSSING, _NO_EFFECT)
        _columns(out, name, *_finish(_minimum(n), _minimum(normal), why_all, missing))

    def _flat_crossing(self, rows, start, limit, k, d, peak_share, level):
        e = self.e[rows]
        se = self.se_n[rows]
        df = self.df[rows]
        sd = self.sd[rows]
        vu = None if self.vu_n is None else self.vu_n[rows]
        v = core._series_cov(se, sd, vu=vu)

        # The SD equivalence reference with finite df has a nonzero limiting P
        # for a nonzero fitted difference. Bound it over all higher n using a ball
        # with known mass under the standard normal numerator errors.
        masses = np.array([0.9, 0.999999])[None, None, :]
        radius = np.sqrt(stats.chi2.ppf(masses, np.arange(1, k + 1)[None, :, None]))
        distance = np.empty((len(rows), k))
        for j in range(1, k + 1):
            ev = e[:, :j]
            if vu is None:
                distance[:, j - 1] = np.sum((ev / se[:, :j]) ** 2, axis=1)
            else:
                coef = np.linalg.solve(v[:, :j, :j], ev[..., None])[..., 0]
                distance[:, j - 1] = np.sum(ev * coef, axis=1)
        lam = d[rows, None] ** 2 / np.maximum.accumulate(se[:, :k] ** 2, axis=1)
        dfd = np.minimum.accumulate(df[:, :k], axis=1)
        row_df = np.min(np.where(np.isfinite(df), df, np.inf), axis=1)

        def possible(ix, size):
            with np.errstate(invalid="ignore", divide="ignore"):
                upper = (np.sqrt(lam[ix, :, None]) + radius / np.sqrt(size[:, None, None])) ** 2
                ratio = upper / distance[ix, :, None]
                df_ = dfd[ix, :, None]
                conditional = np.where(np.isfinite(df_), stats.chi2.sf(df_ * ratio, df_), ratio <= 1)
            return ~(masses * conditional > level).any(axis=(1, 2))

        def row_df_at(ix, size):
            if self.df_prior is None:
                return row_df[ix]
            dn = self.df_at(rows[ix], size)
            return np.min(np.where(np.isfinite(dn), dn, np.inf), axis=1)

        if peak_share is not None:
            def peak_passes(ix, size):
                cov = v[ix] / size[:, None, None]
                p = core._ratio_flat_p(e[ix], cov, row_df_at(ix, size), peak_share)
                return (p[:, :k] <= level).all(axis=1)

            start = _crossing(np.arange(len(rows)), start, peak_passes)

        if self.df_prior is not None:
            # df growing with n: the bounds below hold for fixed df only; the flat parts are evaluated at each
            # n of the doubling and bisection search, which assumes that they fall with n
            if len(rows) and not np.isfinite(d[rows]).any():
                return np.where(np.isfinite(start) & (start <= limit), start, np.nan)
            prefixes_ = np.arange(1, k + 1)

            def flat_passes(ix, size):
                size = np.asarray(size, float)
                dn = np.minimum.accumulate(self.df_at(rows[ix], size)[:, :k], axis=1)
                s_ = distance[ix] * size[:, None]
                nc = lam[ix] * size[:, None]
                return (_flat_p(s_, dn, np.broadcast_to(prefixes_, s_.shape), nc) <= level).all(axis=1)

            out = np.full(len(rows), np.nan)
            ok = np.flatnonzero(np.isfinite(start))
            if ok.size:
                found = _crossing(ok, start[ok], flat_passes)
                out[ok] = np.where(np.isfinite(found) & (found <= limit[ok]), found, np.nan)
            return out

        if len(rows) and not np.isfinite(d[rows]).any():
            # no SD part ('peak:f' alone): the peak part alone decides the lower end
            return np.where(np.isfinite(start) & (start <= limit), start, np.nan)

        prefixes = np.arange(1, k + 1)

        def might_pass(ix, lo, hi):
            # Increasing the observed F or decreasing its noncentrality
            # increases its CDF. Combining the two endpoints of a block
            # therefore gives a lower bound at every integer in the block.
            s = distance[ix] * lo[:, None]
            nc = lam[ix] * hi[:, None]
            df_ = dfd[ix]
            dof = np.broadcast_to(prefixes, s.shape)
            return (_flat_p(s, df_, dof, nc) <= level).all(axis=1)

        def search(ix, lo, hi):
            out = np.full(len(ix), np.nan)
            if not len(ix):
                return out
            survivors = np.flatnonzero(possible(ix, lo))
            if survivors.size:
                survivors = survivors[might_pass(ix[survivors], lo[survivors], hi[survivors])]
            leaf = survivors[lo[survivors] == hi[survivors]]
            out[leaf] = lo[leaf]
            branch = survivors[lo[survivors] < hi[survivors]]
            if branch.size:
                mid = (lo[branch] + hi[branch]) // 2
                left = search(ix[branch], lo[branch], mid)
                out[branch] = left
                pending = ~np.isfinite(left)
                right = branch[pending]
                out[right] = search(ix[right], mid[pending] + 1, hi[right])
            return out

        exact = np.full(len(rows), np.nan)
        active = np.flatnonzero(np.isfinite(start) & (start <= limit))
        lo = start[active].astype(np.int64)
        hi = lo.copy()
        while active.size:
            first = search(active, lo, hi)
            exact[active] = first
            next_block = ~np.isfinite(first) & (hi < limit[active]) & possible(active, hi)
            active = active[next_block]
            lo = hi[next_block] + 1
            hi = np.minimum(2 * hi[next_block], limit[active]).astype(np.int64)
        return exact

    def persistence(self, settings, divergence, divergence_normal, name="difference_persistence",
                    undecided=("undetermined", "divergence not significant"), tail_n=None, margin_sd=None, sign=0):
        """Apply the observed persistence rule at its stagewise level. `divergence`: the n at which the series enters
        the test (the call divergence, or the group passes its own-baseline screen). With the series of a group against
        its first time point, `tail_n` is the tail of the analysis and `margin_sd` the SD of the SD part of the margin
        (the group's own posterior SD by default)."""
        delta, tail, peak_method, margin_test, supported = settings
        out = self.out
        missing = out[f"{name}_call"].isin(list(undecided)).to_numpy()
        n = np.full(self.g, np.nan)
        normal = n.copy()
        reason = np.full(self.g, _NO_DATA, dtype=object)
        if supported:
            if tail_n is None:
                tail_n = 1 if tail == "last" else max(1, min(2, self.k - 1))
            if isinstance(delta, str):
                parts = dict(part.split(":") for part in delta.split("&"))
                d = float(parts.get("sd", np.inf)) * (self.sd if margin_sd is None else margin_sd)
                fraction = float(parts["peak"]) if "peak" in parts else None
                if self.k <= tail_n:
                    fraction = None      # no time point before the tail: the margin keeps its SD part (as the test)
            else:
                d, fraction = np.full(self.g, float(delta)), None
            pk = np.abs(self.e[:, :-tail_n])
            sk = self.se_n[:, :-tail_n]
            dpeak = np.inf if fraction is None else fraction * np.max(
                np.where(np.isfinite(pk), pk, 0), axis=1)
            margin_obs = np.minimum(d, dpeak)
            b, se, df = self.e[:, -tail_n:], self.se_n[:, -tail_n:], self.df[:, -tail_n:]
            check_points = tail == "mean" and tail_n > 1
            point_b, point_se, point_df = b, se, df
            if tail == "mean":
                with np.errstate(invalid="ignore", divide="ignore"):
                    w = np.where(np.isfinite(b), self.se[:, -tail_n:] ** -2, 0)
                    w /= w.sum(axis=1, keepdims=True)
                    b = np.nansum(w * b, axis=1, keepdims=True)
                    cov = core._series_cov(self.se_n, self.sd, vu=self.vu_n)[:, -tail_n:, -tail_n:]
                    variance = np.einsum("pi,pij,pj->p", w, np.nan_to_num(cov), w)
                    se = np.sqrt(variance)[:, None]
                df = np.nanmin(df, axis=1, keepdims=True) if self.tail_df is None else self.tail_df[:, None]

            finite = np.isfinite(b) & np.isfinite(se) & (se > 0)
            eq = (finite & (np.abs(b) < margin_obs[:, None])).all(axis=1)
            # sign "up" / "down": "difference persistent" in that direction (the tail beyond the margin on that
            # side) and "difference transient" for a series whose largest value has that sign
            signed = np.abs(b) if not sign else sign * b
            beyond = (finite & (signed > margin_obs[:, None])).any(axis=1)
            if check_points:
                point_valid = np.isfinite(point_b) & np.isfinite(point_se) & (point_se > 0)
                beyond |= (point_valid
                           & ((np.abs(point_b) if not sign else sign * point_b) > margin_obs[:, None])).any(axis=1)
            if sign:
                whole = np.where(np.isfinite(self.e), self.e, 0.)
                peak_sign = np.sign(whole[np.arange(self.g), np.abs(whole).argmax(axis=1)])
                eq &= peak_sign == sign
            reason = np.where(finite.any(axis=1) & ~eq, _OUTSIDE, reason).astype(object)
            reason[eq | beyond] = ""
            if sign:
                reason[~(eq | beyond) & (np.sign(b) != sign).all(axis=1)] = _NO_EFFECT
            rows = np.flatnonzero(missing & (eq | beyond) & np.isfinite(divergence))

            def tail_dfs(ix, size):
                """df of the tail value(s) and of each tail point at n"""
                if self.df_prior is None:
                    return df[ix], point_df[ix], np.min(np.where(np.isfinite(self.df[ix]), self.df[ix], np.inf), axis=1)
                whole = self.df_at(ix, size)
                pdf = whole[:, -tail_n:]
                tdf = np.nanmin(pdf, axis=1, keepdims=True) if tail == "mean" else pdf
                return tdf, pdf, np.min(np.where(np.isfinite(whole), whole, np.inf), axis=1)

            def possible(ix, size, claim="either"):
                if not (margin_test == "noncentral" and isinstance(delta, str)) or self.df_prior is not None:
                    # the bound below holds for fixed df; with df growing with n every n is searched
                    return np.ones(len(ix), dtype=bool)
                # Bound the noncentral t tails for all larger n by
                # conditioning on a one-sided event on the normal numerator.
                with np.errstate(invalid="ignore", divide="ignore"):
                    difference = np.abs(b[ix])
                    error = 3 * se[ix] / np.sqrt(size[:, None])
                    dx = d[ix, None]
                    dof = df[ix]
                    xeq = dof * ((dx + error) / difference) ** 2
                    xtr = dof * (np.maximum(dx - error, 0) / difference) ** 2
                    # In the one-SE margin rule, the peak margin can bind instead
                    # of the SD margin for equivalence. A smaller margin can
                    # only make the equivalence claim harder, but changes its
                    # null reference, so only the bounded-peak rule is pruned.
                    sd_eq = fraction is None or peak_method == "bound"
                    sd_tr = np.broadcast_to(d, (self.g,))[ix] <= np.broadcast_to(dpeak, (self.g,))[ix]
                    eq_floor = stats.norm.cdf(3) * stats.chi2.sf(xeq, dof)
                    tr_floor = stats.norm.cdf(3) * stats.chi2.cdf(xtr, dof)
                eq_possible = eq[ix] & ~(sd_eq & (eq_floor >= self.stepdown_level).any(axis=1))
                if check_points:
                    # A point may supply evidence even when no projected mean TREAT test can pass.
                    tr_possible = beyond[ix]
                else:
                    tr_possible = beyond[ix] & ~(sd_tr & (tr_floor >= self.stepdown_level / b.shape[1]).all(axis=1))
                if claim == "transient":
                    return eq_possible
                if claim == "persistent":
                    return tr_possible
                return eq_possible | tr_possible

            def passes(ix, size, gaussian=False, claim="either"):
                bx, dx = b[ix], d[ix, None]
                factor = np.sqrt(size[:, None])
                sx = se[ix] / factor
                df_x, point_df_x, df_row = tail_dfs(ix, np.asarray(size).ravel())
                use_nc = isinstance(delta, str) and margin_test == "noncentral" and not gaussian
                bounded_peak = fraction is not None and peak_method == "bound"
                if gaussian:
                    df_x = np.full_like(df_x, np.inf)
                    df_row = np.full_like(df_row, np.inf)
                level = self.stepdown_level
                reached = level
                deq = dtr = dx
                if fraction is not None:
                    base_spread = sk[ix] / factor
                    spread = base_spread
                    if bounded_peak:
                        share = core.PERSISTENCE_BOUND_SHARE
                        prob = share * level / (2 * pk.shape[1])
                        c = np.where(np.isfinite(df_row), stats.t.isf(prob, df_row), stats.norm.isf(prob))
                        spread = spread * c[:, None]
                        reached = (1 - share) * level
                    lower = np.max(np.where(np.isfinite(pk[ix]), pk[ix] - spread, -np.inf), axis=1)
                    upper = np.max(np.where(np.isfinite(pk[ix]), pk[ix] + spread, -np.inf), axis=1)
                    peak_eq = fraction * np.maximum(lower[:, None], 0)
                    deq, dtr = np.minimum(dx, peak_eq), np.minimum(dx, fraction * upper[:, None])
                if bounded_peak:
                    pe = np.maximum(core._transient_of(_persistence_cell_p(bx, sx, df_x, dx, use_nc, "eq")),
                                    core._transient_of(_persistence_cell_p(bx, sx, df_x, peak_eq, False, "eq")))
                else:
                    pe = core._transient_of(_persistence_cell_p(bx, sx, df_x, deq, use_nc & (dx <= deq), "eq"))
                transient = eq[ix] & (pe < reached)
                if claim == "mean equivalence":
                    return transient
                if check_points:
                    values = np.column_stack([bx, point_b[ix]])
                    errors = np.column_stack([sx, point_se[ix] / factor])
                    dfs = np.column_stack([df_x, np.full_like(point_df_x, np.inf) if gaussian else point_df_x])

                    def treat_rejects(alpha):
                        cutoff = alpha
                        margin = dtr
                        if bounded_peak:
                            prob = share * alpha / (2 * pk.shape[1])
                            c = np.where(np.isfinite(df_row), stats.t.isf(prob, df_row), stats.norm.isf(prob))
                            upper = np.max(np.where(np.isfinite(pk[ix]), pk[ix] + base_spread * c[:, None],
                                                    -np.inf), axis=1)
                            margin = np.minimum(dx, fraction * upper[:, None])
                            cutoff = (1 - share) * alpha
                        return (_persistence_cell_p(values, errors, dfs, margin, use_nc & (dx <= margin), "tr")
                                < np.asarray(cutoff).reshape(-1, 1))

                    at_level = treat_rejects(level)
                    transient &= ~at_level[:, 1:].any(axis=1)
                    if claim == "transient":
                        return transient
                    persistent = treat_rejects(level * core._TAIL_MEAN_WEIGHT)[:, 0]
                    point_level = level * (core._TAIL_POINTS_WEIGHT / tail_n)
                    persistent |= treat_rejects(point_level)[:, 1:].any(axis=1)
                    return beyond[ix] & persistent
                pt = core._persistent_of(_persistence_cell_p(bx, sx, df_x, dtr, use_nc & (dx <= dtr), "tr"))
                return transient | (beyond[ix] & (pt < reached))

            def crossing(ix, start, gaussian=False):
                if not check_points:
                    return _crossing(ix, start, lambda rows, size: passes(rows, size, gaussian),
                                     possible=None if gaussian else possible)
                transient_n = _crossing(ix, start, lambda rows, size: passes(rows, size, gaussian, "mean equivalence"),
                                    possible=None if gaussian else lambda rows, size: possible(rows, size, "transient"))
                finite_transient = np.isfinite(transient_n)
                if finite_transient.any():
                    transient_n[finite_transient] = np.where(
                        passes(ix[finite_transient], transient_n[finite_transient], gaussian, "transient"),
                        transient_n[finite_transient], np.nan)
                persistent_n = _crossing(ix, start, lambda rows, size: passes(rows, size, gaussian, "persistent"),
                                         possible=None if gaussian else lambda rows, size: possible(rows, size, "persistent"))
                return np.fmin(transient_n, persistent_n)

            n[rows] = crossing(rows, divergence[rows])
            rows = rows[np.isfinite(n[rows])]
            def gp(ix, size):
                if check_points:
                    return passes(ix, size, True, "transient") | passes(ix, size, True, "persistent")
                return passes(ix, size, True)

            upper = crossing(rows, self.start, gaussian=True)
            ok = np.isfinite(upper)
            normal[rows[ok]] = np.fmax(_normal_crossing(rows[ok], upper[ok], gp),
                                      divergence_normal[rows[ok]])
        else:
            reason[:] = "subject-model persistence projection unavailable"
        zero = self.valid.any(axis=1) & ~_requested(self.e, 0).any(axis=1)
        reason[zero & ~np.isfinite(divergence)] = _NO_EFFECT
        _columns(out, name, *_finish(n, normal, reason, missing))


def design_counts(groups, days, times, control, intervention, subjects=None):
    """Independent samples (subjects when `subjects` is given) in each fitted group x time point cell."""
    counts = []
    for group in (control, intervention):
        row = []
        for time in times:
            cells = (groups == group) & (days == time)
            row.append(cells.sum() if subjects is None else len(np.unique(subjects[cells])))
        counts.append(row)
    return np.array(counts, dtype=float)


@_joined
def add_intervention(out, option, estimate, se, df, p, screen_p, sd, vu, counts, screen_kind, joint=None, persistence=None,
                     marginal_from_p=False, *, own=None, order=None, subject=None, tail_df=None, point=None,
                     df_prior=None, resid_n=None, point_df_prior=None, point_resid_n=None):
    """Replicates needed of test_intervention(n_needed=True), from the fitted statistics.

    The columns of the divergence screen, the divergence, the time points with a difference, the divergence time and the
    difference persistence come first; then the pre-existing difference, the onset time, the two response persistence
    values and the order of onset and divergence. `own`: None (the own-baseline values unavailable, with the reason in
    own["unavailable"]) or a dict with the series of each group against its first time point (see test_intervention).
    `order`: None or a dict with what add_order reads."""
    sign = direction(option)
    projection = _DifferenceProjection(out, estimate, se, df, p, screen_p, sd, vu, counts, screen_kind, joint, marginal_from_p,
                                subject=subject, tail_df=tail_df, point=point, df_prior=df_prior, resid_n=resid_n,
                                point_df_prior=point_df_prior, point_resid_n=point_resid_n)
    projection.add(sign, persistence=persistence)
    pre_obs = (out["pre_existing_call"] == "pre-existing").to_numpy()
    pre = projection.pre_existing(sign, ~pre_obs)
    pre = np.where(pre_obs, projection.start, pre)
    screens = {"difference": projection.screen_crossing}
    if own is not None:
        screens.update(_add_own_baseline(out, sign, own, persistence))
    if order is not None and "onset_divergence_order_call" in out:
        add_order(out, order, screens.get("difference"), screens.get("response"), pre, projection.start)
    return out


def _unavailable(out, name, missing, reason, times=None):
    """NaN replicates needed columns with one reason for every unresolved row (a value whose replicates needed are not
    supported under the options of the analysis)."""
    n = np.full(len(out), np.nan)
    why = np.where(missing, reason, "").astype(object)
    for time in (times or []):
        _columns(out, name, n, n, why, suffix=f"@{time:g}")
    _columns(out, name, n, n, why)


def _add_own_baseline(out, sign, own, persistence):
    """Onset time and the response persistence of both groups, from the series of each group against its first time
    point with its own family: the own-baseline screen (Simes, BH over all features), its step-down level and its
    confirmed time points. Returns the n at which each group's own-baseline screen passes (start where it passed)."""
    times = out.attrs["time_points"][1:]
    undecided = ("undetermined", "onset not significant")
    names = {"response": "response_persistence", "control_response": "control_response_persistence"}
    reason = own.get("unavailable")
    if reason:
        if "onset_time_call" in out:
            _unavailable(out, "onset_time", out["onset_time_call"].isin(["not significant", "not tested"]).to_numpy(),
                         reason, times)
        if persistence is not None:
            for key in ("response", "control_response"):
                _unavailable(out, names[key], out[f"{names[key]}_call"].isin(undecided).to_numpy(), reason)
        return {}
    crossings = {}
    for key in ("response", "control_response"):
        s = own[key]
        family = dict(alpha=out.attrs["fdr"], screen_q=core._bh_all(s["screen_p"]), screened=s["screened"],
                      stepdown_level=s["level"] or out.attrs["fdr"] / len(out), union=False, confirmed=s["confirmed"],
                      tail_df=s.get("tail_df"), df_prior=s.get("df_prior"), resid_n=s.get("resid_n"),
                      union_confirm=s.get("union_confirm", False))
        proj = _DifferenceProjection(out, s["e"], s["se"], s["df"], s["p"], s["screen_p"], s["sd"], s["vu"], s["counts"],
                              "simes", s.get("joint"), **family)
        target, why = proj.target(sign)
        ns, approx, _ = proj.screen_n(target, ~proj.screened)
        crossings[key] = np.where(proj.screened, proj.start, ns)
        normal = np.where(proj.screened, 0, approx)
        if key == "response" and "onset_time_call" in out:
            difference_n, _ = proj.time_n(target, why)
            proj.timing(target, why, np.where(proj.confirmed, proj.start, difference_n), name="onset_time",
                        shares="onset", times=times, point={"first_share": own.get("first_share", 0.)})
        if persistence is not None:
            tail_proj = proj
            if own["tail_covariance"] == "independent":
                # the tail mean of the test treats the tail time points as independent (tail_covariance="independent")
                tail_proj = _DifferenceProjection(out, s["e"], s["se"], s["df"], s["p"], s["screen_p"], s["sd"], None,
                                           s["counts"], "simes", s.get("joint"), **family)
            tail_proj.persistence(persistence, crossings[key], normal, name=names[key], undecided=undecided, sign=sign,
                                  tail_n=own["tail_n"], margin_sd=s["margin_sd"])
    return crossings


_MAX_DRAWS = 200_000      # the most draws held per feature for the replicates needed of a resampling test (_draw_count)
_UNRESOLVED = "resampling resolution cannot reach the cutoff"
_CONTRADICTED = "the draws keep contradicting the call at any n"
_NORMAL_BASIS = "normal approximation of the draws (cutoff below their resolution)"


def _draw_count(n_tested, n_candidates, fdr, n_boot):
    """Draws of a projected order or peak-time P: the redraws the package gives a candidate of a family of
    `n_tested` rows with `n_candidates` candidates (at least one, the projected feature), capped at _MAX_DRAWS."""
    from .peaktime import floor_draws
    return int(min(_MAX_DRAWS, max(n_boot, floor_draws(n_tested, max(int(n_candidates), 1), fdr))))


def _first_beyond(z, threshold, grid):
    """(earliest, latest) time point of a draw's change point on `grid`, as core._change_point_timing and
    order_bootstrap.core_counts read it: the first observed time point beyond the threshold, and the first time point
    after the last observed time point within it before that."""
    finite = np.isfinite(z)
    hit = finite & (np.abs(np.where(finite, z, 0.)) > threshold)
    k = z.shape[-1]
    high = np.where(hit.any(-1), hit.argmax(-1), k)
    within = finite & ~hit & (np.arange(k) < high[:, None])
    low = np.where(within.any(-1), k - within[:, ::-1].argmax(-1), 0)
    return grid[low], grid[high]


class _OrderDraws:
    """Fixed draws of a paired order test, held as standardised series. At n each series is
    draw + (s - 1) centre with s = sqrt(n / n_obs) per time point: the centre (the fitted zero-then-free mean over its
    standard error) grows as the standard error shrinks, and the draw keeps its deviation from the centre, which is
    the rule L + sqrt(n_obs / n) (D - L) on the data scale. The threshold of a series is max(floor, half the centre's
    standardised step on its fitted first time point), the rule of the test, read at n (`steps`: (step, index) per
    series; `penalty`: None for the threshold rule, or (times, penalty) for the change point rule of
    draw_rule="penalty")."""

    def __init__(self, series, centres, scales, steps, floors, grid, block=2000, penalty=None, count=None):
        # `series`: the standardised draws of both series, or a function of the block number that returns them for
        # that block (drawn on demand, in the order of the stream, and kept); `count`: the draws in all with a function
        self.centres, self.scales = centres, scales
        self.steps, self.floors, self.grid, self.block = steps, floors, grid, block
        self.penalty = penalty
        if callable(series):
            self.draw, self.cache, self.count = series, [], int(count)
        else:
            self.count = len(series[0])
            self.cache = [tuple(z[b0:b0 + block] for z in series) for b0 in range(0, self.count, block)]
            self.draw = None

    def _block(self, i):
        while len(self.cache) <= i:
            self.cache.append(self.draw(len(self.cache)))
        return self.cache[i]

    def counts(self, n, column=None, limit=None):
        """Contradiction counts [first not earlier, second not earlier, not the same interval] at n. With `column`
        and `limit` the count stops early once that column exceeds `limit` (it can then only grow)."""
        from .order_bootstrap import contradictions
        s = [np.sqrt(n / scale) for scale in self.scales]
        thresholds = []
        for floor, (step, j), s_ in zip(self.floors, self.steps, s):
            thresholds.append(np.fmax(floor, step * s_[j] / 2) if j < len(s_) else floor)
        total = np.zeros(3, np.int64)
        for i in range(-(-self.count // self.block)):
            times = []
            for z, c, s_, th in zip(self._block(i), self.centres, s, thresholds):
                with np.errstate(invalid="ignore"):
                    zn = z + (s_ - 1) * c
                if self.penalty is None:
                    times.append(_first_beyond(zn, th, self.grid))
                else:
                    cp = core._change_point(zn, self.penalty[0], self.penalty[1])
                    cp = np.where(np.isfinite(cp), cp, np.inf)
                    times.append((cp, cp))
            (al, ah), (bl, bh) = times
            total += contradictions(al, ah, bl, bh)
            if column is not None and total[column] > limit:
                break
        return total


def _order_times(draws, n, blocks=2):
    """Crossing time points (earliest, latest) of both series of the first `blocks` blocks of draws at n."""
    s = [np.sqrt(n / scale) for scale in draws.scales]
    out = [[], []]
    for i in range(min(blocks, -(-draws.count // draws.block))):
        for g, (z, c, s_, (step, j), floor) in enumerate(zip(draws._block(i), draws.centres, s, draws.steps,
                                                            draws.floors)):
            th = np.fmax(floor, step * s_[j] / 2) if j < len(s_) else floor
            with np.errstate(invalid="ignore"):
                zn = z + (s_ - 1) * c
            if draws.penalty is None:
                out[g].append(_first_beyond(zn, th, draws.grid))
            else:
                cp = core._change_point(zn, draws.penalty[0], draws.penalty[1])
                cp = np.where(np.isfinite(cp), cp, np.inf)
                out[g].append((cp, cp))
    return [tuple(np.concatenate(x) for x in zip(*series)) for series in out]


def _normal_order_p(draws, n):
    """P values of the paired order test at n from a normal approximation of the projected draw distribution, for
    cutoffs below the resolution of the draws: [P first not earlier, P second not earlier, P not the same
    interval]. The contradiction of "first earlier" is latest_first >= earliest_second; the difference
    earliest_second - latest_first over the draws (an infinite time, no crossing, set one sampling interval after the
    last time point) is taken as normal with its mean and standard deviation, and P = Phi(-mean / sd); likewise for the
    other direction, and for the same interval P(|difference| >= half the shortest sampling interval). The moments
    come from the first 4,000 draws. A zero standard deviation gives 0 or 1."""
    (al, ah), (bl, bh) = _order_times(draws, n)
    grid = np.asarray(draws.grid, float)
    fin = grid[np.isfinite(grid)]
    w = np.diff(fin).min() if fin.size > 1 else 1.0
    cap = fin.max() + w

    def clip(x):
        return np.where(np.isinf(x), cap, x)

    def tail(m):
        mu, sd = float(np.mean(m)), float(np.std(m))
        if sd == 0:
            return 0.0 if mu > 0 else 1.0
        return float(stats.norm.cdf(-mu / sd))

    p0 = tail(clip(bl) - clip(ah))
    p1 = tail(clip(al) - clip(bh))
    d = clip(ah) - clip(bh)
    mu, sd = float(np.mean(d)), float(np.std(d))
    if sd == 0:
        p2 = 0.0 if abs(mu) < w / 2 else 1.0
    else:
        p2 = float(stats.norm.cdf((-w / 2 - mu) / sd) + stats.norm.sf((w / 2 - mu) / sd))
    return np.array([p0, p1, p2])


def _limit_first(centre, step, j):
    """Index of the time point at which the draws of a series cross as n grows without bound: the threshold is
    max(floor, s step / 2) and the centre grows by s, so the first time point with |centre| > step / 2 (with a zero
    step, the first nonzero centre). len(centre) when the centre never leaves zero."""
    c = np.abs(np.nan_to_num(np.asarray(centre, float)))
    hit = c > (step / 2 if step > 0 and j < len(c) else 0.)
    return int(hit.argmax()) if hit.any() else len(c)


def _order_target(first, second):
    """The call that the fitted first time points give: 0 the first series begins earlier, 1 the second series begins
    earlier, 2 the same interval, -1 neither series leaves zero."""
    if not (np.isfinite(first) or np.isfinite(second)):
        return -1
    return 0 if first < second else 1 if second < first else 2


def _order_crossing(draws, target, cut_order, cut_same, discoveries, start, blocked=None, first_wins_ties=False):
    """Smallest n >= start at which the paired order test returns the target call (see add_order). Returns (n,
    reason, basis). P values (1 + count) / (B + 1) of the fixed draws; the order P is min(1, 2 min) of the two
    directional P values and the call names the direction of the smaller one (ties: the second direction, or the first
    with `first_wins_ties`). When the cutoff lies below the resolution of the draws (2 / (B + 1) for the order,
    1 / (B + 1) for the same interval), the P values come from the normal approximation of the projected draws
    (_normal_order_p) and `basis` says so."""
    total = draws.count + 1

    def normal_path():
        def passes_normal(_, n):
            p = _normal_order_p(draws, int(n[0]))
            if target < 2:
                order_p = min(1., 2 * min(p[0], p[1]))
                direction = (p[0] < p[1] or (first_wins_ties and p[0] == p[1])) if target == 0 else (
                    p[1] < p[0] or (not first_wins_ties and p[0] == p[1]))
                return np.array([bool((order_p <= cut_order if discoveries[0] else order_p < cut_order)
                                      and direction)])
            return np.array([bool(p[2] <= cut_same if discoveries[1] else p[2] < cut_same)])
        n = _crossing(np.array([0]), start, passes_normal)[0]
        if not np.isfinite(n):
            return n, _CONTRADICTED, ""
        if target == 2:
            if blocked is not None and np.isfinite(blocked) and blocked <= n:
                return np.nan, "a pre-existing difference or a change at the first time point is reached first", ""
            p = _normal_order_p(draws, int(n))
            if min(1., 2 * min(p[0], p[1])) <= cut_order:
                return np.nan, "an order call is reached first", ""
        return n, "", _NORMAL_BASIS

    def order_p(n, early=False):
        if early and target < 2:
            # the target direction's own count, stopped once 2 (1 + count) / (B + 1) exceeds the cutoff
            c = draws.counts(n, column=target, limit=cut_order * total / 2 - 1)
        else:
            c = draws.counts(n)
        return (1 + c) / total

    def is_ordered(p):
        order_p = min(1., 2 * min(p[0], p[1]))
        return order_p <= cut_order if discoveries[0] else order_p < cut_order

    if target < 2:
        def passes(_, n):
            p = order_p(int(n[0]), early=True)
            direction = (p[0] < p[1] or (first_wins_ties and p[0] == p[1])) if target == 0 else (
                p[1] < p[0] or (not first_wins_ties and p[0] == p[1]))
            return np.array([bool(is_ordered(p) and direction)])
        floor = 2 / total
        if floor > cut_order or (floor == cut_order and not discoveries[0]):
            return normal_path()
        n = _crossing(np.array([0]), start, passes)[0]
        return n, ("" if np.isfinite(n) else _CONTRADICTED), ("draws" if np.isfinite(n) else "")

    def same_passes(_, n):
        c = draws.counts(int(n[0]), column=2, limit=cut_same * total - 1)
        p = (1 + c[2]) / total
        return np.array([bool(p <= cut_same if discoveries[1] else p < cut_same)])

    floor = 1 / total
    if floor > cut_same or (floor == cut_same and not discoveries[1]):
        return normal_path()
    n = _crossing(np.array([0]), start, same_passes)[0]
    if not np.isfinite(n):
        return n, _CONTRADICTED, ""
    if blocked is not None and np.isfinite(blocked) and blocked <= n:
        return np.nan, "a pre-existing difference or a change at the first time point is reached first", ""
    if is_ordered(order_p(int(n))):
        return np.nan, "an order call is reached first", ""
    return n, "", "draws"


def _order_noise(rng, count, centre_i, centre_c, sd_i, sd_c, factor=None, scale=None, chunk=2000):
    """Draws of the two groups' cell means around their fitted centres, in the blocks and order of the redraws of
    order_bootstrap.core_counts (two standard normal blocks per 2,000 draws)."""
    T = len(centre_i)
    out_i, out_c = [], []
    for b0 in range(0, count, chunk):
        m = min(chunk, count - b0)
        zi = rng.standard_normal((m, T))
        zc = rng.standard_normal((m, T))
        if factor is None:
            out_i.append(centre_i + sd_i * zi)
            out_c.append(centre_c + sd_c * zc)
        else:
            w = scale * (np.concatenate([zi, zc], axis=1) @ factor.T)
            out_i.append(centre_i + w[:, :T])
            out_c.append(centre_c + w[:, T:])
    return np.concatenate(out_i), np.concatenate(out_c)


def add_order(out, order, screen_b, screen_i, pre, start):
    """Order of onset and divergence (`onset_divergence_order_n_needed`), for rows whose call is "not significant"
    or "not tested".

    Target: the call the fitted centres of the test point to: the time point at which each series' draws cross as n
    grows (_limit_first, the first time point beyond half the centre's step on its fitted first time point) on the
    common grid of the time points 2..K (core._order_frame): "divergence first" when the divergence series starts
    earlier, "onset first" when the onset series does, "same sampling interval" when both start at the same time
    point; a feature whose centres never leave zero is not reachable. The fitted centres, the standard
    errors of the draws and the shape of the draws are held fixed; at n the centres grow by sqrt(n / n_obs) per time
    point and the thresholds are read at n (_OrderDraws). The draws are those of the package's redraws (stream tag 1
    of the feature, blocks of 2,000), as many as the package draws for a candidate of the observed family
    (_draw_count). The feature must pass the divergence screen and the onset screen at n (the two screens that put a
    feature in the order test). Order: onset_divergence_order_p at most the largest raw one among the observed order calls
    (alpha / G_tested with none, strict) and the smaller P in the target direction. Same sampling interval: same_sampling_interval_p at
    most its own cutoff; not reachable when the difference at t_1 becomes pre-existing (`pre`) at or before that n (a
    pre-existing feature is not tested for the same interval) or when the order test passes there. The normal column
    is the normal-approximation equation of the replicates needed (_normal_n) on the observed P of the target call.
    Where the cutoff lies below the resolution of the
    draws (2 / (B + 1); with no observed discovery and many tested features the cutoff alpha / G_tested can be), the P
    values at n come from a normal approximation of the projected draws (_normal_order_p) and
    `onset_divergence_order_n_needed_basis` reads "normal approximation of the draws"; "draws" otherwise."""
    from .core import ORDER_Z, feature_rngs
    fdr = out.attrs["fdr"]
    call = out["onset_divergence_order_call"].to_numpy()
    missing = np.isin(call, ["not significant", "not tested"])
    po, ps = out["onset_first_p"].to_numpy(float), out["same_sampling_interval_p"].to_numpy(float)
    order_p, order_q, same_sampling_interval_q = (out[c].to_numpy(float) for c in (
        "onset_divergence_order_p", "onset_divergence_order_q", "same_sampling_interval_q"))
    tested = np.isfinite(po)
    pre_obs = (out["pre_existing_call"] == "pre-existing").to_numpy()
    remaining = tested & ~(np.nan_to_num(order_q, nan=1.) < fdr) & ~pre_obs
    g_t = int(tested.sum())
    cut_order = _cutoff(order_p[tested], order_q[tested], fdr, g_t, strict_first=True)
    cut_same = _cutoff(ps[remaining], same_sampling_interval_q[remaining], fdr, int(remaining.sum()), strict_first=True)
    discoveries = (bool((order_q[tested] < fdr).any()), bool((same_sampling_interval_q[remaining] < fdr).any()))
    band = max(.1, 2 * fdr, 2 / (order["n_boot"] + 1) + np.finfo(float).eps)
    count_dir = _draw_count(g_t, int((order_p[tested] < band).sum()), fdr, order["n_boot"])
    count_same = _draw_count(g_t, int((ps[tested] < band).sum()), fdr, order["n_boot"])
    if not order.get("refine", True):
        count_dir = count_same = int(order["n_boot"])      # order_refine=False: the package draws n_boot only
    counts = order["counts"]                     # 2 x K: control, intervention
    n_b = 2 / (1 / counts[0, 1:] + 1 / counts[1, 1:])
    n_i = 2 / (1 / counts[1, 1:] + 1 / counts[1, 0])
    n_all = counts.size / np.sum(1 / counts)
    n = np.full(len(out), np.nan)
    normal = n.copy()
    reason = np.full(len(out), "", dtype=object)
    basis = np.full(len(out), "", dtype=object)
    rows = np.flatnonzero(missing)
    if screen_i is None:
        # the onset screen was not projected: with confirm="joint" it is the joint screen of the divergence test,
        # otherwise only features that passed it are projected
        screen_i = screen_b if order.get("joint") else np.where(order["screened_i"], start, np.nan)
    screens = np.fmax(screen_b, screen_i)
    for r in rows[~np.isfinite(screens[rows])]:
        reason[r] = "divergence or onset screen not reachable"
    rows = rows[np.isfinite(screens[rows])]
    keys = order["keys"]
    for c0 in range(0, rows.size, 200):
        ix = rows[c0:c0 + 200]
        frame = order["frame"](ix)
        gx = frame["gx"]
        for j, r in enumerate(ix):
            first_i = _limit_first(frame["Zi"][j], float(np.nan_to_num(frame["zi"][j])), int(frame["jI"][j]))
            first_b = _limit_first(frame["Zb"][j], float(np.nan_to_num(frame["zb"][j])), int(frame["jb"][j]))
            target = _order_target(gx[first_i], gx[first_b])   # 0 onset first, 1 divergence first
            if target < 0:
                reason[r] = "neither fitted centre leaves zero"
                continue
            if target == 2 and pre_obs[r]:
                reason[r] = "pre-existing difference: the same sampling interval is not tested"
                continue
            count = count_dir if target < 2 else count_same
            rng = feature_rngs(order["seed"], keys[r:r + 1], tag=1)[0]

            def block(i, rng=rng, j=j, count=count):
                m = min(2000, count - 2000 * i)
                m_int, c = _order_noise(rng, m, frame["fi"][j], frame["fc"][j], frame["sdi"][j], frame["sdc"][j],
                                          None if frame["Lf"] is None else frame["Lf"][j],
                                          None if frame["Dh"] is None else frame["Dh"][j])
                with np.errstate(invalid="ignore", divide="ignore"):
                    return (m_int[:, 1:] - m_int[:, :1]) / frame["seI"][j], ((m_int - c) / frame["seB"][j])[:, 1:]
            draws = _OrderDraws(block, [frame["Zi"][j], frame["Zb"][j]], [n_i, n_b],
                                [(float(np.nan_to_num(frame["zi"][j])), int(frame["jI"][j])),
                                 (float(np.nan_to_num(frame["zb"][j])), int(frame["jb"][j]))],
                                [ORDER_Z, ORDER_Z], gx, count=count)
            first = int(max(start, np.ceil(screens[r])))
            n[r], reason[r], basis[r] = _order_crossing(draws, target, cut_order, cut_same, discoveries, first,
                                              pre[r] if target == 2 else None)
            if np.isfinite(n[r]) and tested[r]:
                normal[r] = _normal_n(order_p[r] if target < 2 else ps[r],
                                      cut_order if target < 2 else cut_same, n_all)
    _columns(out, "onset_divergence_order", *_finish(n, normal, reason, missing))
    out["onset_divergence_order_n_needed_basis"] = np.where(missing & np.isfinite(n), basis, "").astype(object)


def second_counts(meta, group_col, second_col, groups, second_levels, times, subject_col=None):
    """Independent samples of the four cells of each time point of the effect modification test: (level, group) x
    time points in the order (control and intervention at the second control, then control and intervention at the
    second intervention); the subjects of a cell with subject_col."""
    out = []
    for level in second_levels:
        for group in groups:
            row = []
            for t in times:
                cell = (meta["__t"] == t) & (meta[second_col] == level) & (meta[group_col] == group)
                row.append(cell.sum() if subject_col is None else meta.loc[cell, subject_col].nunique())
            out.append(row)
    return np.array(out, float)


def _size_parts(difference, var, cov, cross):
    """The pieces of the size test that are held fixed at every n: the noise-corrected sums n2 (2 x F) and the
    rows where both are positive."""
    with np.errstate(invalid="ignore"):
        ok = np.isfinite(difference).all(axis=(0, 2)) & np.isfinite(var).all(axis=(0, 2))
        n2 = np.nansum(difference ** 2, axis=2) - np.nansum(var, axis=2)
        if cov is not None:
            ok = ok & np.isfinite(cov).all(axis=(0, 2, 3))
            n2 = np.nansum(difference ** 2, axis=2) - np.einsum("gfii->gf", np.where(np.isfinite(cov), cov, 0.))
    return n2, ok & (n2 > 0).all(axis=0), ok


def _size_p(difference, var, n2, scale, df, normal=False, cov=None, cross=None):
    """P of the size test at n for the rows given: the log ratio log(n2_2 / n2_1) of the observed noise-corrected
    sizes held fixed, its delta-method variance with every difference variance multiplied by `scale` (n_obs / n per level and
    time point; 2 x rows x K). Unbiased in the same way as profile.size_test, which it equals at scale 1."""
    with np.errstate(invalid="ignore", divide="ignore"):
        if cov is None:
            vn = var * scale
            v = np.nansum(4.0 * (difference ** 2 - var) * vn + 2.0 * vn ** 2, axis=2)
            v = np.maximum(v, np.nansum(2.0 * vn ** 2, axis=2))
        else:
            A = np.where(np.isfinite(cov), cov, 0.)
            root = np.sqrt(scale)
            An = A * root[..., :, None] * root[..., None, :]
            g0 = np.where(np.isfinite(difference), difference, 0.)
            tr2 = np.einsum("gfij,gfji->gf", An, An)
            v = np.maximum(4.0 * (np.einsum("gfi,gfij,gfj->gf", g0, An, g0) - np.einsum("gfij,gfji->gf", An, A))
                           + 2.0 * tr2, 2.0 * tr2)
        lr = np.log(n2[1]) - np.log(n2[0])
        var_lr = v[1] / n2[1] ** 2 + v[0] / n2[0] ** 2
        if cross is not None and cov is not None:
            S12 = np.asarray(cross, float)
            ok12 = np.isfinite(S12).all(axis=(1, 2))
            S12 = np.where(np.isfinite(S12), S12, 0.)
            Sn = S12 * root[0][:, :, None] * root[1][:, None, :]
            t12 = np.einsum("fij,fij->f", Sn, Sn)
            c12 = 4.0 * (np.einsum("fi,fij,fj->f", g0[0], Sn, g0[1]) - np.einsum("fij,fij->f", Sn, S12)) + 2.0 * t12
            floor = 2.0 * tr2[1] / n2[1] ** 2 + 2.0 * tr2[0] / n2[0] ** 2 - 4.0 * t12 / (n2[1] * n2[0])
            var_lr = np.where(ok12, np.maximum(var_lr - 2.0 * c12 / (n2[1] * n2[0]), np.maximum(floor, 0.)), var_lr)
            var_lr = np.maximum(var_lr, 1e-300)
        stat = np.abs(lr) / np.sqrt(var_lr)
    if normal:
        return 2.0 * stats.norm.sf(stat)
    return 2.0 * stats.t.sf(stat, np.where(np.isfinite(df), df, 1e6))


def add_size(out, sign, difference, difference_seu, s2_post, day_w, df_total, n_obs, fdr, cov=None, cross=None, df_fn=None):
    """Size of the changed difference (`size_changed_n_needed`), rows whose size_changed_call is not significant.

    The statistic of the size test is not a single estimate over its standard error that scales as a whole: it is
    the log ratio of the two noise-corrected sums of squared differences, whose noise correction and delta-method variance both
    depend on the variance of each difference. The rule is applied to its inputs: every difference variance (and
    covariance) is multiplied by n_obs / n (n_obs per level and time point, the harmonic mean of the two groups of that
    level), the observed noise-corrected sizes and with them the log ratio are held fixed (the observed effect), and
    the variance of the log ratio is recomputed at n with the same unbiased estimator as the test (profile.size_test,
    which this equals at n_obs). The cutoff is the largest raw P among the observed size calls (alpha / G with none).
    Not reachable when a level has no positive noise-corrected size (the test returns P = 1 at every n) or when the
    log ratio is zero; `sign` ("up": larger at the second intervention) restricts the direction."""
    difference = np.asarray(difference, float)
    var = np.asarray(difference_seu, float) ** 2 * np.asarray(s2_post, float)[None] / np.asarray(day_w, float)[None, None]
    n2, pos, ok = _size_parts(difference, var, cov, cross)
    df = np.nanmin(np.asarray(df_total, float), axis=1)
    p_obs, q_obs = out["size_changed_p"].to_numpy(float), out["size_changed_q"].to_numpy(float)
    cutoff = _cutoff(p_obs, q_obs, fdr, len(out), strict_first=True)
    missing = ~(out["size_changed_call"] == "size changed").to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        lr = np.log(np.where(pos[None], n2, 1.)[1]) - np.log(np.where(pos[None], n2, 1.)[0])
    target = pos & np.isfinite(lr) & ((lr != 0) if sign == 0 else (sign * lr > 0))
    reason = np.where(~ok, _NO_DATA, np.where(~pos, "no positive noise-corrected size at a level",
                                             np.where(target, "", _NO_EFFECT))).astype(object)
    start = int(np.max(n_obs)) if np.ndim(n_obs) else int(n_obs)

    def passes(ix, n, normal=False):
        scale = np.asarray(n_obs, float)[:, None, :] / np.asarray(n, float)[None, :, None]
        df_n = df[ix] if df_fn is None else np.nanmin(df_fn(ix, np.asarray(n, float)), axis=1)
        p = _size_p(difference[:, ix], var[:, ix], n2[:, ix], scale, df_n, normal,
                    None if cov is None else np.asarray(cov, float)[:, ix],
                    None if cross is None else np.asarray(cross, float)[ix])
        return p <= cutoff

    rows = np.flatnonzero(missing & target)
    n = np.full(len(out), np.nan)
    normal = n.copy()
    n[rows] = _crossing(rows, start, passes)
    upper = _crossing(rows, start, lambda ix, size: passes(ix, size, True))
    fin = np.isfinite(upper)
    normal[rows[fin]] = _normal_crossing(rows[fin], upper[fin], lambda ix, size: passes(ix, size, True))
    _columns(out, "size_changed", *_finish(n, normal, reason, missing))


def add_peak_time(out, sign, difference, difference_seu, s2_post, day_w, df_total, times, n_obs, fdr, seed, ids, start, difference_changed_n,
                  cov=None, cross=None, B_fine=None, condition_alpha=None, df_fn=None):
    """Peak time of the changed difference (`peak_time_n_needed`), rows whose peak_time_call is not significant or not
    tested.

    Target: the direction of the observed shift of the peak D = t*_2 - t*_1 (vertices of the sign-aligned differences, which
    do not depend on n): "peak later" when D lies beyond the margin m, "peak earlier" when it lies below -m. Not
    reachable when D lies within [-m, m] (the bootstrap P of either direction tends to one), when the sampled peak time
    points lie within the margin (the test sets P = 1), or when the target direction stays excluded at an edge. Every
    deciding condition must hold at n: the difference changed call (`difference_changed_n`; the peak-time q is read over
    the features with difference changed), a difference at each level beyond the Bonferroni t value (standardised
    differences grow by sqrt(n / n_obs)), no time point of the opposite sign and the direction allowed in the
    near-maximal sets (their standard errors shrink by sqrt(n_obs / n)), and P = min(1, 2 min(P_later, P_earlier)) below
    fdr max(R, 1) / G (R features with difference changed in the observed result) with the smaller P in the target
    direction. The draws are those of the package's redraws
    (stream tag 1 of the feature, B_fine per batch), as many as the package draws for a screened candidate
    (floor_draws, capped at _MAX_DRAWS), each draw moved to y + sqrt(n_obs / n)(y* - y) per level and time point. The
    sign of each level's profile is held at its observed value. The normal column is the normal-approximation equation
    of the replicates needed (_normal_n) on the observed P."""
    from . import peaktime as pt
    from .core import feature_keys, feature_rngs
    B_fine = pt.B_FINE if B_fine is None else B_fine
    condition_alpha = pt.CONDITION_ALPHA if condition_alpha is None else condition_alpha
    t = np.asarray(times, float)
    difference = np.asarray(difference, float)
    sd = difference_seu * np.sqrt(np.asarray(s2_post, float)[None] / np.asarray(day_w, float)[None, None])
    F, K = difference.shape[1], difference.shape[2]
    df = np.nanmin(np.asarray(df_total, float), axis=1)
    dfc = np.where(np.isfinite(df), df, 1e6)
    with np.errstate(invalid="ignore", divide="ignore"):
        z = difference / sd
    ok = np.isfinite(z).all(axis=(0, 2))
    zz = np.where(np.isfinite(z), z, 0.0)
    jm = np.abs(zz).argmax(axis=2)
    sgn = np.sign(np.take_along_axis(zz, jm[..., None], axis=2)[..., 0])
    sgn = np.where(sgn == 0, 1.0, sgn)
    crit = stats.t.ppf(1 - condition_alpha / (2 * K), dfc)
    y = sgn[..., None] * np.where(np.isfinite(difference), difference, 0.0)
    sdf = np.where(np.isfinite(sd), sd, np.inf)
    v1, k1, _ = pt.vertex(y[0], t)
    v2, k2, _ = pt.vertex(y[1], t)
    D = v2 - v1
    w = np.diff(t)
    kk = np.stack([k1, k2])
    left = np.where(kk > 0, w[np.clip(kk - 1, 0, K - 2)], 0.0)
    right = np.where(kk < K - 1, w[np.clip(kk, 0, K - 2)], 0.0)
    m = np.maximum(left, right).max(axis=0)
    apart = np.abs(t[k2] - t[k1]) > m
    n_obs = np.asarray(n_obs, float)                       # 2 x K

    def eligible(ix, n, direction):
        s = np.sqrt(np.asarray(n, float)[None, :, None] / n_obs[:, None, :])    # 2 x rows x K
        if df_fn is None:
            dfc_n, crit_n = dfc[ix], crit[ix]
        else:                                     # the df of the differences grow with n (prior df fixed)
            d_n = np.nanmin(df_fn(ix, np.asarray(n, float)), axis=1)
            dfc_n = np.where(np.isfinite(d_n), d_n, 1e6)
            crit_n = stats.t.ppf(1 - condition_alpha / (2 * K), dfc_n)
        has_difference = (np.abs(zz[:, ix]) * s).max(axis=2) > crit_n[None]
        sets = np.stack([pt.mcb_set(y[g][ix], sdf[g][ix] / s[g], dfc_n, condition_alpha) for g in (0, 1)])
        opp = (sets & (y[:, ix] < 0)).any(axis=2)
        first, last = sets[..., 0], sets[..., -1]
        allow = ~(last[0] | first[1]) if direction > 0 else ~(first[0] | last[1])
        return has_difference.all(axis=0) & ~opp.any(axis=0) & allow

    screen = (out["difference_changed_call"] == "difference changed").to_numpy()
    R, G = int(screen.sum()), F
    cutoff = fdr * max(R, 1) / G
    count = int(min(_MAX_DRAWS, pt.floor_draws(G, max(R, 1), fdr, B_fine)))
    call = out["peak_time_call"].to_numpy()
    missing = np.isin(call, ["not significant", "not tested"])
    direction = np.where(D > m, 1, np.where(D < -m, -1, 0))
    if sign:
        direction = np.where(direction == sign, direction, 0)
    reason = np.full(F, "", dtype=object)
    reason[direction == 0] = "observed peak shift within the margin or opposite to the requested direction"
    reason[~apart] = "sampled peak time points within the margin"
    reason[~ok] = _NO_DATA
    n = np.full(F, np.nan)
    normal = n.copy()
    keys = feature_keys(range(F) if ids is None else ids)
    chol = joint = None
    if cov is not None:
        from .batch import draw_factor
        chol = np.stack([draw_factor(np.asarray(cov[g], float)) for g in (0, 1)])
        if cross is not None:
            S12 = np.asarray(cross, float)
            Sj = np.block([[np.asarray(cov[0], float), S12 * (sgn[0] * sgn[1])[:, None, None]],
                           [np.transpose(S12, (0, 2, 1)) * (sgn[0] * sgn[1])[:, None, None], np.asarray(cov[1], float)]])
            joint = draw_factor(Sj)
    rows = np.flatnonzero(missing & ok & apart & (direction != 0) & np.isfinite(difference_changed_n))
    p_obs = out["peak_time_p"].to_numpy(float)
    total = count + 1
    for r in rows:
        dr = int(direction[r])
        first_n = _crossing(np.array([r]), int(max(start, difference_changed_n[r])),
                            lambda ix, size: eligible(ix, size, dr))[0]
        if not np.isfinite(first_n):
            reason[r] = "the target direction stays excluded at an edge of the window or by a sign change"
            continue
        gen = feature_rngs(seed, keys[r:r + 1], tag=1)[0]
        batches = []

        def batch(i, gen=gen, r=r):
            """batch i of the redraws (B_fine draws each, in the order of peaktime._draw_counts_batched), on demand"""
            while len(batches) <= i:
                b = min(B_fine, count - B_fine * len(batches))
                V = np.sqrt(gen.chisquare(dfc[r], b) / dfc[r])[:, None]
                if joint is not None:
                    e0, e1 = gen.standard_normal((b, K)), gen.standard_normal((b, K))
                    zj = np.concatenate([e0, e1], axis=1) @ joint[r].T / V
                    batches.append((zj[:, :K], zj[:, K:]))
                else:
                    pair = []
                    for g in (0, 1):
                        eps = gen.standard_normal((b, K))
                        pair.append((eps @ chol[g][r].T if chol is not None else sdf[g][r] * eps) / V)
                    batches.append(tuple(pair))
            return batches[i]

        def passes(ix, size, r=r, dr=dr):
            size = int(size[0])
            if not eligible(np.array([r]), np.array([size]), dr)[0]:
                return np.array([False])
            s = np.sqrt(n_obs / size)
            c = np.zeros(2, np.int64)
            limit = cutoff * total / 2 - 1
            for b0 in range(0, count, 4000):
                nz = batch(b0 // B_fine)
                o = b0 % B_fine
                d_ = (pt.vertex(y[1][r] + s[1] * nz[1][o:o + 4000], t)[0]
                      - pt.vertex(y[0][r] + s[0] * nz[0][o:o + 4000], t)[0])
                c += [(d_ <= m[r]).sum(), (d_ >= -m[r]).sum()]
                if c[0 if dr > 0 else 1] > limit:
                    return np.array([False])
            pl, pe = (1 + c) / total
            p = min(1., 2 * min(pl, pe))
            return np.array([bool(p < cutoff and ((pl <= pe) if dr > 0 else (pe < pl)))])

        if 2 / total >= cutoff:
            reason[r] = _UNRESOLVED
            continue
        n[r] = _crossing(np.array([0]), int(first_n), passes)[0]
        if not np.isfinite(n[r]):
            reason[r] = "the draws keep contradicting the shift at any n"
        elif np.isfinite(p_obs[r]):
            normal[r] = _normal_n(p_obs[r], cutoff, n_obs.size / np.sum(1 / n_obs))
    _columns(out, "peak_time", *_finish(n, normal, reason, missing))


@_joined
def add_second_intervention(out, option, E, P, info, times, counts, fdr, confirm, seed, ids, marginal_from_p=False,
                     profile=True):
    """Replicates needed of the effect modification test (test_second_intervention(n_needed=True)).

    difference changed, its screen and the time points of the changed difference: the changed difference at each time
    point with its moderated standard error and degrees of freedom, the Simes screen with BH over all features and the
    step-down confirmation at the stagewise level, the rule of the divergence test (n_obs of a time point: the harmonic mean of its four
    cells). Size and peak time: add_size and add_peak_time (n_obs of a level and time point: the harmonic mean of
    its two groups)."""
    from .core import _simes, _bh_all
    sign = direction(option)
    screen_p = _simes(P)
    screened = np.asarray(out.attrs["screened"], bool)
    R, G = int(screened.sum()), len(out)
    level = (fdr * R / G if confirm != "full" else fdr) or fdr / G
    # the df grow with n (prior df fixed, residual df of n replicates per cell); with subject_col they stay fixed
    prior = info.get("prior")
    if marginal_from_p or prior is None:
        df_prior, resid_n = None, None
    elif isinstance(prior, list):                     # pool_variance="per_time_point": a prior per time point
        df_prior = np.broadcast_to(np.array([float(p_[1]) for p_ in prior])[None, :], E.shape).copy()
        resid_n = counts.mean(axis=0)
    else:
        df_prior, resid_n = float(prior[1]), float(counts.mean())
    proj = _DifferenceProjection(out, E, info["se"], info["df_total"], P, screen_p, None, None, counts, "simes",
                          marginal_from_p=marginal_from_p, alpha=fdr, screen_q=_bh_all(screen_p), screened=screened,
                          stepdown_level=level, union=False, confirmed=out.attrs["confirmed_time_points"],
                          df_prior=df_prior, resid_n=resid_n)
    df_fn = None if df_prior is None else (lambda ix, n: proj.df_at(ix, n))
    difference_n = proj.add(sign, names=("difference_changed_screen", "changed_difference_time", "difference_changed"))
    changed = (out["difference_changed_call"] == "difference changed").to_numpy()
    changed_n = np.where(changed, proj.start, _minimum(difference_n))
    if not profile:
        return out
    n_level = 2 / (1 / counts[0::2] + 1 / counts[1::2])        # 2 x K: second control, second intervention
    add_size(out, sign, info["difference"], info["difference_seu"], info["s2_post"], info["day_w"], info["df_total"], n_level,
             fdr, info.get("difference_cov"), info.get("difference_cross"), df_fn=df_fn)
    add_peak_time(out, sign, info["difference"], info["difference_seu"], info["s2_post"], info["day_w"], info["df_total"],
                  times, n_level, fdr, seed, ids, proj.start, changed_n, info.get("difference_cov"),
                  info.get("difference_cross"), condition_alpha=fdr, df_fn=df_fn)
    return out


def _harmonic(counts):
    """n_obs of a lag test: the harmonic mean over the group x time point cells. It equals the harmonic mean of the
    two group sizes 2 / (1 / n_1 + 1 / n_2) of the Methods when the size of a group is the harmonic mean of its cells
    over the time points (both are 2K / sum over the cells of 1 / n), and it is the harmonic mean over the time points
    of the per-time-point n_obs of the differences the half-peak times are read from."""
    return counts.size / np.sum(1 / counts)


@_joined
def add_lag_change(out, option, projection, counts, p_rule, alpha, unavailable=None):
    """Lag changed by a second intervention: `lag_changed_n_needed` toward "lag changed" and
    `lag_unchanged_n_needed` toward the exploratory "lag unchanged*", for layers whose lag_changed_call is
    "not significant".

    Each analysis's lag draws D (and its matched-lag draws) are moved about its own estimate L as
    L + sqrt(n_obs / n) (D - L), n_obs the harmonic mean of that analysis's group sizes (_harmonic; the two analyses
    are resampled independently, so each keeps its own n_obs), and the difference is taken draw by draw as the test
    does. Lag changed: the P of _beyond (the rule of the test, with its matched part) at most the largest raw P among
    the observed lag-changed calls (alpha / G with none), in the direction of the observed difference, which every
    part must place beyond the margin (else not reachable); the resolution floor of the draws is checked as for the
    lag. Lag unchanged*: the two one-sided P values of the difference (lag_unchanged_p, from the draws of the Hodges-Lehmann
    lags) below alpha (strict, no adjustment, the rule of the call) with the change test still not significant at that
    n; not reachable when the observed difference lies at or beyond the margin. The normal column is the
    normal-approximation equation of the replicates needed (_normal_n) on the observed P."""
    from .layers import _directional, _beyond
    sign = direction(option)
    n = {key: np.full(len(out), np.nan) for key in ("changed", "unchanged")}
    approx = {key: np.full(len(out), np.nan) for key in n}
    reason = {key: np.full(len(out), "", dtype=object) for key in n}
    missing = (out["lag_changed_call"] == "not significant").to_numpy()
    if unavailable or any(c is None for c in counts):
        for key in n:
            reason[key][missing] = unavailable or "no retained sample data"
        for key, name in (("changed", "lag_changed"), ("unchanged", "lag_unchanged")):
            _columns(out, name, n[key], approx[key], reason[key])
        return out
    n_obs = [_harmonic(c) for c in counts]
    start = ceil(max(c.max() for c in counts))
    cutoff = _cutoff(out["lag_changed_p"], out["lag_changed_q"], alpha, out["lag_changed_p"].count())
    discoveries = (out["lag_changed_q"] < alpha).any()
    n_all = _harmonic(np.concatenate(counts, axis=1))

    def project(raw, size):
        fa, fb = np.sqrt(n_obs[0] / size), np.sqrt(n_obs[1] / size)
        parts = []
        for part in raw:
            da, db, la, lb = part
            d = (lb + fb * (np.asarray(db, float) - lb)) - (la + fa * (np.asarray(da, float) - la))
            parts.append(d[np.isfinite(d)])
        return parts

    for i, row in enumerate(out.itertuples()):
        if not missing[i]:
            continue
        raw, mg = projection.get(i, (None, np.nan))
        if raw is None or any(part is None for part in raw):
            for key in n:
                reason[key][i] = _NO_DATA if raw is None else "matched lag unavailable for an analysis"
            continue
        ests = [part[3] - part[2] for part in raw]
        # lag changed
        requested = sign or int(np.sign(row.lag_difference))
        if not requested or any(requested * est <= mg for est in ests):
            reason["changed"][i] = "zero change, opposite direction, or observed change within the margin"
        else:
            approx["changed"][i] = _normal_n(row.lag_changed_p, cutoff, n_all)
            floor = max((2 if p_rule == "double" else 1) / (1 + len(d)) for d in project(raw, start))
            if floor > cutoff or (floor == cutoff and not discoveries):
                reason["changed"][i] = _UNRESOLVED
            else:
                def passes(_, size, raw=raw, mg=mg, ests=ests, requested=requested):
                    parts = []
                    for d, est in zip(project(raw, int(size[0])), ests):
                        up, dn, _ = _directional(d, mg)
                        parts.append((up, dn, d, est))
                    p, sg = _beyond(parts, mg, p_rule)
                    return np.array([sg == requested and (p <= cutoff if discoveries else p < cutoff)])
                n["changed"][i] = _crossing(np.array([i]), start, passes)[0]
                if not np.isfinite(n["changed"][i]):
                    reason["changed"][i] = _UNRESOLVED
        # lag unchanged*
        if not abs(ests[0]) < mg:
            reason["unchanged"][i] = _OUTSIDE
            continue
        approx["unchanged"][i] = _normal_n(row.lag_unchanged_p, alpha, n_all) if np.isfinite(row.lag_unchanged_p) else np.nan

        def tost_passes(_, size, raw=raw, mg=mg):
            d = project(raw[:1], int(size[0]))[0]
            B = d.size
            p = max((np.sum(d <= -mg) + 1) / (B + 1), (np.sum(d >= mg) + 1) / (B + 1))
            return np.array([p < alpha])
        found = _crossing(np.array([i]), start, tost_passes)[0]
        if not np.isfinite(found):
            reason["unchanged"][i] = _UNRESOLVED
            continue
        parts = []
        for d, est in zip(project(raw, int(found)), ests):
            up, dn, _ = _directional(d, mg)
            parts.append((up, dn, d, est))
        p, _ = _beyond(parts, mg, p_rule)
        if p <= cutoff if discoveries else p < cutoff:
            reason["unchanged"][i] = "the change test passes first"
        else:
            n["unchanged"][i] = found
    for key, name in (("changed", "lag_changed"), ("unchanged", "lag_unchanged")):
        _columns(out, name, *_finish(n[key], approx[key], reason[key], missing))
    return out


def _layer_df(f, ix, n, resid_n, df):
    """df at n of a layer fit's tests: prior df fixed, residual df of n replicates per cell (None: fixed)"""
    if f.get("df_prior") is None or resid_n is None:
        return df
    g = (np.asarray(n, float).reshape(-1, 1) - 1) / max(resid_n - 1, 1e-12)
    return np.where(np.isinf(f["df_prior"]), np.inf, f["df_prior"] + (df - f["df_prior"]) * g)


def _layer_screen_p(f, ix, n, n_obs, resid_n=None):
    """Screen P of the rows ix of one layer fit (layerorder._fit_layer) at n: the series standardised by its fitted
    standard errors grows by sqrt(n / n_obs) per time point; the df grow with n (_layer_df)."""
    s = np.sqrt(np.asarray(n, float)[:, None] / n_obs[None, :])
    Z = f["Z"][ix] * s
    kind = f["screen"]["kind"]
    if kind == "subject":
        from . import subject as _subject
        sf = f["screen"]["fit"]
        sub = _subject.SubjectFit(s2=sf.s2[ix], nu_w=sf.nu_w[ix], nu_b=sf.nu_b[ix])
        c = 1 / s
        cov = c[:, :, None] * c[:, None, :]
        E = f["Z"][ix] * f["se"][ix]
        return sub.screen_p(E, f["screen"]["Vu"][ix] * cov, f["screen"]["Vub"][ix] * cov)[0]
    with np.errstate(invalid="ignore", divide="ignore"):
        if kind == "simes":
            return core._simes(2 * stats.t.sf(np.abs(Z), _layer_df(f, ix, n, resid_n, f["dft"][ix])))
        k = np.maximum(np.isfinite(Z).sum(1), 1)
        F = np.nansum(Z ** 2, axis=1) / k
        dd = _layer_df(f, ix, n, resid_n, f["screen"]["df"][ix][:, None])[:, 0]
        return np.where(np.isfinite(dd), stats.f.sf(F, k, np.where(np.isfinite(dd), dd, 1)), stats.chi2.sf(F * k, k))


@_joined
def add_layer_order(out, option, fits, ia, ib, times, n_obs, cell_counts, fdr, n_boot, seed, keys, draw_rule,
                    change_point_penalty, threshold, refine, left_censored):
    """Order of one feature between layers (`layer_order_n_needed`), for pairs whose layer_order_call is
    "not significant" or "not tested".

    The rule of add_order on the draws of this test (layerorder._order_counts): the fitted centres of both layers'
    series, their fitted standard errors, the between-layer correlation and the draw shapes held fixed; each draw keeps
    its deviation from its centre in standard-error units and the centre grows by sqrt(n / n_obs) per time point
    (n_obs the harmonic mean of the two cells of a difference, or the four of a changed difference); thresholds read at
    n. Target: the order of the fitted change points of the two centres ("B later" when A's is earlier, "B earlier" when B's is,
    "same sampling interval" when equal). Each layer's screen (its BH over the features of the layer, the cutoff the
    largest raw P among its discoveries) and a finite change point at n are required. Same sampling interval is not
    reachable once a layer becomes left-censored (its first-time-point difference passes its BH, or its change point reaches
    t_1) at or before that n. The draws are those of the package's redraws (stream tag 1 of the pair), as many as the
    package draws for a candidate of the observed family (_draw_count). `option` "up" or "down" restricts the series
    to that sign in neither layer (a direction of a difference does not define an order) and is ignored. As for add_order, a cutoff below the resolution of the draws is met with the
    normal approximation of the projected draws (`layer_order_n_needed_basis`)."""
    from .core import _change_point, CHANGE_POINT_PENALTY, feature_rngs, _bh_all
    del option
    call = out["layer_order_call"].to_numpy()
    missing = np.isin(call, ["not significant", "not tested"])
    pl, pe, ps = (out[c].to_numpy(float) for c in ("b_later_p", "b_earlier_p", "same_sampling_interval_p"))
    order_p, order_q, same_sampling_interval_q = (out[c].to_numpy(float) for c in (
        "layer_order_p", "layer_order_q", "same_sampling_interval_q"))
    tested = np.isfinite(order_p)
    ordered = tested & (np.nan_to_num(order_q, nan=1.) < fdr)
    remaining = tested & ~ordered & ~np.asarray(left_censored, bool)
    g_t = int(tested.sum())
    cut_order = _cutoff(order_p[tested], order_q[tested], fdr, g_t, strict_first=True)
    cut_same = _cutoff(ps[remaining], same_sampling_interval_q[remaining], fdr, int(remaining.sum()), strict_first=True)
    discoveries = (bool(ordered.any()), bool((same_sampling_interval_q[remaining] < fdr).any()))
    band = max(.1, 2 * fdr, 2 / (n_boot + 1) + np.finfo(float).eps)
    count_dir = _draw_count(g_t, int((order_p[tested] < band).sum()), fdr, n_boot)
    count_same = _draw_count(g_t, int((ps[tested] < band).sum()), fdr, n_boot)
    if not refine:
        count_dir = count_same = int(n_boot)
    start = int(np.max(cell_counts))
    n_all = cell_counts.size / np.sum(1 / cell_counts)
    resid_n = float(np.mean(cell_counts))
    times = np.asarray(times, float)
    grid = np.r_[times, np.inf]

    def layer_crossings(f, rows):
        """n at which the layer's screen passes with a finite change point, and n at which the layer becomes
        left-censored, for the feature rows `rows` of that layer."""
        p_obs, q_obs = f["p"], f["q"]
        cut = _cutoff(p_obs, q_obs, fdr, len(p_obs), strict_first=True)
        p0 = f["p_cell"][:, 0]
        cut0 = _cutoff(p0, _bh_all(p0), fdr, len(p0), strict_first=True)

        def change_point_at(ix, n):
            s = np.sqrt(np.asarray(n, float)[:, None] / n_obs[None, :])
            return _change_point(f["Z"][ix] * s, times, CHANGE_POINT_PENALTY)

        def enters(ix, n):
            return (_layer_screen_p(f, ix, n, n_obs, resid_n) <= cut) & np.isfinite(change_point_at(ix, n))

        def censored(ix, n):
            t_first = np.sqrt(np.asarray(n, float) / n_obs[0]) * f["Z"][ix, 0]
            with np.errstate(invalid="ignore"):
                p_first = 2 * stats.t.sf(np.abs(t_first), _layer_df(f, ix, n, resid_n, f["dft"][ix, :1])[:, 0])
            return (p_first <= cut0) | (change_point_at(ix, n) <= times[0])

        rows = np.asarray(rows)
        return _crossing(rows, start, enters), _crossing(rows, start, censored)

    rows = np.flatnonzero(missing)
    enter_a, cens_a = layer_crossings(fits[0], np.asarray(ia)[rows])
    enter_b, cens_b = layer_crossings(fits[1], np.asarray(ib)[rows])
    n = np.full(len(out), np.nan)
    normal = n.copy()
    reason = np.full(len(out), "", dtype=object)
    basis = np.full(len(out), "", dtype=object)
    M = fits[0]["M"].shape[1]
    for j, r in enumerate(rows):
        if not (np.isfinite(enter_a[j]) and np.isfinite(enter_b[j])):
            reason[r] = "a layer's screen or change point not reachable"
            continue
        f_a, f_b = fits
        i_a, i_b = ia[r], ib[r]
        steps = [(float(np.nan_to_num(abs(f["centre"][i][f["jf"][i]]))) if f["jf"][i] < len(times) else 0.,
                  int(f["jf"][i])) for f, i in ((f_a, i_a), (f_b, i_b))]
        lim = [_limit_first(f["centre"][i], st, jj) for f, i, (st, jj) in ((f_a, i_a, steps[0]), (f_b, i_b, steps[1]))]
        target = _order_target(grid[lim[0]], grid[lim[1]])   # 0 B later, 1 B earlier
        if target < 0:
            reason[r] = "neither fitted centre leaves zero"
            continue
        count = count_dir if target < 2 else count_same
        corr = float(out["residual_correlation"].iloc[r]) if np.isfinite(out["residual_correlation"].iloc[r]) else 0.
        rng = feature_rngs(seed, keys[r:r + 1], tag=1)[0]

        def block(b, rng=rng, i_a=i_a, i_b=i_b, corr=corr, count=count):
            m = min(2000, count - 2000 * b)
            z = rng.standard_normal((m, M))
            zb = corr * z + np.sqrt(1 - corr ** 2) * rng.standard_normal(z.shape)
            outs = []
            for f, i, noise in ((f_a, i_a, z), (f_b, i_b, zb)):
                with np.errstate(divide="ignore", invalid="ignore"):
                    if f["U"] is None:
                        means = f["fit"][i] + np.sqrt(f["post"][i] / f["N"][i]) * noise
                    else:
                        from . import batch as _batch
                        means = f["fit"][i] + np.sqrt(f["post"][i]) * (noise @ _batch.draw_factor(f["U"][i][None])[0].T)
                    outs.append(np.sum(means[:, f["idx"]] * f["weights"][None, :, None], axis=1) / f["se"][i])
            return tuple(outs)
        draws = _OrderDraws(block, [f_a["centre"][i_a], f_b["centre"][i_b]],
                            [n_obs, n_obs], steps, [threshold, threshold], grid, count=count,
                            penalty=None if draw_rule == "threshold" else (times, change_point_penalty))
        first = int(max(start, enter_a[j], enter_b[j]))
        blocked = np.fmin(cens_a[j], cens_b[j]) if target == 2 else None
        if target == 2 and left_censored[r] and tested[r]:
            blocked = start
        n[r], reason[r], basis[r] = _order_crossing(draws, target, cut_order, cut_same, discoveries, first, blocked)
        if np.isfinite(n[r]) and tested[r]:
            normal[r] = _normal_n(order_p[r] if target < 2 else ps[r], cut_order if target < 2 else cut_same, n_all)
    _columns(out, "layer_order", *_finish(n, normal, reason, missing))
    out["layer_order_n_needed_basis"] = np.where(missing & np.isfinite(n), basis, "").astype(object)
    return out


@_joined
def add_lag(out, option, draws, counts, p_rule, alpha, unavailable=None):
    """Scale lag draws about their fitted shifts and reuse the package's directional test. n_obs: _harmonic (the
    harmonic mean of the two group sizes). Rows whose call is "not tested" get NaN with the reason of the call (the
    feature screen and the feature counts are held fixed); with `unavailable` every unresolved row gets that reason."""
    from .layers import _beyond, _directional

    sign = direction(option)
    if unavailable is not None:
        miss = out["lag_call"].isin(["not significant", "not tested"]).to_numpy()
        n = np.full(len(out), np.nan)
        _columns(out, "lag", n, n.copy(), np.where(miss, unavailable, "").astype(object))
        return out
    n_obs = _harmonic(counts)
    start = ceil(counts.max())
    cutoff = _cutoff(out["lag_p"], out["lag_q"], alpha, out["lag_p"].count())
    discoveries = (out["lag_q"] < alpha).any()
    n = np.full(len(out), np.nan)
    approx = n.copy()
    reason = np.full(len(out), "", dtype=object)
    for i, row in enumerate(out.itertuples()):
        if row.lag_call == "not tested":
            reason[i] = "not tested: " + (out["lag_reason"].iloc[i] if "lag_reason" in out else "") +                 " (the feature screen is held fixed)"
            continue
        if row.lag_call != "not significant":
            continue
        parts = draws[i]
        requested = sign or int(np.sign(row.lag))
        if any(draw is None or not np.isfinite(draw).any() or not np.isfinite(est) for draw, est in parts):
            reason[i] = _NO_DATA
            continue
        if not requested or any(requested * est <= row.lag_margin for _, est in parts):
            reason[i] = "zero lag, opposite direction, or observed lag within the margin"
            continue
        floor = max((2 if p_rule == "double" else 1) / (1 + np.isfinite(draw).sum()) for draw, _ in parts)
        approx[i] = _normal_n(row.lag_p, cutoff, n_obs)
        if floor > cutoff or (floor == cutoff and not discoveries):
            reason[i] = "resampling resolution cannot reach the cutoff"
            continue

        def passes(_, samples):
            projected = []
            for draw, est in parts:
                shrunk = est + np.sqrt(n_obs / int(samples[0])) * (draw - est)
                up, down, _ = _directional(shrunk, row.lag_margin)
                projected.append((up, down, shrunk, est))
            p, sg = _beyond(projected, row.lag_margin, p_rule)
            return np.array([sg == requested and (p <= cutoff if discoveries else p < cutoff)])

        n[i] = _crossing(np.array([i]), start, passes)[0]
        if not np.isfinite(n[i]):
            reason[i] = "resampling resolution cannot reach the cutoff"
    _columns(out, "lag", n, approx, reason)
    return out
