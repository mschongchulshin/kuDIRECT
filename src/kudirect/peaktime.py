"""Peak-time test of the effect modification test: did the second intervention move the time at
which the difference between the two groups peaks?

Per level g of the second intervention the sign-aligned difference y_g(t) = s_g * difference_g(t), s_g the sign of
the difference at its largest |z|. The peak time t*_g is the vertex of the parabola through the sampled maximum of
y_g and its two neighbours, kept within half a sampling interval of the sampled maximum (invariant to a change of
scale, equivariant to a shift of the whole curve by whole intervals). D = t*_2 - t*_1.

A feature is tested only when
  each level has a difference: max_t |z_g(t)| beyond the Bonferroni t value over the K time points at 0.05;
  each level has a single-signed peak: the near-maximal set of Hsu's multiple comparisons with the best (Bonferroni
  over K - 1 comparisons, 0.05) holds no time point of the opposite sign;
  the near-maximal sets leave a direction to test: a set that reaches the first or last sampled time point may hide
  a peak outside the window, so only the direction in which that is conservative is tested (the second intervention
  at the end or the second control at the start: "later" only; the mirror cases: "earlier" only), and a feature with
  neither direction left is not tested.
Otherwise the value is "not tested" (also for a feature that does not pass the interaction screen, the screen of the
changed difference), with the reason in `peak_time_reason`, which also names the single direction tested at an edge
and is empty when both directions were tested.

The margin m is one sampling interval, the wider interval next to either sampled peak time point. The two levels are
drawn independently B = 2,000 times by a parametric bootstrap of the differences, y*_g = y_g + sd_g * eps /
sqrt(chi2_d / d) (the t-type posterior of the standard deviation), and P_later = (1 + #{D* <= m}) / (B + 1),
P_earlier = (1 + #{D* >= -m}) / (B + 1), a draw on the margin counting for the null, and P = min(1, 2 min(P_later,
P_earlier)), the direction not tested at an edge counting as 1. At the boundary only one tail can reject, so the
factor 2 is not a correction for two directions; it is a conservative correction for the bootstrap's own
miscalibration (without it the rejection rate at the boundary exceeds the level under noise shared across features,
and when one level peaks within half an interval of an edge, where the vertex falls on the sampled edge). Both levels
share one estimate of the residual variance, so each draw scales the noise of both levels by one chi-square draw.
Features whose P lies below max(0.02, 2 fdr R / G) are redrawn at least 40,000 times (`B_FINE`, a minimum, not a
maximum); a screened one is redrawn B_s = max(40,000, ceil(20 G / (R fdr))) times (`floor_draws`, more than 40,000
when many features are tested), so that the smallest q a redraw can give, 2 / (B_s + 1) * G / R, lies below fdr / 10
(`FLOOR_DIV`). The two sampled peak time points must also lie more than m apart, otherwise P = 1. The decision is
stagewise over the features with the call difference changed: q = min(1, P G / R), R screened of G features, where R
counts the features with the call difference changed, that is the features whose screen q lies below fdr AND that
have at least one time point confirmed by the step-down rule at the stagewise level. R is at most the number that
pass the screen alone, so q is at least the q over the screen alone (conservative). The value is "earlier" or "later"
(the second intervention against the second control) when q < fdr and "not significant" otherwise. Each feature draws
from its own stream, seeded by `seed` and a stable hash of its id (`kudirect.core.feature_rngs`), the redraws (at
least 40,000) from a second stream of its own.

Size of a feature whose peak moved (aligned size test): the size test of `kudirect.profile.size_test` on the time
points that overlap after the second intervention is moved back by the distance between the two sampled peak time
points in sampling steps (each level with the variance and weight of its own time points), read at the stagewise
level of the peak-time call: q = min(1, P G / R) over the features whose peak moved (`aligned_size_q`)."""
import numpy as np
from scipy import stats

from .core import feature_keys, feature_rngs

B_DRAWS = 2000
B_FINE = 40000
REFINE_BELOW = 0.02
FLOOR_DIV = 10             # the smallest q of a screened feature's redraws lies below fdr / FLOOR_DIV
CONDITION_ALPHA = 0.05
_LEVELS = ("second control", "second intervention")    # the two levels in the reason strings


def vertex(y, t):
    """Vertex of the parabola through the sampled maximum and its neighbours (clipped to half an interval either side);
    returns (peak time, index of the sampled maximum, height)."""
    K = y.shape[-1]
    yy = np.where(np.isfinite(y), y, -np.inf)
    k = yy.argmax(-1)
    kc = np.clip(k, 1, K - 2)

    def g(j):
        return np.take_along_axis(y, j[..., None], -1)[..., 0]
    y0, y1, y2 = g(kc - 1), g(kc), g(kc + 1)
    t0, t1, t2 = t[kc - 1], t[kc], t[kc + 1]
    num = (t1 - t0) ** 2 * (y1 - y2) - (t1 - t2) ** 2 * (y1 - y0)
    den = (t1 - t0) * (y1 - y2) - (t1 - t2) * (y1 - y0)
    with np.errstate(invalid="ignore", divide="ignore"):
        v = t1 - 0.5 * num / den
    v = np.where(np.isfinite(v), v, t1)
    v = np.clip(v, 0.5 * (t0 + t1), 0.5 * (t1 + t2))
    edge = (k == 0) | (k == K - 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        hv = (y0 * (v - t1) * (v - t2) / ((t0 - t1) * (t0 - t2)) + y1 * (v - t0) * (v - t2) / ((t1 - t0) * (t1 - t2))
              + y2 * (v - t0) * (v - t1) / ((t2 - t0) * (t2 - t1)))
    h = np.where(edge, g(k), np.maximum(np.where(np.isfinite(hv), hv, y1), y1))
    return np.where(edge, t[k], v), k, h


def mcb_set(y, se, df, alpha=CONDITION_ALPHA):
    """Near-maximal time points (F x K bool): time point j stays unless some time point is higher by more than
    c * se_ij, c the one-sided t value at alpha / (K - 1) (Bonferroni form of Hsu's multiple comparisons with the
    best)."""
    F, K = y.shape
    dif = y[:, :, None] - y[:, None, :]
    s = np.sqrt(se[:, :, None] ** 2 + se[:, None, :] ** 2)
    c = stats.t.ppf(1 - alpha / (K - 1), np.where(np.isfinite(df), df, 1e6))
    with np.errstate(invalid="ignore"):
        beat = (dif > c[:, None, None] * s) & ~np.eye(K, dtype=bool)[None]
    return ~beat.any(axis=1)


def _draw_counts(y, sd, df, t, B, gens, margin, chol=None, joint=None, quantiles=None):
    """#{D* <= m} and #{D* >= -m} over B draws of the two levels (t-type posterior of the SD); `gens` holds one
    generator per feature. chol (subject_col): 2 x F x K x K factors L of the covariance of the differences of
    each level over the time points (L L' = Sigma); the draws are then L eps instead of sd * eps. joint: F x 2K x 2K
    lower factors of the covariance of the differences of both levels (subjects sampled at both levels of the second
    intervention); the two levels are then drawn together. With no covariance between the levels the draws are those
    of `chol`."""
    K = len(t)
    V = np.sqrt(np.stack([g.chisquare(d, B) for g, d in zip(gens, df)]) / df[:, None])[..., None]  # both levels
    out = []
    if joint is not None:
        e0 = np.stack([r.standard_normal((B, K)) for r in gens])
        e1 = np.stack([r.standard_normal((B, K)) for r in gens])
        z = np.einsum("fij,fbj->fbi", joint, np.concatenate([e0, e1], axis=2)) / V
        Ds = vertex(y[1][:, None, :] + z[..., K:], t)[0] - vertex(y[0][:, None, :] + z[..., :K], t)[0]
        m = margin[:, None]
        if quantiles is not None:
            return (Ds <= m).sum(1), (Ds >= -m).sum(1), np.quantile(Ds, quantiles, axis=1)
        return (Ds <= m).sum(1), (Ds >= -m).sum(1)
    for g in (0, 1):
        eps = np.stack([r.standard_normal((B, K)) for r in gens])
        if chol is not None:
            out.append(vertex(y[g][:, None, :] + np.einsum("fij,fbj->fbi", chol[g], eps) / V, t)[0])
            continue
        out.append(vertex(y[g][:, None, :] + sd[g][:, None, :] / V * eps, t)[0])
    Ds = out[1] - out[0]
    m = margin[:, None]
    if quantiles is not None:
        return (Ds <= m).sum(1), (Ds >= -m).sum(1), np.quantile(Ds, quantiles, axis=1)
    return (Ds <= m).sum(1), (Ds >= -m).sum(1)


def _draw_counts_batched(y, sd, df, t, B, gens, margin, step=B_FINE, chol=None, joint=None):
    """_draw_counts over B draws in batches of at most `step` (memory); each generator goes on from where the last
    batch stopped, so B <= step gives the draws of one run of _draw_counts."""
    a = np.zeros(len(gens), int); b = np.zeros(len(gens), int)
    done = 0
    while done < B:
        n = min(step, B - done)
        da, db = _draw_counts(y, sd, df, t, n, gens, margin, chol, joint)
        a += da; b += db; done += n
    return a, b


def floor_draws(G, R, fdr, B_fine=B_FINE, div=FLOOR_DIV):
    """Redraws of a screened feature: the least B >= B_fine with 2 / (B + 1) * G / R < fdr / div (B_fine when no
    feature is screened)."""
    if R <= 0:
        return int(B_fine)
    B = max(int(np.floor(2.0 * G * div / (R * fdr))) - 1, 1)        # B + 1 > 2 G div / (R fdr), less rounding
    while 2.0 / (B + 1) * G / R >= fdr / div:
        B += 1
    return int(max(B_fine, B))


def peak_time_test(difference, difference_seu, s2_post, day_w, df_total, days, screen, fdr=0.05, seed=0, B=B_DRAWS,
                   B_fine=B_FINE, refine=REFINE_BELOW, condition_alpha=CONDITION_ALPHA, ids=None, cov=None, cross=None):
    """difference, difference_seu: 2 x F x K (the second control and the second intervention); s2_post: F x K
    posterior variance; day_w: K weights of the time points; df_total: F x K; days: the K time points; screen: F bool
    (the call difference changed); ids: F feature ids that seed each feature's stream (None takes the row positions,
    which keeps a feature's draws free of the other rows but not of its row).
    Returns a dict of F-vectors (`draws`: the draws behind each P, 0 when not tested) and the draw counts B, B_fine and
    B_screened (`floor_draws`)."""
    t = np.asarray(days, float)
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
    has_difference = ok[None] & (np.abs(zz).max(axis=2) > crit[None])
    y = sgn[..., None] * np.where(np.isfinite(difference), difference, 0.0)
    sdf = np.where(np.isfinite(sd), sd, np.inf)
    sets = np.stack([mcb_set(y[g], sdf[g], dfc, condition_alpha) for g in (0, 1)])
    opp = (sets & (y < 0)).any(axis=2)
    first, last = sets[..., 0], sets[..., -1]
    # later needs the second control not at the end and the second intervention not at the start
    allow_l = ~(last[0] | first[1])
    allow_e = ~(first[0] | last[1])
    reason = np.full(F, "", dtype=object)                 # empty: tested in both directions
    reason[allow_l & ~allow_e] = "only later tested, peak at or near the first or last sampled time"
    reason[allow_e & ~allow_l] = "only earlier tested, peak at or near the first or last sampled time"
    reason[~allow_l & ~allow_e] = "peak at or near the first or last sampled time"
    for g in (1, 0):
        reason[opp[g]] = f"difference at {_LEVELS[g]} changes sign near its peak"
        reason[~has_difference[g]] = f"no significant difference at {_LEVELS[g]}"
    reason[~ok] = "missing values at a sampled time"
    tested = np.array([(x == "") or str(x).startswith("only ") for x in reason])
    v1, k1, _ = vertex(y[0], t)
    v2, k2, _ = vertex(y[1], t)
    D = v2 - v1
    w = np.diff(t)
    kk = np.stack([k1, k2])
    left = np.where(kk > 0, w[np.clip(kk - 1, 0, K - 2)], 0.0)
    right = np.where(kk < K - 1, w[np.clip(kk, 0, K - 2)], 0.0)
    m = np.maximum(left, right).max(axis=0)
    keys = feature_keys(range(F) if ids is None else ids)
    chol = None
    if cov is not None:           # the differences of a level share the subjects over the time points
        from .batch import draw_factor
        chol = np.stack([draw_factor(np.asarray(cov[g], float)) for g in (0, 1)])
    joint = None
    if cov is not None and cross is not None:   # subjects sampled at both levels: the two levels are drawn together
        from .batch import draw_factor
        S12 = np.asarray(cross, float)
        # the sign of each level's profile (sgn) is applied to y, so the covariance between the levels carries both
        Sj = np.block([[np.asarray(cov[0], float), S12 * (sgn[0] * sgn[1])[:, None, None]],
                       [np.transpose(S12, (0, 2, 1)) * (sgn[0] * sgn[1])[:, None, None], np.asarray(cov[1], float)]])
        joint = draw_factor(Sj)
    pl = np.full(F, np.nan); pe = np.full(F, np.nan)
    shift_lo = np.full(F, np.nan); shift_hi = np.full(F, np.nan)
    idx = np.where(tested)[0]
    for c0 in range(0, idx.size, 400):
        ix = idx[c0:c0 + 400]
        a, b, qs = _draw_counts(y[:, ix], sdf[:, ix], dfc[ix], t, B, feature_rngs(seed, keys[ix]), m[ix],
                                None if chol is None else chol[:, ix], None if joint is None else joint[ix],
                                quantiles=[fdr / 2, 1 - fdr / 2])
        pl[ix] = (1 + a) / (B + 1); pe[ix] = (1 + b) / (B + 1)
        shift_lo[ix], shift_hi[ix] = qs
    pl = np.where(allow_l, pl, 1.0); pe = np.where(allow_e, pe, 1.0)
    screen = np.asarray(screen, bool)
    R, G = int(screen.sum()), F
    draws = np.where(tested, B, 0)

    def combine(pl_, pe_):
        return np.minimum(1.0, 2.0 * np.minimum(pl_, pe_))
    band = max(refine, 2.0 * fdr * R / max(G, 1))            # redraw every P near the stagewise threshold
    fine = idx[combine(pl[idx], pe[idx]) < band]
    B_s = floor_draws(G, R, fdr, B_fine)                     # screened: q can fall below fdr / 10
    nB = np.where(screen[fine], B_s, B_fine)
    for Bn in np.unique(nB):
        fb = fine[nB == Bn]
        for c0 in range(0, fb.size, 20):
            ix = fb[c0:c0 + 20]
            a, b = _draw_counts_batched(y[:, ix], sdf[:, ix], dfc[ix], t, int(Bn),
                                        feature_rngs(seed, keys[ix], tag=1), m[ix], step=max(B_fine, 1),
                                        chol=None if chol is None else chol[:, ix],
                                        joint=None if joint is None else joint[ix])
            pl[ix] = np.where(allow_l[ix], (1 + a) / (Bn + 1), 1.0)
            pe[ix] = np.where(allow_e[ix], (1 + b) / (Bn + 1), 1.0)
        draws[fb] = Bn
    apart = np.abs(t[k2] - t[k1]) > m          # the sampled peak time points lie more than the margin apart
    pl = np.where(apart, pl, 1.0); pe = np.where(apart, pe, 1.0)
    pl = np.where(tested, pl, np.nan); pe = np.where(tested, pe, np.nan)
    p = np.where(tested, combine(pl, pe), np.nan)
    q = np.where(screen & tested, np.minimum(1.0, p * G / max(R, 1)), np.nan)
    changed = np.nan_to_num(q, nan=1.0) < fdr
    later = pl <= pe
    value = np.where(~tested | ~screen, "not tested",
                     np.where(changed, np.where(later, "later", "earlier"), "not significant")).astype(object)
    rs = reason.astype(str)
    reason = np.where(~screen, np.where(rs == "", "interaction screen not passed",
                                        np.char.add(rs, "; interaction screen not passed")), rs).astype(object)
    return dict(k_1=k1, k_2=k2, peak_1=np.where(tested, v1, np.nan), peak_2=np.where(tested, v2, np.nan),
                peak_shift=np.where(tested, D, np.nan), margin=np.where(tested, m, np.nan), p=p, p_later=pl,
                p_earlier=pe, q=q, changed=changed, value=value, reason=reason, draws=draws,
                shift_lo=shift_lo, shift_hi=shift_hi,
                B=int(B), B_fine=int(B_fine), B_screened=int(B_s))


def aligned_size_q(p, rows, G, R):
    """q of the aligned size test at the stagewise level of the peak-time call: min(1, P G / R) for the
    features in `rows` (R screened of G features, as the peak-time q; no P counts as P = 1), NaN elsewhere. A feature
    whose peak moved is a screened feature confirmed at alpha_II = fdr R / G, and its size is then tested at the same
    level, as the other calls of a screened feature are."""
    rows = np.asarray(rows, bool)
    q = np.full(len(p), np.nan)
    if rows.any() and R > 0:
        pp = np.where(np.isfinite(p[rows]), p[rows], 1.0)
        q[rows] = np.minimum(1.0, pp * G / R)
    return q


def aligned_size_p(difference, difference_seu, s2_post, day_w, df_total, days, k_1, k_2, rows, cov=None, cross=None):
    """P of the size test on the time points that overlap after the second intervention is moved back by
    kk = k_2 - k_1 sampling steps (the distance between the two sampled peak time points), for the features in `rows`;
    NaN elsewhere or when fewer than three time points overlap. Each level keeps the variance and weight of its own
    time points: the standard-error units of the second intervention are rescaled so that the variance and weight of
    the time points of the second control passed to size_test give the second intervention its own SD."""
    from .profile import size_test
    K = len(np.asarray(days))
    s2 = np.asarray(s2_post, float)
    w_all = np.asarray(day_w, float)
    dft = np.asarray(df_total, float)
    p = np.full(difference.shape[1], np.nan)
    k = (np.asarray(k_2) - np.asarray(k_1)).astype(int)
    for kk in np.unique(k[rows]):
        r = rows & (k == kk)
        if abs(kk) > K - 3:
            continue
        a = np.arange(0, K - kk) if kk >= 0 else np.arange(-kk, K)          # time points of the second control
        b = a + kk                                                            # those of the second intervention
        ratio = np.sqrt((s2[r][:, b] / w_all[b][None, :]) / (s2[r][:, a] / w_all[a][None, :]))
        g = np.stack([difference[0][r][:, a], difference[1][r][:, b]])
        se = np.stack([difference_seu[0][r][:, a], difference_seu[1][r][:, b] * ratio])
        cv = None
        if cov is not None:       # each level keeps the covariance of its own overlapping time points
            cv = np.stack([np.asarray(cov[0])[r][:, a][:, :, a], np.asarray(cov[1])[r][:, b][:, :, b]])
        cx = None
        if cross is not None and cov is not None:    # time points a of the second control against b of the other
            cx = np.asarray(cross)[r][:, a][:, :, b]
        st = size_test(g, se, s2[r][:, a], w_all[a], np.minimum(dft[r][:, a], dft[r][:, b]), cov=cv, cross=cx)
        p[r] = st["p"]
    return p
