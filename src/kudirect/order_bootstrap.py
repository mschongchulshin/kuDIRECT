"""Independent refinement of Monte Carlo order probabilities."""
import numpy as np


def core_counts(model, rng, count):
    """Contradictions from paired draws on the common onset/divergence grid: the intervention group (i) and the
    control group (c) are drawn, the divergence is read from their difference (b) and the onset from the intervention
    group against its first time point."""
    fi, fc, sdi, sdc, factor, scale, se_b, se_i, cb, ci, grid = model
    zi = rng.standard_normal((count, len(fi)))
    zc = rng.standard_normal(zi.shape)
    if factor is None:
        yi, yc = fi + sdi * zi, fc + sdc * zc
    else:
        w = scale * (np.concatenate([zi, zc], axis=1) @ factor.T)
        yi, yc = fi + w[:, :len(fi)], fc + w[:, len(fi):]

    def crossing(z, threshold):
        finite = np.isfinite(z)
        hit = finite & (np.abs(np.where(finite, z, 0.)) > threshold)
        k = z.shape[-1]
        high = np.where(hit.any(-1), hit.argmax(-1), k)
        within = finite & ~hit & (np.arange(k) < high[:, None])
        low = np.where(within.any(-1), k - within[:, ::-1].argmax(-1), 0)
        return grid[low], grid[high]

    with np.errstate(invalid="ignore", divide="ignore"):
        bl, bh = crossing(((yi - yc) / se_b)[:, 1:], cb)
        il, ih = crossing((yi[:, 1:] - yi[:, :1]) / se_i, ci)
    return contradictions(il, ih, bl, bh)


def contradictions(al, ah, bl, bh):
    same = (ah == bh) & np.isfinite(ah) & (al == ah) & (bl == bh)
    return np.array([(ah >= bl).sum(), (bh >= al).sum(), (~same).sum()])


def refine_order(p, draw, keys, seed, fdr, n_boot):
    """Replace candidate probabilities using independent, memory-bounded draws.

    p has one row per tested feature and columns for the two directions and
    different intervals. draw(row, generator, count) returns contradiction
    counts for those columns. The family is fixed before drawing; processing
    rows separately or in batches does not change their random streams.
    Directional and same-interval candidates have separate floor_draws(G, R,
    fdr) budgets, with G tested rows and R candidates of that kind. A row that
    qualifies for both uses the larger budget. Each redraw uses tag=1 of its
    feature stream and replaces the first-pass probabilities without pooling.
    """
    from .core import feature_rngs
    from .peaktime import floor_draws

    if not len(p):
        return p
    direction = np.minimum(1., 2 * np.min(p[:, :2], axis=1))
    band = max(.1, 2 * fdr, 2 / (n_boot + 1) + np.finfo(float).eps)
    directional = direction < band
    simultaneous = p[:, 2] < band
    candidates = directional | simultaneous
    direction_count = max(n_boot, floor_draws(len(p), int(directional.sum()), fdr))
    same_count = max(n_boot, floor_draws(len(p), int(simultaneous.sum()), fdr))
    result = p.copy()
    for row in np.flatnonzero(candidates):
        count = max(direction_count if directional[row] else 0,
                    same_count if simultaneous[row] else 0)
        rng = feature_rngs(seed, keys[row:row + 1], tag=1)[0]
        totals = np.zeros(3, dtype=np.int64)
        for start in range(0, count, 2000):
            totals += draw(row, rng, min(2000, count - start))
        result[row] = (1 + totals) / (count + 1)
    return result
