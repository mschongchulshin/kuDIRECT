"""Bootstrap intervals of the scores, the method of the Order of one feature between layers intervals (layer_order_score.py,
summarize): whole data sets (or, for the lag rows, whole repetitions) are resampled with replacement, 2,000 draws from
numpy default_rng(1), the counts are pooled inside each draw, and the 2.5th and 97.5th percentiles of the finite pooled
ratios are taken.
precision = correct / made, calls_made = correct / targets (both in %)."""
import re

import numpy as np

DRAWS, SEED = 2000, 1


def _key(uid):
    m = re.search(r"(\d+)$", str(uid))
    return (int(m.group(1)) if m else 0, str(uid))


def unit_matrix(units):
    """units: {unit id: [made, right, targets]} -> (ids, array of shape (k, 3)) in natural id order"""
    ids = sorted(units, key=_key)
    return ids, np.array([units[i] for i in ids], dtype=float)


def pooled_ci(counts):
    """counts: (k, 3) array of made, right, targets per data set; returns the pooled totals and the four limits in %"""
    counts = np.asarray(counts, float)
    draws = np.random.default_rng(SEED).integers(0, len(counts), (DRAWS, len(counts)))
    boot = counts[draws].sum(axis=1)

    def lim(num, den):
        with np.errstate(divide="ignore", invalid="ignore"):
            v = np.where(den != 0, num / np.where(den != 0, den, 1), np.nan)
        v = v[np.isfinite(v)]
        return tuple(100 * x for x in np.percentile(v, [2.5, 97.5])) if len(v) else (np.nan, np.nan)
    return (*lim(boot[:, 1], boot[:, 0]), *lim(boot[:, 1], boot[:, 2]))
