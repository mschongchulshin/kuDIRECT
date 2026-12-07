"""fit_prior leaves out zero and numerically zero residual variances."""
import numpy as np
from kudirect.ebayes import fit_prior


def test_numerically_zero_variances_do_not_move_the_prior():
    rng = np.random.default_rng(0)
    df = 6.0
    s2 = 0.3 * rng.chisquare(df, size=5000) / df
    base = fit_prior(s2, df)
    tiny = np.concatenate([s2, np.full(800, 1e-30), np.zeros(300)])
    got = fit_prior(tiny, df)
    assert np.allclose(base, got)


def test_small_but_real_variances_stay_in_the_fit():
    rng = np.random.default_rng(1)
    df = 6.0
    s2 = 0.3 * rng.chisquare(df, size=5000) / df
    small = np.concatenate([s2, np.full(50, 1e-6)])
    assert not np.allclose(fit_prior(s2, df), fit_prior(small, df))
