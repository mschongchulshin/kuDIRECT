"""Simulation of timing calls and first-significance dating (public API only).

Usage: python run_first_significance.py [--out DIR] [--repeats 5] [--expect-version X]
"""
import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import kudirect
from kudirect.extra import bh, moderated_t

NS = list(range(2, 13)) + [15, 20, 30]      # replicates per group and day
FEATURES = (100, 500)
EFFECTS = (1., 2., 4.)                       # step size in units of each feature's true SD
DAYS = 7
CHANGE_DAY = 4


def fit_p(X, n):
    """Moderated-t P values per day on the pooled cell model (features x groups x days x replicates)."""
    means = X.mean(-1)
    s2 = ((X - means[..., None]) ** 2).sum((1, 2, 3)) / (14 * (n - 1))
    effects = means[:, 1] - means[:, 0]
    _, _, df, post, _ = moderated_t(effects[:, 0], np.full(len(X), np.sqrt(2 / n)), s2, np.full(len(X), 14 * (n - 1)))
    se = np.sqrt(post * 2 / n)
    p = 2 * stats.t.sf(np.abs(effects / se[:, None]), df[:, None])
    Q = np.column_stack([bh(p[:, j]) for j in range(DAYS)])
    return p, Q, df, post, se


def one_run(G, effect, rep, n):
    seed = 20261116 + G * 10000 + int(effect) * 1000 + rep * 100 + n
    rng = np.random.default_rng(seed)
    R = G // 2                                   # responding features; the first half of them return to baseline
    transient = np.arange(R // 2)
    sigma = np.sqrt(8 / rng.chisquare(10, G))    # true SD, 8 / chi-square(10) variance
    mu = np.zeros((G, 2, DAYS))
    mu[:R, 1, 3:] = effect * sigma[:R, None]
    mu[transient, 1, 5:] = 0
    X = mu[..., None] + sigma[:, None, None, None] * rng.normal(size=(G, 2, DAYS, n))
    meta = pd.DataFrame([(f'{a}_{t}_{r}', a, t + 1) for a in range(2) for t in range(DAYS) for r in range(n)],
                        columns=['sample', 'group', 'day']).set_index('sample')
    matrix = pd.DataFrame(X.reshape(G, -1), index=[f'g{i}' for i in range(G)], columns=meta.index)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        res = kudirect.test_intervention(matrix, meta, 'group', control=0, intervention=1, seed=seed, order_refine=False)
    dat = res.iloc[:R]
    call = dict(G=G, effect=effect, repeat=rep, n=n, seed=seed, changes=R, transients=R // 2)
    for prefix, col, hi in [('div', 'divergence_time_call', 'divergence_time_hi'), ('on', 'onset_time_call', 'onset_time_hi')]:
        began = dat[col].str.startswith('began in')
        call[prefix + '_dated'] = int(began.sum())
        call[prefix + '_exact'] = int((began & (dat[hi] == CHANGE_DAY)).sum())
        call[prefix + '_late'] = int((began & (dat[hi] > CHANGE_DAY)).sum())
    call['difference_transient'] = int((res.iloc[transient].difference_persistence_call == 'difference transient').sum())
    call['response_transient'] = int((res.iloc[transient].response_persistence_call == 'response back to baseline').sum())
    call['screen_difference'] = int(np.asarray(res.attrs['screened']).sum())
    call['level_difference'] = res.attrs['confirm_level']['difference']
    call['level_response'] = res.attrs['confirm_level']['response']

    # first-significance comparator: BH over all features at each day, date = first day with q < 0.05
    p, Q, df, post, se = fit_p(X, n)
    assert np.allclose(p, res.attrs['difference_stats']['p'], rtol=1e-10, atol=1e-14)   # same model as the package
    hit = Q[:R] < .05
    first = np.where(hit.any(1), hit.argmax(1) + 1, 0)
    # expected counts: fixed per-day cutoff equal to the realised BH cutoff of that day
    cut = [.05 * int((Q[:, j] < .05).sum()) / G for j in range(DAYS)]

    def power(alpha):
        if alpha == 0:
            return np.zeros(R)
        c = stats.t.isf(alpha / 2, df[:R])
        nc = effect * sigma[:R] / se[:R]
        return stats.nct.sf(c, df[:R], nc) + stats.nct.cdf(-c, df[:R], nc)

    pw = power(cut[CHANGE_DAY - 1])
    later = [power(cut[j]) for j in (4, 5, 6)]
    later[1][:R // 2] = cut[5]                   # returned features: later days are null
    later[2][:R // 2] = cut[6]
    future = 1 - np.prod(1 - np.array(later), axis=0)
    pre_survive = np.prod([1 - a for a in cut[:CHANGE_DAY - 1]])
    fs = dict(G=G, effect=effect, repeat=rep, n=n, changes=R,
              dated=int((first > 0).sum()), exact=int((first == CHANGE_DAY).sum()),
              late=int((first > CHANGE_DAY).sum()), early=int(((first > 0) & (first < CHANGE_DAY)).sum()),
              undated=int((first == 0).sum()), miss_true=int((~hit[:, CHANGE_DAY - 1]).sum()),
              pred_miss=float((1 - pw).sum()), pred_late=float((pre_survive * (1 - pw) * future).sum()),
              alpha4=cut[CHANGE_DAY - 1], median_df=float(np.median(df)))
    return call, fs


def summarise(calls, firsts, out):
    keys = ['G', 'effect', 'n']
    A = calls.groupby(keys, as_index=False).sum(numeric_only=True).drop(columns=['repeat', 'seed'])
    B = firsts.groupby(keys, as_index=False).sum(numeric_only=True).drop(columns=['repeat', 'median_df', 'alpha4'])
    A.to_csv(out / 'simulation_summary.csv', index=False)
    B.to_csv(out / 'first_significance_summary.csv', index=False)
    z = B[B.G == 500]
    supp = pd.DataFrame({'effect': z.effect.astype(int), 'replicates': z.n, 'true_changes': z.changes,
                         'missed_true_day_observed': z.miss_true, 'missed_true_day_predicted': z.pred_miss.round(1),
                         'later_finite_date_observed': z.late, 'later_finite_date_predicted': z.pred_late.round(1),
                         'all_dated': z.dated})
    supp.to_csv(out / 'supp_table_first_significance.tsv', sep='\t', index=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', default=str(Path(__file__).resolve().parent / 'output'))
    ap.add_argument('--repeats', type=int, default=5)
    ap.add_argument('--expect-version', default=None)
    a = ap.parse_args()
    if a.expect_version:
        assert kudirect.__version__ == a.expect_version, kudirect.__version__
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    start = time.time()
    calls, firsts = [], []
    for G in FEATURES:
        for effect in EFFECTS:
            for rep in range(a.repeats):
                for n in NS:
                    c, f = one_run(G, effect, rep, n)
                    calls.append(c)
                    firsts.append(f)
                print(f'G={G} effect={effect:g} repeat={rep + 1}/{a.repeats} elapsed={time.time() - start:.1f}s', flush=True)
    calls, firsts = pd.DataFrame(calls), pd.DataFrame(firsts)
    calls.to_csv(out / 'simulation_raw.csv', index=False)
    firsts.to_csv(out / 'first_significance_raw.csv', index=False)
    summarise(calls, firsts, out)
    (out / 'run_metadata.json').write_text(json.dumps(dict(
        version=kudirect.__version__, repeats=a.repeats, n=NS, features=list(FEATURES), effects=list(EFFECTS),
        responding_share=.5, days=DAYS, change_day=CHANGE_DAY, order_refine=False,
        elapsed_seconds=time.time() - start), indent=2), encoding='utf8')


if __name__ == '__main__':
    main()
