"""Fig. 3c error bars: 95% intervals of the false positive rate of every drawn (value, method) bar.

The false positive rate of a bar is the share of the 220 mock comparisons (11 distinct control groups x 20 repeats,
control against control) with at least one call (out/mock/score_mock_summary.tsv, pct_with_call). The 20 repeats of
one control group are drawn from the same replicates and are not independent; the independent unit is the control group.
Interval: Bayesian cluster bootstrap over the control groups. Per control group the share of its 20 repeats with any = 1
(out/mock/score_mock_draws.tsv), the groups get weights from a Dirichlet(1, ..., 1) distribution 5,000 times, the statistic
of a draw is 100 x the weighted mean of the group shares, the interval is the 2.5th and the 97.5th percentile (numpy
default linear interpolation). Randomness: numpy default_rng(0), started afresh for every (value, method), so that a bar
does not depend on the other rows or on their order; the groups are taken in sorted order of cid.

The interval table uses the same call and method keys as the scored mock comparisons.
A method without a value for a call has no bar or interval for that call.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import table_order as TO

ROOT = Path(os.environ["HELDOUT_OUT"])          # output folder of the driver
DRAWS = ROOT / "mock/score_mock_draws.tsv"
SUMMARY = ROOT / "mock/score_mock_summary.tsv"
OUT = ROOT / "mock/score_mock_ci.tsv"
BOOT, SEED, LEVEL = 5000, 0, 95.0


def cluster_bootstrap(shares, boot=BOOT, seed=SEED, level=LEVEL):
    """shares: the share of repeats with a call of each control group (fractions). Returns (pct, lo, hi) in percent."""
    shares = np.asarray(shares, float)
    rng = np.random.default_rng(seed)
    w = rng.dirichlet(np.ones(len(shares)), size=boot)
    stat = np.clip(100.0 * (w @ shares), 0.0, 100.0)            # weights sum to 1 up to rounding
    tail = (100.0 - level) / 2.0
    lo, hi = np.percentile(stat, [tail, 100.0 - tail])
    return 100.0 * shares.mean(), float(lo), float(hi)


def main(draws=DRAWS, summary=SUMMARY, out=OUT):
    d = pd.read_csv(draws, sep="\t")
    s = pd.read_csv(summary, sep="\t")
    assert d["any"].isin([0, 1]).all(), "any must be 0 or 1 in every row"
    rows = []
    for (call, method), g in TO.groups(d, ["call", "method"]):
        per = g.groupby("cid").agg(n=("any", "size"), k=("any", "sum"))
        assert per.n.nunique() == 1, ("unequal group sizes", call, method, per.n.unique())
        shares = (per.k / per.n).sort_index().to_numpy()
        pct, lo, hi = cluster_bootstrap(shares)
        rows.append(dict(call=call, method=method, pct=pct, lo=lo, hi=hi, groups=len(shares), boot=BOOT, seed=SEED, n_per_group=int(per.n.iloc[0])))
    ci = pd.DataFrame(rows)
    # same rows as the summary, and pct equal to pct_with_call (the summary is rounded to one decimal)
    key = ["call", "method"]
    assert not s.duplicated(key).any() and not ci.duplicated(key).any()
    assert set(map(tuple, s[key].to_numpy())) == set(map(tuple, ci[key].to_numpy())), "rows of the summary and of the draws differ"
    m = s.merge(ci, on=key, validate="one_to_one")
    assert len(m) == len(s)
    assert (m.groups * m.n_per_group == m.comparisons).all(), "comparisons = control groups x repeats"
    assert np.allclose(m.pct.round(1), m.pct_with_call, atol=1e-9), m.loc[~np.isclose(m.pct.round(1), m.pct_with_call), key + ["pct", "pct_with_call"]]
    assert np.allclose(m.pct, 100.0 * m.with_call / m.comparisons, atol=1e-9)
    assert ((m.lo <= m.pct) & (m.pct <= m.hi)).all()
    assert ((m.lo >= 0) & (m.hi <= 100)).all()
    ci = ci.set_index(key).loc[list(map(tuple, s[key].to_numpy()))].reset_index().drop(columns="n_per_group")   # order of the summary
    ci.to_csv(out, sep="\t", index=False, lineterminator="\n")
    print(f"wrote {out}: {len(ci)} rows, {ci.groups.iloc[0]} control groups, {BOOT} draws, seed {SEED}")
    return ci


if __name__ == "__main__":
    main()
