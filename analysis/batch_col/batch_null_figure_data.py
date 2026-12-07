"""Supplementary Fig. 6 table: per batch effect size and analysis (without and with batch_col), the number of null data sets with
at least one divergence call (k), the number of data sets (n), the rate and its 95% Wilson interval, from sim_null_runs.tsv
(layout "aligned": batch 2 holds every intervention sample and no control sample at time points 1 to 3); the numbers of
Supplementary Fig. 6.
Writes batch_null_figure_data.tsv in this folder. Usage: python batch_null_figure_data.py"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def wilson(k, n, z=1.959964):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    sim = pd.read_csv(HERE / "sim_null_runs.tsv", sep="\t")
    sim = sim[sim.layout == "aligned"]
    assert sim.error.isna().all() or (sim.error.fillna("") == "").all()
    rows = []
    for (size, method), g in sim.groupby(["size", "method"]):
        k, n = int(g.any_div.sum()), len(g)
        lo, hi = wilson(k, n)
        rows.append(dict(series=method, batch_effect_size=size, k=k, n=n, rate_pct=100 * k / n,
                         wilson_lo_pct=100 * lo, wilson_hi_pct=100 * hi))
    D = pd.DataFrame(rows)
    D.to_csv(HERE / "batch_null_figure_data.tsv", sep="\t", index=False)
    print(D.round(2).to_string())


if __name__ == "__main__":
    main()
