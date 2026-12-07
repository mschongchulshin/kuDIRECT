# -*- coding: utf-8 -*-
"""Replicates needed for the published claims that need more data (Supplementary Table 4, column "Replicates needed
per group and time point"), with the public replicate projection of kudirect (test_intervention(n_needed=...)).

For every claim test of the selected claims the contrast is prepared and run as run_claims.py does (the same
per-sample design, values, probe set and settings), once with n_needed="up" and once with n_needed="down", and the
projection is read from the result columns at the times the claim reads (protocol, Supplementary Note 5):
    P_at t   difference_time_n_needed@t                      (a confirmed difference in the claimed direction at t)
    P_by t   the smallest difference_time_n_needed@s over the time points s <= t (s after the intervention)
    B t      divergence_time_n_needed@t               (the certified width-one interval ending at t)
in the claimed direction ("up" or "down"). The replicates needed for a claim are the smallest n_needed over its claim
tests (Methods, Tests of published claims). Each row also gives n_obs, t_obs and z_req of Methods equation (15)
(n_needed_normal = n_obs (z_req / t_obs)^2; t_obs the observed statistic of the difference at the time point, z_req the normal
score it reaches at n_needed_normal).

Usage:
    python -B project_claims.py --tests output/tests.tsv [--claims 59 79 93 95 96] [--matrices DIR] [--annot DIR]
                                [--out projection.tsv]
--tests is the tests.tsv that run_claims.py writes (claim_rows, status, contrast_id, feature, form, direction,
claimed_time, time_of_intervention_relative_to_t1)."""
import sys
sys.dont_write_bytecode = True

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_claims as driver             # noqa: E402  (imports kudirect of the repository)

kudirect = driver.kudirect
from kudirect._replicates import design_counts   # noqa: E402


def projections(contrast, tests, matrices, annot, time_variance=None):
    prep = driver.prepare_contrast(contrast, driver.INPUTS / "designs", matrices, annot, {}, {})
    batch = "batch" if driver.CONTRASTS[contrast].get("batch") else None
    runs = {d: driver.run_test_intervention(prep.V, prep.meta, "group", "control", "intervention",
                                            {"n_needed": d, **({} if time_variance is None else
                                                                {"time_variance": time_variance})},
                                            batch)[0] for d in sorted(set(tests.direction))}
    rows = []
    for t in tests.itertuples():
        res = runs[t.direction]
        times = np.asarray(res.attrs["time_points"], float)
        # t_obs and z_req of Methods equation (15), n_needed ~ n_obs (z_req / t_obs)^2: t_obs the observed statistic
        # of the difference at the time point (the single-time-point test: anchored variance where it applies, else the
        # pooled contrast), n_obs the harmonic mean of the two groups' replicates at that time point, and z_req the
        # normal score the statistic reaches at the normal-approximation n (n_needed_normal), t_obs sqrt(n_normal / n_obs)
        av = res.attrs.get("anchored_variance")
        T_obs = np.abs(np.asarray((av if av is not None else res.attrs["difference_stats"])["t"], float))
        nc = design_counts(prep.meta["group"].to_numpy(), np.asarray(prep.meta["time"], float), times,
                           "control", "intervention")
        n_obs_t = 2 / (1 / nc[0] + 1 / nc[1])
        i_f = res.index.get_loc(t.feature)
        allowed = np.isclose(times, float(t.claimed_time))
        if t.form == "P_by":
            allowed = times <= float(t.claimed_time)
            if str(t.time_of_intervention_relative_to_t1).startswith("after"):
                allowed[0] = False
        column = "divergence_time" if t.form == "B" else "difference_time"
        for k in np.flatnonzero(allowed):
            s = driver.fmt_t(times[k])
            rows.append(dict(claim_row=str(t.claim_rows), test_id=t.test_id, paper=t.paper, gene=t.gene,
                             contrast_id=contrast, feature=t.feature, form=t.form, direction=t.direction,
                             time=times[k],
                             n_needed=res.loc[t.feature, f"{column}_n_needed@{s}"],
                             n_needed_normal=res.loc[t.feature, f"{column}_n_needed_normal@{s}"],
                             reason=res.loc[t.feature, f"{column}_n_needed_reason@{s}"],
                             call=res.loc[t.feature, f"{column}_call"],
                             n_obs=n_obs_t[k], t_obs=T_obs[i_f, k],
                             z_req=T_obs[i_f, k] * np.sqrt(float(res.loc[t.feature,
                                                                         f"{column}_n_needed_normal@{s}"]) / n_obs_t[k])))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tests", type=Path, required=True)
    ap.add_argument("--claims", nargs="*", default=["59", "79", "93", "95", "96"])
    ap.add_argument("--matrices", type=Path, default=driver.DATA / "matrices")
    ap.add_argument("--annot", type=Path, default=driver.DATA / "annot")
    ap.add_argument("--out", type=Path, default=HERE / "output" / "claim_replicates_needed.tsv")
    ap.add_argument("--time-variance", default=None, choices=["anchored", "pooled"],
                    help="variance of the single-time-point tests (default: the package default); the values of the "
                         "paper (20, 21, 22, 87 and 674) were computed with the variance pooled over the time points")
    a = ap.parse_args()
    t0 = time.perf_counter()
    tests = pd.read_csv(a.tests, sep="\t", dtype={"feature": str, "claim_rows": str})
    tests = tests[tests.claim_rows.isin(a.claims) & tests.status.eq("test")
                  & tests.form.isin(["B", "P_at", "P_by"])]
    parts = [projections(c, tests[tests.contrast_id == c], a.matrices, a.annot, a.time_variance)
             for c in sorted(set(tests.contrast_id))]
    per_time = pd.concat(parts, ignore_index=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    per_time.to_csv(a.out.with_name(a.out.stem + "_per_time.tsv"), sep="\t", index=False)
    best = per_time.sort_values(["claim_row", "n_needed"]).groupby("claim_row", as_index=False).first()
    best.to_csv(a.out, sep="\t", index=False)
    print(best[["claim_row", "test_id", "gene", "form", "direction", "time", "n_needed", "n_needed_normal", "n_obs",
                "t_obs", "z_req"]].to_string(index=False))
    print(f"Projection completed in {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
