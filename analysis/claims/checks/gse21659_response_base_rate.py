# -*- coding: utf-8 -*-
"""How often the persistence test calls the response of the self-incompatible strain of GSE21659 sustained or back to
baseline, over all features to which the rule of an OWN R test applies.

An OWN R test (return of a group to its own first time point) is Contradicted when the response is called sustained
and Consistent when it is called back to baseline, provided the first confirmed departure of the group from its own
first time point lies before the last two time points (amendment c). This script applies that rule to every feature
of the contrast and counts the calls, for all such features and for the features induced like the four genes of the
return tests (own change above zero at 0.5 h and first confirmed departure at 0.5 h).

Input: the run table runs/GSE21659__SI_vs_WT.tsv of a run of run_claims.py (--run DIR, default output/first_run).
Output in --out: gse21659_response_base_rate.tsv.

Usage: python gse21659_response_base_rate.py [--run DIR] [--out DIR] [--label TEXT]
"""
import sys
sys.dont_write_bytecode = True

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CLAIMS = HERE.parent
CID = "GSE21659__SI_vs_WT"
CALLS = ["response sustained", "response back to baseline", "undetermined"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default=str(CLAIMS / "output" / "first_run"))
    ap.add_argument("--out", default=str(CLAIMS / "output" / "checks"))
    ap.add_argument("--label", default="package defaults")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    R = pd.read_csv(Path(a.run) / "runs" / f"{CID}.tsv", sep="\t", index_col=0, low_memory=False)
    times = sorted(float(c.split("@")[1]) for c in R.columns if c.startswith("difference_estimate@"))
    tail0 = times[-2]
    call = R["response_persistence_call"].astype(str)
    dep = R["first_response_time"].astype(float)
    own_t2 = R[f"own_change@{times[1]:g}"].astype(float)
    screened = call != "onset not significant"
    early = screened & np.isfinite(dep) & (dep < tail0 - 1e-9)
    like = early & (own_t2 > 0) & np.isclose(dep, times[1])
    rows = []
    for name, sel in (("all features of the contrast", pd.Series(True, index=R.index)),
                      ("features that pass the own-baseline screen", screened),
                      (f"features with a first confirmed own departure before {tail0:g} h", early),
                      (f"of these, own change above zero at {times[1]:g} h and first departure at {times[1]:g} h", like)):
        n = int(sel.sum())
        rec = dict(setting=a.label, features=name, n=n)
        for c in CALLS:
            k = int((call[sel] == c).sum())
            rec[f"n {c}"] = k
            rec[f"share {c}"] = k / n if n else np.nan
        rec["n onset not significant"] = int((call[sel] == "onset not significant").sum())
        rows.append(rec)
    T = pd.DataFrame(rows)
    path = out / "gse21659_response_base_rate.tsv"
    if path.exists():
        existing = pd.read_csv(path, sep="\t")
        T = pd.concat([existing[existing.setting != a.label], T], ignore_index=True)
    T.to_csv(path, sep="\t", index=False)
    pd.set_option("display.width", 250)
    print(T.to_string(index=False))


if __name__ == "__main__":
    main()
