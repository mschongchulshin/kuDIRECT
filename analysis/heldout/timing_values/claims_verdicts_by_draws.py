"""Do the verdicts of the published-claims tests change when the first analysis of each contrast uses 2,000 bootstrap
draws instead of 200? Compares tests.tsv and claims.tsv of the two output folders of claims_runs.py.
Usage: python -B claims_verdicts_by_draws.py <out folder, 200 draws> <out folder, 2,000 draws> <table to write (.tsv)>"""
import argparse
import os
import sys

import pandas as pd  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("initial")
parser.add_argument("comparison")
parser.add_argument("out")
args = parser.parse_args()

rows = []
for name, key in (("tests.tsv", "test_id"), ("claims.tsv", None)):
    a = pd.read_csv(os.path.join(args.initial, name), sep="\t")
    b = pd.read_csv(os.path.join(args.comparison, name), sep="\t")
    assert a.shape == b.shape and list(a.columns) == list(b.columns)
    vcol = "verdict" if "verdict" in a.columns else [c for c in a.columns if "verdict" in c][0]
    if key:
        assert (a[key].astype(str) == b[key].astype(str)).all()
    counted = ~a[vcol].astype(str).isin(["Excluded", "Not testable"]) if name == "tests.tsv" else pd.Series(True, index=a.index)
    diff = a[vcol].astype(str) != b[vcol].astype(str)
    rows.append(dict(table=name, verdict_column=vcol, rows=len(a), rows_counted=int(counted.sum()), verdict_differs=int(diff.sum()),
                     verdict_differs_counted=int((diff & counted).sum()),
                     verdicts_B200="; ".join(f"{k} = {v}" for k, v in a.loc[counted, vcol].value_counts().items()),
                     verdicts_B2000="; ".join(f"{k} = {v}" for k, v in b.loc[counted, vcol].value_counts().items())))
R = pd.DataFrame(rows)
R.to_csv(args.out, sep="\t", index=False, lineterminator="\n")
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 120)
print(R.T.to_string())
