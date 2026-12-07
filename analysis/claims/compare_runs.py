# -*- coding: utf-8 -*-
"""The first run of the protocol against the run of the paper, test by test.

The first run (run_claims.py --first-run, registry inputs/first_run/registry.json) counted seven tests that
reading 1 of inputs/readings_v2.md later made not testable (inputs/PROTOCOL_RECORD.md). This script puts the two runs
side by side.

Reads OUT/{tests,claims,papers}.tsv (run of the paper) and FIRST/{tests,claims,papers}.tsv (first run); writes
OUT/runs_compared.tsv (one row per test or not testable assertion of either run: status and verdict in each run and
the calls the first-run verdict read), OUT/runs_compared_claims.tsv and OUT/runs_compared_counts.tsv.

    python compare_runs.py [OUT [FIRST]]        (defaults: output and output/first_run)
"""
import argparse

from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
FIRST = OUT / "first_run"
VERDICTS = ["Consistent", "Contradicted", "Effect not dated", "Undetermined", "Divergence not significant"]
CLAIMS = ["supported", "contradicted", "not decided: the data cannot decide", "not decided: the sentence is not testable"]
CALLS = ["deciding_value", "deciding_call", "decided_by", "verdict_detail", "difference_persistence_call",
         "difference_transient_p", "difference_persistent_p", "response_persistence_call", "response_back_to_baseline_p",
         "response_sustained_p", "divergence_time_call", "difference_time_call", "base_rate"]
# columns of tests.tsv that hold a column of the kuDIRECT result; the comparison stops when a run lacks one
PACKAGE_COLUMNS = ["difference_persistence_call", "difference_transient_p", "difference_persistent_p",
                   "response_persistence_call", "response_back_to_baseline_p", "response_sustained_p",
                   "divergence_time_call", "difference_time_call"]


def read(p):
    return pd.read_csv(p, sep="\t", dtype=str, keep_default_na=False)


def main():
    A, B = read(FIRST / "tests.tsv").set_index("test_id"), read(OUT / "tests.tsv").set_index("test_id")
    assert list(A.index) == list(B.index)
    missing = [c for c in PACKAGE_COLUMNS if c not in A.columns]
    if missing:
        raise SystemExit(f"{FIRST / 'tests.tsv'} lacks the columns {missing}")
    rows = []
    for tid in B.index:
        a, b = A.loc[tid], B.loc[tid]
        if "test" not in (a.status, b.status) and "not testable" not in (a.status, b.status):
            continue
        rec = dict(test_id=tid, paper=b.paper, claim_rows=b.claim_rows, contrast_id=b.contrast_id, gene=b.gene,
                   form=b.form, claimed_time=b.claimed_time, status_first_run=a.status, verdict_first_run=a.verdict,
                   status=b.status, verdict=b.verdict, changed=(a.status != b.status or a.verdict != b.verdict),
                   reason_not_testable=b.reason if b.status == "not testable" else "")
        for c in CALLS:
            rec[f"{c}_first_run"] = a[c] if c in a.index else ""
        rows.append(rec)
    S = pd.DataFrame(rows)
    S.to_csv(OUT / "runs_compared.tsv", sep="\t", index=False)
    CA, CB = read(FIRST / "claims.tsv").set_index("claim_row"), read(OUT / "claims.tsv").set_index("claim_row")
    C = pd.DataFrame(dict(paper=CB.paper, n_tests_first_run=CA.n_tests, claim_verdict_first_run=CA.claim_verdict,
                          decided_tests_first_run=CA.decided_tests, n_tests=CB.n_tests, claim_verdict=CB.claim_verdict,
                          changed=CA.claim_verdict != CB.claim_verdict))
    C.to_csv(OUT / "runs_compared_claims.tsv", sep="\t")
    PA, PB = read(FIRST / "papers.tsv").set_index("paper"), read(OUT / "papers.tsv").set_index("paper")
    cnt = []
    for run, T_, C_, P_ in (("first run", A, CA, PA), ("run of the paper", B, CB, PB)):
        te = T_[T_.status == "test"]
        cnt.append(dict(run=run, table="tests", key="n", n=int(len(te))))
        for v in VERDICTS:
            cnt.append(dict(run=run, table="tests by verdict", key=v, n=int((te.verdict == v).sum())))
        cnt.append(dict(run=run, table="assertions not testable", key="n", n=int((T_.status == "not testable").sum())))
        cnt.append(dict(run=run, table="claims with a test", key="n", n=int((C_.n_tests.astype(int) > 0).sum())))
        for v in CLAIMS:
            cnt.append(dict(run=run, table="claims by verdict", key=v, n=int((C_.claim_verdict == v).sum())))
        cnt.append(dict(run=run, table="papers with a test", key="n", n=int((P_.n_tests.astype(int) > 0).sum())))
        for v in CLAIMS:
            cnt.append(dict(run=run, table="papers by verdict", key=v, n=int((P_.paper_verdict == v).sum())))
    both = S[(S.status_first_run == "test") & (S.status == "test")]
    cnt.append(dict(run="both", table="tests of both runs", key="n", n=int(len(both))))
    cnt.append(dict(run="both", table="tests of both runs", key="same verdict", n=int((~both.changed).sum())))
    ch = S[S.changed]
    cnt.append(dict(run="both", table="assertions whose status or verdict differs", key="n", n=int(len(ch))))
    for r in ch.itertuples():
        cnt.append(dict(run="both", table="changed assertion",
                        key=f"{r.test_id} {r.gene} {r.form}: {r.verdict_first_run} -> {r.verdict}", n=1))
    for r in C[C.changed].itertuples():
        cnt.append(dict(run="both", table="changed claim",
                        key=f"claim row {r.Index} ({r.paper}): {r.claim_verdict_first_run} -> {r.claim_verdict}", n=1))
    pd.DataFrame(cnt).to_csv(OUT / "runs_compared_counts.tsv", sep="\t", index=False)
    print(pd.DataFrame(cnt).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", nargs="?", type=Path, default=OUT)
    parser.add_argument("first", nargs="?", type=Path)
    args = parser.parse_args()
    OUT = args.out.resolve()
    FIRST = args.first.resolve() if args.first is not None else OUT / "first_run"
    main()
