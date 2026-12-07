# -*- coding: utf-8 -*-
"""Sensitivity table of the claims runner: the verdict of every test under the main run (package defaults, protocol
probe rule) against the registered settings of the first analysis (sens_registered), the minimum-q probe rule
(sens_minq), both together (sens_registered_minq) and the persistence test on the last time point alone
(sens_last_time_point), for the runs that are present.
Reads OUT/{tests,claims,papers}.tsv and the same files of the sensitivity runs in OUT/sens_* (run_claims.py
--settings registered --out OUT/sens_registered; --probe-rule minq --out OUT/sens_minq; both options
--out OUT/sens_registered_minq; --settings last_time_point --out OUT/sens_last_time_point); writes
OUT/sensitivity.tsv (one row per test) and OUT/sensitivity_counts.tsv. OUT is analysis/claims/output unless given
(the first run: OUT = output/first_run, with its sensitivity runs made with --first-run):
    python compare_sensitivity.py [OUT]"""
import argparse

import json
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parent / "output"
RUNS = {"main": OUT, "registered": OUT / "sens_registered", "minq": OUT / "sens_minq",
        "registered_minq": OUT / "sens_registered_minq", "last_time_point": OUT / "sens_last_time_point"}
KEEP = ["verdict", "verdict_detail", "probe_chosen", "deciding_call", "difference_time_call", "difference_persistence_call",
        "response_persistence_call", "layer_order_call", "difference_transient_p", "difference_persistent_p",
        "response_back_to_baseline_p", "response_sustained_p", "screen_q", "base_rate"]
# columns of tests.tsv that hold a column of the kuDIRECT result; the comparison stops when a run lacks one
PACKAGE_COLUMNS = ["difference_time_call", "difference_persistence_call", "response_persistence_call",
                   "difference_transient_p", "difference_persistent_p", "response_back_to_baseline_p",
                   "response_sustained_p"]


def main():
    runs = {k: p for k, p in RUNS.items() if (p / "tests.tsv").exists()}
    info = {k: json.loads((p / "run_info.json").read_text(encoding="utf-8")) for k, p in runs.items()}
    T = {k: pd.read_csv(p / "tests.tsv", sep="\t", dtype=str).fillna("").set_index("test_id") for k, p in runs.items()}
    for k, t in T.items():
        missing = [c for c in PACKAGE_COLUMNS if c not in t.columns]
        if missing:
            raise SystemExit(f"{runs[k] / 'tests.tsv'} lacks the columns {missing}")
    base = T["main"]
    tests = base[base.status == "test"]
    rows = []
    for tid, r in tests.iterrows():
        rec = dict(test_id=tid, claim_rows=r.claim_rows, paper=r.paper, contrast_id=r.contrast_id, gene=r.gene[:60],
                   form=r.form, claimed_time=r.claimed_time, direction=r.direction, hedged=r.hedged)
        for k, t in T.items():
            for c in KEEP:
                rec[f"{c}_{k}"] = t.loc[tid, c] if c in t.columns else ""
        for k in T:
            if k != "main":
                rec[f"verdict_changed_{k}"] = rec[f"verdict_{k}"] != rec["verdict_main"]
                rec[f"probe_changed_{k}"] = rec[f"probe_chosen_{k}"] != rec["probe_chosen_main"]
        rows.append(rec)
    S = pd.DataFrame(rows)
    S.to_csv(OUT / "sensitivity.tsv", sep="\t", index=False)
    cnt = []
    for k, t in T.items():
        te = t[t.status == "test"]
        for v, n in te.verdict.value_counts().items():
            cnt.append(dict(run=k, settings=info[k]["settings"], probe_rule=info[k]["probe_rule"], table="tests",
                            key=v, n=int(n)))
        C = pd.read_csv(runs[k] / "claims.tsv", sep="\t", dtype=str).fillna("")
        for v, n in C.claim_verdict.value_counts().items():
            cnt.append(dict(run=k, settings=info[k]["settings"], probe_rule=info[k]["probe_rule"], table="claims",
                            key=v, n=int(n)))
        P = pd.read_csv(runs[k] / "papers.tsv", sep="\t", dtype=str).fillna("")
        P = P[P.n_tests.astype(int) > 0]
        for v, n in P.paper_verdict.value_counts().items():
            cnt.append(dict(run=k, settings=info[k]["settings"], probe_rule=info[k]["probe_rule"],
                            table="papers with at least one test", key=v, n=int(n)))
        if k != "main":
            ch = S[S[f"verdict_changed_{k}"]]
            cnt.append(dict(run=k, settings=info[k]["settings"], probe_rule=info[k]["probe_rule"],
                            table="tests whose verdict differs from the main run", key="n", n=int(len(ch))))
            for _, r in ch.iterrows():
                cnt.append(dict(run=k, settings=info[k]["settings"], probe_rule=info[k]["probe_rule"],
                                table="changed test", key=f"{r.test_id} {r.gene} {r.form}: {r.verdict_main} -> "
                                                          f"{r[f'verdict_{k}']}", n=1))
    pd.DataFrame(cnt).to_csv(OUT / "sensitivity_counts.tsv", sep="\t", index=False)
    for k in T:
        if k != "main":
            ch = S[S[f"verdict_changed_{k}"]]
            print(f"{k}: {len(ch)} verdicts differ from the main run")
            for _, r in ch.iterrows():
                print(f"   {r.test_id} {r.gene[:20]} {r.form} {r.claimed_time}: {r.verdict_main} -> {r[f'verdict_{k}']}"
                      f" (probe {r.probe_chosen_main} -> {r[f'probe_chosen_{k}']})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", nargs="?", type=Path, default=OUT)
    OUT = parser.parse_args().out.resolve()
    main()
