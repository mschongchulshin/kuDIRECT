# -*- coding: utf-8 -*-
"""Batches that GEO does not record, for the two series in which the design file notes one (amendment d of the protocol
acts on recorded batches only).

GSE2413: GEO gives no run or date. The array numbers in the sample titles (Sample 01, Cel.02, ...) fall into blocks of
consecutive numbers. This script lists, per time point, the blocks that hold arrays of both cell lines.
GSE72076: the paper combined two studies for the 8-day necropsy (Table 1, footnote c) and GEO has no study field. This
script lists the arrays of each group at each time point of the two contrasts, so that the 192 h arrays can be seen.

Input: inputs/designs/GSE2413__wt_vs_kin.tsv, GSE72076__GalN_vs_vehicle.tsv, GSE72076__NGN_vs_vehicle.tsv.
Output in --out: unrecorded_batches_gse2413.tsv, unrecorded_batches_gse72076.tsv.
"""
import sys
sys.dont_write_bytecode = True

import argparse
import re
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
CLAIMS = HERE.parent


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--designs", default=str(CLAIMS / "inputs" / "designs"))
    ap.add_argument("--out", default=str(CLAIMS / "output" / "checks"))
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250)

    D = pd.read_csv(Path(a.designs) / "GSE2413__wt_vs_kin.tsv", sep="\t", dtype=str).fillna("")
    D = D[D.used == "yes"].copy()
    D["number"] = D.title.str.extract(r"(\d+)\s*$")[0].astype(int)
    nums = sorted(D.number)
    block, blocks = 1, {nums[0]: 1}
    for x, y in zip(nums, nums[1:]):
        if y - x > 1:
            block += 1
        blocks[y] = block
    D["block"] = D.number.map(blocks)
    span = D.groupby("block").number.agg(["min", "max"])
    rows = []
    for t, sub in D.groupby(D.time.astype(float)):
        b = {g: set(sub[sub.group == g].block) for g in ("control", "intervention")}
        rows.append(dict(series="GSE2413", time_h=t,
                         arrays_kin=", ".join(f"{n} (block {k})" for n, k in sorted(zip(sub[sub.group == "control"].number,
                                                                                         sub[sub.group == "control"].block))),
                         arrays_wild_type=", ".join(f"{n} (block {k})" for n, k in sorted(zip(sub[sub.group == "intervention"].number,
                                                                                               sub[sub.group == "intervention"].block))),
                         blocks_with_both_lines=len(b["control"] & b["intervention"])))
    T = pd.DataFrame(rows)
    T["blocks"] = "; ".join(f"block {k}: numbers {r['min']} to {r['max']}" for k, r in span.iterrows())
    T.to_csv(out / "unrecorded_batches_gse2413.tsv", sep="\t", index=False)
    print(T.to_string(index=False))

    rows = []
    for cid in ("GSE72076__GalN_vs_vehicle", "GSE72076__NGN_vs_vehicle"):
        D = pd.read_csv(Path(a.designs) / f"{cid}.tsv", sep="\t", dtype=str).fillna("")
        D = D[D.used == "yes"]
        for (t, g), sub in D.groupby([D.time.astype(float), "group"]):
            rats = sorted(int(re.search(r"rat(\d+)", x).group(1)) for x in sub.title)
            rows.append(dict(contrast=cid, time_h=t, group=g, group_label=sub.group_label.iloc[0], arrays=len(sub),
                             rat_numbers=", ".join(map(str, rats)),
                             geo_source_names="; ".join(sorted(set(sub.source_name))),
                             batch_note="; ".join(sorted(set(sub.batch_or_block)))))
    T = pd.DataFrame(rows)
    T.to_csv(out / "unrecorded_batches_gse72076.tsv", sep="\t", index=False)
    print(T[["contrast", "time_h", "group", "arrays", "rat_numbers", "geo_source_names"]].to_string(index=False))


if __name__ == "__main__":
    main()
