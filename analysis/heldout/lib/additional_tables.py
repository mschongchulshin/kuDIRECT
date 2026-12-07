"""The tables of the additional analyses of Supplementary Method 2 in the layout of the Source Data, written from
<out>/additional/tables into <out>/additional:
  precision_division_intervals.tsv              every cell of Supplementary Fig. 3 (all methods) with the interval over the 20 divisions
  mock_by_control_group.tsv                the mock comparisons per control group, value and method (all 8 groups; the
                                            vaccine placebo groups marked as not scored)
  mock_participant_level.tsv               the participant-level mock comparisons of the vaccine placebo groups
  mock_participant_level_divisions.tsv     the same, one row per division
  what_is_tested.tsv                       what the held-out analysis tests (divergence-time parts, base rates, order,
                                            bootstrap draws), in long form
  divergence_time_base_rates.tsv            the base rate of the divergence time under three rules
  persistence_last_time_point.tsv           the persistence calls by closing pattern and tail rule
Usage: python -B additional_tables.py   (after participant_level_mock.py to smaller_items.py)"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from additional_common import *  # noqa: F401,F403


def rd(name):
    return pd.read_csv(os.path.join(TAB, name), sep="\t")


def wr(df, name):
    df.to_csv(os.path.join(ADDITIONAL, name), sep="\t", index=False, lineterminator="\n")


C = rd("precision_cells.tsv")
C = C[["value", "method", "gse", "contrasts", "divisions", "returned", "reproduced", "contradicted", "checked", "checked_per_repetition",
       "precision", "mark", "division_lo", "division_hi", "resamples_without_checked_call", "divisions_with_checked_call",
       "largest_division", "largest_division_checked", "largest_division_share_pct", "precision_without_largest_division",
       "highest_or_tied"]].rename(columns={"gse": "data_set", "division_lo": "interval_over_divisions_lo", "division_hi": "interval_over_divisions_hi"})
wr(C, "precision_division_intervals.tsv")
M = rd("mock_by_group.tsv")
M["scored_in_mock_comparisons"] = ~M.vaccine_placebo
wr(M.drop(columns=["cid"]), "mock_by_control_group.tsv")
wr(rd("participant_null.tsv"), "mock_participant_level.tsv")
D = rd("participant_null_runs.tsv")
wr(D.drop(columns=[c for c in D.columns if c.startswith("api_")]), "mock_participant_level_divisions.tsv")
parts = []
for name, block in (("divergence_time_parts.tsv", "divergence time, calls at or before t1 and after t1"),
                    ("divergence_time_base_rates.tsv", "divergence time, base rates"), ("order.tsv", "order of onset and divergence"),
                    ("order_B.tsv", "order test, bootstrap draws")):
    d = rd(name)
    d.insert(0, "block", block)
    parts.append(d.melt(id_vars=["block", d.columns[1]], var_name="quantity", value_name="value").rename(columns={d.columns[1]: "row"}))
wr(pd.concat(parts, ignore_index=True).dropna(subset=["value"]), "what_is_tested.tsv")
wr(rd("divergence_time_base_rates.tsv"), "divergence_time_base_rates.tsv")
wr(rd("persistence_closing.tsv"), "persistence_last_time_point.tsv")
print(sorted(f for f in os.listdir(ADDITIONAL) if f.endswith(".tsv")))
