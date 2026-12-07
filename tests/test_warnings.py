# -*- coding: utf-8 -*-
"""Runtime warning handling in the second-intervention test."""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import kudirect

from test_weighted import design, noise

EXAMPLE = Path(__file__).resolve().parents[1] / "example"
ARGS = dict(group_col="dose_str", second_col="genotype", control="Low", intervention="High", second_control="WT",
            second_intervention="KO")


def test_second_intervention_on_the_example_shows_no_runtime_warning():
    X = pd.read_csv(EXAMPLE / "example_matrix.tsv", sep="\t", index_col=0).drop(columns="geneSymbol")
    meta = pd.read_csv(EXAMPLE / "example_meta.tsv", sep="\t").set_index("sample_id")
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        res = kudirect.test_second_intervention(X[meta.index], meta, **ARGS)
    changed = (res["difference_changed_call"] == "difference changed").to_numpy()
    assert changed.any()
    # for some of these features the upper end of the interval lies among draws without a change point (not a finite
    # time), the case in which a RuntimeWarning could arise
    assert (~np.isfinite(res.loc[changed, "changed_difference_change_point_hi"])).any()
    assert np.isfinite(res.loc[changed, "changed_difference_change_point_lo"]).all()
    assert res.loc[~changed, ["changed_difference_change_point", "changed_difference_change_point_lo",
                              "changed_difference_change_point_hi"]].isna().all().all()


def test_a_cell_without_a_value_shows_no_runtime_warning():
    meta = design()
    X = noise(meta, F=60, seed=11)
    cell = meta.index[(meta.day == 3) & (meta.dose_str == "High") & (meta.genotype == "KO")]
    X.loc[X.index[:5], cell] = np.nan                    # five features have no value in one of the 28 cells
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        res = kudirect.test_second_intervention(X, meta, **ARGS)
    assert len(res) == 60 and kudirect.validate_calls(res) == []
