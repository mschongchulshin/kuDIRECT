"""The public API and the exploratory utilities."""
import pytest

import kudirect
import kudirect.extra as extra


def test_public_exports():
    assert set(kudirect.__all__) == {"test_intervention", "test_second_intervention", "test_lag_between_layers",
                                     "test_lag_change", "test_order_between_layers", "join_layers", "calls",
                                     "validate_calls", "CALL_COLUMNS", "FDR", "FirstTimePointWarning",
                                     "SubjectWarning", "__version__"}
    assert issubclass(kudirect.SubjectWarning, UserWarning) and issubclass(kudirect.FirstTimePointWarning, UserWarning)


def test_exploratory_exports():
    names = {"null_floor", "persistence_contrast", "plateau", "plateau_flags", "matched_layer_lag", "fit_prior",
             "moderated_t", "bh"}
    assert set(extra.__all__) == names
    for name in names:
        assert callable(getattr(extra, name)), name
    with pytest.raises(AttributeError):
        kudirect.no_such_name


def test_a_result_prints_when_its_attrs_hold_arrays():
    import numpy as np
    import pandas as pd
    from test_time_tests import _design

    X, meta = _design([0, 0, 0, 4, 4, 4, 4], G=200)
    r = kudirect.test_intervention(X, meta, "group", "Low", "High", warn_first_time_point=False, n_boot=50)
    assert isinstance(r.attrs["screened"], np.ndarray)
    with pd.option_context("display.max_rows", 10, "display.max_columns", 6):
        assert repr(r) and str(r)             # a truncated print joins parts of the frame
    assert len(pd.concat([r.iloc[:5], r.iloc[5:]])) == len(r)


def test_intervention_accepts_keyword_and_positional_arguments():
    from test_time_tests import _design

    X, meta = _design([0, 0, 0, 4, 4, 4, 4], G=200)
    positional = kudirect.test_intervention(X, meta, "group", "Low", "High", warn_first_time_point=False, n_boot=50)
    keyword = kudirect.test_intervention(X, meta, group_col="group", control="Low", intervention="High",
                                           warn_first_time_point=False, n_boot=50)
    assert positional.equals(keyword)
    with pytest.raises(TypeError):
        kudirect.test_intervention(X, meta, "group", "Low", warn_first_time_point=False)


def test_second_intervention_requires_both_levels():
    from test_weighted import design, noise

    meta = design()
    X = noise(meta, F=60, seed=1)
    with pytest.raises(TypeError):
        kudirect.test_second_intervention(X, meta, "dose_str", "genotype", "Low", "High", "WT")


def test_lag_accepts_keyword_and_positional_reference_layer():
    from test_time_tests import _call_pair

    first = _call_pair(0, seed=1)
    positional = kudirect.test_lag_between_layers(first, "rna", n_boot=100, resampling="features")
    keyword = kudirect.test_lag_between_layers(first, reference_layer="rna", n_boot=100, resampling="features")
    assert positional.equals(keyword)
