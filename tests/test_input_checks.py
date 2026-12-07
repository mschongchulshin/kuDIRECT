"""Input checks of the test functions and of the command line: the two levels of a contrast are distinct, n_boot is a
positive integer, the reference layer is one of the layer labels, and a missing input file ends the command with one
line and exit code 2."""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import kudirect
from kudirect.cli import main
from kudirect.extra import matched_layer_lag

EXAMPLE = Path(__file__).resolve().parents[1] / "example"
GROUPS = ("dose_str", "Low", "High")
SECOND = ("genotype", "WT", "KO")


@pytest.fixture(scope="module")
def example():
    X = pd.read_csv(EXAMPLE / "example_matrix.tsv", sep="\t", index_col=0).select_dtypes("number")
    meta = pd.read_csv(EXAMPLE / "example_meta.tsv", sep="\t").set_index("sample_id")
    return X, meta


@pytest.fixture(scope="module")
def joint(example):
    """Result of test_intervention() within the second intervention, with half of the features in each of two layers."""
    X, meta = example
    m = meta[meta[SECOND[0]] == SECOND[2]]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = kudirect.test_intervention(X[m.index], m, *GROUPS, n_boot=20)
    layer = pd.Series(np.where(np.arange(len(res)) < len(res) // 2, "rna", "protein"), index=res.index)
    return res, layer


def test_control_equal_to_intervention_is_refused(example):
    X, meta = example
    m = meta[meta[SECOND[0]] == SECOND[1]]
    with pytest.raises(ValueError, match="control and intervention must be distinct"):
        kudirect.test_intervention(X[m.index], m, "dose_str", "Low", "Low")
    with pytest.raises(ValueError, match="control and intervention must be distinct"):
        kudirect.test_second_intervention(X, meta, "dose_str", "genotype", "Low", "Low", "WT", "KO")
    with pytest.raises(ValueError, match="second_control and second_intervention must be distinct"):
        kudirect.test_second_intervention(X, meta, "dose_str", "genotype", "Low", "High", "WT", "WT")


def test_lag_change_command_refuses_equal_second_levels(example, tmp_path, capsys):
    X, _ = example
    joint_matrix = X.copy()
    joint_matrix.index = [("rna:" if i < len(X) // 2 else "protein:") + str(name) for i, name in enumerate(X.index)]
    joint_matrix.to_csv(tmp_path / "joint.tsv", sep="	")
    argv = ["lag-change", "--matrix", str(tmp_path / "joint.tsv"), "--meta", str(EXAMPLE / "example_meta.tsv"),
            "--group-col", "dose_str", "--control", "Low", "--intervention", "High", "--second-col", "genotype",
            "--second-control", "WT", "--second-intervention", "WT", "--reference-layer", "rna", "--n-boot", "20",
            "-o", str(tmp_path / "out.tsv")]
    with pytest.raises(SystemExit) as e:
        main(argv)
    assert e.value.code == 2 and "--second-control and --second-intervention must be distinct" in capsys.readouterr().err
    assert not (tmp_path / "out.tsv").exists()


@pytest.mark.parametrize("n_boot", [0, -1, 2.5, True, None])
def test_n_boot_must_be_a_positive_integer(example, joint, n_boot):
    X, meta = example
    m = meta[meta[SECOND[0]] == SECOND[2]]
    res, layer = joint
    with pytest.raises(ValueError, match="n_boot must be a positive integer"):
        kudirect.test_intervention(X[m.index], m, *GROUPS, n_boot=n_boot)
    with pytest.raises(ValueError, match="n_boot must be a positive integer"):
        kudirect.test_second_intervention(X, meta, GROUPS[0], SECOND[0], *GROUPS[1:], *SECOND[1:], n_boot=n_boot)
    for resampling in ("samples", "features"):
        with pytest.raises(ValueError, match="n_boot must be a positive integer"):
            kudirect.test_lag_between_layers(res, "rna", layer=layer, n_boot=n_boot, resampling=resampling)
        with pytest.raises(ValueError, match="n_boot must be a positive integer"):
            kudirect.test_lag_change(res, res, "rna", layer_a=layer, layer_b=layer, n_boot=n_boot, resampling=resampling)
    with pytest.raises(ValueError, match="n_boot must be a positive integer"):
        matched_layer_lag(res, "rna", layer=layer, n_boot=n_boot)


def test_n_boot_is_not_read_without_the_change_point_test(example):
    X, meta = example
    m = meta[meta[SECOND[0]] == SECOND[2]]
    res = kudirect.test_intervention(X[m.index], m, *GROUPS, timing=None, n_boot=0)
    assert "divergence_change_point" not in res and len(res) == len(X)
    res2 = kudirect.test_second_intervention(X, meta, GROUPS[0], SECOND[0], *GROUPS[1:], *SECOND[1:], timing=None,
                                             n_boot=0)
    assert "changed_difference_change_point" not in res2 and len(res2) == len(X)


def test_reference_layer_must_be_a_layer_label(joint):
    res, layer = joint
    with pytest.raises(ValueError, match=r"reference_layer 'plasma' is not among the layer labels of res \('rna', 'protein'\)"):
        kudirect.test_lag_between_layers(res, "plasma", layer=layer, n_boot=20)
    with pytest.raises(ValueError, match=r"reference_layer 'plasma' is not among the layer labels of res_a \('rna', 'protein'\)"):
        kudirect.test_lag_change(res, res, "plasma", layer_a=layer, layer_b=layer, n_boot=20)
    with pytest.raises(ValueError, match=r"reference_layer 'rna' is not among the layer labels of res_b \('mrna', 'protein'\)"):
        kudirect.test_lag_change(res, res, "rna", layer_a=layer, layer_b=layer.replace("rna", "mrna"), n_boot=20)


def test_reference_layer_without_a_screened_feature_is_not_tested(joint):
    res, layer = joint
    quiet = res.copy()
    quiet.attrs = dict(res.attrs)
    quiet.loc[layer == "rna", "divergence_screen_q"] = 1.0            # the reference layer is present, none of it is screened
    out = kudirect.test_lag_between_layers(quiet, "rna", layer=layer, n_boot=20, resampling="features")
    assert list(out.layer) == ["protein"] and list(out.lag_call) == ["not tested"]
    assert list(out.lag_reason) == ["no screened feature with a time in the layer or the reference"]
    change = kudirect.test_lag_change(quiet, quiet, "rna", layer_a=layer, layer_b=layer, n_boot=20, resampling="features")
    assert list(change.layer) == ["protein"] and list(change.lag_changed_call) == ["not tested"]


@pytest.mark.parametrize("command, option", [("first", "--matrix"), ("first", "--meta"), ("second", "--matrix"),
                                              ("lag", "--matrix"), ("lag-change", "--meta"), ("order", "--matrix-a"),
                                              ("order", "--matrix-b"), ("order", "--pairs")])
def test_missing_input_file_gives_one_line_and_exit_code_2(tmp_path, capsys, command, option):
    present = str(EXAMPLE / "example_matrix.tsv")
    files = {"--matrix": present, "--meta": str(EXAMPLE / "example_meta.tsv")}
    if command == "order":
        files = {"--matrix-a": present, "--matrix-b": present, "--pairs": present, "--meta": files["--meta"]}
    missing = str(tmp_path / "no_such_file.tsv")
    files[option] = missing
    argv = [command] + [x for pair in files.items() for x in pair]
    argv += ["--group-col", "dose_str", "--control", "Low", "--intervention", "High", "-o", str(tmp_path / "out.tsv")]
    if command in ("second", "lag-change"):
        argv += ["--second-col", "genotype", "--second-control", "WT", "--second-intervention", "KO"]
    if command in ("lag", "lag-change"):
        argv += ["--reference-layer", "rna"]
    with pytest.raises(SystemExit) as stop:
        main(argv)
    assert stop.value.code == 2
    err = capsys.readouterr().err
    assert err.splitlines() == [f"kudirect {command}: input file not found: {missing} ({option})"]
    assert not (tmp_path / "out.tsv").exists()
