# -*- coding: utf-8 -*-
"""Command-line tables, call counts and required options."""
from pathlib import Path

import pandas as pd
import pytest

import kudirect
from kudirect.cli import main

EXAMPLE = Path(__file__).resolve().parents[1] / "example"
MATRIX, META, META_KO = (str(EXAMPLE / n) for n in ("example_matrix.tsv", "example_meta.tsv", "example_meta_KO.tsv"))


def _call_columns(path, function):
    t = pd.read_csv(path, sep="\t", index_col=0, keep_default_na=False)
    return t[kudirect.CALL_COLUMNS[function]]


def test_example_meta_ko_is_the_knockout_part_of_the_example():
    full = pd.read_csv(META, sep="\t")
    ko = pd.read_csv(META_KO, sep="\t")
    assert ko.equals(full[full.genotype == "KO"].reset_index(drop=True)) and len(ko) == 42


def test_first_writes_the_calls_of_test_intervention_and_prints_their_counts(tmp_path, capsys):
    out = tmp_path / "first.tsv"
    assert main(["first", "--matrix", MATRIX, "--meta", META_KO, "--group-col", "dose_str", "--control", "Low",
                 "--intervention", "High", "--label-col", "geneSymbol", "-o", str(out)]) == 0
    err = capsys.readouterr().err
    X = pd.read_csv(MATRIX, sep="\t", index_col=0).drop(columns="geneSymbol")
    m = pd.read_csv(META_KO, sep="\t").set_index("sample_id")
    res = kudirect.test_intervention(X[m.index], m, "dose_str", control="Low", intervention="High", time_col="day")
    expected = kudirect.calls(res)
    got = _call_columns(out, "test_intervention")
    assert got.index.equals(expected.index) and (got.to_numpy() == expected.to_numpy()).all()
    assert out.read_text(encoding="utf-8").split("\n", 1)[0].split("\t")[:2] == ["feature", "label"]
    assert (expected["divergence_call"] == "divergence").any()       # the example has calls in one genotype
    n = int((expected["divergence_call"] == "divergence").sum())
    assert "divergence_call" in err and f"{'divergence':<34} {n:>8}" in err
    assert "note:" not in err


def test_first_needs_both_groups(tmp_path, capsys):
    with pytest.raises(SystemExit) as e:
        main(["first", "--matrix", MATRIX, "--meta", META_KO, "--group-col", "dose_str", "--control", "Low",
              "-o", str(tmp_path / "x.tsv")])
    assert e.value.code == 2 and "--intervention" in capsys.readouterr().err


def test_an_input_the_function_does_not_accept_ends_with_one_line(tmp_path, capsys):
    with pytest.raises(SystemExit) as e:
        main(["first", "--matrix", MATRIX, "--meta", META_KO, "--group-col", "dose_str", "--control", "Low",
              "--intervention", "Medium", "-o", str(tmp_path / "x.tsv")])
    err = capsys.readouterr().err
    assert e.value.code == 2 and err.startswith("kudirect first: error: ") and err.count("\n") == 1


def test_second_writes_the_calls_of_test_second_intervention(tmp_path, capsys):
    output = tmp_path / "second.tsv"
    common = ["second", "--matrix", MATRIX, "--meta", META]
    assert main(common + ["--group-col", "dose_str", "--control", "Low", "--intervention", "High", "--second-col",
                          "genotype", "--second-control", "WT", "--second-intervention", "KO", "-o", str(output)]) == 0
    err = capsys.readouterr().err
    X = pd.read_csv(MATRIX, sep="\t", index_col=0).drop(columns="geneSymbol")
    m = pd.read_csv(META, sep="\t").set_index("sample_id")
    res = kudirect.test_second_intervention(X[m.index], m, group_col="dose_str", second_col="genotype", control="Low",
                                            intervention="High", second_control="WT", second_intervention="KO")
    expected = kudirect.calls(res)
    got = _call_columns(output, "test_second_intervention")
    assert got.index.equals(expected.index) and (got.to_numpy() == expected.to_numpy()).all()
    n = int((expected["difference_changed_call"] == "difference changed").sum())
    assert n > 0 and f"{'difference changed':<34} {n:>8}" in err


def test_second_runs_with_a_batch_column_by_default(tmp_path, capsys):
    m = pd.read_csv(META, sep="\t")
    m["batch"] = m["replicate"].map({"R0": "b1", "R1": "b2", "R2": "b1"})      # a batch that crosses every cell
    meta = tmp_path / "meta_batch.tsv"
    m.to_csv(meta, sep="\t", index=False)
    out = tmp_path / "second.tsv"
    assert main(["second", "--matrix", MATRIX, "--meta", str(meta), "--group-col", "dose_str", "--control", "Low",
                 "--intervention", "High", "--second-col", "genotype", "--second-control", "WT",
                 "--second-intervention", "KO", "--batch-col", "batch", "-o", str(out)]) == 0
    assert len(pd.read_csv(out, sep="\t", index_col=0)) == 300
    assert "np.int64" not in capsys.readouterr().err               # time points are printed as plain numbers
