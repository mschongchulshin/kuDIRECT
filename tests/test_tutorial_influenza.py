# -*- coding: utf-8 -*-
"""Check the influenza data archive and execute the notebook against the reference outputs."""
import csv
import hashlib
import io
import json
import os
import re
import shutil
import urllib.request
import warnings
import zipfile
from pathlib import Path

import pytest

import kudirect

TUTORIALS = Path(__file__).resolve().parents[1] / "tutorials"
NOTEBOOK = TUTORIALS / "kudirect_influenza.ipynb"
DATA = os.environ.get("KUDIRECT_INFLUENZA_DATA")
if DATA:
    DATA = str(Path(DATA).resolve())                               # absolute before the test changes the working folder
ALL_LAYERS = ["lung_protein", "lung_rna", "blood_rna", "mln_rna", "lung_metab", "plasma_metab", "gut_species"]


def test_public_influenza_archive_matches_manifest_and_omits_day_zero():
    repo = TUTORIALS.parent
    manifest = repo / "analysis/influenza/inputs/data_files.tsv"
    with manifest.open(encoding="utf-8", newline="") as f:
        files = list(csv.DictReader(f, delimiter="\t"))
    with zipfile.ZipFile(repo / "data/kudirect_influenza_data.zip") as archive:
        assert archive.namelist() == [row["file"] for row in files]
        assert len(files) == 16
        for row in files:
            name = row["file"]
            contents = archive.read(name)
            assert len(contents) == int(row["bytes"]), name
            assert hashlib.sha256(contents).hexdigest() == row["sha256"], name
            if row["role"] == "sample table":
                samples = csv.DictReader(io.StringIO(contents.decode("utf-8")), delimiter="\t")
                assert not any(s.get("genotype", "WT") == "IFNAR_KO" and int(s["day"]) == 0
                               for s in samples), name


def with_settings(source, layers):
    """The settings cell with the data folder of the test and, if given, the layers of the test."""
    setting = f"DATA_DIR = {DATA!r}"
    source = re.sub(r'^DATA_DIR = ".*?"', lambda _match: setting, source, flags=re.M)   # a function: a path keeps its backslashes
    if layers:
        chosen = ALL_LAYERS if layers == ["all"] else layers
        for name in ALL_LAYERS:
            source = re.sub(rf"^{name} = (True|False)", f"{name} = {name in chosen}", source, flags=re.M)
    return source


@pytest.mark.skipif(not DATA, reason="KUDIRECT_INFLUENZA_DATA (the processed tables of the influenza experiment) is unset")
def test_influenza_notebook_runs_and_matches_the_reference(monkeypatch, tmp_path, capsys):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")

    def no_web(*args, **kwargs):
        raise AssertionError("the influenza notebook made a web request although the tables are in a folder")

    monkeypatch.setattr(urllib.request, "urlopen", no_web)
    monkeypatch.setattr(urllib.request, "urlretrieve", no_web)
    shutil.copy(TUTORIALS / "influenza_expected.tsv", tmp_path / "influenza_expected.tsv")
    monkeypatch.chdir(tmp_path)
    layers = [x for x in os.environ.get("KUDIRECT_INFLUENZA_LAYERS", "").replace(" ", "").split(",") if x]
    cells = [c for c in json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"] if c["cell_type"] == "code"]
    scope = {"__name__": "__tutorial__"}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                              # e.g. the Agg backend cannot show a figure
        for i, cell in enumerate(cells):
            source = "".join(cell["source"])
            if "DATA_DIR =" in source:
                source = with_settings(source, layers)
            exec(compile(source, f"<influenza notebook code cell {i}>", "exec"), scope)
    out = capsys.readouterr().out
    assert f"kudirect {kudirect.__version__}" in out
    comparison = scope["comparison"]
    assert len(comparison) > 0
    assert (comparison["equal"] == "yes").all(), comparison[comparison["equal"] != "yes"].to_string()
    for name, res in scope["first"].items():
        assert kudirect.validate_calls(res) == [], name
    for name, res in scope["second"].items():
        assert kudirect.validate_calls(res) == [], name
    counts = scope["call_counts"]                                    # the table in the layout of Fig. 5b
    for key, res in scope["first"].items():
        row = ("Divergence test", "divergence at any time point", "divergence")
        assert counts.loc[row, key] == (res["divergence_call"] == "divergence").sum(), key
        assert counts[key].xs("difference transient or persistent", level="value").sum() == len(res), key
    assert (tmp_path / "kudirect_influenza_calls.xlsx").exists() or (tmp_path / "kudirect_influenza_calls.zip").exists()
