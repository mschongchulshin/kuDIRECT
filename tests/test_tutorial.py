# -*- coding: utf-8 -*-
"""Execute the tutorial against the example data in the repository."""
import json
import urllib.request
import warnings
from pathlib import Path

import pytest

import kudirect

NOTEBOOK = Path(__file__).resolve().parents[1] / "tutorials" / "kudirect_tutorial.ipynb"


def test_tutorial_notebook_runs_on_example_data(monkeypatch, capsys):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")

    def no_web(*args, **kwargs):
        raise AssertionError("the tutorial made a web request although the example is in the clone")

    monkeypatch.setattr(urllib.request, "urlopen", no_web)
    monkeypatch.chdir(NOTEBOOK.parent)
    cells = [c for c in json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"] if c["cell_type"] == "code"]
    assert len(cells) == 14
    scope = {"__name__": "__tutorial__"}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                              # e.g. the Agg backend cannot show a figure
        for i, cell in enumerate(cells):
            source = "".join(cell["source"])
            exec(compile(source, f"<tutorial code cell {i}>", "exec"), scope)
    out = capsys.readouterr().out
    assert f"kudirect {kudirect.__version__}" in out and "example data read from ../example/" in out
    # every result of the notebook holds allowed call strings only, and the simulated two-day delay is called a lag
    for name in ("res", "res_j", "res_j2", "lag", "order", "change", "res2"):
        assert kudirect.validate_calls(scope[name]) == [], name
    confirmed = scope["np"].asarray(scope["res"].attrs["confirmed_time_points"], bool).any(axis=1)
    assert (scope["calls"]["divergence_call"] == "divergence").sum() == confirmed.sum() > 0
    lag = scope["lag"].set_index("layer")
    assert lag.loc["taxa", "lag_call"] == "lag" and 1.0 < lag.loc["taxa", "lag"] < 3.0
    assert list(kudirect.calls(scope["order"]).columns) == ["layer_order_call"]
    assert scope["change"].set_index("layer").loc["taxa", "lag_changed_call"] == "lag changed"
    assert list(scope["calls2"].columns) == kudirect.CALL_COLUMNS["test_second_intervention"]
    assert kudirect.validate_calls(scope["res30"]) == []
    # the 30-replicate example returns the dated calls that three replicates do not return
    calls30 = scope["calls30"]
    assert calls30["divergence_time_call"].str.startswith("began in (").any()
    assert calls30["onset_time_call"].str.startswith("began in (").any()
    assert calls30["onset_divergence_order_call"].isin(["onset first", "divergence first"]).any()
