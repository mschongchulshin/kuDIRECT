# -*- coding: utf-8 -*-
"""Tests for pool_variance="weighted" (day-weighted pooling).

The pooled rule ("all") assumes one residual variance per feature on every day. Where the
variance moves with the day, the pooled rule is anti-conservative on the noisy days. limma's
remedy is arrayWeights(var.group = day); this file pins the package's version of it, and pins
that the other rules do not depend on it.
"""

import numpy as np
import pandas as pd
import pytest

from kudirect import test_second_intervention as second_intervention_test
from kudirect.extra import null_floor
from kudirect.second_order import _interaction, _time_point_weights_reml

ARGS = ("dose_str", "genotype", ("Low", "High"), ("WT", "KO"))


def design(T=7, R=3, groups=("Low", "High"), second_levels=("WT", "KO")):
    recs, i = [], 0
    for d in range(1, T + 1):
        for q in groups:
            for g in second_levels:
                for r in range(R):
                    recs.append(dict(sample_id=f"s{i}", day=d, dose_str=q,
                                     genotype=g, replicate=f"R{r}"))
                    i += 1
    return pd.DataFrame(recs).set_index("sample_id")


def noise(meta, F=400, seed=0, day_var=None):
    """Gaussian noise; `day_var` multiplies the variance on each day (index day - 1)."""
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(F, len(meta)))
    if day_var is not None:
        A = A * np.sqrt(np.asarray(day_var, float)[meta["day"].to_numpy() - 1])
    return pd.DataFrame(A, columns=meta.index, index=[f"f{i}" for i in range(F)])


def changed(result):
    return result.difference_changed_call == "difference changed"


def _md(meta):
    md = meta.copy()
    md["__t"] = md["day"]
    return md, sorted(md["day"].unique())


def limma_fixture():
    """The fixed data the limma reference values below were computed on
    (limma 3.68.5 was run on exactly this matrix)."""
    meta = design(T=5, R=3)
    rng = np.random.default_rng(2026)
    fac = np.array([1.0, 2.5, 0.6, 1.4, 0.8])
    A = (rng.normal(size=(300, len(meta))) * np.sqrt(fac[meta["day"].to_numpy() - 1])
         * rng.gamma(4.0, 0.25, size=(300, 1)))
    X = pd.DataFrame(A, columns=meta.index, index=[f"f{i}" for i in range(300)])
    return X, meta


# limma 3.68.5, R 4.6.1: arrayWeights(X, model.matrix(~ 0 + genotype:dose_str:day), var.group = day,
# method = "reml") on limma_fixture(), one value per day 1..5
LIMMA_REML_W = [1.0953617621, 0.446933635142, 1.84377058751, 0.80197758159, 1.38143442133]
LIMMA_REML_W_PRIOR0 = [1.09387302043, 0.431809385533, 1.91600480641, 0.788908135689,
                       1.40061244999]
# the same weights through lmFit(weights = w) -> contrasts.fit -> eBayes(legacy = TRUE):
# s2.prior, df.prior, and the standard error of feature f0's interaction on days 1..5
LIMMA_WTD_S2_PRIOR = 0.50325047852
LIMMA_WTD_DF_PRIOR = 2.3425864586
LIMMA_WTD_SE_F0 = [2.02636556965, 3.17230595015, 1.56186374675, 2.3681841582, 1.80439431092]


# --------------------------------------------------------------- the weighted mode
def test_weighted_mode_runs_and_records_its_time_point_weights():
    meta = design()
    X = noise(meta, F=400, seed=41)
    r = second_intervention_test(X, meta, *ARGS[:2], *ARGS[2], *ARGS[3], pool_variance="weighted")
    a = second_intervention_test(X, meta, *ARGS[:2], *ARGS[2], *ARGS[3], pool_variance="all")
    assert r.attrs["pool_variance"] == "weighted"
    w = r.attrs["time_point_weights"]
    assert list(w) == list(r.attrs["time_points"])
    v = np.array(list(w.values()))
    assert np.all(np.isfinite(v) & (v > 0))
    assert np.isclose(np.exp(np.mean(np.log(v))), 1.0)       # limma's normalisation, balanced
    fit = r.attrs["time_point_weights_fit"]
    assert fit["method"] == "reml" and fit["status"] == "converged"
    assert fit["n_features"] == 400 and fit["prior_n"] == 10.0
    # same columns as the other rules; the effect (and so its size, direction and time) is not reweighted
    assert list(r.columns) == list(a.columns)
    assert np.allclose(r["max_abs_changed_difference"], a["max_abs_changed_difference"], equal_nan=True)
    assert "time_point_weights" not in a.attrs                       # nothing added to "all"
    # the floor goes through the same rule
    rf = second_intervention_test(X, meta, *ARGS[:2], *ARGS[2], *ARGS[3], pool_variance="weighted", n_perm=5)
    assert set(rf.attrs["floor"]) == {"additive_p95", "floor"}
    assert rf.attrs["time_point_weights"] == w


def test_weighted_mode_tolerates_missing_values():
    meta = design()
    X = noise(meta, F=300, seed=42, day_var=[1, 2, 1, 1, 0.5, 1, 1])
    rng = np.random.default_rng(43)
    X = X.mask(rng.uniform(size=X.shape) < 0.05)
    r = second_intervention_test(X, meta, *ARGS[:2], *ARGS[2], *ARGS[3], pool_variance="weighted")
    v = np.array(list(r.attrs["time_point_weights"].values()))
    assert np.all(np.isfinite(v)) and r.attrs["time_point_weights_fit"]["n_features"] == 300
    assert v[4] > v[1]                                         # quiet day 5 > noisy day 2


def test_weighted_recovers_a_planted_day_factor_and_removes_its_false_calls():
    """What the weighted rule is for: a day factor shared by all features inflates the calls of the pooled rule."""
    meta = design()
    fac = np.array([0.5, 1.0, 2.0, 1.0, 0.7, 3.0, 1.0])
    X = noise(meta, F=2000, seed=44, day_var=fac)
    a = second_intervention_test(X, meta, *ARGS[:2], *ARGS[2], *ARGS[3], pool_variance="all")
    r = second_intervention_test(X, meta, *ARGS[:2], *ARGS[2], *ARGS[3], pool_variance="weighted")
    w = np.array(list(r.attrs["time_point_weights"].values()))
    truth = (1 / fac) / np.exp(np.mean(np.log(1 / fac)))
    assert np.max(np.abs(w / truth - 1)) < 0.05, (w, truth)
    assert changed(a).sum() >= 5                                # "all" is fooled ...
    assert changed(r).sum() <= 1                                # ... the weighted rule is not


def test_weighted_reproduces_all_under_equal_day_variance():
    meta = design()
    X = noise(meta, F=2000, seed=45)
    hit = X.index[:100]
    on = meta.index[(meta.day >= 4) & (meta.dose_str == "High") & (meta.genotype == "KO")]
    X.loc[hit, on] += 3.0
    a = second_intervention_test(X, meta, *ARGS[:2], *ARGS[2], *ARGS[3], pool_variance="all")
    r = second_intervention_test(X, meta, *ARGS[:2], *ARGS[2], *ARGS[3], pool_variance="weighted")
    w = np.array(list(r.attrs["time_point_weights"].values()))
    assert np.max(np.abs(np.log(w))) < 0.05, w
    md, days = _md(meta)
    _, Pa, ia = _interaction(X[md.index], md, days, *ARGS, pool_variance="all", details=True)
    _, Pw, iw = _interaction(X[md.index], md, days, *ARGS, pool_variance="weighted",
                             details=True)
    ratio = iw["se"] / ia["se"]
    assert 0.97 < ratio.min() and ratio.max() < 1.03, (ratio.min(), ratio.max())
    assert np.corrcoef(np.log(Pa.ravel()), np.log(Pw.ravel()))[0, 1] > 0.9995
    assert changed(a).sum() > 20
    assert (changed(a) != changed(r)).sum() <= 3


def test_unit_time_point_weights_are_the_pooled_rule_and_scale_does_not_matter():
    meta = design(T=5)
    X = noise(meta, F=300, seed=46, day_var=[1, 3, 1, 0.5, 1])
    md, days = _md(meta)
    Ea, Pa, ia = _interaction(X[md.index], md, days, *ARGS, pool_variance="all", details=True)
    E1, P1, i1 = _interaction(X[md.index], md, days, *ARGS, pool_variance="weighted",
                              details=True, time_point_weights={d: 1.0 for d in days})
    assert np.array_equal(Ea, E1, equal_nan=True)
    assert np.allclose(P1, Pa, rtol=1e-12, atol=0)
    assert np.allclose(i1["se"], ia["se"], rtol=1e-12, atol=0)
    assert i1["time_point_weights_fit"]["method"] == "given"
    # t is invariant to a common rescaling of the weights; a sequence aligned to days also works
    w = [0.7, 1.9, 0.8, 2.5, 1.1]
    _, Pw = _interaction(X[md.index], md, days, *ARGS, pool_variance="weighted",
                         time_point_weights=w)
    _, Ps = _interaction(X[md.index], md, days, *ARGS, pool_variance="weighted",
                         time_point_weights=[7 * x for x in w])
    assert np.allclose(Pw, Ps, rtol=1e-9, atol=0)
    # The public fit records explicitly supplied weights.
    r = second_intervention_test(X, meta, *ARGS[:2], *ARGS[2], *ARGS[3], pool_variance="weighted", time_point_weights=dict(zip(days, w)))
    assert r.attrs["time_point_weights"] == dict(zip(days, w))
    assert r.attrs["time_point_weights_fit"]["method"] == "given"


def test_time_point_weights_are_validated():
    meta = design(T=4)
    X = noise(meta, F=50, seed=47)
    with pytest.raises(ValueError, match="only to pool_variance='weighted'"):
        second_intervention_test(X, meta, *ARGS[:2], *ARGS[2], *ARGS[3], pool_variance="all", time_point_weights={1: 1, 2: 1, 3: 1, 4: 1})
    with pytest.raises(ValueError, match="finite and positive"):
        second_intervention_test(X, meta, *ARGS[:2], *ARGS[2], *ARGS[3], pool_variance="weighted", time_point_weights={1: 1, 2: -1, 3: 1, 4: 1})
    with pytest.raises(ValueError, match="no weight for time point"):
        second_intervention_test(X, meta, *ARGS[:2], *ARGS[2], *ARGS[3], pool_variance="weighted", time_point_weights={1: 1, 2: 1, 3: 1})


# --------------------------------------------------------------- against limma
def test_reml_time_point_weights_equal_limma_arrayweights():
    X, meta = limma_fixture()
    md, days = _md(meta)
    for prior_n, expected in ((10.0, LIMMA_REML_W), (0.0, LIMMA_REML_W_PRIOR0)):
        _, _, info = _interaction(X[md.index], md, days, *ARGS, pool_variance="weighted",
                                  details=True, weights_prior_n=prior_n)
        w = np.array([info["time_point_weights"][d] for d in days])
        assert np.allclose(w, expected, rtol=1e-8, atol=0), (prior_n, w, expected)
    _, _, info = _interaction(X[md.index], md, days, *ARGS, pool_variance="weighted",
                              details=True)
    assert np.isclose(info["prior"][0], LIMMA_WTD_S2_PRIOR, rtol=1e-8)
    assert np.isclose(info["prior"][1], LIMMA_WTD_DF_PRIOR, rtol=1e-8)
    assert np.allclose(info["se"][0], LIMMA_WTD_SE_F0, rtol=1e-8)


def test_cli_second_accepts_the_weighted_rule(tmp_path, capsys):
    from kudirect.cli import main
    meta = design(T=4)
    X = noise(meta, F=60, seed=50, day_var=[1, 2, 1, 0.5])
    X.to_csv(tmp_path / "X.tsv", sep="\t")
    meta.reset_index().to_csv(tmp_path / "m.tsv", sep="\t", index=False)
    out = tmp_path / "r.tsv"
    assert main(["second", "--matrix", str(tmp_path / "X.tsv"), "--meta", str(tmp_path / "m.tsv"),
                 "--group-col", "dose_str", "--control", "Low", "--intervention", "High",
                 "--second-col", "genotype", "--second-control", "WT", "--second-intervention", "KO", "--n-perm", "2", "--pool-variance", "weighted",
                 "-o", str(out)]) == 0
    assert "time point weights:" in capsys.readouterr().err
    assert len(pd.read_csv(out, sep="\t", index_col=0)) == 60


#
