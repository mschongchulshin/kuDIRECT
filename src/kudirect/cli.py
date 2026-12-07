# -*- coding: utf-8 -*-
"""Command-line entry points for kuDIRECT."""
import argparse
import os
import sys

import pandas as pd

from . import api, __version__
from .callcols import calls
from .core import _parse_persistence_margin, _check_distinct, _check_columns

# call columns whose strings list time points ("difference at 2, 3, 5"): counted together in the summary
_TIME_LISTS = {"difference_time_call": "difference at ", "changed_difference_time_call": "changed difference at "}


def _read_meta(meta, sample_col):
    """The sample table indexed by --sample-col."""
    m = pd.read_csv(meta, sep="\t")
    if sample_col not in m.columns:
        raise ValueError(f"--sample-col '{sample_col}' is not a column of {meta} (columns: {list(m.columns)[:8]})")
    return m.set_index(sample_col)


def _load(matrix, meta, sample_col):
    X = pd.read_csv(matrix, sep="\t", index_col=0, low_memory=False)
    m = _read_meta(meta, sample_col)
    shared = [c for c in X.columns if c in m.index]
    if len(shared) < 6:
        raise ValueError(f"only {len(shared)} columns of {matrix} are sample ids of {meta} "
                         f"(--sample-col '{sample_col}')")
    return X, m.loc[shared]


def _check_input_files(a):
    """Every input file named on the command line exists; else one line on stderr and exit code 2."""
    for option in ("matrix", "matrix_a", "matrix_b", "pairs", "meta"):
        path = getattr(a, option, None)
        if path is not None and not os.path.isfile(path):
            print(f"kudirect {a.cmd}: input file not found: {path} (--{option.replace('_', '-')})", file=sys.stderr)
            raise SystemExit(2)


def _persistence_margin(text):
    """--persistence-margin: 'none' (the persistence test does not run), a positive number on the data scale, or a margin
    'sd:k', 'peak:f' or 'sd:k&peak:f', checked as test_intervention() checks it."""
    if text.strip().lower() == "none":
        return None
    try:
        value = float(text)
    except ValueError:
        value = text.strip()
    try:
        _parse_persistence_margin(value)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from None
    return value


def _plain(values):
    """Time points as plain Python numbers (numpy scalars print with their type name)."""
    return [v.item() if hasattr(v, "item") else v for v in values]


def call_counts(res):
    """The count of each call of every call column of a result (the values of the paper), as text. The calls that
    list time points ("difference at 2, 3, 5") are counted together as "difference at t"."""
    c = calls(res)
    lines = []
    for col in c.columns:
        s = c[col].astype(str)
        if col in _TIME_LISTS:
            s = s.where(~s.str.startswith(_TIME_LISTS[col]), _TIME_LISTS[col] + "t")
        lines.append(f"  {col}")
        for call, n in s.value_counts().items():
            lines.append(f"      {call:<34} {n:>8}")
    return "\n".join(lines)


def _layer_command(a):
    """`lag`, `lag-change` and `order`."""
    m = _read_meta(a.meta, a.sample_col)
    kw = dict(time_col=a.time_col, fdr=a.fdr, warn_first_time_point=False, batch_col=a.batch_col, subject_col=a.subject_col)
    if a.cmd == "order":
        A = pd.read_csv(a.matrix_a, sep="\t", index_col=0)
        B = pd.read_csv(a.matrix_b, sep="\t", index_col=0)
        pairs = pd.read_csv(a.pairs, sep="\t")
        second = {} if a.second_col is None else dict(second_col=a.second_col, second_control=a.second_control,
                                                      second_intervention=a.second_intervention)
        res = api.test_order_between_layers(A, B, m, pairs, a.group_col, a.control, a.intervention,
                                            time_col=a.time_col, fdr=a.fdr, seed=0 if a.seed is None else a.seed,
                                            batch_col=a.batch_col, subject_col=a.subject_col, n_needed=a.n_needed,
                                            **second)
    else:
        X = pd.read_csv(a.matrix, sep="\t", index_col=0, low_memory=False)

        def first(meta):
            cols = [c for c in X.columns if c in meta.index]
            return api.test_intervention(X[cols], meta.loc[cols], a.group_col, control=a.control,
                                         intervention=a.intervention, **kw)
        if a.cmd == "lag":
            res = api.test_lag_between_layers(first(m), a.reference_layer, n_boot=a.n_boot,
                                              seed=0 if a.seed is None else a.seed, n_needed=a.n_needed)
        else:
            _check_columns(m, second_col=a.second_col)
            _check_distinct(str(a.second_control), str(a.second_intervention),
                            "--second-control and --second-intervention")
            ra = first(m[m[a.second_col].astype(str) == str(a.second_control)])
            rb = first(m[m[a.second_col].astype(str) == str(a.second_intervention)])
            res = api.test_lag_change(ra, rb, a.reference_layer, n_boot=a.n_boot,
                                      seed=20261012 if a.seed is None else a.seed, n_needed=a.n_needed)
    print(call_counts(res), file=sys.stderr)
    res.to_csv(a.out, sep="\t", index=False)
    print(f"\nwrote {a.out}  ({len(res)} rows)", file=sys.stderr)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog="kudirect", description="kuDIRECT calls for designed time courses", allow_abbrev=False)
    ap.add_argument("--version", action="version", version=f"kudirect {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    usage = ("kudirect {} --matrix X.tsv --meta m.tsv --group-col COLUMN --control LEVEL --intervention LEVEL "
             "{}-o OUT.tsv [options]")
    for name in ("first", "second"):
        p = sub.add_parser(
            name, allow_abbrev=False, usage=usage.format(name, "" if name == "first" else
                                     "--second-col COLUMN --second-control LEVEL --second-intervention LEVEL "),
            help="test_intervention(): divergence, change point and persistence tests" if name == "first"
            else "test_second_intervention(): effect modification test")
        p.add_argument("--matrix", required=True, help="TSV, features x samples")
        p.add_argument("--meta", required=True, help="TSV sample table")
        p.add_argument("--group-col", required=True,
                       help="column of the sample table with the group of each sample (required)")
        p.add_argument("--control", required=True, help="the control group, a value of --group-col (required)")
        p.add_argument("--intervention", required=True,
                       help="the intervention group, a value of --group-col (required)")
        if name == "second":
            p.add_argument("--second-col", required=True,
                           help="column of the sample table with the two levels, second control and second "
                                "intervention (required)")
            p.add_argument("--second-control", required=True,
                           help="the second control, the level of --second-col that is the reference for the "
                                "change of the difference (required)")
            p.add_argument("--second-intervention", required=True,
                           help="the second intervention, the other level of --second-col (required)")
        p.add_argument("-o", "--out", required=True, help="TSV to write: the table of the result with the call columns")
        p.add_argument("--sample-col", default="sample_id")
        p.add_argument("--time-col", default="day")
        p.add_argument("--label-col", default=None,
                       help="column of the matrix (not of the sample table) with a label of each feature, for "
                            "example the gene symbol; returned as the first column `label`")
        p.add_argument("--fdr", type=float, default=0.05)
        p.add_argument("--pool-variance", choices=["all", "per_time_point", "weighted"], default=None,
                       help="residual variance model: all (default, pooled over time), weighted by time point, or "
                            "per time point; weighted and per_time_point are not available with batch/subject columns")
        p.add_argument("--batch-col", default=None,
                       help="column of the sample table with the batch of each sample: the model with one "
                            "coefficient per cell (group x time) plus batch dummies, as limma ~ 0 + group:time + batch")
        p.add_argument("--subject-col", default=None,
                       help="column of the sample table with the subject (participant, animal, plant) of each sample "
                            "for designs in which the same subject is sampled at several time points")
        p.add_argument("--n-needed", action="store_true",
                       help="append the replicates needed for unresolved calls")
        if name == "first":
            p.add_argument("--order-refine", action=argparse.BooleanOptionalAction, default=True,
                           help="independent refinement of candidate order probabilities (default on)")
            p.add_argument("--retain-samples", action=argparse.BooleanOptionalAction, default=True,
                           help="retain sample context in memory for lag resampling (TSV does not retain attrs)")
            p.add_argument("--min-reps", type=int, default=2)
            p.add_argument("--screen", choices=["f", "simes", "simes_f", "union"], default="f",
                           help="screen of the divergence test: the moderated F (default), "
                                "Simes, their Cauchy combination, or the uncontrolled any-time-point union")
            p.add_argument("--baseline-variance", choices=["own", "pooled"], default="own",
                           help="variance for the own-baseline families: each group's own cells "
                                "(default) or pooled over both groups")
            # the persistence options of test_intervention()
            p.add_argument("--persistence-margin", type=_persistence_margin, default="sd:2&peak:0.5", metavar="MARGIN",
                           help="margin of the persistence test: 'sd:k', 'peak:f' or 'sd:k&peak:f' (default "
                                "sd:2&peak:0.5), a positive number on the data scale, or 'none' (the persistence "
                                "test does not run: difference_persistence_call reads 'not tested' for a feature "
                                "with the call 'divergence' and 'divergence not significant' for the others, and "
                                "the two response persistence columns read 'not tested' for every feature)")
            p.add_argument("--persistence-tail", choices=["mean", "each", "last"], default="mean",
                           help="tail of the persistence test: the precision-weighted mean of the last two usable "
                                "time points (default), each of the two, or the last usable time point alone")
            p.add_argument("--persistence-peak", choices=["bound", "se"], default="bound",
                           help="peak part of the margin: f times a simultaneous confidence bound on the largest "
                                "value before the tail (default) or that value shrunk or inflated by one standard "
                                "error")
            p.add_argument("--margin-test", choices=["noncentral", "shifted"], default="noncentral",
                           help="test of the tail against a margin in SD units: the noncentral t (default) or the "
                                "shifted central t")
            p.add_argument("--tail-covariance", choices=["shared", "independent"], default="shared",
                           help="variance of the pooled tail of a group against its first time point: with the "
                                "covariance of the shared mean of the first time point (default) or as independent "
                                "values")
            p.add_argument("--baseline-sd", choices=["own", "pooled"], default="own",
                           help="SD part of the margin of the response persistence: the group's own posterior SD "
                                "(default) or the pooled SD")
            p.add_argument("--time-variance", choices=["anchored", "pooled"], default=None,
                           help="variance of the tests of the difference at one time point (time points with a difference, "
                                "pre-existing difference): the variance of the time point anchored to the feature's "
                                "variance at the other time points (default with --pool-variance all) or the "
                                "variance pooled over the time points; the screen keeps the pooled variance")
        else:
            p.add_argument("--n-perm", type=int, default=0,
                           help="null draws for the descriptive null floor in result metadata "
                                "(default 0; the calls do not use the floor; unavailable with --batch-col)")
            p.add_argument("--null", choices=["additive", "label_swap"], default="additive",
                           help="the additive null, the projection onto no changed difference (default), or the "
                                "label-swap null")
            p.add_argument("--seed", type=int, default=0)

    for name, helptext in (("lag", "test_lag_between_layers(): lag of each layer behind a reference layer"),
                           ("lag-change", "test_lag_change(): change of the lag by a second intervention"),
                           ("order", "test_order_between_layers(): order of one feature between two layers")):
        p = sub.add_parser(name, help=helptext, allow_abbrev=False)
        if name == "order":
            p.add_argument("--matrix-a", required=True, help="TSV, features x samples of layer A")
            p.add_argument("--matrix-b", required=True, help="TSV, features x samples of layer B (same sample ids)")
            p.add_argument("--pairs", required=True, help="TSV with the columns a and b (one pair per row)")
        else:
            p.add_argument("--matrix", required=True, help="TSV, joint matrix with rows named layer:feature")
            p.add_argument("--reference-layer", required=True)
            p.add_argument("--n-boot", type=int, default=300 if name == "lag" else 2000)
        p.add_argument("--meta", required=True)
        p.add_argument("--group-col", required=True)
        p.add_argument("--control", required=True)
        p.add_argument("--intervention", required=True)
        if name != "lag":
            p.add_argument("--second-col", default=None, required=name == "lag-change")
            p.add_argument("--second-control", default=None, required=name == "lag-change")
            p.add_argument("--second-intervention", default=None, required=name == "lag-change")
        p.add_argument("-o", "--out", required=True)
        p.add_argument("--sample-col", default="sample_id")
        p.add_argument("--time-col", default="day")
        p.add_argument("--fdr", type=float, default=0.05)
        p.add_argument("--seed", type=int, default=None)
        p.add_argument("--subject-col", default=None)
        p.add_argument("--batch-col", default=None)
        p.add_argument("--n-needed", action="store_true", help="append the replicates needed for unresolved calls")

    a = ap.parse_args(argv)
    _check_input_files(a)
    try:
        return _command(a)
    except ValueError as e:                     # an input the functions do not accept: one line, exit code 2
        ap.exit(2, f"kudirect {a.cmd}: error: {e}\n")


def _command(a):
    """Run the command of the parsed arguments `a`."""
    if a.cmd in ("lag", "lag-change", "order"):
        return _layer_command(a)

    if a.cmd == "first":
        X, m = _load(a.matrix, a.meta, a.sample_col)
        res = api.test_intervention(X, m, a.group_col, control=a.control, intervention=a.intervention,
                                    time_col=a.time_col,
                   label_col=a.label_col, min_reps=a.min_reps, fdr=a.fdr, screen=a.screen,
                   baseline_variance=a.baseline_variance, batch_col=a.batch_col, persistence_margin=a.persistence_margin,
                   persistence_tail=a.persistence_tail, persistence_peak=a.persistence_peak, margin_test=a.margin_test,
                   tail_covariance=a.tail_covariance, baseline_sd=a.baseline_sd, subject_col=a.subject_col,
                   pool_variance=a.pool_variance, time_variance=a.time_variance, order_refine=a.order_refine,
                   retain_samples=a.retain_samples,
                   n_needed=a.n_needed)
        print(f"  contrast: {res.attrs.get('contrast')}   time points: {_plain(res.attrs.get('time_points'))}   "
              f"samples: {res.attrs.get('n_samples')}   features: {len(res)}", file=sys.stderr)
        print(call_counts(res), file=sys.stderr)
        if a.screen == "union":
            print("\n  WARNING: screen='union' is the any-time-point rule and is NOT FDR-controlled. It is "
                  "provided for comparison only.", file=sys.stderr)
    else:
        X, m = _load(a.matrix, a.meta, a.sample_col)
        res = api.test_second_intervention(X, m, a.group_col, a.second_col, a.control, a.intervention,
                                           a.second_control, a.second_intervention,
                    time_col=a.time_col, label_col=a.label_col, fdr=a.fdr,
                    n_perm=a.n_perm, seed=a.seed, null=a.null,
                    pool_variance=a.pool_variance, batch_col=a.batch_col, subject_col=a.subject_col,
                    n_needed=a.n_needed)
        print(f"  contrast: {res.attrs['contrast']}", file=sys.stderr)
        print(f"  time points: {_plain(res.attrs['time_points'])}   samples: {res.attrs['n_samples']}   "
              f"features: {len(res)}", file=sys.stderr)
        if "time_point_weights" in res.attrs:
            print("  time point weights: " + "  ".join(f"{t}: {w:.4f}" for t, w in
                                                 res.attrs["time_point_weights"].items()),
                  file=sys.stderr)
        print(call_counts(res), file=sys.stderr)
    print(f"  pool_variance: {res.attrs['pool_variance']}", file=sys.stderr)
    res.to_csv(a.out, sep="\t", index_label="feature")
    print(f"\nwrote {a.out}  ({len(res)} features)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
