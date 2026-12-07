"""Score paired layer-order simulations with dataset-level percentile bootstrap CIs."""
from pathlib import Path
import argparse

import numpy as np
import pandas as pd

from .simulate import ANSWERS

METHODS = {
    "divergence change point difference": "divergence_change_point_answer",
    "first-significant difference": "first_significant_answer",
    "limma first-significant difference": "limma_first_significant_answer",
    "edgeR first-significant difference": "edger_first_significant_answer",
    "DESeq2 first-significant difference": "deseq2_first_significant_answer",
}


def ratio(num, den):
    num, den = np.asarray(num, float), np.asarray(den, float)
    return np.divide(num, den, out=np.full(np.broadcast_shapes(num.shape, den.shape), np.nan), where=den != 0)


def summarize(counts, draws):
    # Resample whole datasets jointly, then pool counts. Never resample features.
    totals = counts.sum(axis=0)
    boot = counts[draws].sum(axis=1)
    estimates = dict(returned=totals[0], correct=totals[1], true_targets=totals[2],
                     precision=float(ratio(totals[1], totals[0])),
                     recall=float(ratio(totals[1], totals[2])))
    metrics = dict(returned=boot[:, 0], precision=ratio(boot[:, 1], boot[:, 0]),
                   recall=ratio(boot[:, 1], boot[:, 2]))
    for name, values in metrics.items():
        finite = values[np.isfinite(values)]
        lo, hi = np.percentile(finite, [2.5, 97.5]) if len(finite) else (np.nan, np.nan)
        estimates.update({f"{name}_ci_lo": lo, f"{name}_ci_hi": hi,
                          f"{name}_bootstrap_valid": len(finite)})
    return estimates


def score(root, allow_incomplete=False):
    rows = []
    n_folders = sorted(root.glob("n[0-9]*"), key=lambda p: int(p.name[1:]))
    if not n_folders:
        raise FileNotFoundError(f"No nN input directories under {root}")
    for folder in n_folders:
        reps = sorted(folder.glob("rep[0-9]*"), key=lambda p: int(p.name[3:]))
        variants = sorted({p.stem.removeprefix("layer_order_")
                           for rep in reps for p in rep.glob("layer_order_*.tsv")})
        methods = {**{f"kuDIRECT layer order {v}": "layer_order_answer" for v in variants}, **METHODS}
        datasets = {method: [] for method in methods}
        if not allow_incomplete and [p.name for p in reps] != [f"rep{k}" for k in range(10)]:
            raise ValueError(f"Expected rep0 through rep9 in {folder}; allow_incomplete=True scores a partial run")
        for rep in reps:
            truth = pd.read_csv(rep / "truth.tsv", sep="\t", index_col=0).fillna({"true_answer": ""})
            sources = [(f"kuDIRECT layer order {v}", "layer_order_answer",
                        rep / f"layer_order_{v}.tsv") for v in variants]
            sources += [(method, col, rep / "paired_feature_times.tsv") for method, col in METHODS.items()]
            cache = {}
            for method, col, path in sources:
                if not path.exists() and allow_incomplete:
                    continue
                if path not in cache:
                    cache[path] = pd.read_csv(path, sep="\t", index_col=0).fillna("")
                result = cache[path]
                if (not result.index.is_unique or not truth.index.is_unique
                        or set(result.index) != set(truth.index)):
                    raise ValueError(f"Pair IDs must match exactly: {path}")
                joined = truth.join(result[[col]])
                bad = set(joined[col]) - set(ANSWERS) - {""}
                if bad:
                    raise ValueError(f"Unknown answers in {path}/{col}: {bad}")
                datasets[method].append(joined)
        strata = [("overall", "all", lambda t: np.ones(len(t), bool))]
        for rho in [0., 0.3, 0.6]:
            strata.append(("rho", str(rho), lambda t, r=rho: np.isclose(t.rho, r)))
        for delay in range(4):
            strata.append(("abs_d", str(delay), lambda t, d=delay: t.d.abs().eq(d).to_numpy()))
        strata.append(("abs_d", "undefined", lambda t: t.d.isna().to_numpy()))
        for method, column in methods.items():
            method_datasets = datasets[method]
            if not method_datasets:
                if allow_incomplete:
                    continue
                raise ValueError(f"No datasets for {method} in {folder}")
            draws = np.random.default_rng(1).integers(0, len(method_datasets), (2000, len(method_datasets)))
            for stratum, value, selector in strata:
                counts = []
                for t in method_datasets:
                    sub = t.loc[selector(t)]
                    returned = sub[column].isin(ANSWERS)
                    target = sub.true_answer.isin(ANSWERS)
                    correct = returned & target & sub[column].eq(sub.true_answer)
                    counts.append([returned.sum(), correct.sum(), target.sum()])
                rows.append(dict(N=int(folder.name[1:]), method=method, stratum=stratum,
                                 value=value, datasets=len(method_datasets), bootstrap_draws=2000,
                                 bootstrap_seed=1, **summarize(np.asarray(counts), draws)))
    scores = pd.DataFrame(rows)
    if scores.empty:
        raise ValueError(f"No completed results under {root}")
    scores.to_csv(root / "scores.tsv", sep="\t", index=False)
    lines = ["# Layer order simulation scores", "",
             "Design: days 1-7; starts 2-7; delays -2,-1,0,1,2,3; 60% steps, "
             "40% bumps lasting 2-3 days (truncated at day 7); rho in {0,0.3,0.6}. Six delay counts "
             "are balanced to within one pair because 1,300 is not divisible by six.", "",
             "Counts are pooled across datasets. Precision counts every returned answer on a null, "
             "single-layer, or mismatched-truth pair as wrong. Recall targets all both-changing pairs, "
             "including zero delay. Undefined ratios are NA.", "",
             "95% percentile CIs resample whole datasets (2,000 draws, seed 1). "
             "Undefined bootstrap ratios are excluded; valid draw counts are in scores.tsv. "
             "A one-dataset smoke run gives degenerate CIs.", "",
             "| N | Method | Returned (95% CI) | Precision (95% CI) | Recall (95% CI) |",
             "|---:|---|---:|---|---|"]
    def fmt(row, name):
        if not np.isfinite(row[name]):
            return "NA"
        return f"{row[name]:.3f} ({row[name+'_ci_lo']:.3f}, {row[name+'_ci_hi']:.3f})"
    for _, row in scores[scores.stratum == "overall"].iterrows():
        lines.append(f"| {row.N} | {row.method} | {fmt(row, 'returned')} | {fmt(row, 'precision')} | {fmt(row, 'recall')} |")
        print(f"N={row.N} {row.method}: returned={int(row.returned)} correct={int(row.correct)} "
              f"targets={int(row.true_targets)} precision={row.precision:.3f} recall={row.recall:.3f}")
    lines += ["", "## Precision by |d|", "",
              "| N | Method | Absolute delay | Precision (95% CI) |", "|---:|---|---:|---|"]
    for _, row in scores[scores.stratum == "abs_d"].iterrows():
        lines.append(f"| {row.N} | {row.method} | {row.value} | {fmt(row, 'precision')} |")
    lines += ["", "scores.tsv also reports precision and recall by residual correlation rho and |d|. "
              "The undefined |d| stratum contains null and single-layer pairs."]
    (root / "scores_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return scores


