"""Add the pooled scores of the layer order simulation to the score table of the values."""
from pathlib import Path
import pandas as pd


def append_layerorder_scores(table, marks, root):
    source = Path(root) / 'sim_layer_order/scores.tsv'
    scores = pd.read_csv(source, sep='\t')
    scores = scores[scores.stratum.eq('overall')]
    row = 'Order of one feature between layers'
    result = table[~table.call.eq(row)].copy()
    rows = []
    for (label, method), mark in marks.items():
        if label != row or not mark:
            continue
        rule = 'kuDIRECT layer order thr2576' if method == 'kuDIRECT' else f'{method} first-significant difference'
        for _, s in scores[scores.method.eq(rule)].iterrows():
            rows.append(dict(replicates=int(s.N), call=row, method=method,
                             made=int(s.returned), wrong=int(s.returned-s.correct),
                             targets=int(s.true_targets), precision=100*s.precision,
                             calls_made=100*s.recall, unit='feature pair',
                             units_run=int(s.datasets), units_total=10, partial=s.datasets < 10,
                             mark=mark, score_rule=rule,
                             score_source='sim_layer_order/scores.tsv',
                             precision_ci_lo=100*s.precision_ci_lo,
                             precision_ci_hi=100*s.precision_ci_hi,
                             calls_made_ci_lo=100*s.recall_ci_lo,
                             calls_made_ci_hi=100*s.recall_ci_hi))
    return pd.concat([result, pd.DataFrame(rows)], ignore_index=True)
