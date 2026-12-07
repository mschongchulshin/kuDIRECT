# Null simulations with a batch effect (Supplementary Fig. 6)

`sim_null.py` simulates null data sets (two groups, six time points, three replicates, 1,000 features, no intervention effect and no
time effect; `simlib.py`) in which a second batch holds samples of one group more than of the other, for six batch effect sizes, and
analyses each data set with `kudirect.test_intervention` without and with `batch_col`. `batch_null_figure_data.py` counts, for the layout of
Supplementary Fig. 6 (`aligned`), the data sets with at least one divergence call and writes `batch_null_figure_data.tsv`, the numbers of
Supplementary Fig. 6.

`sim_null_runs.tsv` records the runs used in the figure (4,800 rows, SHA-256 `9bf43cf257deac3edbc8841adcb14ea5215dcc5dfc9baffd3f7b249a50431ded`): one row per layout, batch effect size, data
set and analysis, with the seed, whether any feature had a divergence or pre-existing call, their numbers, the smallest screen q and an
error text (empty).

```
python sim_null.py 8          # 8 worker processes; skips the data sets already in sim_null_runs.tsv
python batch_null_figure_data.py
```
