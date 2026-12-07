# Timing values on the real data of the paper: runs of the other two drivers

`run_heldout.py --steps timing` writes the table of the timing values that kuDIRECT returned on every real data set of
the paper (`<out>/additional/timing_values.tsv`): diverging features, divergence
times at or before t1, in (t1, t2] and later, onset times, and the order of onset and divergence with 200 and with
2,000 bootstrap draws. The rows of the held-out data sets (analyzed halves, all replicates, mock comparisons) come
from the outputs of `run_heldout.py` itself. The rows of the published-claims contrasts and of the influenza
experiment need the first analyses of those two drivers at both numbers of draws. The scripts of this folder make them.

| script | what it runs | inputs |
|---|---|---|
| `claims_runs.py <n_boot> <out> <matrices> <annotations>` | `analysis/claims/run_claims.py` with its default settings (n_boot 200) or with `n_boot` 2,000 for the first analysis of each contrast; run with `--no-base-rates` and without `--first-significance`, so the output folder has no base-rate columns and no `first_significance_*.tsv` files | the series matrices and platform annotations that `analysis/claims/README.md` names |
| `claims_verdicts_by_draws.py <out 200> <out 2,000> <table.tsv>` | compares the verdicts of the claim tests and of the claims between the two runs | the two output folders of `claims_runs.py` |
| `influenza_runs.py <B> <out> <job> <data>` | the first analyses of the influenza experiment (job `sep:<layer>` for the two genotypes of a layer, or `joint`) with the loader, the joint matrix, the settings and the drop of constant features of `analysis/influenza/steps/fit_omics_layers.py`, for B = 200 and B = 2,000; 16 jobs | the processed data of the influenza experiment (`analysis/influenza/README.md`) |

Then:

```
python analysis/heldout/run_heldout.py --geo-dir data/geo --out analysis/heldout/output --steps timing \
       --claims-b200 <out 200>/runs --claims-b2000 <out 2,000>/runs \
       --influenza-b <out of influenza_runs.py> --influenza-run <folder atlas/ of an output folder of run_influenza.py>
```

The table checks that the influenza analyses run at B = 200 with the calls of the run folder (`timing_checks.tsv` lists the differing call cells),
and reads the layer order, lag and lag change calls from that folder. With 2,000 draws only the Monte Carlo floor of
the order test and the bootstrap of the time values change.

B controls the initial draws and descriptive intervals. Candidate order probabilities use independent refinement. Lag tests resample samples.
