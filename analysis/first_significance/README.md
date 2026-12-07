# Timing calls and first-significance dating in simulated data

`run_first_significance.py` simulates two-group time courses with seven days and a change that starts on day 4 in half of
the features. Half of the changing features return to baseline on days 6 and 7, and the others stay changed. Feature
variances are 8 / chi-square(10). Features differ in effect size by design: the step is 1, 2 or 4 times each feature's own
standard deviation. The grid covers 100 and 500 features and 2 to 12, 15, 20 and 30 replicates per group and day, with five
independent data sets for every setting. Seeds are fixed (`20261116 + 10000 * features + 1000 * effect + 100 * repeat + replicates`).

Each data set is analyzed in two ways.

- `kudirect.test_intervention` with its defaults except `order_refine=False` (no order refinement) and `seed` set to the seed of the data set.
  The script counts, among the true changes, the features with a "began in" divergence call and onset call, how many of
  these end on day 4, and how many true transients receive a difference transient or response back to baseline call.
- A first-significance comparator on the same moderated-t model, with Benjamini-Hochberg correction across all features
  separately at each day. A feature is dated at the first day with q < 0.05. The script counts missed day-4 detections,
  later dates, earlier dates and undated features, and compares them with expected counts. The expected counts use the
  non-central t power of each feature at the realized day-specific BH cutoff, the chance of no earlier detection and the
  chance of a later detection. They are an approximation, because the shared variance estimate and the data-dependent
  cutoffs are ignored.

## Run

```
pip install -e .                      # from the repository root (or put src/ on PYTHONPATH)
python analysis/first_significance/run_first_significance.py --out analysis/first_significance/output
```

Options: `--repeats` (data sets per setting, default 5) and `--expect-version` (stop if another package version is
installed). The run takes about one minute on one core.

## Outputs

| file | content |
|---|---|
| `simulation_raw.csv`, `simulation_summary.csv` | kuDIRECT calls per data set and summed over the five data sets (divergence and onset: dated, exact, late; difference transient and response transient calls; screen size and confirmation levels) |
| `first_significance_raw.csv`, `first_significance_summary.csv` | first-significance dating per data set and summed: dated, exact, late, early, undated, missed day-4 detections with their expected counts |
| `supp_table_first_significance.tsv` | Supplementary Table 3: 500 features, observed and expected missed day-4 detections and later dates, and all dated features, per effect size and number of replicates (1,250 true changes per row) |
| `run_metadata.json` | package version, settings and run time |
