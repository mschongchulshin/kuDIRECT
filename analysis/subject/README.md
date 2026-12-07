# Repeated measures: the subject term (`subject_col`)

Supplementary Tables 6 and 7 use `--sizes 3,4`.

`participant_mock.py` checks `subject_col` of `kudirect.test_intervention` in two ways. In both, every call that is made
is a false positive, because the data hold no difference between the groups.

**Participant-level mock comparisons (real data).** The placebo participants of three vaccine studies (GSE124533
CRC305A, GSE124533 CRC305C and GSE124689) all received the same treatment. Every division of them into two groups of three
participants, with all time points of a participant in the same group, is analyzed with `test_intervention` once without
and once with `subject_col`. The three studies give 280, 280 and 10 divisions, 570 in all. With `--sizes 3,4` the
divisions into two groups of four are added (35 for each of the two GSE124533 studies; GSE124689 has six placebo
participants and is left out). For each value the driver counts the divisions with at least one false positive and the false
calls in all divisions.

**Simulated repeated measures.** Two groups, six time points, 3, 6 or 30 subjects per group, each subject measured at every
time point and in one group only, 1,000 features. A stable subject effect makes up 0, 30, 60 or 90% of the variance on
average (12 cells). Each cell has 40 data sets without any effect (the share of them with a false positive is counted) and 20
data sets in which 5% of the features of each of four types carry an effect (sustained divergence, transient divergence,
constant difference, response in both groups with a further change in the intervention group; the share of false positives among all
calls and the power are counted). Every data set is analyzed without and with `subject_col`.

## Run

```
pip install -e .                      # from the repository root (or put src/ on PYTHONPATH)
python analysis/subject/participant_mock.py --geo-dir data/geo --out analysis/subject/output --workers 8 --sizes 3,4
```

`--geo-dir` holds the series matrices of GSE124533 and GSE124689 (found as `DIR/<GSE>_series_matrix.txt.gz`,
`DIR/<GSE>/<GSE>_series_matrix.txt.gz` or `DIR/_field/<GSE>/<GSE>_series_matrix.txt.gz`). They are two of the files listed in
`analysis/heldout/README.md` (with their SHA-256) and are not in the repository. The samples, their placebo participants
and their time points are read from `analysis/heldout/inputs/designs`, and the data are prepared exactly as in the
held-out analysis (log2 transform for raw-scale data, only the features without a missing value kept, then the 1,000
features of largest variance over all samples of the study). No R is needed.

`--parts participant` or `--parts simulation` runs one part. `--null-sets` and `--signal-sets` change the number of
simulated data sets per cell (defaults 40 and 20). `--require-version X.Y.Z` stops the run when another version of
kudirect is imported.

Seeds: the divisions of a study are numbered in the order of the sorted participant labels, and division k is analyzed
with `seed = k mod 20`, 200 bootstrap draws and the other settings of the held-out driver (`confirm="stagewise"`,
`timing="change_point"`, `min_reps=2`). Simulated data set j of cell number c (cells ordered by subjects per group, then
by subject share) uses the random seed 1000 c + j without an effect and 1000 c + 500 + j with effects, and
`test_intervention` is run with `seed=0` and the package defaults.

## Outputs (in `--out/tables`)

| file | content |
|---|---|
| `participant_runs.tsv` | one row per division and analysis: group size, study, division, seed, number of calls of every value |
| `participant_summary.tsv` | per group size, analysis, study (and all studies) and value: divisions with a false positive, share and Wilson interval, false positives, largest and median number in one division, false positives per feature (or per feature and time point) |
| `participant_table.tsv` | the summary over all studies in one table: per value and group size, the divisions with a false positive, their share (%) and the false positives, without and with `subject_col` |
| `simulation_runs.tsv` | one row per data set, analysis and value: calls, false positives, right calls, true calls |
| `simulation_summary.tsv` | per cell, analysis and value: data sets without an effect with a false positive (share, Wilson interval), false share of calls, power |
| `simulation_table.tsv` | per value: the largest share over the 12 cells of data sets with a false positive and of false positives among calls, and the power at 3, 6 and 30 subjects per group without a subject effect, without and with `subject_col` |

The nine values are the divergence at any time point, the time points with a difference, the pre-existing difference, the
divergence time, the onset time, the order of onset and divergence (any of its three calls), the transient or persistent
difference, and the return to baseline or sustained response of the intervention group and of the control group. `participant_mock.log`
and `run_info.json` record the package version and the run time.

## Runtime

About 3 minutes with 8 workers on a 32-core Windows 11 machine: reading the two series matrices 35 s, the 640 divisions
(570 of three against three and 70 of four against four, each analyzed twice) 68 s, the 720 simulated data sets (each
analyzed twice) 92 s.
