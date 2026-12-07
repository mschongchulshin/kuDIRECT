# Tests of published timing claims

The analysis uses pooled variance across time and independent order refinement. Tests at a single time point use
anchored variance. The composite set-order test passes through the first-intervention fit's variance model and batch
column. The registered persistence settings and the other sensitivity settings can be run separately.

`run_claims.py` reruns every test of a published timing claim in the paper (Fig. 4, Supplementary Fig. 4 and
Supplementary Table 4) with the package defaults of `kudirect.test_intervention()`, under the scoring protocol
`inputs/PROTOCOL_v2_final.md` (its SHA-256 is checked against `inputs/PROTOCOL_v2_final.sha256` and the registry at
start).

## Inputs in this folder

| file | content |
|---|---|
| `inputs/registry.json`, `registry.tsv` | the claim registry: every claim row, its assertions, and per assertion a test, not testable (with the reason) or excluded (with the rule); the table is the same content, one row per assertion |
| `inputs/first_run/registry.json`, `registry.tsv` | the registry of the first run of the protocol (option `--first-run`) |
| `inputs/PROTOCOL_RECORD.md` | what the protocol hash covers and when it was written, the two runs, the SHA-256 of the registry of each run and of the readings. The counts in it are those of the runs of 2026-11; the counts of a run made with the current package are in `counts.tsv` of its output |
| `inputs/readings_v2.md` | the readings of the protocol where the protocol text leaves a choice, among them the time points a test reads under amendment (d) |
| `inputs/protocol_decisions.md`, `inputs/claim_testability.tsv` | the decisions and the claim table that the protocol and the registry cite |
| `inputs/input_hashes.tsv` | SHA-256 of every file of `inputs/` |
| `inputs/designs/*.tsv`, `_index.tsv` | the per-sample design of each contrast (group, time, sample unit, batch or block, the arrays used) |
| `inputs/sentences.tsv` | the cited sentences with their place in the paper and SHA-256 |
| `inputs/value_transforms.tsv` | the scale of the deposited values and the transform applied per series |
| `inputs/probe_candidates.tsv`, `inputs/annotation_files.tsv` | records: probe sets of every gene, the platform files used |

The field `submitted_test` of `inputs/registry.json` records the test of the submitted version of the paper and names its items
by the numbering of that version: Supplementary Table 2 there is Supplementary Table 4 of the paper, and Supplementary Fig. 2
there is Supplementary Fig. 4. The deposited registries differ from the registries the two runs read only in text fields
(`inputs/PROTOCOL_RECORD.md`); a run records the SHA-256 of the registry it read in `output/run_info.json`.
`inputs/PROTOCOL_RECORD.md` and `inputs/readings_v2.md` name the driver `run_claims_v2.py`; the driver is `run_claims.py`.

## GEO files (not in the repository)

Put the series matrices in `data/matrices/` (or give `--matrices DIR`; a matrix is found as `DIR/<GSE>_series_matrix.txt.gz`,
`DIR/<GSE>/<GSE>_series_matrix.txt.gz` or `DIR/_field/<GSE>/<GSE>_series_matrix.txt.gz`) and the platform files in
`data/annot/` (or `--annot DIR`). The tables give the size and SHA-256 of the copies the paper used.

| series matrix | bytes | SHA-256 |
|---|---|---|
| `GSE72076_series_matrix.txt.gz` | 4,374,682 | `fa19416ab97933877cd745f564d6e8cf5a10eb29243e6a1596debdff88621e4f` |
| `GSE60684_series_matrix.txt.gz` | 40,509,413 | `c1ecea2a0fb6e7111a509d1fabd5987cfb184e5ca6e68523e97d1c3ad0d86010` |
| `GSE2413_series_matrix.txt.gz` | 3,439,394 | `529a9c4e8e89059f85370ca05e90957763444087f27c34ae7263da6188b47163` |
| `GSE4514_series_matrix.txt.gz` | 3,524,078 | `8367bf88658bf32a9e075c743e0b318e0e76280da568bd86e00954ba2d9e57e5` |
| `GSE21659_series_matrix.txt.gz` | 4,633,775 | `e864c9063963cd33fce1cfda4149b2cf4466f3c589edb76f955b7419564e2d21` |
| `GSE45042_series_matrix.txt.gz` | 5,973,532 | `9b78f55d9df88ee9aa1cee0c440c952d8b5ba617d92ce47bc171b5e52c9810cb` |
| `GSE89483_series_matrix.txt.gz` | 248,678 | `4745c97c478c7f84b08ea141d02d7c7c90d65071381f458f70197aa9fddcd8fb` |
| `GSE72517_series_matrix.txt.gz` | 56,729,908 | `c2d7d99c1d9b00db07d08b93b9c299d96f086add65034380555d3b8640c1c295` |
| `GSE10032_series_matrix.txt.gz` | 5,798,673 | `302218c6eb7a3306cfb7955bbc4c8b3fd40139528210280a3d42bfbc15abd1af` |
| `GSE34716_series_matrix.txt.gz` | 24,607,511 | `8122a6995bb16fb51e85885b903f9a26d8471eade6b43e92e9179648d92abd7f` |

| platform file | platform | used by | bytes | SHA-256 |
|---|---|---|---|---|
| `GPL1355.annot.gz` | GPL1355 | GSE72076, GSE4514 | 5,714,896 | `959b0339252170160d81d1e4a218c706910d0deef9caf0ef583e57291c316d08` |
| `GPL1261.annot.gz` | GPL1261 | GSE60684, GSE72517 | 8,389,179 | `394c103cf4ca99500d06369e4fb2b9b9bffc2c10fd3cbeb0b0d64c51c3fc95f8` |
| `GPL339.annot.gz` | GPL339 | GSE2413 | 5,130,293 | `a097185b03ce8bbc3f2757e9c2865438380132a7425777af1879e228bf1d9d9c` |
| `GPL6480.annot.gz` | GPL6480 | GSE45042 (and GSE28166, excluded row 18) | 7,380,104 | `aacec81b2d95f183f0827b43e769388a92917811b81920c13ecc8fe148c5a3ab` |
| `GPL890.annot.gz` | GPL890 | GSE10032 | 4,252,052 | `70ff65ad5f2cbde5fd8f0bb6f4ad983b0586012f53d91fd5b28f980c9dfc63d7` |
| `GPL10116.soft.txt` | GPL10116 | GSE21659 | 5,062,148 | `11e6afcfbe790fe808638c18f9274831d733a4b8a036f4c3044ae5446e1b1692` |
| `GPL14688.soft.txt` | GPL14688 | GSE34716 | 18,913,348 | `918532128afc1edeccc39ecb7ad2a9f0866375b3e20dc81f81c9ae9428fbb95b` |
| `GPL22634.soft.txt` | GPL22634 | GSE89483 | 59,198 | `cfb1ea64561d88026b6e51675b9886d1c583a7e19739ac64c7375bbf158c6dda` |

## Run

```
pip install -e .                      # from the repository root
python analysis/claims/run_claims.py --first-significance  # package defaults, protocol probe rule (the paper)
python analysis/claims/run_claims.py --settings registered --out analysis/claims/output/sens_registered
python analysis/claims/run_claims.py --probe-rule minq --out analysis/claims/output/sens_minq
python analysis/claims/run_claims.py --settings registered --probe-rule minq --out analysis/claims/output/sens_registered_minq
python analysis/claims/run_claims.py --settings last_time_point --out analysis/claims/output/sens_last_time_point
python analysis/claims/compare_sensitivity.py

python analysis/claims/run_claims.py --first-run --first-significance      # the first run, into output/first_run
python analysis/claims/run_claims.py --first-run --settings registered --out analysis/claims/output/first_run/sens_registered
python analysis/claims/run_claims.py --first-run --probe-rule minq --out analysis/claims/output/first_run/sens_minq
python analysis/claims/run_claims.py --first-run --settings registered --probe-rule minq --out analysis/claims/output/first_run/sens_registered_minq
python analysis/claims/run_claims.py --first-run --settings last_time_point --out analysis/claims/output/first_run/sens_last_time_point
python analysis/claims/compare_sensitivity.py analysis/claims/output/first_run
python analysis/claims/compare_runs.py                        # the two runs side by side
```

The main run takes about two minutes on one core. Outputs in `output/`: `tests.tsv` (one row per assertion: the test,
its verdict and the values it reads), `claims.tsv` and `papers.tsv` (claim and paper verdicts), `counts.tsv`,
`dataset_summary.tsv`, `probes_all.tsv`, `run_info.json` (package files, inputs and GEO files with SHA-256), and in
`runs/` the full result of `test_intervention()` for each contrast, and `not_testable_calls.tsv` (the calls of every
not testable assertion; a set assertion has one line per named member). `compare_sensitivity.py` writes the verdict of
every test under the sensitivity runs (`sensitivity.tsv`, `sensitivity_counts.tsv`).

## Protocol departure

The protocol was written after some results had been seen. Seven tests were declared not testable after the initial results were examined (`inputs/PROTOCOL_RECORD.md`; the counts of verdicts there are those of the runs of 2026-11). `--first-run` reads the registry of the first run, which
counted seven tests that reading 1 of `inputs/readings_v2.md` later made not testable, and reproduces it: 82 tests with
2 Contradicted, against 75 tests with none in the run of the paper. `compare_runs.py` writes `runs_compared.tsv` (status
and verdict of every assertion in each run), `runs_compared_claims.tsv` and `runs_compared_counts.tsv`.

Use `project_claims.py --tests analysis/claims/output/tests.tsv` to calculate the number of replicates needed per
group and time point. The script writes the projected sample sizes and the observed design and test quantities.

## First significance

`--first-significance` also writes the verdict of every test under a per-time-point moderated t test with
Benjamini-Hochberg across the features of the contrast at each time point (q < 0.05), in a binary reading (a change is
present or absent at the claimed times) and a dating reading (the change is dated at its first significant time
point); the rule is the constant `FIRST_SIGNIFICANCE` of the driver and is copied into `run_info.json`. Files:
`first_significance_tests.tsv`, `first_significance_claims.tsv`, `first_significance_papers.tsv`,
`first_significance_counts.tsv` and `first_significance_datasets.tsv` (per contrast: diverging features, certified
divergence and onset intervals, first significant time points). The other outputs do not depend on the option.

## Checks of GSE21659 and of unrecorded batches (`checks/`)

```
python analysis/claims/checks/gse21659_spikein.py                 # external spike-in controls by strain, time and slide
python analysis/claims/checks/gse21659_response_base_rate.py      # calls of the return rule over all features (first run)
python analysis/claims/checks/gse21659_response_base_rate.py --run analysis/claims/output/first_run/sens_last_time_point --label "last time point alone"
python analysis/claims/checks/unrecorded_batches.py               # GSE2413 array blocks, GSE72076 arrays by time
Rscript analysis/claims/checks/gse21659_random_slide.R <GSE21659_series_matrix.txt.gz> <GPL10116.soft.txt> analysis/claims/inputs/designs/GSE21659__SI_vs_WT.tsv analysis/claims/output/checks
```

The Python checks write into `output/checks`. The R script needs R with the Bioconductor package limma; it repeats the
return tests of the self-incompatible strain with the slide as a random effect.
