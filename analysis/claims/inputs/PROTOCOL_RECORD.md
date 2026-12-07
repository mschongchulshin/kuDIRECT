# Record of the scoring protocol, the registry and the two runs

Written on 2026-11-15. Every hash below is the SHA-256 of the file named, computed on that date.

## What the protocol hash covers

`PROTOCOL_v2_final.md` holds the rules: which assertions are eligible, how the data are handled, how a sentence is read,
which call decides each verdict, and the amendments (a) to (f). Its SHA-256 is
`b4538e8b3b07058ba0ac601bda9c5ed7de7a39aa366c7ed9143f687e0a84ccbb`.
The file and its hash were written on 2026-11-10 at 20:06, before the first run (2026-11-10, 21:32). The driver checks
the hash at every start.

The hash does not cover the claim registry (`registry.json`: the assertions, their forms, times, probe sets and the
status of each assertion), the readings (`readings_v2.md`) or the decisions that the registry cites
(`protocol_decisions.md`). Of the 215 statuses of the registry, the hashed text itself fixes one (N011, Menon et
al., amendment d).

The protocol was written during the revision, after audits of the first analysis. Those audits had previewed some
outcomes, as the protocol text says. Among them, an audit written before the protocol was hashed had stated that the
persistence test called the own responses of Pa_1_16130 and Pa_2_6830 in the self-incompatible strain sustained.

## The two runs

Two documents written before the first run disagreed on the four return tests of Bidard et al. (T061, T063, T065,
T067) and the three start tests of Menachery et al. (T068, T069, T070). Amendment (d) of the hashed protocol makes a
test not testable when the two groups were processed in different recorded batches at the time points the test reads,
and by its words it covers these seven tests. The reading decision 1.4 (`protocol_decisions.md`), which was not hashed,
included the return tests of Bidard et al. The registry built before the first run recorded the disagreement in the
field `batch_check` of the seven tests and kept them as tests.

First run (2026-11-10, registry `first_run/registry.json`): 82 tests, 43 Consistent, 2 Contradicted, 11 Effect not dated, 9 Undetermined, 17 Divergence not significant;
claims 13 supported, 2 contradicted, 6 the data cannot decide;
papers 6 supported, 1 contradicted, 3 the data cannot decide.
T061 and T065 were Contradicted (response sustained).

On 2026-11-11, after the outcome of the first run was known, the disagreement was resolved for amendment (d): reading
1 of `readings_v2.md` was written and the seven tests became not testable. 21 cells of the registry changed
(the fields batch_check, reason, status of T061, T063, T065, T067, T068, T069, T070); no other cell did.

Run of the paper (registry `registry.json`): 75 tests, 43 Consistent, 0 Contradicted, 8 Effect not dated, 7 Undetermined, 17 Divergence not significant;
claims 15 supported, 0 contradicted, 5 the data cannot decide;
papers 7 supported, 0 contradicted, 2 the data cannot decide.

Both runs are reproduced by `run_claims_v2.py` (the first with `--first-run`). The tests that the two runs share have
the same verdict in both.

## Hashes of the registry and the readings

| file | SHA-256 | state |
|---|---|---|
| registry of the first run, as the first run read it | `7dbcd7b9aadecc906a6aabd47aad622dc0f761b47d0105aed3553a2e45e95b5d` | written 2026-11-10 20:41 |
| registry of the paper, as the run of the paper read it | `f3a3e16cc3522ee0628be9c53211b72101c376bb59516ee913f553bc2c010ccf` | written 2026-11-11 04:41 |
| `first_run/registry.json` (deposited) | `651c97e962444f205d1f729c5baeaa70f1dd764e07dea04a5107f4f0097a20cf` | 2026-11-15 |
| `registry.json` (deposited) | `45f58eaba33fb3fb513e2d68897f9b5a281a0530a8b4b42a04f32695cad6f9b4` | 2026-11-15 |
| `readings_v2.md` | `10ac0f73bbf28776addcae2111feb631f6abea0b956584f5d691792a735a3e3a` | last changed 2026-11-11 05:05; unchanged since |

The deposited registries differ from the registries the runs read only in text: labels of working records of the
revision were removed from the fields notes, reason, the sources of the probe sets, submitted_test and the note on the
first time point, and the identifiers in source_specs were emptied. Status, form, times, direction, probe sets, claim
rows and sentences are the same, and the driver gives the same verdict, calls and numbers for every assertion with
either copy. `input_hashes.tsv` lists the SHA-256 of every deposited input.

## Corrections of statements in the inputs

- The protocol text says that its hash is written to `PROTOCOL_v2.sha256`. The file is `PROTOCOL_v2_final.sha256`. The
  sentence was carried over from the draft of the protocol, and the protocol text is not changed because a change
  would change its hash.
- Both registries carry `"built": "2026-11-10"`. The registry of the paper was updated on 2026-11-11 (reading 1). The
  deposited copy records this in the fields `updated` and `update_note`.

## Files that the protocol and the registry cite

| cited as | deposited as |
|---|---|
| `out/_qa/R4_claim_testability.tsv` (protocol section 1) | `claim_testability.tsv` (77 claim rows of 39 papers, written 2026-11-06) |
| `DECISIONS.md 1.2`, `1.4`, `1.5` | `protocol_decisions.md` |

The designs and audits of the first analysis that the protocol mentions and the logs of the runs are working records
of the revision and are not deposited.
