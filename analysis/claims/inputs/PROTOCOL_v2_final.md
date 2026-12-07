# Scoring protocol v2 for the published-claim tests (revision 2026-11-10)

Status: fixed before the v2 rerun. The SHA-256 of this file is written to `PROTOCOL_v2.sha256` before the runner is
executed, and the runner records the hash in its output. Written in response to Reviewer 2 (M1, M2, M7, M8) after the
phase-1 audits; the audits previewed some outcomes, so the paper states that the protocol was written during the revision.

## 1. Which claims are tested (eligibility)
A timing claim of a published paper is tested when all of the following hold. Every claim row of the testability table
(`out/_qa/R4_claim_testability.tsv`) is classified by these rules, and the rule that removes a row is reported.
- E1 Data. The paper's deposited time course (the GEO series linked to the paper, with its SuperSeries or SubSeries) holds
  the intervention group and a control group of the system the claim is about.
- E2 Groups on separate arrays. Each sample measures one group (single-channel arrays, sequencing, or two-colour arrays
  against a common reference). Direct-comparison two-colour designs, in which the intervention and the control are
  hybridized together, are not eligible.
- E3 Replicates. At least two biological replicates per group and time point on a time grid shared by both groups, with at
  least three shared time points. Technical replicate arrays of one animal are averaged first.
- E4 Gene. The sentence (or the figure or table the sentence cites) names the gene, and the platform has a probe for it in
  the GEO platform annotation or in the source paper's own table.
- E5 Form. The assertion has one of the forms of section 3.
Rows of the eleven tested papers and rows of dropped papers are classified by the same rules.

## 2. Data handling
- Values: the deposited processed values on the log2 scale. A series whose deposited values are not log2 signals is
  transformed to log2 once, by a rule checked against a fold change printed in the source paper (GSE2413: the deposited
  values are squared log2 GC-RMA signals, so the square root is taken). Otherwise the preprocessing of Supplementary
  Method 4 applies (log2(x + 1) when the 99th percentile exceeds 50; features missing in more than 30% of samples removed).
- Time axis: time since the intervention of the contrast, in the unit of the series (hours, or days for GSE89483 and
  GSE60684). The time grid is the set of time points with at least two replicates in both groups. Time points after the
  end of the intervention (recovery groups) are not part of the grid.
- Samples: the samples the paper analysed when the series holds more (GSE34716: the paper's 36 arrays).
- Batch: when GEO records a processing block per sample and the paper modelled it, `batch_col` is set to it
  (GSE10032: hybridization date; GSE72517: the paper's repeat group), if the block is not confounded with group and time.
- Probe: (1) the probe set the source paper names for the gene in a table, when it names one; otherwise (2) among the
  probe sets annotated to the gene in the GEO platform annotation, the one with the highest mean log2 value over all arrays
  of the series (group-blind; ties broken by the probe identifier). Replicate spots of one oligonucleotide (GPL10116) are
  averaged, not chosen. Every probe set of the gene is run and reported with its calls; the reported q value is not
  adjusted for the choice among probe sets.
- kuDIRECT settings: the package defaults, the same as in every other analysis of the paper (persistence test on the last
  two time points pooled by inverse variance, margin of Methods eq. 9, n_boot 200, seed 0, FDR 0.05). Order tests:
  `test_order_between_layers` with n_boot 2,000 and seed 0. The registered settings of the first analysis (margin twice
  the posterior standard deviation, each of the last two time points tested separately) are reported as a sensitivity.

## 3. Forms and verdicts
A form is assigned to every assertion from the wording of the sentence, without looking at the data, by this table:
| Wording of the sentence | Form |
|---|---|
| changed / induced / increased / decreased / up- or down-regulated / significant at t, or at t1, t2 and t3 | P_at t (one test per stated time) |
| by t, within t, as early as t, from t, already at t, began t (as an upper bound on when the change is present) | P_by t |
| before t (an event at time t), prior to t | P_before t |
| first at t, only from t, only becoming different at t, not before t, failed to change before t | B t (start bounded below and above) |
| change of one group over time against its own start, with no comparison to the control at that time (for example each time point compared with time 0 of the same strain or cell line) | OWN t (with the time word mapped as above) |
| transient, returned to normal, back to baseline, decreased to the initial level, declined to control | R |
| sustained, persisted, stayed elevated, remained | S |
| no change at the stated times, when the stated times are the last two time points of the grid | N (read as R) |
| A before B, A precedes B, B follows A | O |
A peak statement (peaks at t, highest at t) is read as P_at t for the named gene; the peak time itself is not tested.
A hedged statement (suggested, appeared, may) is tested and marked hedged. A statement about another genotype, tissue or
arm than the one in the data, or about an unnamed set of genes, is not tested.

Verdicts. The deciding value is given for every form. A confirmed gap is a time point of the value "Time points with a gap"
of the divergence test (FDR across features, then step-down within the feature). Only time points after the intervention
count for P forms.
- P_at t. Consistent: the gap is confirmed at t in the claimed direction. Contradicted: the gap is confirmed at t in the
  opposite direction, or the change point test certifies that the divergence began after t. Effect not dated: the feature
  diverges but neither holds. Divergence not significant: the feature does not diverge.
- P_by t, P_before t. Consistent: a gap is confirmed in the claimed direction at a time point s after the intervention with
  s ≤ t (s < t for before). Contradicted: the change point test certifies that the divergence began after t, or every gap
  confirmed at s ≤ t has the opposite direction. Otherwise Effect not dated or Divergence not significant as for P_at.
  A confirmed gap bounds the start of the divergence from above. That is all a by- or before-claim asserts, which is why a
  confirmed gap decides these forms and does not decide B.
- B t. Consistent: the change point test certifies a divergence interval (t_{k−1}, t_k] that lies in the claimed window
  (for first at t: t_k = t; for not before t: t_{k−1} ≥ the time point before t). Contradicted: a gap in the claimed
  direction is confirmed at a time point before the claimed window, or the certified interval lies outside the window.
  Effect not dated: the feature diverges but neither holds.
- OWN t. As P or B, read on the onset time (change of the named group from its own first time point, which must precede
  the intervention) and its screen, with the time word mapped as in the table. The between-group divergence screen does not
  gate an OWN row. When the sentence says the change is specific to the intervention group, a gap against the control must
  also be confirmed at a time point ≤ t.
- R, S, N. Testable only when both of the last two time points of the grid lie after the time up to which the sentence
  places the change. Read on the call of the persistence test for the gap (or, for an OWN claim, for the response of the
  group): R and N: gap transient = Consistent, gap persistent = Contradicted; S: gap persistent = Consistent, gap transient =
  Contradicted; undetermined = Undetermined. When no gap is confirmed at a time point before the last two, the row is
  Undetermined (no earlier change from which to return or which to sustain). The feature must diverge (otherwise
  Divergence not significant).
- O. Read on the layer order test (or on the onset and divergence order test for two values of one feature) of the two
  features. A before B = Consistent when the test calls A earlier, Contradicted when it calls A later or the same sampling
  interval, Undetermined when not significant. When the sentence orders two sets of genes, each set is represented by the
  per-sample median of the standardized expression of its named members, and one test is made.
- Not testable: an assertion that meets E1-E5 but whose window condition fails (for example R with the claimed window
  reaching into the last two time points). Not testable rows are listed with the reason and are not counted.

## 4. What is reported
- Per test: paper, claim row, sentence(s) with locator, form, contrast, unit, grid, gene, probe set and source of the probe
  mapping, every probe set's calls, the deciding value and call, the confirmed time points with their gaps, the
  pre-existing call, the divergence time call, the onset time call, the persistence calls, the verdict, and the base rate
  (the share of all features of the contrast that would receive Consistent for the same form, time and direction).
- Per claim and per paper: the counts of verdicts. A paper is reported as supported when at least one of its tests is
  Consistent and none is Contradicted, contradicted when at least one is Contradicted, and undecided otherwise.
- Sensitivities: the registered persistence settings; the minimum-q probe rule of the first analysis.

## 5. Amendments (DECISIONS.md 1.2, 2026-11-10)
Added before the run, as decided in DECISIONS.md 1.2 (words copied from that file). They are part of this protocol.

- (a) probe rule step 1 also accepts a probe set that the source paper maps to the gene in a figure (Zambon Fig. 3A, Icer).
- (b) a sentence about a set of genes is tested gene by gene for the members named in the sentence or in the figure, table or key the sentence cites, and a sentence that orders two sets gets one set-level order test.
- (c) an R or S test needs a gap confirmed before the last two time points, otherwise Undetermined.
- (d) when the two groups were processed in different recorded batches at the time points a test reads, the test is Not testable for that reason (Menon R/N on days 3 and 7).
- (e) values already batch-corrected in the deposit get no batch_col (GSE72517).
- (f) duplicated assertions (same gene, form, contrast, time) are one test linked to every claim row that makes it.
