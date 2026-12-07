# Readings of PROTOCOL_v2_final.md where the protocol text is silent

The scoring protocol PROTOCOL_v2_final.md does not change (SHA-256 b4538e8b3b07058ba0ac601bda9c5ed7de7a39aa366c7ed9143f687e0a84ccbb).
This file lists every reading that the claim registry and the claims runner (run_claims_v2.py) use where the protocol text leaves a
choice. Reading 1 was applied on 2026-11-11 and makes seven tests Not testable. The readings of sections 2 and 3 are the readings
the runner used from its first run, and writing them down changes no verdict. Sources are the log of the claims runner (section 3.3),
the independent recomputation of the verdicts (differences D02 to D17) and the update of 2026-11-11.

## 1. Amendment (d): the time points a test reads

The time points a test reads are the time points whose comparison decides the verdict.

| form | time points read |
|---|---|
| P_at t | t |
| P_by t | the time points at or before t after the intervention |
| P_before t | the time points before t after the intervention |
| B | the time points of the claimed window from the grid time before the claimed time to the end of the window, the time points the certified divergence interval reads |
| OWN P_by t | the own first time point of the group and the time points up to t (own change), and for the specificity clause the time points at or before t after the intervention (gap against the control) |
| OWN R, R, S, N | the last two time points (gap between the groups) and the own first time point of the group (own change) |
| O | every time point |

The two groups were processed in different recorded batches at a time point when no recorded batch of the design (slide, cartridge,
hybridization date, repeat group) holds arrays of both groups at that time point. A comparison of a group with the own first time
point crosses batches when the arrays of the group at the time point share no recorded batch with the arrays of the same group at the
own first time point. Amendment (d) applies when at least one time point that a test reads separates the groups or crosses batches.
The Contradicted route of the P forms through a divergence certified to begin after t and the Contradicted route of B through a gap
before the claimed window read further time points. No test of the registry is decided by either route.

Result. T061, T063, T065 and T067 (Bidard 2013, OWN R, GSE21659) and T068, T069 and T070 (Menachery 2014, B, GSE45042) are Not
testable. N011 (Menon 2016, R and N on days 3 and 7) was Not testable by the same amendment before. Every other test reads only time
points at which the groups share a recorded batch, or comes from a contrast without a recorded batch. T071 (Menon 2016, P_at day 1)
reads day 1, and both groups have arrays on cartridge 20151118 1st on day 1. The Bidard OWN P_by tests (T060, T062, T064, T066) read
0 h and 0.5 h, and the strains share slides at both time points.

## 2. Verdict rules

1. P forms count only time points after the intervention. The registry field on the first time point and the intervention decides
   whether t1 counts (t1 precedes the intervention in GSE2413, GSE21659 and GSE89483).
2. For the P forms the Consistent route is checked first, and a test where a Contradicted route also holds is flagged. For B the
   Contradicted route is checked first. No test meets both routes.
3. The Contradicted route of P_by and P_before needs at least one gap confirmed at or before t (before t for P_before), with every
   such gap in the opposite direction (D04). Under the empty reading T030, T051, T052 and T056 would be Contradicted.
4. The direction any (not stated) accepts a gap of either sign (Smith 2016).
5. B reads the window (t_prev, t2], with t_prev the grid time before the claimed time and t2 the end of the claimed window (Thbs1
   (1, 2] h, Myoz1 (8, 72] h, Menachery (7, 24] h). Only gaps after the intervention count for the Contradicted route. The Consistent
   route needs the gap at the end of the certified interval in the claimed direction (D11). A divergence time at or before t1 lies
   outside every window.
6. OWN P_by reads the onset time call. The specificity clause needs a gap against the control in the claimed direction, confirmed at
   a time point at or before t after the intervention (D09). An onset time call of not tested counts as Divergence not significant.
7. R and S verdicts carry no direction (D10). Amendment (c) for R and S needs a gap of either sign confirmed after the intervention
   at a time point before the second-to-last time point.
8. Amendment (c) for OWN R reads the first confirmed departure of the group from the own first time point (D12). A response
   persistence call of onset not significant counts as Divergence not significant.
9. O. The order call B later is Consistent. B earlier and same sampling interval are Contradicted. Not significant is Undetermined,
   and not tested is Divergence not significant. Each member of a set is standardized over the samples of the contrast (mean 0,
   standard deviation with ddof 1), and the composite of the set is the per-sample median of the members (D14). The pair identifier
   of the order test is the test identifier T044, and the pair identifier fixes the random stream (D13). The P value of T044 ranges
   from 0.785 to 0.828 over ten identifiers and is not significant for every identifier.
10. The base rate applies the verdict function of the test (form, times, direction, specificity clause) to every feature of the
    contrast after preparation and gives the share of Consistent features. The set-level order test has no base rate.
11. A claim or a paper is contradicted when one test is Contradicted, and supported when at least one test is Consistent and none is
    Contradicted (DECISIONS 1.5). A claim with tests and no decided test is not decided because the data cannot decide. A claim
    without a test is not decided because the sentence is not testable. Not testable assertions are listed with their calls and are
    not counted.
12. The kind of evidence of a decided P test is the kind of the earliest confirmed gap that decides the test. A Consistent test rests
    only on a gap at the first sampled time point when no other confirmed gap in the claimed window decides the test (D03).

## 3. Data handling and probe sets

1. The probe-mean rule over all arrays of the series uses the 47 arrays of the prefrontal cortex SubSeries GSE72507 for GSE72517
   (D02).
2. GSE21659 (GPL10116). The replicate spots of one oligonucleotide are averaged per array first (mean of the available spots), and
   the 30% missing-value rule then applies to the oligonucleotides (D05). Control spots (CONTROL_TYPE other than 0) are left out (D06).
3. GSE89483. The technical replicate arrays of one animal and day (design column sample_unit) are averaged after the preparation (D15).
4. GSE10032 is the only contrast with a batch term (hybridization date). GSE72517 has no batch term by amendment (e) (D16).
5. GSE72076. The 192 h vehicle arrays are the 8d set (DECISIONS 1.4, D17).
6. Probe rule. Step 1 takes the probe set the paper names (for Crem the paper names two probe sets, and the probe set with the higher
   mean is taken). Step 2 takes the probe set with the highest mean over all arrays of the series, with ties broken by the identifier.
   Probe sets marked not selectable (Crem 1430598_at) are never chosen. The minimum-q sensitivity takes the smallest divergence screen q
   among the selectable candidates, including the candidates of paper-named genes that the paper does not name.
