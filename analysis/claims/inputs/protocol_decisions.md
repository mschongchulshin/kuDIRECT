# Decisions cited by the scoring protocol and the claim registry

The scoring protocol `PROTOCOL_v2_final.md` cites `DECISIONS.md 1.2` (its amendments), and the claim registry and
`readings_v2.md` cite `DECISIONS.md 1.4` (readings of single sentences and data sets) and `DECISIONS.md 1.5` (claim and
paper verdicts). The three sections follow word for word, as the file read on 2026-11-15. The file was written on
2026-11-10, before the protocol was hashed and before the first run. It was not hashed, and no copy from before the
first run was kept. The six amendments of the hashed protocol repeat section 1.2 word for word (checked by script).
Section 1.4 names file locations and sections of the working records of the revision; these are not deposited.

## 1.2

- 1.2 Amendments: (a) probe rule step 1 also accepts a probe set that the source paper maps to the gene in a figure
  (Zambon Fig. 3A, Icer); (b) a sentence about a set of genes is tested gene by gene for the members named in the sentence
  or in the figure, table or key the sentence cites, and a sentence that orders two sets gets one set-level order test;
  (c) an R or S test needs a gap confirmed before the last two time points, otherwise Undetermined; (d) when the two
  groups were processed in different recorded batches at the time points a test reads, the test is Not testable for
  that reason (Menon R/N on days 3 and 7); (e) values already batch-corrected in the deposit get no batch_col (GSE72517);
  (f) duplicated assertions (same gene, form, contrast, time) are one test linked to every claim row that makes it.

## 1.4

- 1.4 Specific readings (from the verified specs): Brown row 91 sustained on nevirapine + galactosamine against vehicle;
  class II P_by 48 h tests in galactosamine alone are counted; Mrc1, Cd163, Lcn2 of the row-91 cell excluded (cell
  markers, no timing assertion); Brown row 85 (Lcn2 by 48 h with nevirapine + galactosamine) included; 192 h vehicle
  arrays = the '8d' set; R tests of row 88 Not testable (tail rule). Luisier: wild type only, grid days 1-91, the
  Discussion sentence about humanized livers is removed from the quote; ten key genes of Fig. 5A included; one set-level
  order test replaces the nine gene pairs. Zambon: OWN onset with the specificity clause; Ccng2 and Per1 (row 71) included;
  sqrt of the deposited values. Lahousse: Thbs1 form B (1, 2] with the probe set of the paper's Table 2; hedged statements
  tested and flagged; Nfkb2 included; Map2k4 excluded (no probe set in the GEO annotation or the paper's printed tables).
  Bidard: OWN onset and OWN return against each strain's own 0 h; rows 6 and 7 (Pa_1_16130, Pa_2_6830) included.
  Menachery: form B, three genes from Fig. 2. Menon: P_at day 1 after averaging the technical replicates; R/N Not testable
  (cartridges). Smith: B at 72 h and P_at 168 h for Myoz1 and Sgsh with the paper's Table 3 probe sets, no batch_col.
  Wade: P_at 4, 8 and 12 h for H1f0 plus P_at 4 h for the four mappable Table 1 genes, batch_col = hybridization date;
  data-identity caveat. Baghdoyan: excluded (E2). Hiolski: P_at 2 weeks down on the paper's 36 arrays.

## 1.5

- 1.5 Reporting: per test, per claim and per paper. A claim or paper is supported when at least one test is Consistent
  and none is Contradicted; contradicted when one is Contradicted; otherwise not decided, split into the data cannot
  decide (no test decided) and the sentence is not testable. The base rate is given for every test.
