"""Scope of the held-out and mock analyses.

Three data sets leave the analysis because they do not meet the stated rule of the held-out analysis (one control level
against one intervention level within one combination of the remaining factors, independent replicates in the two
halves). Their files stay in out/heldout and out/mock; the scorers read only the contrasts below.

  GSE5923_eker         a genotype contrast (Eker against wild type) whose two groups each pool three treatments
                       (aristolochic acid, ochratoxin A, vehicle); the treatment is not held fixed.
  GSE26400_vancomycin  every array is a two-colour log ratio of strain PA (channel 1, the reference) against strain C1
                       or T8 (channel 2), three technical replicates per partner strain; the two halves are not
                       independent biological replicates, and its mock comparisons contrast the partner strains.
  GSE120717_yes        a repeated-measures vaccine study split within cell, so that subjects have samples in both
                       halves (on average 17.3 of 22 subjects per split)."""
import os

EXCLUDED = {
    "GSE5923_eker": "genotype contrast pooling three treatments in each group",
    "GSE26400_vancomycin": "technical replicates of two-colour log ratios with a partner strain that changes within a cell",
    "GSE120717_yes": "repeated measures split within cell, subjects in both halves",
}
N_CONTRASTS_ALL = 15
N_ANALYSED = 12                      # contrasts of the held-out analysis after the exclusion
N_DATASETS = 6                       # GSE124533, GSE124689, GSE39304, GSE42641, GSE47963, GSE72514
# Mock comparisons: the three vaccine placebo groups are not scored. Their mock division is made at each time point, so
# most placebo participants have samples in both mock groups and the comparison does not carry the differences between
# participants that an analysis of these data meets (participant-level mock comparisons are reported separately).
MOCK_NOT_SCORED = {
    "GSE124533_crc305a_stamaril": "placebo participants sampled at every time point, mock division made at each time point",
    "GSE124533_crc305c_agrippal": "placebo participants sampled at every time point, mock division made at each time point",
    "GSE124689_crc305d_fluadd": "placebo participants sampled at every time point, mock division made at each time point",
}
N_MOCK_GROUPS = 5                    # distinct control groups of the scored mock comparisons
EXCLUDED_SERIES = sorted({c.split("_")[0] for c in EXCLUDED})


def cid_of(path):
    return os.path.basename(os.path.normpath(path))


def analysed(cdirs):
    """the contrast folders (or contrast ids) of the analysis, in the given order, without the excluded contrasts"""
    out = [c for c in cdirs if cid_of(c) not in EXCLUDED]
    assert len(out) == len(cdirs) - sum(cid_of(c) in EXCLUDED for c in cdirs)
    return out


def is_analysed(cid):
    return cid_of(cid) not in EXCLUDED


def is_scored_mock(cid):
    return is_analysed(cid) and cid_of(cid) not in MOCK_NOT_SCORED
