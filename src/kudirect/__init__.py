"""kuDIRECT: time-course omics with a designed intervention.

For a feature measured over time in an intervention group and a control group, kudirect makes four kinds of
statements, each with the error control that the specification gives it (the Methods of the paper; Supplementary Table 1
lists the 15 values with their calls, null hypotheses, statistics and error control):

    divergence test            does the difference between the groups depart from zero, at which time points, and is a
                               difference already present at the first time point?
    change point test          when did the divergence and the onset begin, in what order, how far does one omics layer
                               lag behind another, does a second intervention change that lag, and in what order do
                               two layers change for one feature?
    persistence test           is the difference transient or persistent, and does the response of each group return to
                               baseline or is it sustained?
    effect modification test   does a second intervention change the difference, at which time points, the timing of its peak
                               and its size?

Together they give the 15 values of the paper. Each value takes one of a fixed set of calls, and every call is its own
string column of the result (a call column).

Functions (one per test; each starts with test_)

    test_intervention(...)            divergence, change point and persistence tests of the intervention group against
                                      the control group
    test_second_intervention(...)     the effect modification test: does a second intervention change the difference?
    test_lag_between_layers(...)      the lag of each omics layer behind a reference layer, from the result of
                                      test_intervention() on the joint matrix of join_layers()
    test_lag_change(...)              does the second intervention change that lag?
    test_order_between_layers(...)    the order of the change point of one feature between two layers
    join_layers(...)                  several omics layers measured in the same individuals as one matrix, for one
                                      joint analysis

    calls(res)           the call columns of a result, the way to read the paper's calls (CALL_COLUMNS lists them;
                         validate_calls(res) returns the entries that are not an allowed call string)

The argument batch_col of test_intervention(), test_second_intervention() and test_order_between_layers() names the
column of `meta` that holds the batch of each sample; the cell means and their standard errors then come from the model
with one coefficient per group x time cell plus batch dummies (limma ~ 0 + group:time + batch).

The argument subject_col of the same three functions names the column of `meta` that holds the subject
(participant, animal, plant) of each sample, for designs in which the same subject is sampled at several time points.
Each feature is then fitted with a subject effect, and the standard errors, degrees of freedom, screens and draws of
every test use the covariance of the cell means that the repeated measures imply (kudirect.subject). Without
subject_col the samples of a cell are treated as independent, which gives false calls when stable differences between
subjects are present.

The divergence and onset times use interval certificates by default. Set timing_certificate="point" to
certify the sampling interval ending at the estimated change point. The lag tests read the half-peak time of
the difference by default (time_estimate="half_peak_time") and use matched detectability when the ratio of
detectability exceeds match_ratio (matched="auto").

Error control. A feature is screened by the moderated F test across the time points, and time points are confirmed
within the screened features at a level that keeps the false discovery rate at FDR = 0.05 (stagewise testing, see the
Methods of the paper). Where a call is made for each feature, the Benjamini-Hochberg procedure runs across features, in the families stated in
the Methods of the paper. Exploratory calls are marked in the README.

Exploratory functions and statistical utilities are available in kudirect.extra.
"""
from .core import FDR, FirstTimePointWarning
from .subject import SubjectWarning
from .layers import join_layers
from .api import (test_intervention, test_second_intervention, test_lag_between_layers, test_lag_change,
                  test_order_between_layers)
from .callcols import calls, validate_calls, CALL_COLUMNS
from . import extra

__version__ = "0.9.10"
__all__ = ["test_intervention", "test_second_intervention", "test_lag_between_layers", "test_lag_change",
           "test_order_between_layers", "join_layers", "calls", "validate_calls", "CALL_COLUMNS", "FDR",
           "FirstTimePointWarning", "SubjectWarning", "__version__"]
