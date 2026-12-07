"""Exploratory summaries, resampling diagnostics and empirical Bayes utilities.

These functions are outside the specification of the 15 values in Supplementary Table 1.
"""
from .second_order import null_floor
from .shape import persistence_contrast, plateau, plateau_flags
from .ebayes import fit_prior, moderated_t, bh
from .api import matched_layer_lag

__all__ = ["null_floor", "persistence_contrast", "plateau", "plateau_flags",
           "matched_layer_lag", "fit_prior", "moderated_t", "bh"]
