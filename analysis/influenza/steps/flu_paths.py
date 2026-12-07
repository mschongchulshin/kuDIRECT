"""Folders of one run of run_influenza.py, and the check that the kudirect imported is the package the driver checked.

Every step script imports this module before it reads or writes anything. run_influenza.py sets in the environment:
    KUDIRECT_FLU_DATA     the processed data folder (data/influenza_processed of the deposit)
    KUDIRECT_FLU_OUT      the output folder of the run
    KUDIRECT_FLU_INPUTS   inputs/ of analysis/influenza (per-sample processing tables, library QC of IFNAR-KO lung RNA)
    KUDIRECT_FLU_WORKERS  the number of worker processes of the steps that run analyses in parallel
    KUDIRECT_FLU_PKG      the folder of the kudirect package that the driver checked against src/kudirect
    KUDIRECT_FLU_CONSTANT drop (default) or keep: the features constant or unmeasured within a genotype
                          (constant_features.py)
A step started by hand needs the first five variables (README.md).
"""
import os
import sys


def _env(name):
    value = os.environ.get(name, "")
    if not value:
        sys.exit(f"{name} is not set; run the steps through analysis/influenza/run_influenza.py (see README.md)")
    return value


DATA = _env("KUDIRECT_FLU_DATA")
OUT = _env("KUDIRECT_FLU_OUT")
INPUTS = _env("KUDIRECT_FLU_INPUTS")
WORKERS = max(1, int(_env("KUDIRECT_FLU_WORKERS")))
LAYERS_DIR = os.path.join(OUT, "layers")              # separate and joint analyses, lags, layer order
ATLAS_DIR = os.path.join(OUT, "atlas")                # results with call columns and pickles, call atlas, examples
SENS = os.path.join(OUT, "sensitivity")         # day-1 and library-GC sensitivities, processing tables
AS_FITTED_DIR = os.path.join(OUT, "layers_as_fitted")  # four tables of layers/ as fit_omics_layers.py wrote them
DESIGN = os.path.join(OUT, "design")            # sample table written by design_samples.py
SUMMARY = os.path.join(OUT, "summary")          # the tables behind the numbers of Results 5 (results_tables.py)
for _d in (LAYERS_DIR, ATLAS_DIR, SENS, AS_FITTED_DIR, DESIGN, SUMMARY):
    os.makedirs(_d, exist_ok=True)

import kudirect  # noqa: E402

_got = os.path.normcase(os.path.dirname(os.path.abspath(kudirect.__file__)))
_want = os.path.normcase(os.path.abspath(_env("KUDIRECT_FLU_PKG")))
if _got != _want:
    sys.exit(f"kudirect was imported from {_got}, not from the package the driver checked ({_want})")
