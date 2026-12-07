"""The claims driver (analysis/claims/run_claims.py) once with the package defaults (200 bootstrap draws) and once
with n_boot = 2,000 for the first analysis of each contrast (the order of
onset and divergence then has the Monte Carlo floor 2/2,001 instead of 2/201). Nothing else differs: the settings
dictionary of the driver's "default" run is {} or {"n_boot": 2000}. Base rates are skipped. Writes a complete driver
output folder; the timing-value table reads <out>/runs/<contrast>.tsv and .attrs.json.
Usage: python -B claims_runs.py <n_boot> <out folder> <matrices folder> <annotation folder>
(the folders of series matrices and platform annotations that analysis/claims/README.md names)"""
import importlib.util
import argparse
import os
import sys

sys.dont_write_bytecode = True
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
HERE = os.path.dirname(os.path.abspath(__file__))
import kudirect  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("draws", type=int)
parser.add_argument("out")
parser.add_argument("matrices")
parser.add_argument("annotations")
args = parser.parse_args()
B, OUT = args.draws, os.path.abspath(args.out)
MAT, ANN = args.matrices, args.annotations
spec = importlib.util.spec_from_file_location("run_claims", os.path.join(HERE, "..", "..", "claims", "run_claims.py"))
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
assert mod.kudirect is kudirect
assert mod.SETTINGS["default"] == {}, mod.SETTINGS["default"]
if B != 200:
    mod.SETTINGS["default"] = {"n_boot": B}
print("kudirect", kudirect.__version__, kudirect.__file__, "settings", mod.SETTINGS["default"], flush=True)
mod.main(["--matrices", MAT, "--annot", ANN, "--out", OUT, "--no-base-rates"])
