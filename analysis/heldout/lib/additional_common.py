"""Shared helpers of the scripts of the step `additional` of run_heldout.py: the additional analyses of Supplementary Method 2 on the
outputs of the driver. Every script imports this module first. Folders come from the environment the driver sets: HELDOUT_OUT (the
output folder of the driver), HELDOUT_LIB (this folder), HELDOUT_GEO (the folder of the GEO series matrices). Tables are written to
<out>/additional/tables, kuDIRECT runs to <out>/additional/runs/<setting>/<contrast>. The scripts use kuDIRECT from this repository."""
import hashlib
import os
import sys

sys.dont_write_bytecode = True
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

OUT = os.environ["HELDOUT_OUT"]
LIB = os.environ.get("HELDOUT_LIB", os.path.dirname(os.path.abspath(__file__)))
GEO = os.environ.get("HELDOUT_GEO", "")
INPUTS = os.environ.get("HELDOUT_INPUTS", os.path.join(os.path.dirname(LIB), "inputs"))
HELDOUT =os.path.join(OUT, "heldout")                      # analysed halves (12 contrasts x 20 repetitions)
MOCK = os.path.join(OUT, "mock")                # mock comparisons
EFFECT_MODIFICATION = os.path.join(OUT, "effect_modification")                # held-out test of effect modification
ADDITIONAL = os.path.join(OUT, "additional")
TAB = os.path.join(ADDITIONAL, "tables")
RUNS = os.path.join(ADDITIONAL, "runs")
for _d in (TAB, RUNS):
    os.makedirs(_d, exist_ok=True)

import kudirect  # noqa: E402


import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def runs_dir(setting):
    """folder of the kuDIRECT files of a setting: the runs of the driver's kudirect step (200 bootstrap draws) for heldout_B200 and
    mock_B200, the runs of additional_kudirect_runs.py for the others"""
    return {"heldout_B200": HELDOUT, "mock_B200": MOCK}.get(setting, os.path.join(RUNS, setting))


def series_matrix(gse):
    """the GEO series matrix of a series under HELDOUT_GEO (the three layouts run_heldout.py accepts)"""
    for p in (os.path.join(GEO, f"{gse}_series_matrix.txt.gz"), os.path.join(GEO, gse, f"{gse}_series_matrix.txt.gz"),
              os.path.join(GEO, "_field", gse, f"{gse}_series_matrix.txt.gz")):
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"series matrix of {gse} not found under {GEO}")

CIDS12 = ["GSE124533_crc305a_stamaril", "GSE124533_crc305a_varilrix", "GSE124533_crc305c_agrippal",
          "GSE124533_crc305c_fluadc", "GSE124689_crc305d_fluadd", "GSE39304_polyic", "GSE42641_h1n1",
          "GSE47963_batsrbd", "GSE47963_dorf6", "GSE47963_h1n1", "GSE47963_icsars", "GSE72514_ethanol"]
# the 8 distinct control groups of the mock comparisons (the first analysed contrast in name order of each); the three
# vaccine placebo groups are run and not scored (scope.MOCK_NOT_SCORED)
MOCK8 = ["GSE124533_crc305a_stamaril", "GSE124533_crc305c_agrippal", "GSE124689_crc305d_fluadd", "GSE39304_polyic",
         "GSE42641_h1n1", "GSE47963_batsrbd", "GSE47963_h1n1", "GSE72514_ethanol"]
VACCINE_GROUPS = ["GSE124533_crc305a_stamaril", "GSE124533_crc305c_agrippal", "GSE124689_crc305d_fluadd"]
MOCK5 = [c for c in MOCK8 if c not in VACCINE_GROUPS]
GROUP_LABEL = {"GSE124533_crc305a_stamaril": "GSE124533 CRC305A placebo", "GSE124533_crc305c_agrippal": "GSE124533 CRC305C placebo",
               "GSE124689_crc305d_fluadd": "GSE124689 placebo", "GSE39304_polyic": "GSE39304 saline",
               "GSE42641_h1n1": "GSE42641 sham", "GSE47963_batsrbd": "GSE47963 mock (SARS-CoV contrasts)",
               "GSE47963_h1n1": "GSE47963 mock (H1N1 contrast)", "GSE72514_ethanol": "GSE72514 air"}

# kuDIRECT columns that the driver writes per analysed half (run_heldout.KD_COLS) and that the values read
KD_COLS = ["divergence_call", "divergence_screen_q", "pre_existing_call", "first_response_time", "first_difference_time",
           "onset_first_p", "divergence_first_p", "onset_change_point", "divergence_change_point",
           "divergence_change_point_lo", "divergence_change_point_hi", "onset_change_point_lo", "onset_change_point_hi",
           "difference_persistence_call", "response_persistence_call", "onset_divergence_order_p",
           "onset_divergence_order_q", "same_sampling_interval_q", "same_sampling_interval_p",
           "onset_divergence_order_call", "divergence_time_p", "divergence_time_q", "divergence_time_call",
           "divergence_time_margin", "onset_time_p", "onset_time_q", "onset_time_call", "onset_time_margin",
           "difference_transient_p", "difference_persistent_p", "response_back_to_baseline_p", "response_sustained_p",
           "control_response_back_to_baseline_p", "control_response_sustained_p", "control_response_persistence_call"]
CALL_COLS = ["divergence_call", "pre_existing_call", "difference_persistence_call", "response_persistence_call",
             "onset_divergence_order_call", "divergence_time_call", "onset_time_call",
             "control_response_persistence_call"]


def gse(cid):
    return cid.split("_")[0]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_contrast(cid, root=HELDOUT):
    X = pd.read_csv(os.path.join(root, cid, "X.tsv.gz"), sep="\t", index_col=0)
    meta = pd.read_csv(os.path.join(root, cid, "meta.tsv"), sep="\t")
    sp = pd.read_csv(os.path.join(root, cid, "splits.tsv"), sep="\t")
    return X, meta, sp


def run_kd(X, m, seed, n_boot=200, **kw):
    """test_intervention with the
    package defaults, stage-wise screen, change point timing, min_reps 2; `kw` adds options (persistence_tail)"""
    import warnings
    warnings.filterwarnings("ignore")
    return kudirect.test_intervention(X, m, "group", "control", "case", time_col="time", warn_first_time_point=False,
                                      confirm="stagewise", timing="change_point", min_reps=2, n_boot=n_boot, seed=seed,
                                      **kw)


def kd_table(r):
    """the table the driver writes for one run: KD_COLS then decl_1 .. decl_K"""
    D = r[[c for c in KD_COLS if c in r.columns]].copy()
    for j, _ in enumerate(r.attrs["time_points"]):
        D[f"decl_{j + 1}"] = r.attrs["confirmed_time_points"][:, j]
    return D


def half_design(meta, sp, d, half="test"):
    ids = list(sp[(sp.draw == d) & (sp.half == half)]["sample"])
    m = meta.set_index("sample")
    return pd.DataFrame({"group": m.loc[ids, "group"].values, "time": m.loc[ids, "time"].astype(float).values}, index=ids)


def with_subject(cid, m):
    """the design `m` (index: samples) and the keyword arguments of a kuDIRECT fit on samples of contrast `cid`: for a
    contrast split by participant (inputs/contrasts.tsv) the participant of each sample (inputs/designs/<cid>.tsv, column
    replicate) is added as column subject and passed as subject_col, as the driver's kudirect step does; otherwise
    unchanged"""
    C = pd.read_csv(os.path.join(INPUTS, "contrasts.tsv"), sep="\t").set_index("cid")
    if C.loc[cid, "split"] != "participant":
        return m, {}
    des = pd.read_csv(os.path.join(INPUTS, "designs", f"{cid}.tsv"), sep="\t", dtype={"gsm": str, "replicate": str})
    part = dict(zip(des.gsm, des.replicate))
    m = m.copy()
    m["subject"] = [part[s] for s in m.index]
    return m, {"subject_col": "subject"}


def values_module():
    """values.py of this folder (one construction of every value, as score_values.py reads it)"""
    if LIB not in sys.path:
        sys.path.insert(0, LIB)
    import values as VL
    return VL


def write_tsv(df, name, index=False, folder=TAB):
    p = os.path.join(folder, name)
    df.to_csv(p, sep="\t", index=index, lineterminator="\n")
    return p


def wilson(k, n, z=1.959963984540054):
    """Wilson score interval for k of n, in percent"""
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (100 * max(0.0, c - h), 100 * min(1.0, c + h))


def cluster_bootstrap(shares, boot=5000, seed=0, level=95.0):
    """mock_intervals.cluster_bootstrap: shares of the comparisons with a call per control group (fractions), groups
    weighted `boot` times by Dirichlet(1, ..., 1) draws (Bayesian bootstrap) with default_rng(seed); 2.5th and 97.5th percentile in percent"""
    shares = np.asarray(shares, float)
    rng = np.random.default_rng(seed)
    w = rng.dirichlet(np.ones(len(shares)), size=boot)
    stat = np.clip(100.0 * (w @ shares), 0.0, 100.0)            # weights sum to 1 up to rounding
    tail = (100.0 - level) / 2.0
    lo, hi = np.percentile(stat, [tail, 100.0 - tail])
    return 100.0 * shares.mean(), float(lo), float(hi)
