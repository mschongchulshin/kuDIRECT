# -*- coding: utf-8 -*-
"""Claims runner: every published-claim test of the claim registry, reproduced from the per-sample designs and the
GEO series matrices under the scoring protocol PROTOCOL_v2_final.md.

Inputs (folder inputs):
    registry.json          the claim registry (objects with status test, not testable, exclude)
    first_run/registry.json  the registry of the first run (option --first-run; see inputs/PROTOCOL_RECORD.md)
    designs/*.tsv          frozen per-sample designs, one file per contrast (column `used`), and designs/_index.tsv
    sentences.tsv          the cited sentences (ids, locators, SHA-256); the text is not copied into the outputs
    value_transforms.tsv   deposited scale and transform per series (checked against the transform applied here)
    PROTOCOL_v2_final.md   the protocol; its SHA-256 must equal PROTOCOL_v2_final.sha256 (checked at start)
Data: GEO series matrices (--matrices) and GEO platform annotation copies (--annot).
Package: kudirect of this repository (installed with `pip install -e .`, or src/ of the repository when it is not installed).
GEO files: by default analysis/claims/data/matrices and analysis/claims/data/annot (README.md lists them).

Usage:
    python -B run_claims.py [--settings default|registered|last_time_point] [--probe-rule protocol|minq]
                            [--first-run] [--first-significance] [--out DIR]
                            [--registry F] [--designs D] [--matrices D] [--annot D] [--contrasts ID ...]

Settings: "default" = package defaults of test_intervention() (only time_col and, for GSE10032, batch_col passed);
"registered" = the settings of the first analysis (persistence_margin="sd:2", persistence_tail="each"; every other
argument of the first analysis equals the package default); "last_time_point" = the package defaults with
persistence_tail="last"
(the persistence test reads the last usable time point alone). The order test always runs test_order_between_layers with n_boot=2000,
seed=0. Probe rule: "protocol" = PROTOCOL_v2_final.md section 2 with amendment (a); "minq" = the minimum-q rule of the
first analysis (smallest divergence screen q among the selectable candidate probe sets).

--first-run reads inputs/first_run/registry.json, the registry of the first run of the protocol (before reading 1 of
inputs/readings_v2.md made seven tests not testable), and writes to output/first_run unless --out is given.

--first-significance also writes the verdict of every test under a per-time-point moderated t test with
Benjamini-Hochberg across the features of the contrast at each time point (q < 0.05), the rule of an analysis that
calls a change at its first significant time point, in two readings (FIRST_SIGNIFICANCE below). The files tests.tsv,
probes_all.tsv, claims.tsv, papers.tsv, counts.tsv, dataset_summary.tsv and runs/ do not depend on this option.

Outputs in --out: tests.tsv, probes_all.tsv, claims.tsv, papers.tsv, counts.tsv, dataset_summary.tsv, run_info.json,
runs/<contrast>.tsv (full test_intervention result plus per-time difference columns read from the result attributes),
runs/<contrast>.attrs.json, runs/<contrast>__order_<test>.tsv (and the set composites), not_testable_calls.tsv (the
calls of every not testable assertion; a set assertion has one line per named member). With --first-significance:
first_significance_tests.tsv, first_significance_claims.tsv, first_significance_papers.tsv,
first_significance_counts.tsv, first_significance_datasets.tsv.
"""
import sys
sys.dont_write_bytecode = True

import argparse
import datetime
import gzip
import hashlib
import io
import json
import platform
import re
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]                                  # the repository root
INPUTS = HERE / "inputs"
DATA = HERE / "data"                                    # default folders of the GEO files (README.md)


def _import_kudirect():
    """kudirect of this repository: the installed package, or src/ of the repository when it is not installed"""
    try:
        import kudirect as kd
    except ImportError:
        sys.path.insert(0, str(REPO / "src"))
        import kudirect as kd
    return kd


kudirect = _import_kudirect()
from kudirect import extra  # noqa: E402

VERDICTS = ["Consistent", "Contradicted", "Effect not dated", "Undetermined", "Divergence not significant"]
DNS = "Divergence not significant"

# kuDIRECT values (Supplementary Table 1 names) and the call column that holds each
VALUE_NAME = {"divergence_call": "Divergence at any time point", "difference_time_call": "Time points with a difference",
              "pre_existing_call": "Pre-existing difference", "divergence_time_call": "Divergence time",
              "onset_time_call": "Onset time", "onset_divergence_order_call": "Order of onset and divergence",
              "difference_persistence_call": "Difference transient or persistent",
              "response_persistence_call": "Response back to baseline or sustained",
              "layer_order_call": "Order of one feature between layers"}

SETTINGS = {"default": {}, "registered": {"persistence_margin": "sd:2", "persistence_tail": "each"},
            "last_time_point": {"persistence_tail": "last"}}
ORDER_SETTINGS = {"n_boot": 2000, "seed": 0}

# Per-contrast data rules (protocol section 2). Checked at run time against designs/_index.tsv (batch_col, grid) and
# value_transforms.tsv (transform); a disagreement stops the run.
#   transform: "sqrt" = square root of the deposited values (GSE2413, protocol section 2), then the rule below;
#              "rule" = Supplementary Method 4 (log2(x + 1) when the 99th percentile of the contrast's values > 50)
#   spot_average: replicate spots of one oligonucleotide (GPL10116, same NAME and SEQUENCE) averaged per array
#   unit_average: technical replicate arrays of one animal and day (design column sample_unit) averaged
#   batch: batch_col of the package (from design column batch_or_block)
#   series_arrays: the arrays over which the probe-mean rule is taken (default: every array of the series matrix)
CONTRASTS = {
    "GSE72076__GalN_vs_vehicle": dict(gse="GSE72076", platform="GPL1355", transform="rule"),
    "GSE72076__NGN_vs_vehicle": dict(gse="GSE72076", platform="GPL1355", transform="rule"),
    "GSE60684__WT_PB_vs_control": dict(gse="GSE60684", platform="GPL1261", transform="rule"),
    "GSE2413__wt_vs_kin": dict(gse="GSE2413", platform="GPL339", transform="sqrt"),
    "GSE4514__MEHP_vs_cornoil": dict(gse="GSE4514", platform="GPL1355", transform="rule"),
    "GSE21659__SI_vs_WT": dict(gse="GSE21659", platform="GPL10116", transform="rule", spot_average=True),
    "GSE45042__MERS_vs_mock": dict(gse="GSE45042", platform="GPL6480", transform="rule"),
    "GSE89483__6.5Gy_vs_0Gy": dict(gse="GSE89483", platform="GPL22634", transform="rule", unit_average=True),
    "GSE72517__PFC_CIE_vs_air": dict(gse="GSE72517", platform="GPL1261", transform="rule",
                                     series_arrays=("GSM1863562", "GSM1863608")),   # PFC SubSeries GSE72507
    "GSE10032__MAA_vs_saline": dict(gse="GSE10032", platform="GPL890", transform="rule", batch="hyb date"),
    "GSE34716__DA_vs_PBS": dict(gse="GSE34716", platform="GPL14688", transform="rule"),
}
# transform per series as written in value_transforms.tsv (column transform); the others read "none ..."
EXPECTED_TRANSFORM = {"GSE2413": "square root", "GSE4514": "log2(x + 1)"}

ANNOT = {"GPL1355": ("GPL1355.annot.gz", "Gene symbol"), "GPL1261": ("GPL1261.annot.gz", "Gene symbol"),
         "GPL339": ("GPL339.annot.gz", "Gene symbol"), "GPL6480": ("GPL6480.annot.gz", "Gene symbol"),
         "GPL890": ("GPL890.annot.gz", "Gene symbol"), "GPL10116": ("GPL10116.soft.txt", "GENE_NAME"),
         "GPL14688": ("GPL14688.soft.txt", "GENE_SYMBOL"), "GPL22634": ("GPL22634.soft.txt", "miRNA_ID")}


# ----------------------------------------------------------------------------------------------------------- helpers
def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fmt_t(t):
    return format(float(t), "g")


def signed(x):
    return "nan" if not np.isfinite(x) else f"{x:+.2f}"


def check_out_dir(out):
    return Path(out).resolve()


def matrix_path(matrices, gse):
    root = Path(matrices)
    for p in (root / "_field" / gse / f"{gse}_series_matrix.txt.gz", root / gse / f"{gse}_series_matrix.txt.gz",
              root / f"{gse}_series_matrix.txt.gz"):
        if p.exists():
            return p
    raise FileNotFoundError(f"series matrix of {gse} not found under {root}")


def read_series_matrix(path):
    """Numeric table (ID x GSM) of a GEO series matrix: tab split, quotes stripped from the IDs and the header
    only, values through pandas.to_numeric(errors='coerce')."""
    rows, inside = [], False
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if line.startswith("!series_matrix_table_begin"):
                inside = True
                continue
            if line.startswith("!series_matrix_table_end"):
                break
            if inside:
                rows.append(line)
    cols = [c.strip('"') for c in rows[0].split("\t")]
    data = [r.split("\t") for r in rows[1:] if r]
    X = pd.DataFrame([d[1:] for d in data], index=[d[0].strip('"') for d in data], columns=cols[1:])
    return X.apply(pd.to_numeric, errors="coerce")


def platform_table(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8", errors="replace") as f:
        lines = f.read().splitlines()
    i = lines.index("!platform_table_begin")
    j = lines.index("!platform_table_end")
    return pd.read_csv(io.StringIO("\n".join(lines[i + 1:j])), sep="\t", dtype=str).fillna("")


def annotation(annot_dir, gpl, cache):
    if gpl not in cache:
        fname, col = ANNOT[gpl]
        path = Path(annot_dir) / fname
        T = platform_table(path)
        ids = T["ID"].astype(str).tolist()
        sym = {i: {s.strip() for s in str(v).split("///") if s.strip()} for i, v in zip(ids, T[col].tolist())}
        T.index = ids
        cache[gpl] = dict(table=T, symbols=sym, column=col, path=path, sha256=sha256_file(path))
    return cache[gpl]


def parse_intervals(calls):
    """(a, b) arrays from 'began in (a, b]' / 'at or before t' strings (a = -inf); NaN where not certified."""
    s = pd.Series(list(calls), dtype=object).astype(str)
    m = s.str.extract(r"^began in \(([-\d.eE+]+), ([-\d.eE+]+)\]$")
    a = pd.to_numeric(m[0], errors="coerce").to_numpy(float)
    b = pd.to_numeric(m[1], errors="coerce").to_numpy(float)
    m2 = pd.to_numeric(s.str.extract(r"^at or before ([-\d.eE+]+)$")[0], errors="coerce").to_numpy(float)
    first = np.isfinite(m2)
    return np.where(first, -np.inf, a), np.where(first, m2, b)


def dir_ok(g, direction):
    if not np.isfinite(g):
        return False
    if direction == "up":
        return g > 0
    if direction == "down":
        return g < 0
    return True                      # "any (not stated)"


# -------------------------------------------------------------------------------------------- inputs and checks
def check_protocol(protocol, sha_file, registry_sha):
    got = sha256_file(protocol)
    expected = Path(sha_file).read_text(encoding="utf-8").split()[0].strip().lower()
    info = dict(path=str(protocol), sha256=got, expected_from_sha256_file=expected, sha256_file=str(sha_file),
                registry_protocol_sha256=registry_sha, matches_sha256_file=(got == expected),
                matches_registry=(got == registry_sha))
    if got != expected or got != registry_sha:
        raise RuntimeError(f"protocol hash mismatch: {info}")
    return info


def load_design_index(designs_dir):
    idx = pd.read_csv(Path(designs_dir) / "_index.tsv", sep="\t", dtype=str).fillna("")
    return idx.set_index("contrast_id")


def check_contrast_rules(design_index, transforms):
    """CONTRASTS against designs/_index.tsv and value_transforms.tsv"""
    problems = []
    tr = {str(s).split(" ")[0]: str(t) for s, t in zip(transforms["series"], transforms["transform"])}
    for cid, C in CONTRASTS.items():
        if cid not in design_index.index:
            problems.append(f"{cid}: not in designs/_index.tsv")
            continue
        b = design_index.loc[cid, "batch_col"].strip()
        if (C.get("batch") or "none") != b.split(" (")[0]:
            problems.append(f"{cid}: batch {C.get('batch')} against _index {b!r}")
        t = tr.get(C["gse"], "")
        exp = EXPECTED_TRANSFORM.get(C["gse"])
        if exp is not None and not t.startswith(exp):
            problems.append(f"{cid}: value_transforms.tsv transform {t!r}, expected {exp!r}")
        if exp is None and not t.startswith("none"):
            problems.append(f"{cid}: value_transforms.tsv transform {t!r}, expected none")
        if C.get("spot_average") and "averaged" not in t:
            problems.append(f"{cid}: spot averaging not in value_transforms.tsv")
        if C.get("unit_average") and "averaged" not in t:
            problems.append(f"{cid}: technical replicate averaging not in value_transforms.tsv")
    if problems:
        raise RuntimeError("contrast rules disagree with the registry inputs: " + "; ".join(problems))
    return tr


# --------------------------------------------------------------------------------------------- data preparation
def average_spots(X, ann):
    """GPL10116: the non-control spots (CONTROL_TYPE 0) averaged per array within one oligonucleotide (NAME), NaN
    skipped. Returns the averaged table (index NAME), the spot -> NAME map and counts."""
    T = ann["table"]
    nc = T[T["CONTROL_TYPE"] == "0"]
    seqs = nc.groupby("NAME")["SEQUENCE"].nunique()
    if (seqs > 1).any():
        raise RuntimeError(f"GPL10116: {int((seqs > 1).sum())} NAMEs carry more than one SEQUENCE")
    keep = set(nc.index)
    spots = [s for s in X.index if s in keep]
    name = nc.loc[spots, "NAME"]
    Xa = X.loc[spots].groupby(name.values).mean()
    info = dict(spots_in_matrix=int(len(X)), noncontrol_spots=int(len(spots)), oligonucleotides=int(len(Xa)),
                spots_per_oligonucleotide=sorted(set(int(v) for v in nc.groupby("NAME").size())),
                sequences_per_name=sorted(set(int(v) for v in seqs)))
    return Xa, name.to_dict(), info


class Prepared:
    """the prepared values of one contrast (V: features x sample units; meta: group, time, batch per unit)"""


def prepare_contrast(cid, designs, matrices, annot_dir, mcache, acache):
    C = CONTRASTS[cid]
    gse = C["gse"]
    D = pd.read_csv(Path(designs) / f"{cid}.tsv", sep="\t", dtype=str).fillna("")
    if gse not in mcache:
        p = matrix_path(matrices, gse)
        mcache[gse] = (read_series_matrix(p), p, sha256_file(p))
    X, mpath, msha = mcache[gse]
    P = Prepared()
    P.cid, P.gse, P.platform, P.design = cid, gse, C["platform"], D
    P.matrix_path, P.matrix_sha256, P.n_series_matrix_rows = str(mpath), msha, int(len(X))
    P.spot_info, P.spot_name = None, {}
    if C.get("spot_average"):
        X, P.spot_name, P.spot_info = average_spots(X, annotation(annot_dir, C["platform"], acache))
    Xs = np.sqrt(X.clip(lower=0)) if C["transform"] == "sqrt" else X
    used = D[D.used == "yes"]
    missing = [g for g in used.gsm if g not in Xs.columns]
    if missing:
        raise RuntimeError(f"{cid}: {len(missing)} used arrays not in the series matrix: {missing[:5]}")
    use = set(used.gsm)
    order = [c for c in Xs.columns if c in use]          # the order of the series matrix
    V = Xs[order]
    q99 = float(np.nanpercentile(V.to_numpy(float), 99))
    logged = q99 > 50
    if logged:
        V = np.log2(V.clip(lower=0) + 1)
    n_before = int(len(V))
    V = V[V.isna().mean(axis=1) <= 0.30]
    # analysis-scale values over all arrays of the series (the probe-mean rule)
    if C.get("series_arrays"):
        lo, hi = (int(g[3:]) for g in C["series_arrays"])
        arrays_all = [c for c in Xs.columns if c.startswith("GSM") and lo <= int(c[3:]) <= hi]
    else:
        arrays_all = list(Xs.columns)
    Vall = Xs[arrays_all]
    if logged:
        Vall = np.log2(Vall.clip(lower=0) + 1)
    P.Vall, P.n_series_arrays = Vall, len(arrays_all)
    # sample units (technical replicate arrays averaged)
    u = used.set_index("gsm")
    unit_of = u["sample_unit"] if C.get("unit_average") else pd.Series(list(u.index), index=u.index)
    if C.get("unit_average"):
        V = V.T.groupby(unit_of.loc[list(V.columns)].values, sort=True).mean().T
    meta_rows = {}
    for g, r in u.iterrows():
        key = unit_of.loc[g]
        rec = dict(group=r["group"], time=float(r["time"]))
        if C.get("batch"):
            m = re.search(r"hyb date (\d{4}-\d{2}-\d{2})", r["batch_or_block"])
            if not m:
                raise RuntimeError(f"{cid}: no hybridization date for {g}")
            rec["batch"] = m.group(1)
        if key in meta_rows and meta_rows[key] != rec:
            raise RuntimeError(f"{cid}: unit {key} mixes {meta_rows[key]} and {rec}")
        meta_rows[key] = rec
    meta = pd.DataFrame.from_dict(meta_rows, orient="index").loc[list(V.columns)]
    P.V, P.meta = V, meta
    P.n_arrays_used, P.n_units = int(len(used)), int(V.shape[1])
    P.q99, P.logged, P.n_features_matrix, P.n_features_prepped = q99, bool(logged), n_before, int(len(V))
    P.transform = ("square root of the deposited values, then " if C["transform"] == "sqrt" else "") + (
        "log2(x + 1) (99th percentile %.4g > 50)" % q99 if logged else
        "no log transform (99th percentile %.4g <= 50)" % q99)
    if C.get("spot_average"):
        P.transform += "; replicate spots averaged per array"
    if C.get("unit_average"):
        P.transform += "; technical replicate arrays averaged per animal and day"
    return P


# ------------------------------------------------------------------------------------------------- package runs
def run_test_intervention(V, meta, group_col, control, intervention, settings, batch_col=None):
    kw = dict(SETTINGS[settings]) if isinstance(settings, str) else dict(settings)
    if batch_col:
        kw["batch_col"] = batch_col
    t0 = time.time()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = kudirect.test_intervention(V, meta, group_col, control=control, intervention=intervention,
                                         time_col="time", **kw)
    msgs = sorted({f"{w.category.__name__}: {w.message}" for w in caught})
    return res, kw, round(time.time() - t0, 2), msgs


class Run:
    """The arrays the verdicts read, for every feature of one contrast."""

    def __init__(self, cid, res, V, meta, after_t1, group_col="group", control="control",
                 intervention="intervention"):
        self.cid = cid
        self.res = res
        self.features = list(res.index)
        self.row = {f: i for i, f in enumerate(self.features)}
        self.n = len(res)
        self.times = np.asarray(res.attrs["time_points"], float)
        self.declared = np.asarray(res.attrs["confirmed_time_points"], bool)
        gs = res.attrs["difference_stats"]
        self.difference = np.asarray(gs["estimate"], float)
        self.difference_se = np.asarray(gs["se"], float)
        self.difference_p = np.asarray(gs["p"], float)
        self.screened = np.asarray(res.attrs["screened"], bool)
        self.div = (res["divergence_call"] == "divergence").to_numpy(bool)
        self.gpc = res["difference_persistence_call"].astype(str).to_numpy(object)
        self.rpc = res["response_persistence_call"].astype(str).to_numpy(object)
        self.dtc = res["divergence_time_call"].astype(str).to_numpy(object)
        self.otc = res["onset_time_call"].astype(str).to_numpy(object)
        self.gtc = res["difference_time_call"].astype(str).to_numpy(object)
        self.div_a, self.div_b = parse_intervals(self.dtc)
        self.on_a, self.on_b = parse_intervals(self.otc)
        self.first_response_time = res["first_response_time"].to_numpy(float)
        # time points after the intervention (protocol section 3: only those count for P forms)
        self.after = np.ones(len(self.times), bool)
        if after_t1 is False:
            self.after[0] = False
        # raw cell means of the prepared values
        Vv = V.loc[self.features, list(meta.index)].to_numpy(float)
        grp = meta[group_col].astype(str).to_numpy()
        tt = meta["time"].to_numpy(float)
        self.mean_int = np.full((self.n, len(self.times)), np.nan)
        self.mean_ctl = np.full((self.n, len(self.times)), np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            for k, t in enumerate(self.times):
                self.mean_int[:, k] = np.nanmean(Vv[:, (grp == str(intervention)) & np.isclose(tt, t)], axis=1)
                self.mean_ctl[:, k] = np.nanmean(Vv[:, (grp == str(control)) & np.isclose(tt, t)], axis=1)
        self.raw_difference = self.mean_int - self.mean_ctl
        self.own = self.mean_int - self.mean_int[:, [0]]

    def tk(self, t):
        hit = np.where(np.isclose(self.times, float(t)))[0]
        return int(hit[0]) if len(hit) else None

    def confirmed(self, i, after_only=True):
        return [(k, float(t)) for k, t in enumerate(self.times)
                if self.declared[i, k] and (self.after[k] or not after_only)]

    def augmented(self):
        """result table plus per-time columns read from the attributes (model difference, its P, the step-down flags) and
        the raw cell-mean difference and own change of the intervention group"""
        out = self.res.copy()
        out.insert(0, "screened", self.screened)
        extra = {}
        for k, t in enumerate(self.times):
            s = fmt_t(t)
            extra[f"difference_estimate@{s}"] = self.difference[:, k]
            extra[f"difference_se@{s}"] = self.difference_se[:, k]
            extra[f"difference_p@{s}"] = self.difference_p[:, k]
            extra[f"difference_confirmed@{s}"] = self.declared[:, k]
            extra[f"raw_difference@{s}"] = self.raw_difference[:, k]
            extra[f"own_change@{s}"] = self.own[:, k]
        return pd.concat([out, pd.DataFrame(extra, index=out.index)], axis=1)


# ----------------------------------------------------------------------------------------------------- verdicts
def _res(verdict, detail, value, call, decided_by="", conflict=""):
    return dict(verdict=verdict, verdict_detail=detail, deciding_value=VALUE_NAME.get(value, value),
                deciding_call_column=value, deciding_call=call, decided_by=decided_by, conflict=conflict)


def verdict_for(R, i, T):
    """The verdict of PROTOCOL_v2_final.md section 3 (with amendment (c)) of feature row i of run R for the test spec T
    (dict: form, t, t2, direction, specificity). The set-level O form is read by verdict_order()."""
    form, t, t2, d = T["form"], T["t"], T["t2"], T["direction"]
    times = R.times
    if form in ("P_at", "P_by", "P_before"):
        call = R.gtc[i]
        if not R.div[i]:
            return _res(DNS, "divergence_call = not significant", "difference_time_call", call)
        conf = R.confirmed(i)
        if form == "P_at":
            cand = [(k, s) for k, s in conf if np.isclose(s, t)]
        elif form == "P_by":
            cand = [(k, s) for k, s in conf if s <= t + 1e-9]
        else:
            cand = [(k, s) for k, s in conf if s < t - 1e-9]
        ind = [(k, s) for k, s in cand if dir_ok(R.difference[i, k], d)]
        a, b = R.div_a[i], R.div_b[i]
        cert_after = bool(np.isfinite(b) and a >= t - 1e-9)
        if ind:
            k, s = ind[0]
            return _res("Consistent", f"difference confirmed at {fmt_t(s)} in the claimed direction", "difference_time_call", call,
                        f"difference at {fmt_t(s)} ({signed(R.difference[i, k])})",
                        "Contradicted route also holds: divergence certified to begin after t" if cert_after else "")
        if cand:
            k, s = cand[0]
            what = ("the difference confirmed at t has the opposite direction" if form == "P_at" else
                    "every difference confirmed at or before t has the opposite direction" if form == "P_by" else
                    "every difference confirmed before t has the opposite direction")
            return _res("Contradicted", what, "difference_time_call", call, f"difference at {fmt_t(s)} ({signed(R.difference[i, k])})")
        if cert_after:
            return _res("Contradicted", "the change point test certifies that the divergence began after t",
                        "divergence_time_call", R.dtc[i], R.dtc[i])
        later = [s for _, s in conf if s > t]
        detail = ("no difference confirmed at t" if form == "P_at" else "no difference confirmed at or before t" if form == "P_by"
                  else "no difference confirmed before t") + (f"; first confirmed difference at {fmt_t(later[0])}" if later else "")
        return _res("Effect not dated", detail, "difference_time_call", call)
    if form == "B":
        call = R.dtc[i]
        if not R.div[i]:
            return _res(DNS, "divergence_call = not significant", "divergence_time_call", call)
        k_t = R.tk(t)
        lo = float(times[k_t - 1]) if (k_t is not None and k_t > 0) else -np.inf
        hi = float(t2) if t2 is not None else float(t)
        conf = R.confirmed(i)
        pre = [(k, s) for k, s in conf if s <= lo + 1e-9 and dir_ok(R.difference[i, k], d)]
        a, b = R.div_a[i], R.div_b[i]
        inside = bool(np.isfinite(b) and a >= lo - 1e-9 and b <= hi + 1e-9)
        kb = R.tk(b) if np.isfinite(b) else None
        win = f"({fmt_t(lo)}, {fmt_t(hi)}]"
        if pre:
            k, s = pre[0]
            return _res("Contradicted", f"a difference in the claimed direction is confirmed at {fmt_t(s)}, before the "
                        f"window {win}", "difference_time_call", R.gtc[i], f"difference at {fmt_t(s)} ({signed(R.difference[i, k])})",
                        "Consistent route also holds: certified interval inside the window" if inside else "")
        if np.isfinite(b):
            if inside and kb is not None and dir_ok(R.difference[i, kb], d):
                return _res("Consistent", f"divergence time certified inside the window {win}", "divergence_time_call",
                            call, call)
            if not inside:
                return _res("Contradicted", f"the certified divergence interval lies outside the window {win}",
                            "divergence_time_call", call, call)
            return _res("Effect not dated", f"certified interval inside {win} but the difference at its end has the opposite "
                        "direction", "divergence_time_call", call)
        return _res("Effect not dated", f"no certified divergence interval (window {win})", "divergence_time_call",
                    call)
    if form == "OWN P_by":
        call = R.otc[i]
        if call == "not tested":
            return _res(DNS, "onset_time_call = not tested (outside the own-baseline screen or no change point)",
                        "onset_time_call", call)
        spec_txt, spec_ok = "", True
        if T.get("specificity"):
            sp = [(k, s) for k, s in R.confirmed(i) if s <= t + 1e-9 and dir_ok(R.difference[i, k], d)]
            spec_ok = bool(sp)
            spec_txt = (f"; specificity: difference against the control confirmed at {fmt_t(sp[0][1])} "
                        f"({signed(R.difference[i, sp[0][0]])})" if sp else "; specificity clause not met: no difference against "
                        "the control confirmed at or before t in the claimed direction")
        a, b = R.on_a[i], R.on_b[i]
        if np.isfinite(b):
            kb = R.tk(b)
            own_b = R.own[i, kb] if kb is not None else np.nan
            if b <= t + 1e-9:
                if dir_ok(own_b, d):
                    if spec_ok:
                        return _res("Consistent", f"onset time certified {call}, ending at or before t; own change "
                                    f"at {fmt_t(b)} {signed(own_b)}" + spec_txt, "onset_time_call", call, call)
                    return _res("Effect not dated", f"onset certified {call}" + spec_txt, "onset_time_call", call)
                return _res("Contradicted", f"onset certified {call} with the own change at {fmt_t(b)} in the "
                            f"opposite direction ({signed(own_b)})", "onset_time_call", call, call)
            if a >= t - 1e-9:
                return _res("Contradicted", "the change point test certifies that the onset began after t",
                            "onset_time_call", call, call)
        return _res("Effect not dated", f"onset_time_call = {call}" + spec_txt, "onset_time_call", call)
    if form in ("R", "S"):
        call = R.gpc[i]
        if not R.div[i]:
            return _res(DNS, "divergence_call = not significant", "difference_persistence_call", call)
        tail0 = float(times[-2])
        earlier = [(k, s) for k, s in R.confirmed(i) if s < tail0 - 1e-9]
        if not earlier:
            return _res("Undetermined", "amendment (c): no difference confirmed before the last two time points",
                        "difference_persistence_call", call)
        m = ({"difference transient": "Consistent", "difference persistent": "Contradicted"} if form == "R" else
             {"difference persistent": "Consistent", "difference transient": "Contradicted"})
        v = m.get(call, "Undetermined")
        return _res(v, f"difference_persistence_call = {call}; earlier confirmed difference at {fmt_t(earlier[0][1])}",
                    "difference_persistence_call", call, call if v != "Undetermined" else "")
    if form == "OWN R":
        call = R.rpc[i]
        if call == "onset not significant":
            return _res(DNS, "response_persistence_call = onset not significant (own-baseline screen not passed)",
                        "response_persistence_call", call)
        tail0 = float(times[-2])
        oa = R.first_response_time[i]
        if not (np.isfinite(oa) and oa < tail0 - 1e-9):
            return _res("Undetermined", "amendment (c): no own-baseline departure confirmed before the last two time "
                        "points", "response_persistence_call", call)
        m = {"response back to baseline": "Consistent", "response sustained": "Contradicted"}
        v = m.get(call, "Undetermined")
        return _res(v, f"response_persistence_call = {call}; first confirmed own departure at {fmt_t(oa)}",
                    "response_persistence_call", call, call if v != "Undetermined" else "")
    raise ValueError(f"form {form} has no verdict rule")


def verdict_order(call):
    m = {"B later": ("Consistent", "the test calls B (subset 2) later, so subset (1) earlier"),
         "B earlier": ("Contradicted", "the test calls B (subset 2) earlier"),
         "same sampling interval": ("Contradicted", "the test calls the same sampling interval"),
         "not significant": ("Undetermined", "order not significant"),
         "not tested": (DNS, "a set composite does not pass the order test's screen")}
    v, detail = m.get(call, ("Undetermined", f"unexpected call {call}"))
    return _res(v, detail, "layer_order_call", call, call if v in ("Consistent", "Contradicted") else "")


def evidence_kind(obj, v, R, feat):
    """the kind of evidence that decided a Consistent or Contradicted verdict (empty otherwise)"""
    if v["verdict"] not in ("Consistent", "Contradicted"):
        return ""
    col = v["deciding_call_column"]
    if col == "difference_time_call":
        m = re.match(r"difference at ([-\d.eE+]+)", v["decided_by"])
        at_first = bool(m) and np.isclose(float(m.group(1)), R.times[0])
        pre = R.res["pre_existing_call"].iat[R.row[feat]] == "pre-existing"
        return "confirmed difference at a time point (divergence test)" + (
            "; the deciding difference is at the first sampled time point" + (", which is called pre-existing" if pre else "")
            if at_first else "")
    if col == "divergence_time_call":
        return "certified divergence interval (change point test)"
    if col == "onset_time_call":
        return "certified onset interval against the group's own first time point, before the intervention (change point test)"
    if col == "difference_persistence_call":
        return "persistence test of the difference"
    if col == "response_persistence_call":
        return "persistence test of the group's response"
    return col


def base_rate(R, T):
    """count of all features of the contrast that receive Consistent for the same form, time(s), direction (and
    specificity clause), and the number of features"""
    form = T["form"]
    if form == "OWN P_by":
        rows = np.where(pd.Series(R.otc).str.startswith("began").to_numpy())[0]
    elif form == "OWN R":
        rows = np.where(R.rpc == "response back to baseline")[0]
    else:
        rows = np.where(R.div)[0]          # a feature that does not diverge is never Consistent for these forms
    n = sum(1 for i in rows if verdict_for(R, i, T)["verdict"] == "Consistent")
    return n, R.n


# -------------------------------------------------------------------------------------------- probes and genes
SYM_RE = re.compile(r"\((?:Gene symbol|GENE_SYMBOL|GENE_NAME|miRNA_ID) = ([^,]+), file")


def candidate_list(obj):
    out = []
    for p in obj["probes"]:
        src = p.get("sources", "")
        out.append(dict(probe=str(p["probe"]), sources=src, selectable=("not selectable" not in src),
                        paper_named=any(seg.strip().startswith("paper ") for seg in src.split(";")),
                        geo=("GEO annotation" in src), registry_selected=str(p.get("selected", "")),
                        registry_mean=p.get("mean_over_all_arrays", "")))
    return out


def check_candidates(obj, ann):
    """GEO-annotation candidates of the registry against the annotation file: the same probe sets?"""
    cands = candidate_list(obj)
    syms = set()
    for c in cands:
        for m in SYM_RE.finditer(c["sources"]):
            syms.update(x.strip() for x in m.group(1).split("/") if x.strip())
    if not syms:
        gene = {obj["gene"].split(" (")[0].strip()}
        hits = sorted(p for p, s in ann["symbols"].items() if s & gene)
        named = [c["probe"] for c in cands]
        sym_named = {c["probe"]: sorted(ann["symbols"].get(c["probe"], set())) for c in cands}
        return (f"no GEO-annotation candidate in the registry; the annotation maps {sorted(gene)} to {hits or 'no probe set'}"
                f" and gives {sym_named} for the paper-named {named}")
    from_annot = sorted(p for p, s in ann["symbols"].items() if s & syms)
    from_reg = sorted(c["probe"] for c in cands if c["geo"])
    if from_annot == from_reg:
        return f"equal ({len(from_reg)} probe sets for {'/'.join(sorted(syms))} in {Path(ann['path']).name})"
    return f"DIFFERENT: annotation {from_annot} against registry {from_reg} for {'/'.join(sorted(syms))}"


def choose_probe(obj, P, R, rule):
    """(feature id in the result, how it was chosen, candidate dicts with mean, rank and flags)"""
    cands = candidate_list(obj)
    step = obj["probe_rule_step"]
    if step == "averaged spots":
        names = {P.spot_name.get(c["probe"]) for c in cands}
        if len(names) != 1 or None in names:
            raise RuntimeError(f"{obj['test_id']}: spots {[c['probe'] for c in cands]} map to {names}")
        feat = names.pop()
        for c in cands:
            c.update(feature=feat, mean_all_arrays=np.nan, rank_by_mean="", in_result=feat in R.row)
        return feat, f"replicate spots averaged ({len(cands)} spots of {feat}; no choice)", cands
    for c in cands:
        c["feature"] = c["probe"]
        c["in_result"] = c["probe"] in R.row
        c["mean_all_arrays"] = float(P.Vall.loc[c["probe"]].mean()) if c["probe"] in P.Vall.index else np.nan
    ranked = sorted([c for c in cands if np.isfinite(c["mean_all_arrays"])],
                    key=lambda c: (-round(c["mean_all_arrays"], 10), c["probe"]))
    for c in cands:
        c["rank_by_mean"] = (ranked.index(c) + 1) if c in ranked else ""
    if rule == "protocol":
        if step == "paper-named":
            pool = [c for c in cands if c["paper_named"] and c["selectable"] and np.isfinite(c["mean_all_arrays"])]
            how = "protocol step 1, paper-named" + (" (two named: the higher mean)" if len(pool) > 1 else "")
        else:
            pool = [c for c in cands if c["selectable"] and np.isfinite(c["mean_all_arrays"])]
            how = "protocol step 2, highest mean over all arrays of the series"
        if not pool:
            raise RuntimeError(f"{obj['test_id']}: no selectable candidate in the series matrix")
        best = sorted(pool, key=lambda c: (-round(c["mean_all_arrays"], 10), c["probe"]))[0]
        return best["probe"], how, cands
    pool = [c for c in cands if c["selectable"] and c["in_result"]]
    if not pool:
        raise RuntimeError(f"{obj['test_id']}: no selectable candidate in the result")
    q = R.res["divergence_screen_q"]
    best = sorted(pool, key=lambda c: (np.nan_to_num(float(q.loc[c["probe"]]), nan=np.inf), c["probe"]))[0]
    return best["probe"], "minimum divergence screen q among the selectable candidates (first analysis)", cands


def spec_of(obj):
    t = obj["claimed_time"]
    t2 = obj["claimed_time_2"]
    return dict(form=obj["form"], t=None if t is None else float(t), t2=None if t2 is None else float(t2),
                direction=obj["direction"], specificity=bool(obj.get("specificity_clause")))


def tail_check(obj, R):
    """protocol section 3 window condition of R, S and OWN R: both of the last two time points after the claimed time"""
    if obj["form"] not in ("R", "S", "OWN R"):
        return ""
    tail = R.times[-2:]
    t = obj["claimed_time"]
    if obj["form"] == "S" and obj["claimed_time_2"] is not None:
        t = obj["claimed_time_2"]               # S: the end of the window the sentence places the change in
    if t is None:
        return (f"no claimed time in the registry; registry tail_ok = {obj['tail_ok']} "
                f"(tail {fmt_t(tail[0])}, {fmt_t(tail[1])})")
    ok = bool(all(x > float(t) for x in tail))
    agree = str(obj["tail_ok"]) == str(ok)
    return (f"tail {fmt_t(tail[0])}, {fmt_t(tail[1])} after {fmt_t(t)}: {ok}; registry tail_ok = {obj['tail_ok']}"
            + ("" if agree else " (DISAGREES)"))


def feature_calls(R, f):
    """the calls and values of feature f, flattened for the output tables"""
    i = R.row[f]
    r = R.res.iloc[i]
    conf = R.confirmed(i, after_only=False)
    tail = R.times[-2:]

    def ci(lo, hi, est):
        return f"[{fmt_t(lo)}, {fmt_t(hi)}]" if np.isfinite(est) else ""

    return dict(
        feature=f, divergence_call=r["divergence_call"], screen_q=float(r["divergence_screen_q"]),
        difference_time_call=r["difference_time_call"],
        confirmed_times_signed_differences="; ".join(f"{fmt_t(s)} ({signed(R.difference[i, k])})" for k, s in conf),
        confirmed_before_intervention="; ".join(fmt_t(s) for k, s in conf if not R.after[k]),
        differences_model_all_times="; ".join(f"{fmt_t(t)}: {signed(R.difference[i, k])}" for k, t in enumerate(R.times)),
        difference_p_all_times="; ".join(f"{fmt_t(t)}: {R.difference_p[i, k]:.3g}" for k, t in enumerate(R.times)),
        differences_raw_all_times="; ".join(f"{fmt_t(t)}: {signed(R.raw_difference[i, k])}" for k, t in enumerate(R.times)),
        own_change_all_times="; ".join(f"{fmt_t(t)}: {signed(R.own[i, k])}" for k, t in enumerate(R.times) if k > 0),
        pre_existing_call=r["pre_existing_call"],
        divergence_time_call=r["divergence_time_call"], divergence_time_estimate=float(r["divergence_change_point"]),
        divergence_time_ci90=ci(r["divergence_change_point_lo"], r["divergence_change_point_hi"],
                                float(r["divergence_change_point"])),
        divergence_time_q=float(r["divergence_time_q"]),
        onset_time_call=r["onset_time_call"], onset_time_estimate=float(r["onset_change_point"]),
        onset_time_ci90=ci(r["onset_change_point_lo"], r["onset_change_point_hi"], float(r["onset_change_point"])),
        onset_time_q=float(r["onset_time_q"]), first_confirmed_own_departure=float(r["first_response_time"]),
        onset_divergence_order_call=r["onset_divergence_order_call"],
        difference_persistence_call=r["difference_persistence_call"],
        difference_transient_p=float(r["difference_transient_p"]),
        difference_persistent_p=float(r["difference_persistent_p"]),
        response_persistence_call=r["response_persistence_call"],
        response_back_to_baseline_p=float(r["response_back_to_baseline_p"]),
        response_sustained_p=float(r["response_sustained_p"]),
        control_response_persistence_call=r["control_response_persistence_call"],
        tail_times=f"{fmt_t(tail[0])}, {fmt_t(tail[1])}",
        tail_differences_model=f"{signed(R.difference[i, -2])}, {signed(R.difference[i, -1])}")


# ------------------------------------------------------------------------------------------------ the order test
SET_RE = re.compile(r"subset \(1\) \[([^\]]+)\] before subset \(2\) \[([^\]]+)\]")


def set_composites(P, member_features):
    """per-sample median of the members' values standardized over the contrast's samples (mean 0, SD 1, ddof 1)"""
    Z = P.V.loc[member_features, list(P.meta.index)]
    Z = Z.sub(Z.mean(axis=1), axis=0).div(Z.std(axis=1, ddof=1), axis=0)
    return Z.median(axis=0)


def set_order_test(obj, P, R, objects, rule, out_runs):
    m = SET_RE.search(obj["gene"])
    if not m:
        raise RuntimeError(f"{obj['test_id']}: cannot read the two sets from {obj['gene']!r}")
    sets = [[g.strip() for g in m.group(k).split(",")] for k in (1, 2)]
    members, member_rows = [], []
    for k, genes in enumerate(sets, 1):
        for g in genes:
            src = [o for o in objects if o["status"] == "test" and o["contrast_id"] == obj["contrast_id"]
                   and o["gene"] == g and o["form"] != "O"]
            if not src:
                raise RuntimeError(f"{obj['test_id']}: member {g} has no registry object with its probe sets")
            feat, how, cands = choose_probe(src[0], P, R, rule)
            members.append((k, g, feat))
            for c in cands:
                member_rows.append(dict(test_id=obj["test_id"], status=obj["status"], role=f"set member, subset ({k})",
                                        gene=g, form="O", registry_object=src[0]["test_id"], candidate=c["probe"],
                                        sources=c["sources"], selectable=c["selectable"],
                                        paper_named=c["paper_named"], in_result=c["in_result"],
                                        mean_all_arrays=c["mean_all_arrays"], registry_mean=c["registry_mean"],
                                        rank_by_mean=c["rank_by_mean"], registry_selected=c["registry_selected"],
                                        chosen=(c["probe"] == feat), chosen_how=how,
                                        **(feature_calls(R, c["probe"]) if c["probe"] in R.row else {})))
    comps = [set_composites(P, [f for kk, _, f in members if kk == k]) for k in (1, 2)]
    ida, idb = f"__SET1_{obj['test_id']}__", f"__SET2_{obj['test_id']}__"
    W = pd.concat([P.V[list(P.meta.index)], pd.DataFrame([comps[0], comps[1]], index=[ida, idb])])
    pairs = pd.DataFrame({"a": [ida], "b": [idb]}, index=[obj["test_id"]])
    t0 = time.time()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        lo = kudirect.test_order_between_layers(matrix_a=W, matrix_b=W, meta=P.meta, pairs=pairs, group_col="group",
                                                control="control", intervention="intervention", time_col="time",
                                                pool_variance=R.res.attrs["pool_variance"],
                                                batch_col=R.res.attrs.get("batch_col"),
                                                **ORDER_SETTINGS)
    lo.to_csv(Path(out_runs) / f"{P.cid}__order_{obj['test_id']}.tsv", sep="\t")
    pd.DataFrame({"subset (1) composite": comps[0], "subset (2) composite": comps[1]}).to_csv(
        Path(out_runs) / f"{P.cid}__order_{obj['test_id']}__composites.tsv", sep="\t")
    o = lo.iloc[0]
    info = dict(layer_order_call=o["layer_order_call"], change_point_a=float(o["change_point_a"]),
                change_point_b=float(o["change_point_b"]),
                change_point_a_ci90=f"[{fmt_t(o['change_point_a_lo'])}, {fmt_t(o['change_point_a_hi'])}]",
                change_point_b_ci90=f"[{fmt_t(o['change_point_b_lo'])}, {fmt_t(o['change_point_b_hi'])}]",
                residual_correlation=float(o["residual_correlation"]),
                b_later_p=float(o["b_later_p"]), b_earlier_p=float(o["b_earlier_p"]),
                layer_order_p=float(o["layer_order_p"]), layer_order_q=float(o["layer_order_q"]),
                same_sampling_interval_p=float(o["same_sampling_interval_p"]),
                same_sampling_interval_q=float(o["same_sampling_interval_q"]),
                order_seconds=round(time.time() - t0, 2),
                set_members="; ".join(f"({k}) {g}: {f}" for k, g, f in members),
                order_warnings=" | ".join(sorted({str(w.message) for w in caught})))
    return info, member_rows, members


# ----------------------------------------------------------------------------------- not testable assertions
def member_genes(gene_field):
    """the genes a set assertion names: the list before the bracket when it is separated by semicolons, otherwise the
    list inside the bracket"""
    head, _, rest = str(gene_field).partition("(")
    if ";" in head:
        return [g.strip() for g in head.split(";") if g.strip()]
    return [g.strip() for g in rest.rstrip(") ").split(",") if g.strip()]


def not_testable_calls(objects, runs, preps, chosen_feature, rule):
    """The calls of every not testable assertion (not counted). An assertion about one gene has one line with the
    calls of its probe set and the verdict the rule of its form would give if the assertion were counted. A set
    assertion (no probe set of its own) has one line per named member, with the calls of the member's probe set in
    the contrast of the assertion; a member without a probe set in the registry is listed without calls."""
    rows = []
    for obj in objects:
        if obj["status"] != "not testable":
            continue
        cid = obj["contrast_id"]
        head = dict(test_id=obj["test_id"], paper=obj["paper"], claim_rows=";".join(str(x) for x in obj["claim_rows"]),
                    contrast_id=cid, gene=obj["gene"], form=obj["form"], claimed_time=obj["claimed_time"],
                    claimed_time_2=obj["claimed_time_2"], direction=obj["direction"], reason=obj["reason"])
        if cid not in runs:
            rows.append(dict(head, member="", note="contrast not run"))
            continue
        R, P = runs[cid], preps[cid]
        if obj["test_id"] in chosen_feature:
            feat = chosen_feature[obj["test_id"]]
            T = spec_of(obj)
            T["form"] = obj["form"].split(" (")[0]
            v = verdict_for(R, R.row[feat], T)
            rows.append(dict(head, member="", verdict_rule_if_counted=v["verdict"],
                             verdict_rule_detail=v["verdict_detail"], note="", **feature_calls(R, feat)))
            continue
        for g in member_genes(obj["gene"]):
            src = [o for o in objects if o["gse"] == obj["gse"] and o["gene"] == g and o["probes"]
                   and o["form"] != "O" and o["status"] in ("test", "not testable")]
            if not src:
                rows.append(dict(head, member=g, note="no probe set of this member in the registry"))
                continue
            feat, how, _ = choose_probe(src[0], P, R, rule)
            if feat not in R.row:
                rows.append(dict(head, member=g, note=f"probe set {feat} not in the prepared values"))
                continue
            rows.append(dict(head, member=g, verdict_rule_if_counted="", verdict_rule_detail="",
                             note=f"set assertion: calls of the member's probe set ({how}; probe sets of "
                                  f"{src[0]['test_id']})", **feature_calls(R, feat)))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------- first significance
FS_ALPHA = 0.05
FS_ND = "not decided"
FIRST_SIGNIFICANCE = (
    "Per-time-point moderated t (the difference statistics of test_intervention(), without the divergence screen and the "
    "step-down), Benjamini-Hochberg across the features of the contrast at each time point, significant at q < 0.05. "
    "The own change of the intervention group against its own first time point is tested in the same way, with the "
    "within-cell variance of the group and its empirical Bayes prior. Only time points after the intervention count. "
    "Binary reading: a change is called present or absent at the time points the claim names. P at, by or before t: "
    "Consistent when a qualifying time point (t; at or before t; before t) is significant in the claimed direction; "
    "Contradicted when the significant qualifying time points all have the opposite direction. OWN P by t: the same "
    "on the own change, with a significant difference against the control at or before t when the sentence has the "
    "specificity clause. B: Consistent when the first significant time point in the claimed direction lies in the "
    "claimed window; Contradicted when it lies before the window. S: Consistent when both of the last two time "
    "points are significant in the claimed direction; Contradicted when an earlier time point is and neither of the "
    "last two is significant. R (OWN R on the own change): Consistent when an earlier time point is significant in "
    "the claimed direction and neither of the last two is significant; Contradicted when an earlier one is and the "
    "last time point is still significant in that direction. O: not decided. Dating reading: as the binary reading, "
    "and each change is dated at its first significant time point in the claimed direction. P by t (before t) is "
    "Contradicted when that time point lies after t (at or after t); B is Contradicted when it lies after the "
    "claimed window; O is Consistent when the median first significant time point of the members of set (1) lies "
    "before that of set (2), and Contradicted when it lies at or after it. Every other case is not decided.")


def bh_all(p):
    """BH across all features, a feature without a P value counted as P = 1 (the rule of the package's pre-existing
    call); q is NaN where P is"""
    p = np.asarray(p, float)
    q = extra.bh(np.where(np.isfinite(p), p, 1.0))
    return np.where(np.isfinite(p), q, np.nan)


def own_change_stats(P, R, group="intervention"):
    """Moderated t of the change of one group against its own first time point at every later time point, with the
    within-cell variance of the group's own cells and the empirical Bayes prior fitted to it (the statistic that the
    onset screen of the package reads with its default baseline variance). Returns (estimate, P), features x time
    points with NaN in the first column; None for a contrast with a batch term."""
    if "batch" in P.meta.columns:
        return None
    sel = (P.meta["group"].astype(str) == group).to_numpy()
    cols = list(P.meta.index[sel])
    X = P.V.loc[R.features, cols].to_numpy(float)
    tt = P.meta.loc[cols, "time"].to_numpy(float)
    K = len(R.times)
    M, N, SS = np.full((R.n, K), np.nan), np.zeros((R.n, K)), np.zeros(R.n)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for k, t in enumerate(R.times):
            sub = X[:, np.isclose(tt, t)]
            N[:, k] = np.sum(~np.isnan(sub), axis=1)
            M[:, k] = np.nanmean(sub, axis=1)
            SS += np.nansum((sub - M[:, [k]]) ** 2, axis=1)
    df = N.sum(axis=1) - (N > 0).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        s2 = SS / df
        s2[df <= 0] = np.nan
        prior = extra.fit_prior(s2, df)
        E, Pv = np.full((R.n, K), np.nan), np.full((R.n, K), np.nan)
        for k in range(1, K):
            E[:, k] = M[:, k] - M[:, 0]
            Pv[:, k] = extra.moderated_t(E[:, k], np.sqrt(1 / N[:, k] + 1 / N[:, 0]), s2, df, *prior)[1]
    return E, Pv


class FirstSig:
    """per-time-point BH q values of the difference and of the own change of the intervention group, for one contrast"""

    def __init__(self, R, P):
        K = len(R.times)
        self.q = np.column_stack([bh_all(R.difference_p[:, k]) for k in range(K)])
        with np.errstate(invalid="ignore"):
            self.sig = self.q < FS_ALPHA
        own = own_change_stats(P, R)
        self.own = self.own_p = self.own_q = self.own_sig = None
        if own is not None:
            self.own, self.own_p = own
            self.own_q = np.column_stack([np.full(R.n, np.nan)] + [bh_all(self.own_p[:, k]) for k in range(1, K)])
            with np.errstate(invalid="ignore"):
                self.own_sig = self.own_q < FS_ALPHA


def fs_verdict(R, F, i, T):
    """The verdict of feature row i under first significance in the two readings (FIRST_SIGNIFICANCE). Returns a dict:
    fs_binary, fs_dating, fs_detail, fs_first_significant_time (claimed direction; own change for the OWN forms)."""
    form, t, t2, d = T["form"], T["t"], T["t2"], T["direction"]
    times, K = R.times, len(R.times)
    aft = [k for k in range(K) if R.after[k]]
    sig, difference = F.sig[i], R.difference[i]
    sig_dir = [k for k in aft if sig[k] and dir_ok(difference[k], d)]
    first = float(times[sig_dir[0]]) if sig_dir else np.nan

    def res(b, dt, detail, first_=None):
        return dict(fs_binary=b, fs_dating=dt, fs_detail=detail,
                    fs_first_significant_time=first if first_ is None else first_)

    if form in ("P_at", "P_by", "P_before"):
        qual = [k for k in aft if (np.isclose(times[k], t) if form == "P_at" else times[k] <= t + 1e-9
                                   if form == "P_by" else times[k] < t - 1e-9)]
        qs = [k for k in qual if sig[k]]
        qsd = [k for k in qs if dir_ok(difference[k], d)]
        if qsd:
            k = qsd[0]
            return res("Consistent", "Consistent", f"difference significant at {fmt_t(times[k])} in the claimed direction "
                       f"({signed(difference[k])}, q {F.q[i, k]:.3g})")
        if qs:
            return res("Contradicted", "Contradicted", "every significant difference at a qualifying time point has the "
                       "opposite direction")
        if form != "P_at" and sig_dir:
            return res(FS_ND, "Contradicted", f"no significant difference at a qualifying time point; first significant "
                       f"time point in the claimed direction {fmt_t(first)}, after the claimed time")
        return res(FS_ND, FS_ND, "no significant difference at a qualifying time point")
    if form == "OWN P_by":
        if F.own_q is None:
            return res(FS_ND, FS_ND, "own change not computed for a contrast with a batch term", np.nan)
        own_sig = [k for k in range(1, K) if F.own_sig[i, k]]
        own_dir = [k for k in own_sig if dir_ok(F.own[i, k], d)]
        first_own = float(times[own_dir[0]]) if own_dir else np.nan
        qual = [k for k in own_sig if times[k] <= t + 1e-9]
        quald = [k for k in qual if dir_ok(F.own[i, k], d)]
        spec = [k for k in aft if times[k] <= t + 1e-9 and sig[k] and dir_ok(difference[k], d)]
        if quald:
            k = quald[0]
            txt = f"own change significant at {fmt_t(times[k])} ({signed(F.own[i, k])}, q {F.own_q[i, k]:.3g})"
            if not T.get("specificity"):
                return res("Consistent", "Consistent", txt, first_own)
            if spec:
                return res("Consistent", "Consistent", txt + f"; specificity: difference against the control significant "
                           f"at {fmt_t(times[spec[0]])} ({signed(difference[spec[0]])}, q {F.q[i, spec[0]]:.3g})", first_own)
            return res(FS_ND, FS_ND, txt + "; specificity clause not met: no significant difference against the control at "
                       "or before t in the claimed direction", first_own)
        if qual:
            return res("Contradicted", "Contradicted", "every significant own change at or before t has the "
                       "opposite direction", first_own)
        if own_dir:
            return res(FS_ND, "Contradicted", f"no significant own change at or before t; first significant own "
                       f"change in the claimed direction at {fmt_t(first_own)}, after the claimed time", first_own)
        return res(FS_ND, FS_ND, "no significant own change at or before t", first_own)
    if form in ("R", "S"):
        early = [k for k in aft if k < K - 2 and sig[k] and dir_ok(difference[k], d)]
        tail_any = bool(sig[K - 2] or sig[K - 1])
        if form == "S":
            if all(sig[k] and dir_ok(difference[k], d) for k in (K - 2, K - 1)):
                return res("Consistent", "Consistent", "difference significant in the claimed direction at both of the last "
                           "two time points")
            if early and not tail_any:
                return res("Contradicted", "Contradicted", f"difference significant at {fmt_t(times[early[0]])} and at "
                           "neither of the last two time points")
            return res(FS_ND, FS_ND, "neither condition holds")
        if early and not tail_any:
            return res("Consistent", "Consistent", f"difference significant at {fmt_t(times[early[0]])} and at neither of "
                       "the last two time points")
        if early and sig[K - 1] and dir_ok(difference[K - 1], d):
            return res("Contradicted", "Contradicted", f"difference significant at {fmt_t(times[early[0]])} and still "
                       f"significant in the same direction at the last time point ({signed(difference[K - 1])}, "
                       f"q {F.q[i, K - 1]:.3g})")
        return res(FS_ND, FS_ND, "neither condition holds")
    if form == "OWN R":
        if F.own_q is None:
            return res(FS_ND, FS_ND, "own change not computed for a contrast with a batch term", np.nan)
        osig, own = F.own_sig[i], F.own[i]
        early = [k for k in range(1, K - 2) if osig[k] and dir_ok(own[k], d)]
        first_own = float(times[early[0]]) if early else np.nan
        tail_any = bool(osig[K - 2] or osig[K - 1])
        if early and not tail_any:
            return res("Consistent", "Consistent", f"own change significant at {fmt_t(times[early[0]])} and at "
                       "neither of the last two time points", first_own)
        if early and osig[K - 1] and dir_ok(own[K - 1], d):
            return res("Contradicted", "Contradicted", f"own change significant at {fmt_t(times[early[0]])} and "
                       f"still significant in the same direction at the last time point ({signed(own[K - 1])}, "
                       f"q {F.own_q[i, K - 1]:.3g})", first_own)
        return res(FS_ND, FS_ND, "neither condition holds", first_own)
    if form == "B":
        k_t = R.tk(t)
        lo = float(times[k_t - 1]) if (k_t is not None and k_t > 0) else -np.inf
        hi = float(t2) if t2 is not None else float(t)
        win = f"({fmt_t(lo)}, {fmt_t(hi)}]"
        if not sig_dir:
            return res(FS_ND, FS_ND, f"no significant difference in the claimed direction (window {win})")
        if lo < first <= hi + 1e-9:
            return res("Consistent", "Consistent", f"first significant time point {fmt_t(first)} inside the window {win}")
        if first <= lo:
            return res("Contradicted", "Contradicted", f"first significant time point {fmt_t(first)} before the "
                       f"window {win}")
        return res(FS_ND, "Contradicted", f"first significant time point {fmt_t(first)} after the window {win}")
    raise ValueError(f"form {form} has no first-significance rule")


def fs_order(R, F, members, direction):
    """set-level order under the dating reading: median first significant time point of the members of each set"""
    firsts = {1: [], 2: []}
    for k, g, feat in members:
        i = R.row[feat]
        hit = [j for j in range(len(R.times)) if R.after[j] and F.sig[i, j] and dir_ok(R.difference[i, j], direction)]
        firsts[k].append((g, float(R.times[hit[0]]) if hit else np.nan))
    med = {k: (float(np.median([x for _, x in v if np.isfinite(x)])) if any(np.isfinite(x) for _, x in v) else np.nan)
           for k, v in firsts.items()}
    txt = "; ".join(f"set ({k}) median {fmt_t(med[k]) if np.isfinite(med[k]) else 'none'} ("
                    + ", ".join(f"{g} {fmt_t(x) if np.isfinite(x) else 'none'}" for g, x in firsts[k]) + ")"
                    for k in (1, 2))
    if not (np.isfinite(med[1]) and np.isfinite(med[2])):
        v = FS_ND
    else:
        v = "Consistent" if med[1] < med[2] else "Contradicted"
    return dict(fs_binary=FS_ND, fs_dating=v, fs_detail="first significant time points: " + txt,
                fs_first_significant_time=med[1])


def three_way(v):
    return v if v in ("Consistent", "Contradicted") else "neither"


def write_first_significance(out, objects, T, runs, preps, chosen_feature, order_members):
    """first_significance_*.tsv (module docstring). T is the table of tests.tsv."""
    F = {cid: FirstSig(runs[cid], preps[cid]) for cid in runs}
    kud = dict(zip(T.test_id, T.verdict))
    rows = []
    for obj in objects:
        if obj["status"] not in ("test", "not testable"):
            continue
        tid, cid = obj["test_id"], obj["contrast_id"]
        rec = dict(test_id=tid, status=obj["status"], paper=obj["paper"],
                   claim_rows=";".join(str(x) for x in obj["claim_rows"]), contrast_id=cid, gene=obj["gene"],
                   form=obj["form"], claimed_time=obj["claimed_time"], claimed_time_2=obj["claimed_time_2"],
                   direction=obj["direction"], specificity_clause=bool(obj.get("specificity_clause")),
                   feature=chosen_feature.get(tid, ""), verdict=kud.get(tid, ""))
        if cid not in runs:
            rows.append(rec)
            continue
        R, Fc = runs[cid], F[cid]
        if obj["form"] == "O" and tid in order_members:
            rec.update(fs_order(R, Fc, order_members[tid], obj["direction"]))
        elif tid in chosen_feature:
            i = R.row[chosen_feature[tid]]
            Ts = spec_of(obj)
            Ts["form"] = obj["form"].split(" (")[0]
            rec.update(fs_verdict(R, Fc, i, Ts))
            rec["difference_q_all_times"] = "; ".join(f"{fmt_t(t)}: {Fc.q[i, k]:.3g}" for k, t in enumerate(R.times))
            if Fc.own_q is not None:
                rec["own_change_q_all_times"] = "; ".join(f"{fmt_t(t)}: {Fc.own_q[i, k]:.3g}"
                                                          for k, t in enumerate(R.times) if k > 0)
                rec["own_change_p_all_times"] = "; ".join(f"{fmt_t(t)}: {Fc.own_p[i, k]:.3g}"
                                                          for k, t in enumerate(R.times) if k > 0)
        if obj["status"] == "test" and "fs_dating" in rec:
            rec["same_as_kudirect_binary"] = three_way(rec["verdict"]) == three_way(rec["fs_binary"])
            rec["same_as_kudirect_dating"] = three_way(rec["verdict"]) == three_way(rec["fs_dating"])
        rows.append(rec)
    FT = pd.DataFrame(rows)
    FT.to_csv(out / "first_significance_tests.tsv", sep="\t", index=False)
    te = FT[FT.status == "test"]
    readings = (("kudirect", "verdict"), ("first_significance_binary", "fs_binary"),
                ("first_significance_dating", "fs_dating"))
    crows = []
    for cr in sorted({int(x) for o in objects for x in o["claim_rows"]}):
        ids = [o["test_id"] for o in objects if cr in o["claim_rows"]]
        sub = te[te.test_id.isin(ids)]
        rec = dict(claim_row=cr, paper="; ".join(sorted({o["paper"] for o in objects if cr in o["claim_rows"]})),
                   n_tests=len(sub))
        for name, col in readings:
            rec[f"claim_verdict_{name}"] = claim_verdict(list(sub[col]), len(sub))
            rec[f"contradicted_tests_{name}"] = "; ".join(f"{r.test_id} {r.gene} {r.form}" for r in sub.itertuples()
                                                         if getattr(r, col) == "Contradicted")
        crows.append(rec)
    FC = pd.DataFrame(crows)
    FC.to_csv(out / "first_significance_claims.tsv", sep="\t", index=False)
    prows = []
    for paper in sorted({o["paper"] for o in objects}):
        sub = te[te.paper == paper]
        crs = sorted({int(x) for o in objects if o["paper"] == paper for x in o["claim_rows"]})
        rec = dict(paper=paper, n_claim_rows=len(crs), n_tests=len(sub))
        for name, col in readings:
            rec[f"paper_verdict_{name}"] = claim_verdict(list(sub[col]), len(sub))
            cv = FC[FC.claim_row.isin(crs)][f"claim_verdict_{name}"].value_counts()
            rec[f"claims_supported_{name}"] = int(cv.get("supported", 0))
            rec[f"claims_contradicted_{name}"] = int(cv.get("contradicted", 0))
            rec[f"claims_data_cannot_decide_{name}"] = int(cv.get("not decided: the data cannot decide", 0))
        prows.append(rec)
    FP = pd.DataFrame(prows)
    FP.to_csv(out / "first_significance_papers.tsv", sep="\t", index=False)
    cnt = []
    for name, col in readings:
        for k, n in te[col].value_counts().items():
            cnt.append(dict(table=f"tests by verdict, {name}", key=k, n=int(n)))
        for k, n in FC[f"claim_verdict_{name}"].value_counts().items():
            cnt.append(dict(table=f"claims by verdict, {name}", key=k, n=int(n)))
        for k, n in FP[f"paper_verdict_{name}"].value_counts().items():
            cnt.append(dict(table=f"papers by verdict, {name}", key=k, n=int(n)))
    for name, col in readings[1:]:
        same = te["verdict"].map(three_way) == te[col].map(three_way)
        cnt.append(dict(table=f"tests with the same three-way outcome as kudirect, {name}", key="same", n=int(same.sum())))
        cnt.append(dict(table=f"tests with the same three-way outcome as kudirect, {name}", key="different",
                        n=int((~same).sum())))
        for (a, b), n in te.groupby(["verdict", col]).size().items():
            cnt.append(dict(table=f"tests, kudirect verdict by {name}", key=f"{a} | {b}", n=int(n)))
    pf = te[te.form.isin(["P_at", "P_by", "P_before"])]
    kc, fc = pf.verdict == "Consistent", pf.fs_binary == "Consistent"
    cnt.append(dict(table="P-form tests", key="n", n=int(len(pf))))
    cnt.append(dict(table="P-form tests", key="same Consistent or not under kudirect and first significance",
                    n=int((kc == fc).sum())))
    cnt.append(dict(table="P-form tests", key="Consistent under kudirect", n=int(kc.sum())))
    cnt.append(dict(table="P-form tests", key="Consistent under kudirect and under first significance",
                    n=int((kc & fc).sum())))
    cnt.append(dict(table="P-form tests", key="Consistent under first significance", n=int(fc.sum())))
    pd.DataFrame(cnt).to_csv(out / "first_significance_counts.tsv", sep="\t", index=False)
    drows = []
    for cid, R in runs.items():
        Fc = F[cid]
        K = len(R.times)
        first = np.full(R.n, np.nan)
        for k in range(K - 1, -1, -1):
            first[Fc.sig[:, k]] = R.times[k]
        dtc, otc = pd.Series(R.dtc), pd.Series(R.otc)
        began_first = otc.eq(f"began in ({fmt_t(R.times[0])}, {fmt_t(R.times[1])}]")
        drows.append(dict(
            contrast_id=cid, features=R.n, diverging_features=int(R.div.sum()),
            diverging_with_divergence_time_began_in=int((dtc.str.startswith("began").to_numpy() & R.div).sum()),
            diverging_with_divergence_time_at_or_before_t1=int((dtc.str.startswith("at or before").to_numpy()
                                                                 & R.div).sum()),
            features_significant_at_any_time_point=int(np.isfinite(first).sum()),
            diverging_first_significant_at_t1=int((R.div & (first == R.times[0])).sum()),
            diverging_first_significant_after_t1=int((R.div & (first > R.times[0])).sum()),
            diverging_never_significant=int((R.div & ~np.isfinite(first)).sum()),
            onset_time_began_in=int(otc.str.startswith("began").sum()),
            onset_time_began_in_first_interval=int(began_first.sum()),
            pre_existing_calls=int((R.res["pre_existing_call"] == "pre-existing").sum()),
            significant_at_t1=int(Fc.sig[:, 0].sum()),
            own_change_computed=Fc.own_q is not None))
    pd.DataFrame(drows).to_csv(out / "first_significance_datasets.tsv", sep="\t", index=False)
    return {name: dict(tests={k: int(n) for k, n in te[col].value_counts().items()},
                       claims={k: int(n) for k, n in FC[f"claim_verdict_{name}"].value_counts().items()})
            for name, col in readings}


# ------------------------------------------------------------------------------------------------------ main
OBJ_KEYS = ["test_id", "status", "paper", "paper_reference", "gse", "platform", "contrast_id", "control", "intervention",
            "genotype_or_stratum", "unit", "grid", "time_of_intervention_relative_to_t1", "batch_col", "design_file",
            "gene", "probe_rule_step", "form", "time_word", "claimed_time", "claimed_time_2", "window", "direction",
            "own_group", "specificity_clause", "tail_ok", "hedged", "hedge_words", "reason", "batch_check", "notes",
            "submitted_test"]


def object_base(obj, sentences):
    sids = obj.get("sentence_ids") or []
    loc, sha = [], []
    for s in sids:
        sid = s["sentence_id"]
        loc.append(f"{sid}: {s.get('section', '')}; {s.get('page', '')}; {s.get('column', '')} [{s.get('role', '')}]")
        sha.append(f"{sid}: {sentences.get(sid, {}).get('sha256', 'MISSING')}")
    base = {k: obj.get(k) for k in OBJ_KEYS}
    base["claim_rows"] = ";".join(str(x) for x in obj["claim_rows"])
    base["source_specs"] = ";".join(obj.get("source_specs") or [])
    base["sentence_ids"] = ";".join(s["sentence_id"] for s in sids)
    base["sentences_with_locator"] = " | ".join(loc)
    base["sentence_sha256"] = " | ".join(sha)
    base["registry_probe_candidates"] = ";".join(str(p["probe"]) for p in obj["probes"])
    base["registry_selected_probe"] = ";".join(str(p["probe"]) for p in obj["probes"] if p.get("selected") == "yes")
    return base


RULE_RE = re.compile(r"^(E[1-5]|DECISIONS\.md 1\.\d|amendment \([a-f]\)|protocol section \d)")


def first_rule(reason):
    """the first rule a reason names (E1-E5, DECISIONS.md 1.x, amendment (x), protocol section n)"""
    m = RULE_RE.match(str(reason).strip())
    return m.group(1) if m else str(reason).split(":")[0][:60]


def claim_verdict(verdicts, n_tests):
    """DECISIONS.md 1.5"""
    if "Contradicted" in verdicts:
        return "contradicted"
    if "Consistent" in verdicts:
        return "supported"
    if n_tests:
        return "not decided: the data cannot decide"
    return "not decided: the sentence is not testable"


def main(argv=None):
    ap = argparse.ArgumentParser(description="Test published timing claims")
    ap.add_argument("--registry", default=None,
                    help="default inputs/registry.json (inputs/first_run/registry.json with --first-run)")
    ap.add_argument("--designs", default=str(INPUTS / "designs"))
    ap.add_argument("--sentences", default=str(INPUTS / "sentences.tsv"))
    ap.add_argument("--transforms", default=str(INPUTS / "value_transforms.tsv"))
    ap.add_argument("--protocol", default=str(INPUTS / "PROTOCOL_v2_final.md"))
    ap.add_argument("--protocol-sha", default=str(INPUTS / "PROTOCOL_v2_final.sha256"))
    ap.add_argument("--matrices", default=str(DATA / "matrices"), help="folder of the GEO series matrices (README.md)")
    ap.add_argument("--annot", default=str(DATA / "annot"), help="folder of the GEO platform annotation files (README.md)")
    ap.add_argument("--out", default=None, help="default output (output/first_run with --first-run)")
    ap.add_argument("--settings", choices=["default", "registered", "last_time_point"], default="default")
    ap.add_argument("--first-run", action="store_true",
                    help="read the registry of the first run (inputs/first_run/registry.json); default --out output/first_run")
    ap.add_argument("--first-significance", action="store_true",
                    help="also write the verdicts under per-time-point moderated t with BH across features (two readings)")
    ap.add_argument("--probe-rule", choices=["protocol", "minq"], default="protocol")
    ap.add_argument("--contrasts", nargs="*", default=None, help="restrict to these contrast ids (debugging)")
    ap.add_argument("--no-base-rates", action="store_true", help="skip the base rates (debugging)")
    args = ap.parse_args(argv)
    if args.registry is None:
        args.registry = str(INPUTS / "first_run" / "registry.json" if args.first_run else INPUTS / "registry.json")
    if args.out is None:
        args.out = str(HERE / "output" / "first_run" if args.first_run else HERE / "output")
    started = datetime.datetime.now().isoformat(timespec="seconds")
    t_start = time.time()
    out = check_out_dir(args.out)
    runs_dir = out / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    reg = json.loads(Path(args.registry).read_text(encoding="utf-8"))
    proto = check_protocol(args.protocol, args.protocol_sha, reg.get("protocol_sha256"))
    print(f"protocol SHA-256 {proto['sha256']} (matches PROTOCOL_v2_final.sha256 and registry.json)", flush=True)
    objects = reg["objects"]
    if len(objects) != reg.get("n_objects", len(objects)):
        raise RuntimeError("registry n_objects disagrees with the object list")
    S = pd.read_csv(args.sentences, sep="\t", dtype=str).fillna("")
    sentences = {a: dict(sha256=b) for a, b in zip(S["sentence_id"], S["sha256"])}
    missing_sent = sorted({s["sentence_id"] for o in objects for s in (o.get("sentence_ids") or [])} - set(sentences))
    if missing_sent:
        raise RuntimeError(f"sentence ids not in sentences.tsv: {missing_sent[:10]}")
    transforms = pd.read_csv(args.transforms, sep="\t", dtype=str).fillna("")
    design_index = load_design_index(args.designs)
    check_contrast_rules(design_index, transforms)

    run_ids = sorted({o["contrast_id"] for o in objects if o["status"] in ("test", "not testable")
                      and o["contrast_id"] in CONTRASTS})
    if args.contrasts:
        run_ids = [c for c in run_ids if c in args.contrasts]
    mcache, acache, runs, preps, summaries, run_log = {}, {}, {}, {}, [], {}
    for cid in run_ids:
        P = prepare_contrast(cid, args.designs, args.matrices, args.annot, mcache, acache)
        idx = design_index.loc[cid]
        grid_reg = [float(x) for x in idx["grid"].split(",")]
        firsts = {o["time_of_intervention_relative_to_t1"] for o in objects if o["contrast_id"] == cid}
        if len(firsts) != 1:
            raise RuntimeError(f"{cid}: time_of_intervention_relative_to_t1 differs between objects: {firsts}")
        after_t1 = not next(iter(firsts)).startswith("after")
        batch = "batch" if CONTRASTS[cid].get("batch") else None
        res, kw, secs, msgs = run_test_intervention(P.V, P.meta, "group", "control", "intervention", args.settings,
                                                    batch)
        R = Run(cid, res, P.V, P.meta, after_t1)
        if [float(t) for t in R.times] != grid_reg:
            raise RuntimeError(f"{cid}: package grid {list(R.times)} differs from the registry grid {grid_reg}")
        runs[cid], preps[cid] = R, P
        R.augmented().to_csv(runs_dir / f"{cid}.tsv", sep="\t")
        attrs = {k: v for k, v in res.attrs.items() if k not in ("confirmed_time_points", "screened", "difference_stats")}
        attrs = json.loads(json.dumps(attrs, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)))
        (runs_dir / f"{cid}.attrs.json").write_text(json.dumps(dict(
            attrs=attrs, settings_passed=kw, warnings=msgs, t1_after_intervention=after_t1,
            transform=P.transform, q99=P.q99,
            meta=P.meta.reset_index().rename(columns={"index": "sample_unit"}).to_dict("records")), indent=1),
            encoding="utf-8")
        dtc = pd.Series(R.dtc)
        summaries.append(dict(
            contrast_id=cid, gse=P.gse, platform=P.platform, unit=idx["unit"], grid=idx["grid"],
            t1_after_intervention=after_t1, arrays_in_series_matrix=int(mcache[P.gse][0].shape[1]),
            arrays_used=P.n_arrays_used, sample_units_used=P.n_units, cells=idx["cells_sample_units"],
            transform=P.transform, batch_col=batch or "none", rows_in_series_matrix=P.n_series_matrix_rows,
            features_before_missing_filter=P.n_features_matrix, features=R.n,
            diverging_features=int(R.div.sum()),
            smallest_screen_q=float(np.nanmin(res["divergence_screen_q"].to_numpy(float))),
            divergence_time_began_in=int(dtc.str.startswith("began").sum()),
            divergence_time_at_or_before_t1=int(dtc.str.startswith("at or before").sum()),
            features_with_certified_divergence_time=int(dtc.str.startswith(("began", "at or before")).sum()),
            features_with_certified_onset_time=int(pd.Series(R.otc).str.startswith("began").sum()),
            difference_transient=int((R.gpc == "difference transient").sum()), difference_persistent=int((R.gpc == "difference persistent").sum()),
            settings=json.dumps(kw), seconds=secs, warnings=" | ".join(msgs),
            spot_averaging=json.dumps(P.spot_info) if P.spot_info else "",
            matrix=P.matrix_path, matrix_sha256=P.matrix_sha256))
        run_log[cid] = dict(seconds=secs, settings=kw, warnings=msgs)
        print(f"  {cid}: {R.n} features, {int(R.div.sum())} diverge, min q {summaries[-1]['smallest_screen_q']:.3g}, "
              f"{secs} s", flush=True)

    # ------------------------------------------------------------------------------------------ the objects
    rows, prow, order_members, chosen_feature = [], [], {}, {}
    for obj in objects:
        base = object_base(obj, sentences)
        base.update(settings=args.settings, probe_rule=args.probe_rule)
        cid = obj["contrast_id"]
        if obj["status"] == "exclude" or cid not in runs or not obj["probes"]:
            if obj["status"] == "test":
                if cid in CONTRASTS and args.contrasts:
                    base.update(verdict="not run (--contrasts)", verdict_detail="")
                    rows.append(base)
                    continue
                raise RuntimeError(f"{obj['test_id']}: a test without a runnable contrast or probe")
            base.update(verdict="Excluded" if obj["status"] == "exclude" else "Not testable",
                        verdict_detail=obj["reason"])
            rows.append(base)
            continue
        R, P = runs[cid], preps[cid]
        T = spec_of(obj)
        if obj["status"] == "not testable":         # calls are reported for information; the form word is normalized
            T["form"] = obj["form"].split(" (")[0]
        if obj["form"] == "O":
            info, mrows, order_members[obj["test_id"]] = set_order_test(obj, P, R, objects, args.probe_rule,
                                                                        runs_dir)
            base.update(info)
            vo = verdict_order(info["layer_order_call"])
            base.update(vo)
            base["evidence_kind"] = "order between layers test (set composites)" if vo["verdict"] in (
                "Consistent", "Contradicted") else ""
            base.update(probe_chosen="set composites (per-sample median of the standardized members)",
                        probe_chosen_how=f"members by the {args.probe_rule} probe rule", base_rate=np.nan,
                        base_rate_note="not defined for a set-level order test (no feature-level analogue)")
            if obj["status"] == "not testable":
                base.update(verdict="Not testable", verdict_detail=obj["reason"])
            rows.append(base)
            for r_ in mrows:
                prow.append(dict(r_, contrast_id=cid, settings=args.settings, probe_rule=args.probe_rule))
            continue
        ann = annotation(args.annot, P.platform, acache)
        base["candidates_check"] = check_candidates(obj, ann)
        feat, how, cands = choose_probe(obj, P, R, args.probe_rule)
        if feat not in R.row:
            raise RuntimeError(f"{obj['test_id']}: chosen feature {feat} not in the result of {cid}")
        reg_sel = [c["probe"] for c in cands if c["registry_selected"] == "yes"]
        chosen_mean = [c.get("mean_all_arrays") for c in cands if c["feature"] == feat][0]
        base.update(probe_chosen=feat, probe_chosen_how=how, probe_chosen_mean_all_arrays=chosen_mean,
                    probe_chosen_equals_registry=("averaged spots" if obj["probe_rule_step"] == "averaged spots"
                                                  else str(reg_sel == [feat])),
                    n_candidates=len(cands),
                    n_candidates_diverging=int(sum(1 for f in {c["feature"] for c in cands}
                                                   if f in R.row and R.div[R.row[f]])))
        base.update(feature_calls(R, feat))
        chosen_feature[obj["test_id"]] = feat
        base["tail_condition"] = tail_check(obj, R)
        if obj["status"] == "not testable":
            base.update(verdict="Not testable", verdict_detail=obj["reason"],
                        calls_note="calls reported for information; the object is not counted")
        else:
            v = verdict_for(R, R.row[feat], T)
            base.update(v)
            base["evidence_kind"] = evidence_kind(obj, v, R, feat)
            if not args.no_base_rates:
                n_c, n_all = base_rate(R, T)
                base.update(base_rate=n_c / n_all, base_rate_n=n_c, base_rate_features=n_all)
        rows.append(base)
        seen = set()
        for c in cands:
            f = c["feature"]
            if (c["probe"], f) in seen:
                continue
            seen.add((c["probe"], f))
            cv = feature_calls(R, f) if f in R.row else dict(feature=f)
            vv = verdict_for(R, R.row[f], T) if f in R.row else {}
            prow.append(dict(test_id=obj["test_id"], status=obj["status"], role="gene", contrast_id=cid,
                             gene=obj["gene"], form=obj["form"], claimed_time=obj["claimed_time"],
                             settings=args.settings, probe_rule=args.probe_rule, candidate=c["probe"],
                             sources=c["sources"], selectable=c["selectable"], paper_named=c["paper_named"],
                             in_result=c["in_result"], mean_all_arrays=c.get("mean_all_arrays"),
                             registry_mean=c["registry_mean"], rank_by_mean=c.get("rank_by_mean"),
                             registry_selected=c["registry_selected"], chosen=(f == feat),
                             verdict_with_this_probe=vv.get("verdict", ""),
                             verdict_detail_with_this_probe=vv.get("verdict_detail", ""), **cv))
    T = pd.DataFrame(rows)
    PA = pd.DataFrame(prow)
    T.to_csv(out / "tests.tsv", sep="\t", index=False)
    PA.to_csv(out / "probes_all.tsv", sep="\t", index=False)
    pd.DataFrame(summaries).to_csv(out / "dataset_summary.tsv", sep="\t", index=False)

    # ------------------------------------------------------------------------------- claims and papers
    tested = T[T.status == "test"]
    crows = []
    for cr in sorted({int(x) for o in objects for x in o["claim_rows"]}):
        ids = [o["test_id"] for o in objects if cr in o["claim_rows"]]
        sub = T[T.test_id.isin(ids)]
        te = sub[sub.status == "test"]
        vc = te.verdict.value_counts()
        crows.append(dict(
            claim_row=cr, paper="; ".join(sorted(set(sub.paper))), n_objects=len(sub), n_tests=len(te),
            **{f"n_{v.replace(' ', '_')}": int(vc.get(v, 0)) for v in VERDICTS},
            n_not_testable=int((sub.status == "not testable").sum()), n_excluded=int((sub.status == "exclude").sum()),
            n_hedged_tests=int(te.hedged.astype(str).eq("True").sum()),
            claim_verdict=claim_verdict(list(te.verdict), len(te)),
            decided_tests="; ".join(f"{r.test_id} {r.gene} {r.form} {r.verdict}" for r in te.itertuples()
                                    if r.verdict in ("Consistent", "Contradicted")),
            tests="; ".join(f"{r.test_id} {r.verdict}" for r in te.itertuples()),
            not_testable="; ".join(f"{r.test_id} {r.gene}" for r in sub[sub.status == "not testable"].itertuples()),
            exclusion_rules="; ".join(sorted({first_rule(r.reason) for r in sub[sub.status == "exclude"].itertuples()}))))
    C = pd.DataFrame(crows)
    C.to_csv(out / "claims.tsv", sep="\t", index=False)
    prows = []
    for paper in sorted({o["paper"] for o in objects}):
        sub = T[T.paper == paper]
        te = sub[sub.status == "test"]
        vc = te.verdict.value_counts()
        crs = sorted({int(x) for o in objects if o["paper"] == paper for x in o["claim_rows"]})
        cv = C[C.claim_row.isin(crs)].claim_verdict.value_counts()
        prows.append(dict(
            paper=paper, claim_rows=";".join(str(x) for x in crs), n_claim_rows=len(crs), n_tests=len(te),
            **{f"n_{v.replace(' ', '_')}": int(vc.get(v, 0)) for v in VERDICTS},
            n_not_testable=int((sub.status == "not testable").sum()), n_excluded=int((sub.status == "exclude").sum()),
            claims_supported=int(cv.get("supported", 0)), claims_contradicted=int(cv.get("contradicted", 0)),
            claims_data_cannot_decide=int(cv.get("not decided: the data cannot decide", 0)),
            claims_not_testable=int(cv.get("not decided: the sentence is not testable", 0)),
            paper_verdict=claim_verdict(list(te.verdict), len(te))))
    PP = pd.DataFrame(prows)
    PP.to_csv(out / "papers.tsv", sep="\t", index=False)
    cnt = []
    for what, ser in (("tests by verdict", tested.verdict), ("claims by verdict", C.claim_verdict),
                      ("papers by verdict", PP.paper_verdict), ("objects by status", T.status)):
        for k, n in ser.value_counts().items():
            cnt.append(dict(table=what, key=k, n=int(n)))
    for (paper, v), n in tested.groupby(["paper", "verdict"]).size().items():
        cnt.append(dict(table="tests by paper and verdict", key=f"{paper} | {v}", n=int(n)))
    for (form, v), n in tested.groupby(["form", "verdict"]).size().items():
        cnt.append(dict(table="tests by form and verdict", key=f"{form} | {v}", n=int(n)))
    dec = tested[tested.verdict.isin(["Consistent", "Contradicted"])]
    for (v, dv), n in dec.groupby(["verdict", "deciding_value"]).size().items():
        cnt.append(dict(table="decided tests by deciding value", key=f"{v} | {dv}", n=int(n)))
    for (v, ek), n in dec.groupby(["verdict", "evidence_kind"]).size().items():
        cnt.append(dict(table="decided tests by kind of evidence", key=f"{v} | {ek}", n=int(n)))
    for k, n in tested[tested.hedged.astype(str) == "True"].verdict.value_counts().items():
        cnt.append(dict(table="hedged tests by verdict", key=k, n=int(n)))
    for k, n in tested[tested.pre_existing_call.astype(str) == "pre-existing"].verdict.value_counts().items():
        cnt.append(dict(table="tests whose chosen probe is pre-existing, by verdict", key=k, n=int(n)))
    conf = tested[tested.conflict.fillna("").astype(str) != ""]
    cnt.append(dict(table="tests where both a Consistent and a Contradicted route hold", key="n", n=int(len(conf))))
    pd.DataFrame(cnt).to_csv(out / "counts.tsv", sep="\t", index=False)

    # --------------------------------------------------------- not testable assertions; first significance
    not_testable_calls(objects, runs, preps, chosen_feature, args.probe_rule).to_csv(
        out / "not_testable_calls.tsv", sep="\t", index=False)
    fs_counts = None
    if args.first_significance:
        fs_counts = write_first_significance(out, objects, T, runs, preps, chosen_feature, order_members)

    # ------------------------------------------------------------------------------------------- run_info
    pkg_files = sorted(Path(kudirect.__file__).parent.glob("*.py"))
    pkg_hash = hashlib.sha256()
    for p in pkg_files:
        pkg_hash.update(p.name.encode() + bytes.fromhex(sha256_file(p)))
    import scipy
    info = dict(
        runner=str(Path(__file__).resolve()), runner_sha256=sha256_file(Path(__file__).resolve()),
        command=" ".join([sys.executable] + sys.argv), started=started,
        finished=datetime.datetime.now().isoformat(timespec="seconds"), seconds=round(time.time() - t_start, 1),
        settings=args.settings, test_intervention_arguments=SETTINGS[args.settings], order_arguments=ORDER_SETTINGS,
        probe_rule=args.probe_rule, protocol=proto,
        registry=dict(path=str(args.registry), sha256=sha256_file(args.registry), first_run=bool(args.first_run)),
        first_significance=(dict(rule=FIRST_SIGNIFICANCE, alpha=FS_ALPHA, counts=fs_counts)
                            if args.first_significance else None),
        package=dict(name="kudirect", version=kudirect.__version__, path=str(Path(kudirect.__file__).parent),
                     files={p.name: sha256_file(p) for p in pkg_files}, combined_sha256=pkg_hash.hexdigest()),
        python=sys.version, numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__,
        platform=platform.platform(), dont_write_bytecode=sys.dont_write_bytecode,
        inputs={str(p): sha256_file(p) for p in [Path(args.registry), Path(args.sentences), Path(args.transforms),
                                                  Path(args.protocol), Path(args.protocol_sha)]
                + sorted(Path(args.designs).glob("*.tsv"))},
        series_matrices={g: dict(path=str(v[1]), sha256=v[2]) for g, v in mcache.items()},
        annotations={g: dict(path=str(v["path"]), sha256=v["sha256"]) for g, v in acache.items()},
        contrasts=run_log, contrast_rules=CONTRASTS,
        counts=dict(objects=len(T), tests=int(len(tested)),
                    tests_by_verdict={k: int(v) for k, v in tested.verdict.value_counts().items()},
                    claims_by_verdict={k: int(v) for k, v in C.claim_verdict.value_counts().items()},
                    papers_by_verdict={k: int(v) for k, v in PP.paper_verdict.value_counts().items()}))
    (out / "run_info.json").write_text(json.dumps(info, indent=1, default=str), encoding="utf-8")
    print("tests by verdict:", info["counts"]["tests_by_verdict"], flush=True)
    print("claims by verdict:", info["counts"]["claims_by_verdict"], flush=True)
    print("papers by verdict:", info["counts"]["papers_by_verdict"], flush=True)
    print(f"done in {info['seconds']} s -> {out}", flush=True)
    return T


if __name__ == "__main__":
    main()
