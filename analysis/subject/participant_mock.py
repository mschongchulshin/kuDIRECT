# -*- coding: utf-8 -*-
"""Repeated measures: the subject term of kudirect.test_intervention (subject_col), checked on real data and in simulations.

part "participant"  Participant-level mock comparisons in the placebo groups of three vaccine studies (GSE124533 CRC305A
                    and CRC305C, GSE124689). Every division of the placebo participants into three against three
                    (with all time points of a participant in one group) is analysed without and with subject_col.
                    All placebo participants receive the same treatment, so every call is false. 570 divisions
                    (280 + 280 + 10); with --sizes 3,4 also the divisions into four against four (35 + 35).
part "simulation"   Simulated repeated measures with known truth: two groups, six time points, 3, 6 or 30 subjects per
                    group, 1,000 features, a subject effect that makes up 0, 30, 60 or 90% of the variance (12 cells),
                    40 data sets without an effect and 20 with effects per cell, analysed without and with subject_col.

Usage:
  python participant_mock.py --geo-dir DIR --out DIR [--workers N] [--parts participant,simulation] [--sizes 3,4]
                             [--null-sets 40] [--signal-sets 20] [--require-version X.Y.Z]
See README.md."""
import sys

sys.dont_write_bytecode = True

import argparse
import itertools
import json
import os
import platform
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
HELDOUT = REPO / "analysis" / "heldout"
INPUTS = HELDOUT / "inputs"

try:
    import kudirect
except ImportError:
    sys.path.insert(0, str(REPO / "src"))
    import kudirect

N_FEAT = 1000
PLACEBO_GROUPS = [("GSE124533_crc305a_stamaril", "GSE124533 CRC305A placebo"),
                  ("GSE124533_crc305c_agrippal", "GSE124533 CRC305C placebo"),
                  ("GSE124689_crc305d_fluadd", "GSE124689 placebo")]
# the two analyses: without the subject term and with it (subject_col names the column with the participant)
ANALYSES = {"without": {}, "with": dict(subject_col="subject")}

# ------------------------------------------------------------------------------------------------ values and labels
LABEL = {"divergence": "Divergence at any time point", "difference_time": "Time points with a difference",
         "pre_existing": "Pre-existing difference", "divergence_time": "Divergence time", "onset_time": "Onset time",
         "order": "Order of onset and divergence", "difference_persistence": "Difference transient or persistent",
         "response_persistence": "Response back to baseline or sustained (intervention group)",
         "control_response_persistence": "Response back to baseline or sustained (control group)"}
VALUES = list(LABEL)
CALL_COL = {"divergence": "divergence_call", "pre_existing": "pre_existing_call", "divergence_time": "divergence_time_call",
            "onset_time": "onset_time_call", "order": "onset_divergence_order_call",
            "difference_persistence": "difference_persistence_call", "response_persistence": "response_persistence_call",
            "control_response_persistence": "control_response_persistence_call"}
# the calls that count as a call of each value (a feature with one of these calls has a call)
CALLED = {"divergence": ["divergence"], "pre_existing": ["pre-existing"],
          "divergence_time": ["began in", "at or before"], "onset_time": ["began in"],
          "order": ["onset first", "divergence first", "same sampling interval"],
          "difference_persistence": ["difference transient", "difference persistent"],
          "response_persistence": ["response back to baseline", "response sustained"],
          "control_response_persistence": ["response back to baseline", "response sustained"]}
# the order of the values within one data set and analysis in simulation_runs.tsv and simulation_summary.tsv
ROW_ORDER = ["difference_persistence", "difference_time", "divergence", "divergence_time", "onset_time", "order",
             "pre_existing", "control_response_persistence", "response_persistence"]


def count_calls(res):
    """Per value, the number of features (for the time points with a difference: of feature x time point pairs) with a call."""
    c = kudirect.calls(res)
    out = {"difference_time": int(np.asarray(res.attrs["confirmed_time_points"], bool).sum())}
    for v, words in CALLED.items():
        s = c[CALL_COL[v]].astype(str)
        hit = s.str.startswith(tuple(words)) if v in ("divergence_time", "onset_time") else s.isin(words)
        out[v] = int(hit.sum())
    return out


def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return float("nan"), float("nan")
    ph = k / n
    den = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / den
    h = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return 100 * max(0.0, c - h), 100 * min(1.0, c + h)


def write_tsv(df, path):
    df.to_csv(path, sep="\t", index=False, lineterminator="\n")


def log(msg, fh=None):
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    if fh is not None:
        fh.write(line + "\n")
        fh.flush()


# ----------------------------------------------------------------------------------------------------- real data
def series_path(geo_dir, gse):
    root = Path(geo_dir)
    for p in (root / f"{gse}_series_matrix.txt.gz", root / gse / f"{gse}_series_matrix.txt.gz",
              root / "_field" / gse / f"{gse}_series_matrix.txt.gz"):
        if p.exists():
            return p
    raise FileNotFoundError(f"series matrix of {gse} not found under {root}")


def prepare(geo_dir, out, fh):
    """The placebo samples of the three studies, prepared as in the held-out analysis (heldout/run_heldout.py,
    step prepare): log2(x + 1) when the 99th percentile exceeds 50, features with more than 30% missing values removed,
    then the 1,000 features of largest variance over all samples of the contrast (placebo and vaccine groups) that have
    no missing value. Writes <out>/prepared/<cid>/X.tsv.gz (placebo samples) and meta.tsv (sample, participant, time)."""
    sys.path.insert(0, str(HELDOUT))
    import run_heldout as rh
    C = pd.read_csv(INPUTS / "contrasts.tsv", sep="\t", dtype={"control": str, "intervention": str}).set_index("cid")
    cache = {}
    for cid, _ in PLACEBO_GROUPS:
        c = C.loc[cid]
        des = pd.read_csv(INPUTS / "designs" / f"{cid}.tsv", sep="\t", dtype={"gsm": str, "group": str, "replicate": str})
        if c.gse not in cache:
            cache = {c.gse: rh.read_series_matrix(series_path(geo_dir, c.gse), columns=sorted(
                set().union(*[set(pd.read_csv(INPUTS / "designs" / f"{x}.tsv", sep="\t", usecols=["gsm"]).gsm)
                              for x in C.index[C.gse == c.gse]])))}
            log(f"read {c.gse}: {cache[c.gse].shape[0]} features x {cache[c.gse].shape[1]} samples", fh)
        V = rh.prep(cache[c.gse], list(des.gsm))
        W = V[list(des.gsm)]
        W = W[W.notna().all(axis=1)]
        W = W.loc[W.var(axis=1).sort_values(ascending=False).index[:N_FEAT]]
        ctl = des[des.group == str(c.control)]
        d = Path(out) / "prepared" / cid
        d.mkdir(parents=True, exist_ok=True)
        W[list(ctl.gsm)].to_csv(d / "X.tsv.gz", sep="\t", compression="gzip")
        pd.DataFrame({"sample": ctl.gsm.values, "participant": ctl.replicate.values,
                      "time": ctl.time.astype(float).values}).to_csv(d / "meta.tsv", sep="\t", index=False)
        log(f"{cid}: {W.shape[0]} features, {ctl.replicate.nunique()} placebo participants, {len(ctl)} samples", fh)


def divisions(parts, size):
    """Every division of the participants into two groups of `size` (the first group holds the smallest participant)."""
    out = []
    for a in itertools.combinations(parts, size):
        rest = [p for p in parts if p not in a]
        for b in itertools.combinations(rest, size):
            if a < b:
                out.append((a, b))
    return out


_CACHE = {}


def load_prepared(out, cid):
    if cid not in _CACHE:
        d = Path(out) / "prepared" / cid
        X = pd.read_csv(d / "X.tsv.gz", sep="\t", index_col=0)
        meta = pd.read_csv(d / "meta.tsv", sep="\t", dtype={"participant": str}).set_index("sample")
        _CACHE[cid] = (X, meta)
    return _CACHE[cid]


def division_job(arg):
    out, cid, label, size, k, a, b = arg
    X, meta = load_prepared(out, cid)
    m = meta[meta.participant.isin(a + b)].copy()
    m["subject"] = m.participant
    m["group"] = np.where(m.participant.isin(a), "control", "case")
    rows = []
    for name, kw in ANALYSES.items():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = kudirect.test_intervention(X[list(m.index)], m[["group", "time", "subject"]], "group", "control", "case",
                                           time_col="time", warn_first_time_point=False, confirm="stagewise",
                                           timing="change_point", min_reps=2, n_boot=200, seed=k % 20, **kw)
        row = dict(size=size, group=label, cid=cid, division=k, seed=k % 20, analysis=name, samples=len(m),
                   features=len(r), time_points_analysed=len(r.attrs["time_points"]))
        row.update(count_calls(r))
        rows.append(row)
    return rows


def run_participant(out, sizes, workers, fh):
    t0 = time.time()
    jobs = []
    for size in sizes:
        for cid, label in PLACEBO_GROUPS:
            _, meta = load_prepared(out, cid)
            parts = sorted(meta.participant.unique())
            if len(parts) < 2 * size:
                log(f"{label}: {len(parts)} placebo participants, left out of the {size} against {size} divisions", fh)
                continue
            spl = divisions(parts, size)
            log(f"{label}: {len(parts)} placebo participants, {len(spl)} divisions of {size} against {size}", fh)
            jobs += [(str(out), cid, label, size, k, a, b) for k, (a, b) in enumerate(spl)]
    with ProcessPoolExecutor(workers) as ex:
        D = pd.DataFrame([r for rows in ex.map(division_job, jobs, chunksize=4) for r in rows])
    D = D.sort_values(["size", "cid", "division", "analysis"], kind="stable")
    tab = Path(out) / "tables"
    tab.mkdir(exist_ok=True)
    write_tsv(D, tab / "participant_runs.tsv")
    rows = []
    for (size, analysis), g in D.groupby(["size", "analysis"], sort=False):
        for scope, gg in list(g.groupby("group", sort=False)) + [("all groups", g)]:
            for v in VALUES:
                k = int((gg[v] > 0).sum())
                lo, hi = wilson(k, len(gg))
                units = gg.features * (gg.time_points_analysed if v == "difference_time" else 1)
                rows.append(dict(size=size, analysis=analysis, group=scope, value=LABEL[v], divisions=len(gg),
                                 with_false_call=k, share_pct=100 * k / len(gg), wilson_lo=lo, wilson_hi=hi,
                                 false_calls=int(gg[v].sum()), largest_in_one_division=int(gg[v].max()),
                                 median_in_one_division=float(gg[v].median()), units=int(units.sum()),
                                 per_feature_rate_pct=100 * gg[v].sum() / units.sum()))
    S = pd.DataFrame(rows)
    write_tsv(S, tab / "participant_summary.tsv")
    # layout of Supplementary Table 6: per value, mock comparisons with a false positive, share and false calls, per size and analysis
    A = S[S.group == "all groups"]
    T = pd.DataFrame({"Value": [LABEL[v] for v in VALUES]})
    for size in sizes:
        for analysis in ("without", "with"):
            a = A[(A["size"] == size) & (A.analysis == analysis)].set_index("value")
            pre = f"{size} against {size}, {analysis} subject_col"
            T[f"{pre}, mock comparisons with a false positive"] = [int(a.loc[LABEL[v], "with_false_call"]) for v in VALUES]
            T[f"{pre}, mock comparisons with a false positive (%)"] = [round(float(a.loc[LABEL[v], "share_pct"]), 1) for v in VALUES]
            T[f"{pre}, false positives"] = [int(a.loc[LABEL[v], "false_calls"]) for v in VALUES]
            T[f"{pre}, divisions"] = int(a.divisions.iloc[0])
    write_tsv(T, tab / "participant_table.tsv")
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    print(T.to_string(index=False))
    log(f"participant mock: {len(D)} runs ({len(D) // 2} divisions) in {time.time() - t0:.0f} s", fh)


# ---------------------------------------------------------------------------------------------------- simulation
def rho_of(rho, G, rng, kappa=6.0):
    """Subject share of the variance per feature: 0 if rho is 0, otherwise Beta with mean rho (features differ)."""
    if rho <= 0:
        return np.zeros(G)
    return rng.beta(rho * kappa, (1 - rho) * kappa, G)


def simulate(S, rho, seed, signal, G=1000, Tn=6, effect=(2.0, 3.0)):
    """Two groups, Tn time points, S subjects per group, each sampled at every time point and in one group only.
    The variance of a feature is sd^2, of which the share rho_g is a stable subject effect. signal=False: no effect.
    signal=True: 5% of the features each of four types, effect 2 to 3 SD: A sustained divergence from time 3,
    B transient divergence at times 3 and 4, C constant difference at every time point (pre-existing), D both groups respond
    from time 2 and the intervention group moves further from time 4. Returns X, meta and the true call per feature."""
    rng = np.random.default_rng(seed)
    sd = 0.3 * np.exp(rng.normal(0, 0.3, G))
    rg = rho_of(rho, G, rng)
    m = rng.uniform(6, 10, G)
    typ = np.full(G, "null", dtype=object)
    if signal:
        u = rng.random(G)
        for k, t_ in enumerate(("A", "B", "C", "D")):
            typ[(u >= 0.05 * k) & (u < 0.05 * (k + 1))] = t_
    d = rng.choice([-1.0, 1.0], G) * rng.uniform(effect[0], effect[1], G) * sd
    times = np.arange(1, Tn + 1, dtype=float)
    mu = {"control": np.zeros((G, Tn)), "case": np.zeros((G, Tn))}
    for j, t in enumerate(times):
        mu["case"][:, j] += np.where(typ == "A", d * (t >= 3), 0) + np.where(typ == "B", d * ((t == 3) | (t == 4)), 0)
        mu["case"][:, j] += np.where(typ == "C", d, 0) + np.where(typ == "D", d * (t >= 2) + d * (t >= 4), 0)
        mu["control"][:, j] += np.where(typ == "D", d * (t >= 2), 0)
    cols, rows = [], []
    sb, sw = sd * np.sqrt(rg), sd * np.sqrt(1 - rg)
    for group in ("control", "case"):
        for s in range(S):
            b = sb * rng.standard_normal(G)
            for j, t in enumerate(times):
                e = rng.standard_normal(G)             # independent residual at every time point
                cols.append(m + mu[group][:, j] + b + sw * e)
                rows.append((f"{group}_s{s}_t{int(t)}", group, t, f"{group}_s{s}"))
    X = pd.DataFrame(np.column_stack(cols), index=[f"f{i}" for i in range(G)], columns=[r[0] for r in rows])
    meta = pd.DataFrame(rows, columns=["sample", "group", "time", "subject"]).set_index("sample")
    tmap = lambda dct: pd.Series(typ, index=X.index).map(dct).to_numpy()
    truth = pd.DataFrame({"type": typ}, index=X.index)
    truth["divergence"] = np.where(typ != "null", "divergence", "none")
    truth["pre_existing"] = np.where(typ == "C", "pre-existing", "none")
    truth["divergence_time"] = tmap({"null": "none", "A": "began in (2, 3]", "B": "began in (2, 3]",
                                     "C": "at or before 1", "D": "began in (3, 4]"})
    truth["onset_time"] = tmap({"null": "none", "A": "began in (2, 3]", "B": "began in (2, 3]", "C": "none",
                                "D": "began in (1, 2]"})
    truth["order"] = tmap({"null": "none", "A": "same sampling interval", "B": "same sampling interval", "C": "none",
                           "D": "onset first"})
    truth["difference_persistence"] = tmap({"null": "none", "A": "difference persistent", "B": "difference transient", "C": "difference persistent",
                                     "D": "difference persistent"})
    truth["response_persistence"] = tmap({"null": "none", "A": "response sustained", "B": "response back to baseline",
                                          "C": "none", "D": "response sustained"})
    truth["control_response_persistence"] = np.where(typ == "D", "response sustained", "none")
    truth.attrs["difference"] = (mu["case"] - mu["control"]) != 0
    return X, meta, truth


NO_CALL = {"not significant", "not tested", "undetermined", "divergence not significant", "onset not significant",
           "not significant at every t"}


def score(res, truth):
    """Per value: (calls made, false calls, right calls, features or feature x time point pairs with a true call,
    units). A false call is a call on a feature whose true call is another call or none."""
    c = kudirect.calls(res)
    out = {}
    for v in VALUES:
        if v == "difference_time":
            dec = np.asarray(res.attrs["confirmed_time_points"], bool)
            difference = truth.attrs["difference"]
            out[v] = (int(dec.sum()), int((dec & ~difference).sum()), int((dec & difference).sum()), int(difference.sum()), int(dec.size))
            continue
        call = c[CALL_COL[v]].astype(str).to_numpy()
        made = ~np.isin(call, list(NO_CALL))
        tr = truth[v].to_numpy()
        right = made & (call == tr)
        out[v] = (int(made.sum()), int((made & ~right).sum()), int(right.sum()), int((tr != "none").sum()), len(call))
    return out


def sim_job(a):
    S, rho, seed, signal = a
    X, meta, truth = simulate(S, rho, seed, signal)
    rows = []
    for name, kw in ANALYSES.items():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = kudirect.test_intervention(X, meta, "group", "control", "case", time_col="time", seed=0, **kw)
        for v, (calls, false, right, targets, units) in score(r, truth).items():
            rows.append(dict(subjects_per_group=S, rho=rho, seed=seed, signal=signal, analysis=name, value=v,
                             calls=calls, false=false, right=right, targets=targets, units=units))
    return rows


def run_simulation(out, workers, n_null, n_signal, fh):
    t0 = time.time()
    cells = [(S, rho) for S in (3, 6, 30) for rho in (0.0, 0.3, 0.6, 0.9)]
    jobs = []
    for ci, (S, rho) in enumerate(cells):
        jobs += [(S, rho, 1000 * ci + s, False) for s in range(n_null)]
        jobs += [(S, rho, 1000 * ci + 500 + s, True) for s in range(n_signal)]
    jobs.sort(key=lambda j: -j[0])                     # the large designs first
    log(f"simulation: {len(cells)} cells, {len(jobs)} data sets x 2 analyses", fh)
    with ProcessPoolExecutor(workers) as ex:
        D = pd.DataFrame([r for rows in ex.map(sim_job, jobs, chunksize=1) for r in rows])
    D["value_rank"] = D.value.map(ROW_ORDER.index)
    D = D.sort_values(["subjects_per_group", "rho", "signal", "seed", "analysis", "value_rank"], kind="stable")
    D = D.drop(columns="value_rank")
    tab = Path(out) / "tables"
    tab.mkdir(exist_ok=True)
    write_tsv(D, tab / "simulation_runs.tsv")
    rows = []
    for (S, rho, v, analysis), g in D.groupby(["subjects_per_group", "rho", "value", "analysis"], sort=False):
        n0, n1 = g[~g.signal], g[g.signal]
        k = int((n0.false > 0).sum())
        lo, hi = wilson(k, len(n0))
        rows.append(dict(subjects_per_group=S, rho=rho, value=LABEL[v], analysis=analysis, null_data_sets=len(n0),
                         null_with_false_call=k, null_share_pct=100 * k / max(len(n0), 1), null_wilson_lo=lo,
                         null_wilson_hi=hi, signal_data_sets=len(n1), calls=int(n1.calls.sum()),
                         false_calls=int(n1.false.sum()),
                         false_share_of_calls_pct=100 * n1.false.sum() / max(n1.calls.sum(), 1),
                         right_calls=int(n1.right.sum()), targets=int(n1.targets.sum()),
                         power_pct=100 * n1.right.sum() / max(n1.targets.sum(), 1)))
    S_ = pd.DataFrame(rows)
    write_tsv(S_, tab / "simulation_summary.tsv")
    # layout of Supplementary Table 7: largest share over the 12 cells, and the power without an individual effect (rho 0)
    T = pd.DataFrame({"Value": [LABEL[v] for v in VALUES]})
    for col, head in (("null_share_pct", "Null data sets with a false positive, largest share (%)"),
                      ("false_share_of_calls_pct", "False positives among calls, largest share (%)")):
        for analysis in ("without", "with"):
            a = S_[S_.analysis == analysis].groupby("value")[col].max()
            T[f"{head}, {analysis} subject_col"] = [float(a[LABEL[v]]) for v in VALUES]
    T["cells"] = S_.groupby(["subjects_per_group", "rho"]).ngroups
    for n in (3, 6, 30):
        for analysis in ("without", "with"):
            a = S_[(S_.analysis == analysis) & (S_.rho == 0.0) & (S_.subjects_per_group == n)].set_index("value")
            T[f"Power without an individual effect (%), {n} individuals per group, {analysis} subject_col"] = [
                float(a.loc[LABEL[v], "power_pct"]) for v in VALUES]
    write_tsv(T, tab / "simulation_table.tsv")
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    print(T.round(1).to_string(index=False))
    log(f"simulation: {len(jobs)} data sets in {time.time() - t0:.0f} s", fh)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--geo-dir", default=None, help="folder of the GEO series matrices GSE124533 and GSE124689 "
                                                     "(see ../heldout/README.md); needed for part participant")
    ap.add_argument("--out", required=True, help="output folder")
    ap.add_argument("--workers", type=int, default=4, help="parallel processes (default 4)")
    ap.add_argument("--parts", default="participant,simulation", help="comma list of participant, simulation")
    ap.add_argument("--sizes", default="3", help="participants per group in the real-data divisions (default 3; 3,4 adds four against four)")
    ap.add_argument("--null-sets", type=int, default=40, help="simulated data sets without an effect per cell (default 40)")
    ap.add_argument("--signal-sets", type=int, default=20, help="simulated data sets with effects per cell (default 20)")
    ap.add_argument("--require-version", default=None, help="stop unless kudirect has this version")
    a = ap.parse_args()
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / "tables").mkdir(exist_ok=True)
    parts = a.parts.split(",")
    if a.require_version and kudirect.__version__ != a.require_version:
        raise SystemExit(f"kudirect {kudirect.__version__} found, {a.require_version} required")
    with open(out / "participant_mock.log", "a", encoding="utf-8") as fh:
        log(f"participant_mock.py parts {a.parts}; kudirect {kudirect.__version__} from {os.path.dirname(kudirect.__file__)}; "
            f"Python {platform.python_version()}, numpy {np.__version__}, pandas {pd.__version__}", fh)
        t0 = time.time()
        sizes = [int(x) for x in a.sizes.split(",")]
        if "participant" in parts:
            if not a.geo_dir:
                raise SystemExit("--geo-dir is needed for part participant")
            prepare(a.geo_dir, out, fh)
            run_participant(out, sizes, a.workers, fh)
        if "simulation" in parts:
            run_simulation(out, a.workers, a.null_sets, a.signal_sets, fh)
        json.dump(dict(kudirect=kudirect.__version__, parts=parts, sizes=sizes, null_sets=a.null_sets,
                       signal_sets=a.signal_sets, seconds=round(time.time() - t0, 1)),
                  open(out / "run_info.json", "w", encoding="utf-8"), indent=1)
        log(f"done ({time.time() - t0:.0f} s)", fh)


if __name__ == "__main__":
    main()
