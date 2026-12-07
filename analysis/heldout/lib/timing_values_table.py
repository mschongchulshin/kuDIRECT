"""The timing values that kuDIRECT returned on every real data set of the paper.

One row per analysis and one row per group of analyses:
  published-claims contrasts   the claims driver run with 200 and with 2,000 bootstrap draws (folders given with
                               --claims200 and --claims2000: <folder>/<contrast>.tsv and .attrs.json; written by
                               ../timing_values/claims_runs.py), optionally checked against another claims run
                               (--claims-check);
  influenza, separate          14 analyses (7 layers x 2 genotypes), and
  influenza, joint             2 analyses of the six layers measured in the same animals: the first analyses run with
                               the influenza driver's loader and settings at B = 200 and B = 2,000 (folder given with
                               --flu-b, written by ../timing_values/influenza_runs.py), checked against the run folder
                               of the influenza driver given with --flu-run (ind_first_<layer>_<genotype>.tsv,
                               joint_first_<genotype>.tsv); layer order, lag and lag change are read from that run folder;
  held-out, analysed halves    12 contrasts x 20 divisions (the driver's kudirect step and additional_kudirect_runs.py);
  held-out sets, all replicates, 1,000-feature universe and every complete feature (full_set_runs.py);
  mock comparisons             8 control groups x 20: every call is false (context row).
The rows of the published-claims contrasts and of the influenza experiment are written only when their folders are given
(run_heldout.py passes --claims-b200, --claims-b2000, --influenza-b and --influenza-run).
Columns: features; diverging features; divergence-time calls at or before t1, began in (t1, t2], began in a later
interval; onset-time calls and those after the first interval; order of onset and divergence: tested features, onset
first, divergence first and same sampling interval with 200 bootstrap draws, and the same with 2,000 draws; replicates per
group and time point. The first interval is taken from the time grid of each analysis, and every call string is checked
to name two adjacent grid times.
Writes <out>/additional/tables/timing_by_analysis.tsv, timing_table.tsv (groups), influenza_layer_tests.tsv, timing_checks.tsv,
and <out>/additional/timing_values.tsv (the table as it prints: the group rows, then one row per analysis).
Usage: python -B timing_values_table.py [--flu-run DIR] [--flu-b DIR] [--claims200 DIR] [--claims2000 DIR]
                                         [--claims-check DIR]"""
import argparse
import ast
import glob
import json
import os
import re
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--flu-run", default="")
ap.add_argument("--flu-b", default="")
ap.add_argument("--claims200", default="")
ap.add_argument("--claims2000", default="")
ap.add_argument("--claims-check", dest="claims_scored", default="")
args = ap.parse_args()

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from additional_common import *  # noqa: E402,F401,F403   (reads HELDOUT_OUT, set by the driver)

_BEG = re.compile(r"^began in \((-?[0-9.eE+-]+), (-?[0-9.eE+-]+)\]$")
_AOB = re.compile(r"^at or before (-?[0-9.eE+-]+)$")
LAYERS = ["lung_rna", "lung_protein", "blood_rna", "mln_rna", "lung_metab", "plasma_metab", "gut_species"]
GENOS = ["WT", "IFNAR_KO"]
USE = ["divergence_call", "pre_existing_call", "divergence_time_call", "onset_time_call", "onset_divergence_order_call",
       "onset_first_p", "divergence_first_p", "onset_divergence_order_q", "divergence_time_q", "onset_time_q", "layer"]
CHECKS = []


def classify_time(series, times, kind):
    t = sorted(float(x) for x in times)
    out = dict(at_or_before_t1=0, began_first=0, began_later=0)
    for v, n in series.astype(str).value_counts().items():
        m, a = _BEG.match(v), _AOB.match(v)
        if m:
            lo, hi = float(m.group(1)), float(m.group(2))
            ka, kb = int(np.argmin([abs(lo - x) for x in t])), int(np.argmin([abs(hi - x) for x in t]))
            assert abs(t[ka] - lo) < 1e-9 and abs(t[kb] - hi) < 1e-9 and kb == ka + 1, (v, t)
            out["began_first" if ka == 0 else "began_later"] += int(n)
        elif a:
            assert kind == "divergence" and abs(float(a.group(1)) - t[0]) < 1e-9, (v, t)
            out["at_or_before_t1"] += int(n)
        else:
            assert v in ("not significant", "not tested", "nan"), v
    return out


def read(path):
    with open(path, encoding="utf-8") as f:
        head = f.readline().rstrip("\r\n").split("\t")
    keep = [0] + [i for i, c in enumerate(head) if i > 0 and c in USE]
    d = pd.read_csv(path, sep="\t", index_col=0, usecols=keep, low_memory=False)
    d.index = d.index.astype(str)
    return d


def order_counts(d):
    o = d["onset_divergence_order_call"].astype(str)
    tested = int(pd.to_numeric(d["onset_first_p"], errors="coerce").notna().sum())
    q = pd.to_numeric(d["onset_divergence_order_q"], errors="coerce")
    return dict(order_tested=tested, onset_first=int((o == "onset first").sum()),
                divergence_first=int((o == "divergence first").sum()), same=int((o == "same sampling interval").sum()),
                smallest_q=float(q.min()) if q.notna().any() else np.nan)


def count(d, times, d2000=None):
    diverging = d["divergence_call"].astype(str).eq("divergence")
    dt = classify_time(d["divergence_time_call"], times, "divergence")
    on = classify_time(d["onset_time_call"], times, "onset")
    assert int((pd.to_numeric(d["divergence_time_q"], errors="coerce") < 0.05).sum()) == sum(dt.values())
    assert int((pd.to_numeric(d["onset_time_q"], errors="coerce") < 0.05).sum()) == on["began_first"] + on["began_later"]
    o = order_counts(d)
    rec = dict(features=len(d), time_points=len(times), diverging=int(diverging.sum()),
               pre_existing=int(d["pre_existing_call"].astype(str).eq("pre-existing").sum()),
               dt_at_or_before_t1=dt["at_or_before_t1"], dt_first_interval=dt["began_first"], dt_later=dt["began_later"],
               onset_calls=on["began_first"] + on["began_later"], onset_first_interval=on["began_first"], onset_later=on["began_later"],
               order_tested=o["order_tested"], order_onset_first_B200=o["onset_first"],
               order_divergence_first_B200=o["divergence_first"], order_same_B200=o["same"], order_smallest_q_B200=o["smallest_q"])
    if d2000 is not None:
        assert list(d2000.index) == list(d.index)
        o2 = order_counts(d2000)
        assert o2["order_tested"] == o["order_tested"]
        rec.update(order_onset_first_B2000=o2["onset_first"], order_divergence_first_B2000=o2["divergence_first"],
                   order_same_B2000=o2["same"], order_smallest_q_B2000=o2["smallest_q"],
                   diverging_differs_B2000=int((d2000["divergence_call"].astype(str) != d["divergence_call"].astype(str)).sum()),
                   dt_calls_B2000=int((pd.to_numeric(d2000["divergence_time_q"], errors="coerce") < 0.05).sum()),
                   dt_after_t1_B2000=int(d2000["divergence_time_call"].astype(str).str.startswith("began in").sum()),
                   onset_later_B2000=classify_time(d2000["onset_time_call"], times, "onset")["began_later"])
    return rec


def same_calls(a, b, cols):
    b = b.loc[a.index]
    return {c: int((a[c].astype(str).to_numpy() != b[c].astype(str).to_numpy()).sum()) for c in cols}


ROWS = []
CALLCOLS = ["divergence_call", "pre_existing_call", "divergence_time_call", "onset_time_call", "onset_divergence_order_call"]

# ------------------------------------------------------------------ published-claims contrasts
for f in (sorted(glob.glob(os.path.join(args.claims200, "GSE*.tsv"))) if args.claims200 else []):
    if "__order_" in os.path.basename(f):
        continue
    cid = os.path.basename(f)[:-4]
    A = json.load(open(f[:-4] + ".attrs.json", encoding="utf-8"))
    at = ast.literal_eval(A["attrs"]) if isinstance(A["attrs"], str) else A["attrs"]
    meta = pd.DataFrame(ast.literal_eval(A["meta"]) if isinstance(A["meta"], str) else A["meta"])
    times = [float(x) for x in at["time_points"]]
    reps = meta[meta.time.astype(float).isin(times)].groupby(["group", "time"]).size()
    d, d2 = read(f), read(os.path.join(args.claims2000, cid + ".tsv"))
    fz = os.path.join(args.claims_scored, cid + ".tsv")
    if args.claims_scored and os.path.exists(fz):
        df = same_calls(d, read(fz), CALLCOLS)
        CHECKS.append(dict(check="claims contrast, against the run given with --claims-check (call cells that differ)", analysis=cid,
                           cells=len(d) * len(CALLCOLS), differ=sum(df.values()), detail=str({k: v for k, v in df.items() if v})))
    ROWS.append(dict(group="Published-claims contrasts", analysis=cid, data_set=cid.split("__")[0], runs=1,
                     reps_min=int(reps.min()), reps_max=int(reps.max()), **count(d, times, d2)))

# ------------------------------------------------------------------ influenza
FLU_RUN = args.flu_run


def flu_grid(tag):
    return pd.concat([pd.read_csv(p, sep="\t") for p in glob.glob(os.path.join(args.flu_b, f"grid_{tag}_B200.tsv"))])


for g in (GENOS if args.flu_b else []):
    for l in LAYERS:
        name = f"sep_{l}_{g}"
        d = read(os.path.join(args.flu_b, f"calls_{name}_B200.tsv"))
        d2 = read(os.path.join(args.flu_b, f"calls_{name}_B2000.tsv"))
        gr = flu_grid(f"sep_{l}")
        gr = gr[gr.analysis == name].iloc[0]
        times = [float(x) for x in str(gr.time_points).split(",")]
        fr = os.path.join(FLU_RUN, f"ind_first_{l}_{g}.tsv")
        if FLU_RUN and os.path.exists(fr):
            F = read(fr)
            same_set = set(F.index) == set(d.index)
            df = same_calls(d, F, CALLCOLS) if same_set else {}
            CHECKS.append(dict(check="influenza separate analysis, rerun at B = 200 against the run folder (call cells that differ)",
                               analysis=name, cells=len(d) * len(CALLCOLS), differ=sum(df.values()) if same_set else -1,
                               detail=("" if same_set else f"feature sets differ: rerun {len(d)}, run folder {len(F)}") + str({k: v for k, v in df.items() if v})))
        ROWS.append(dict(group="Influenza, separate analyses", analysis=f"{l} {g}", data_set="influenza experiment", runs=1,
                         reps_min=int(gr.reps_min), reps_max=int(gr.reps_max), **count(d, times, d2)))
for g in (GENOS if args.flu_b else []):
    name = f"joint_{g}"
    d = read(os.path.join(args.flu_b, f"calls_{name}_B200.tsv"))
    d2 = read(os.path.join(args.flu_b, f"calls_{name}_B2000.tsv"))
    gr = flu_grid("joint")
    gr = gr[gr.analysis == name].iloc[0]
    times = [float(x) for x in str(gr.time_points).split(",")]
    fr = os.path.join(FLU_RUN, f"joint_first_{g}.tsv")
    if FLU_RUN and os.path.exists(fr):
        F = read(fr)
        same_set = set(F.index) == set(d.index)
        df = same_calls(d, F, CALLCOLS) if same_set else {}
        CHECKS.append(dict(check="influenza joint analysis, rerun at B = 200 against the run folder (call cells that differ)",
                           analysis=name, cells=len(d) * len(CALLCOLS), differ=sum(df.values()) if same_set else -1,
                           detail=("" if same_set else f"feature sets differ: rerun {len(d)}, run folder {len(F)}") + str({k: v for k, v in df.items() if v})))
    ROWS.append(dict(group="Influenza, joint analyses", analysis=f"joint {g}", data_set="influenza experiment", runs=1,
                     reps_min=int(gr.reps_min), reps_max=int(gr.reps_max), **count(d, times, d2)))

# layer order, lag, lag change of the run folder
LT = []
for a in (("WT", "IFNAR_KO", "receptor") if FLU_RUN else ()):
    p = os.path.join(FLU_RUN, f"layer_order_{a}.tsv")
    if os.path.exists(p):
        o = pd.read_csv(p, sep="\t", index_col=0, low_memory=False)
        vc = o["layer_order_call"].astype(str).value_counts()
        LT.append(dict(test="layer order of lung RNA and lung protein per gene", analysis=a, units=len(o),
                       tested=int(len(o) - vc.get("not tested", 0)), calls="; ".join(f"{k} = {v}" for k, v in vc.items()),
                       directional_calls=int(sum(v for k, v in vc.items() if k not in ("not tested", "not significant", "same sampling interval", "nan") and "same" not in k))))
for g in GENOS:
    p = os.path.join(FLU_RUN, f"layer_lag_{g}.tsv")
    if FLU_RUN and os.path.exists(p):
        t = pd.read_csv(p, sep="\t")
        vc = t["lag_call"].astype(str).value_counts()
        LT.append(dict(test="lag of a layer behind lung RNA", analysis=g, units=len(t), tested=len(t),
                       calls="; ".join(f"{k} = {v}" for k, v in vc.items()), directional_calls=int(vc.get("lag", 0)),
                       detail="; ".join(f"{r.layer} {r.lag:.2f} d ({r.lag_call})" for r in t.itertuples())))
p = os.path.join(FLU_RUN, "joint_lag_difference.tsv")
if FLU_RUN and os.path.exists(p):
    t = pd.read_csv(p, sep="\t")
    vc = t["lag_changed_call"].astype(str).value_counts()
    LT.append(dict(test="lag changed between IFNAR-KO and WT", analysis="joint", units=len(t), tested=len(t),
                   calls="; ".join(f"{k} = {v}" for k, v in vc.items()), directional_calls=int(vc.get("lag changed", 0)),
                   detail="; ".join(f"{r.layer} {r.lag_difference:.2f} d ({r.lag_changed_call})" for r in t.itertuples())))
LT = pd.DataFrame(LT, columns=["test", "analysis", "units", "tested", "calls", "directional_calls", "detail"])
write_tsv(LT, "influenza_layer_tests.tsv")

# ------------------------------------------------------------------ held-out halves and mock comparisons
for label, s200, s2000, root, cids in (("Held-out data sets, analysed halves", "heldout_B200", "heldout_B2000", HELDOUT, CIDS12),
                                        ("Mock comparisons of control replicates (every call false)", "mock_B200", "mock_B2000", MOCK, MOCK8)):
    for cid in cids:
        X, meta, sp = load_contrast(cid, root)
        acc = None
        rmin, rmax = 10 ** 9, 0
        for d_ in range(20):
            m = half_design(meta, sp, d_)
            cnt = m.groupby(["group", "time"]).size().unstack("group")
            times = sorted(float(t) for t in cnt.index[(cnt.fillna(0) >= 2).all(axis=1)])
            a = read(os.path.join(runs_dir(s200), cid, f"kudirect_d{d_}_test.tsv"))
            b = read(os.path.join(runs_dir(s2000), cid, f"kudirect_d{d_}_test.tsv"))
            c = count(a, times, b)
            rr = cnt.loc[times].to_numpy()
            rmin, rmax = min(rmin, int(rr.min())), max(rmax, int(rr.max()))
            if acc is None:
                acc = c
            else:
                for k, v in c.items():
                    if k.startswith("order_smallest_q"):
                        acc[k] = np.nanmin([acc[k], v]) if np.isfinite(v) or np.isfinite(acc[k]) else np.nan
                    elif k == "time_points":
                        assert acc[k] == v
                    else:
                        acc[k] += v
        ROWS.append(dict(group=label, analysis=cid, data_set=gse(cid), runs=20, reps_min=rmin, reps_max=rmax, **acc))

# ------------------------------------------------------------------ held-out sets with all replicates
for fset, label in (("u1000", "Held-out data sets, all replicates, 1,000-feature universe"),
                    ("all", "Held-out data sets, all replicates, every complete feature")):
    for cid in CIDS12:
        info = dict(l.rstrip("\n").split("\t", 1) for l in open(os.path.join(RUNS, "full", f"{cid}__{fset}_B200.info"), encoding="utf-8"))
        times = [float(x) for x in info["time_points"].split(",")]
        a = read(os.path.join(RUNS, "full", f"{cid}__{fset}_B200.tsv"))
        b = read(os.path.join(RUNS, "full", f"{cid}__{fset}_B2000.tsv"))
        ROWS.append(dict(group=label, analysis=cid, data_set=gse(cid), runs=1, reps_min=int(info["reps_min"]),
                         reps_max=int(info["reps_max"]), **count(a, times, b)))

Rr = pd.DataFrame(ROWS)
write_tsv(Rr, "timing_by_analysis.tsv")
num = [c for c in Rr.columns if c not in ("group", "analysis", "data_set", "reps_min", "reps_max", "time_points") and not c.startswith("order_smallest_q")]
G = Rr.groupby("group", sort=False).agg(analyses=("analysis", "size"), runs=("runs", "sum"), data_sets=("data_set", "nunique"),
                                        reps_min=("reps_min", "min"), reps_max=("reps_max", "max"),
                                        **{c: (c, "sum") for c in num if c != "runs"},
                                        order_smallest_q_B200=("order_smallest_q_B200", "min"),
                                        order_smallest_q_B2000=("order_smallest_q_B2000", "min")).reset_index()
G["dt_after_t1"] = G.dt_first_interval + G.dt_later
G["dt_after_t1_pct_of_diverging"] = 100 * G.dt_after_t1 / G.diverging
G["order_directional_B200"] = G.order_onset_first_B200 + G.order_divergence_first_B200
G["order_directional_B2000"] = G.order_onset_first_B2000 + G.order_divergence_first_B2000
G["contrasts_with_directional_call_B2000"] = [int(((x.order_onset_first_B2000 + x.order_divergence_first_B2000) > 0).sum())
                                              for _, x in Rr.groupby("group", sort=False)]
lag = {"Influenza, joint analyses": "; ".join(f"{r.test}, {r.analysis}: {r.directional_calls} of {r.tested}" for r in LT.itertuples()
                                              if r.test.startswith("lag"))} if len(LT) else {}
G["lag_calls"] = G.group.map(lag).fillna("not applicable")
write_tsv(G, "timing_table.tsv")
CK = pd.DataFrame(CHECKS, columns=["check", "analysis", "cells", "differ", "detail"])
write_tsv(CK, "timing_checks.tsv")
# ---- the table as it prints: one block of rows per group of analyses, then one row per analysis
HEAD = {"group": "Data", "analysis": "Analysis", "runs": "Runs", "reps": "Replicates per group and time point",
        "time_points": "Time points", "features": "Features", "diverging": "Diverging features",
        "dt_at_or_before_t1": "Divergence time at or before t1", "dt_first_interval": "Divergence time began in (t1, t2]",
        "dt_later": "Divergence time began later", "onset_calls": "Onset time calls", "onset_later": "Onset time after (t1, t2]",
        "order_tested": "Order tested", "order_dir_200": "Onset first / divergence first, B = 200",
        "order_same_B200": "Same sampling interval, B = 200", "order_dir_2000": "Onset first / divergence first, B = 2,000",
        "order_same_B2000": "Same sampling interval, B = 2,000", "lag_calls": "Lag and lag changed calls"}
lag_txt = "; ".join(f"{r.test}, {r.analysis}: {int(r.directional_calls)} of {int(r.tested)}" for r in LT.itertuples())


def fmt(x, group, analysis, runs, tp):
    return {"group": group, "analysis": analysis, "runs": int(runs), "reps": f"{int(x.reps_min)}-{int(x.reps_max)}" if x.reps_min != x.reps_max else f"{int(x.reps_min)}",
            "time_points": tp, "features": int(x.features), "diverging": int(x.diverging),
            "dt_at_or_before_t1": int(x.dt_at_or_before_t1), "dt_first_interval": int(x.dt_first_interval), "dt_later": int(x.dt_later),
            "onset_calls": int(x.onset_calls), "onset_later": int(x.onset_later), "order_tested": int(x.order_tested),
            "order_dir_200": f"{int(x.order_onset_first_B200)} / {int(x.order_divergence_first_B200)}", "order_same_B200": int(x.order_same_B200),
            "order_dir_2000": f"{int(x.order_onset_first_B2000)} / {int(x.order_divergence_first_B2000)}", "order_same_B2000": int(x.order_same_B2000)}


prows = []
for g_ in G.itertuples():
    r_ = fmt(g_, g_.group, f"all {int(g_.analyses)} analyses", g_.runs, "")
    r_["lag_calls"] = lag_txt if g_.group == "Influenza, joint analyses" else "not applicable"
    prows.append(r_)
for b_ in Rr.itertuples():
    r_ = fmt(b_, b_.group, b_.analysis, b_.runs, int(b_.time_points))
    r_["lag_calls"] = ""
    prows.append(r_)
pd.DataFrame(prows).rename(columns=HEAD).to_csv(os.path.join(ADDITIONAL, "timing_values.tsv"), sep="\t", index=False, lineterminator="\n")
pd.set_option("display.width", 300); pd.set_option("display.max_columns", 60); pd.set_option("display.max_colwidth", 80)
print(G.T.to_string())
print(CK.groupby("check").agg(analyses=("analysis", "size"), cells=("cells", "sum"), differ=("differ", "sum")).to_string())
print(CK[CK.differ != 0].to_string())
print(LT.to_string())
print(Rr[(Rr.order_onset_first_B2000 + Rr.order_divergence_first_B2000 > 0) | (Rr.order_onset_first_B200 + Rr.order_divergence_first_B200 > 0)]
      [["group", "analysis", "order_tested", "order_onset_first_B200", "order_divergence_first_B200", "order_onset_first_B2000",
        "order_divergence_first_B2000", "order_smallest_q_B2000"]].to_string())
