"""Participant-level mock comparisons in the vaccine placebo groups (GSE124533 CRC305A and CRC305C, GSE124689).

The mock comparisons of Fig. 3c divide the control samples at each time point, so in these three groups most placebo
participants have samples in both mock groups (part A below counts them from the mock designs). Here every division
of the placebo participants into three against three, with all days of each participant in one group, is analysed with
kuDIRECT: 280 divisions of the 8 CRC305A placebo participants, 280 of the 8 CRC305C placebo participants and 10 of the 6
GSE124689 placebo participants (570). Every call is false.

Data: the 1,000-feature matrices of the held-out analysis, <out>/heldout/<cid>/X.tsv.gz and meta.tsv
(control samples), and the participant of each sample from the header of the GEO series matrix (characteristic
`participant`). kuDIRECT: the call of the driver's kudirect step (package defaults, stage-wise screen, change point timing,
min_reps 2, 200 bootstrap draws), seed = index of the division modulo 20. Values counted with the rules of the mock
scoring (score_values.py): divergence (divergence_call), time points with a difference (confirmed time points), pre-existing difference,
divergence time (a call began in or at or before), order (any of the three calls; directional separately), difference transient
or persistent (difference_persistence_call); the call columns returned by kudirect.calls are counted beside them as a check.
A second pass (`extra`) repeats the two GSE124533 groups on the feature sets of their other contrast (varilrix, fluadc).

Writes <out>/additional/tables/vaccine_samples.tsv, mock_participants.tsv, participant_null_runs.tsv (one row per
division), participant_null.tsv (per value and group), participant_null_extra.tsv.
Usage: python -B participant_level_mock.py [processes]"""
import gzip
import itertools
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from additional_common import *  # noqa: F401,F403

MAIN = [("GSE124533_crc305a_stamaril", "GSE124533 CRC305A placebo"), ("GSE124533_crc305c_agrippal", "GSE124533 CRC305C placebo"),
        ("GSE124689_crc305d_fluadd", "GSE124689 placebo")]
EXTRA = [("GSE124533_crc305a_varilrix", "GSE124533 CRC305A placebo (features of the Varilrix contrast)"),
         ("GSE124533_crc305c_fluadc", "GSE124533 CRC305C placebo (features of the Fluad contrast)")]
VALUES = ["divergence", "time_points", "pre_existing", "divergence_time", "order", "order_directional", "difference_persistence"]
VALUE_LABEL = {"divergence": "Divergence", "time_points": "Time points with a difference", "pre_existing": "Pre-existing difference",
               "divergence_time": "Divergence time", "order": "Order of onset and divergence (any call)",
               "order_directional": "Order of onset and divergence (onset first or divergence first)",
               "difference_persistence": "Difference transient or persistent"}


def vaccine_samples():
    rows = []
    for g in ("GSE124533", "GSE124689"):
        acc, ch = None, []
        with gzip.open(series_matrix(g), "rt", encoding="utf-8", errors="replace") as f:
            for line in f:
                if line.startswith("!series_matrix_table_begin"):
                    break
                parts = [x.strip().strip('"') for x in line.rstrip("\r\n").split("\t")]
                if parts[0] == "!Sample_geo_accession":
                    acc = parts[1:]
                elif parts[0] == "!Sample_characteristics_ch1":
                    ch.append(parts[1:])
        for j, gsm in enumerate(acc):
            rec = {"gse": g, "sample": gsm}
            for c in ch:
                if ":" in c[j]:
                    k, v = c[j].split(":", 1)
                    rec[k.strip()] = v.strip()
            rows.append(rec)
    return pd.DataFrame(rows)


def divisions(parts):
    out = []
    for a in itertools.combinations(parts, 3):
        rest = [p for p in parts if p not in a]
        for b in itertools.combinations(rest, 3):
            if a < b:
                out.append((a, b))
    return out


def counts(r):
    out = {}
    st = (r["divergence_call"] == "divergence").to_numpy()
    out["divergence"] = int(st.sum())
    out["time_points"] = int(np.asarray(r.attrs["confirmed_time_points"], bool).sum())
    out["pre_existing"] = int((r["pre_existing_call"] == "pre-existing").sum())
    out["divergence_time"] = int(r["divergence_time_call"].astype(str).str.startswith(("began in", "at or before")).sum())
    o = r["onset_divergence_order_call"].astype(str)
    out["order"] = int(o.isin(["onset first", "divergence first", "same sampling interval"]).sum())
    out["order_directional"] = int(o.isin(["onset first", "divergence first"]).sum())
    out["difference_persistence"] = int(r["difference_persistence_call"].astype(str).isin(["difference transient", "difference persistent"]).sum())
    c = kudirect.calls(r)
    out["api_divergence"] = int((c.divergence_call == "divergence").sum())
    out["api_pre_existing"] = int((c.pre_existing_call == "pre-existing").sum())
    out["api_divergence_time"] = int(c.divergence_time_call.astype(str).str.startswith(("began in", "at or before")).sum())
    out["api_difference_persistence"] = int(c.difference_persistence_call.isin(["difference transient", "difference persistent"]).sum())
    out["api_order"] = int(c.onset_divergence_order_call.isin(["onset first", "divergence first", "same sampling interval"]).sum())
    return out


def job(arg):
    cid, label, k, a, b, part = arg
    X, meta, _ = load_contrast(cid)
    meta = meta.set_index("sample")
    ctl = meta[meta.group == "control"].copy()
    ctl["p"] = [part[s] for s in ctl.index]
    m = ctl[ctl.p.isin(a + b)].copy()
    m["group"] = np.where(m.p.isin(a), "control", "case")
    m["time"] = m.time.astype(float)
    r = run_kd(X[list(m.index)], m[["group", "time"]], seed=k % 20)
    out = dict(cid=cid, group=label, division=k, seed=k % 20, group_1=",".join(a), group_2=",".join(b), samples=len(m),
               features=len(r), time_points_analysed=len(r.attrs["time_points"]))
    out.update(counts(r))
    return out


def run(defs, part, procs):
    jobs = []
    for cid, label in defs:
        meta = pd.read_csv(os.path.join(HELDOUT, cid, "meta.tsv"), sep="\t").set_index("sample")
        ctl = meta[meta.group == "control"]
        parts = sorted({part[s] for s in ctl.index})
        per = pd.Series([part[s] for s in ctl.index]).value_counts()
        spl = divisions(parts)
        print(f"{label}: {len(parts)} participants, {sorted(per.unique())} samples each, {len(spl)} divisions", flush=True)
        jobs += [(cid, label, k, a, b, part) for k, (a, b) in enumerate(spl)]
    with ProcessPoolExecutor(procs) as ex:
        return pd.DataFrame(list(ex.map(job, jobs, chunksize=4)))


def summarise(D):
    rows = []
    for scope, g in list(D.groupby("group", sort=False)) + [("all groups", D)]:
        for v in VALUES:
            k = int((g[v] > 0).sum())
            lo, hi = wilson(k, len(g))
            units = g.features * (g.time_points_analysed if v == "time_points" else 1)
            rows.append(dict(group=scope, value=VALUE_LABEL[v], divisions=len(g), with_false_call=k,
                             share_pct=100 * k / len(g), wilson_lo=lo, wilson_hi=hi, false_calls=int(g[v].sum()),
                             largest_in_one_division=int(g[v].max()), median_in_one_division=float(g[v].median()),
                             units=int(units.sum()), per_feature_rate_pct=100 * g[v].sum() / units.sum()))
    S = pd.DataFrame(rows)
    gm = S[S.group != "all groups"].groupby("value", sort=False).share_pct.mean().rename("mean_of_group_shares_pct")
    return S.merge(gm, on="value", how="left")


if __name__ == "__main__":
    procs = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    VS = vaccine_samples()
    write_tsv(VS, "vaccine_samples.tsv")
    part = dict(zip(VS["sample"], VS["participant"].astype(str)))
    # A. the mock division at each time point: placebo participants with samples in both mock groups
    rows = []
    for cid in VACCINE_GROUPS:
        mm = pd.read_csv(os.path.join(MOCK, cid, "meta.tsv"), sep="\t")
        mm["draw"] = mm["sample"].str.split("__d").str[1].astype(int)
        mm["participant"] = [part[s.split("__d")[0]] for s in mm["sample"]]
        allp = {part[s] for s in pd.read_csv(os.path.join(HELDOUT, cid, "meta.tsv"), sep="\t").query("group == 'control'")["sample"]}
        for d, g in mm.groupby("draw"):
            na = g.groupby("participant").group.nunique()
            rows.append(dict(cid=cid, group=GROUP_LABEL[cid], draw=d, placebo_participants=len(allp),
                             participants_in_comparison=len(na), participants_in_both_groups=int((na == 2).sum())))
    A = pd.DataFrame(rows)
    write_tsv(A, "mock_participants.tsv")
    print(A.groupby("group").agg(placebo_participants=("placebo_participants", "first"), comparisons=("draw", "size"),
                                 mean_in_both=("participants_in_both_groups", "mean"), min_in_both=("participants_in_both_groups", "min"),
                                 max_in_both=("participants_in_both_groups", "max")).to_string(), flush=True)
    # B. the participant-level mock comparisons
    t0 = time.time()
    D = run(MAIN, part, procs)
    write_tsv(D, "participant_null_runs.tsv")
    for a, b in (("divergence", "api_divergence"), ("pre_existing", "api_pre_existing"), ("divergence_time", "api_divergence_time"),
                 ("difference_persistence", "api_difference_persistence"), ("order", "api_order")):
        print(f"rule check {a} against {b}: equal in {int((D[a] == D[b]).sum())} of {len(D)} divisions")
        assert (D[a] == D[b]).all()
    S = summarise(D)
    write_tsv(S, "participant_null.tsv")
    E = run(EXTRA, part, procs)
    write_tsv(E, "participant_null_extra_runs.tsv")
    SE = summarise(E)
    write_tsv(SE, "participant_null_extra.tsv")
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(S.round(3).to_string(index=False))
    print(SE[SE.value == "Divergence"].round(3).to_string(index=False))
    print(f"kudirect {kudirect.__version__}; {len(D) + len(E)} runs in {time.time() - t0:.0f} s")
