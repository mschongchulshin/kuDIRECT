"""The held-out readings of kuDIRECT on the 12 analysed contrasts (scope.py), recomputed independently with
readings_lib.py from the saved inputs (heldout/<cid>/X.tsv.gz, meta.tsv, splits.tsv) and the kuDIRECT files
kudirect_d<d>_test.tsv. The main readings must equal heldout/values_draws.tsv."""
import glob
import os
import sys
from collections import Counter

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.environ["HELDOUT_LIB"])
import readings_lib as RL  # noqa: E402
import scope as SC  # noqa: E402
import table_order as TO  # noqa: E402

H, M = os.path.join(os.environ["HELDOUT_OUT"], "heldout"), os.path.join(os.environ["HELDOUT_OUT"], "mock")
OUT = os.path.join(os.environ["HELDOUT_OUT"], "text")
CIDS = sorted(os.path.basename(c) for c in glob.glob(os.path.join(H, "*")) if os.path.isdir(c) and SC.is_analysed(c))
assert len(CIDS) == SC.N_ANALYSED

rows, wide, byans = [], [], []
for cid in CIDS:
    cdir = os.path.join(H, cid)
    X, meta, sp = RL.load_contrast(cdir)
    for d in range(20):
        T, V = RL.split_readings(cdir, d, X, meta, sp)
        days = T["days"]

        def put(value, reading, n, r, w):
            rows.append(dict(cid=cid, draw=d, call=value, reading=reading, n=n, right=r, wrong=w))
        c = V["diverging"]
        put("Divergence at any time point", "main", int(c.sum()), int((c & (T["tdiv"] == 1)).sum()), int((c & (T["tdiv"] == -1)).sum()))
        g, tv = V["decl"].ravel(), T["TG"].ravel()
        put("Time points with a difference", "main", int(g.sum()), int((g & (tv == 1)).sum()), int((g & (tv == -1)).sum()))
        p, T1 = V["pre"], T["T1"]
        put("Pre-existing difference", "main", int(p.sum()), int((p & (T1 == 1)).sum()), int((p & (T1 == -1)).sum()))
        put("Divergence time", "main", *RL.counts(RL.time_outcome(days, V["bhi"], T["fd"], t1_claim=V["t1c"], t1_truth=T1)))
        put("Onset time", "main", *RL.counts(RL.time_outcome(days, V["ohi"], T["fo"])))
        mk = np.isfinite(V["order"]); dec = np.isfinite(T["tO"]) & mk
        put("Order of onset and divergence", "main", int(mk.sum()), int((dec & (T["tO"] == V["order"])).sum()),
            int((dec & (T["tO"] != V["order"])).sum()))
        put("Difference transient or persistent", "main", *RL.two(V["difference"], T["tDifference"]))
        put("Response back to baseline or sustained", "main", *RL.two(V["resp"], T["tResp"]))
        put("Difference transient or persistent", "welch_last", *RL.two(V["difference"], T["tDifferenceW"]))
        put("Response back to baseline or sustained", "welch_last", *RL.two(V["resp"], T["tRespW"]))
        for value, val, tm, tw, names in (("Difference transient or persistent", V["difference"], T["tDifference"], T["tDifferenceW"], ("difference transient", "difference persistent")),
                                          ("Response back to baseline or sustained", V["resp"], T["tResp"], T["tRespW"],
                                           ("response back to baseline", "response sustained"))):
            for a, nm in ((1.0, names[0]), (-1.0, names[1])):
                sel = val == a
                for reading, t_ in (("main", tm), ("welch_last", tw)):
                    byans.append(dict(cid=cid, draw=d, call=value, answer=nm, reading=reading, n=int(sel.sum()),
                                      right=int((sel & (t_ == a)).sum()), wrong=int((sel & (t_ == -a)).sum())))
        put("Divergence time", "strict", *RL.counts(RL.time_outcome(days, V["bhi"], T["fd"], t1_claim=V["t1c"], t1_truth=T1, exact=True)))
        put("Onset time", "strict", *RL.counts(RL.time_outcome(days, V["ohi"], T["fo"], exact=True)))
        t1v = np.where(V["t1c"], V["bhi"], np.nan)
        iv = np.where(~V["t1c"], V["bhi"], np.nan)
        put("Divergence time", "main_t1_claims", *RL.counts(RL.time_outcome(days, t1v, T["fd"], t1_claim=V["t1c"], t1_truth=T1)))
        put("Divergence time", "main_interval_claims", *RL.counts(RL.time_outcome(days, iv, T["fd"])))
        for value, v, ti, k0 in (("Divergence time", iv, T["fd"], 0), ("Onset time", V["ohi"], T["fo"], 1)):
            called = np.isfinite(v)
            best = (int(called.sum()), 0, 0)
            for k in range(k0, len(days)):
                cc = RL.counts(RL.time_outcome(days, np.where(called, days[k], np.nan), ti))
                if cc[1] > best[1]:
                    best = cc
            put(value, "base_matched" if value == "Onset time" else "base_matched_interval_claims", *best)
        mk = np.isfinite(V["order"])
        tv = T["tO"][mk]
        dec = np.isfinite(tv)
        best = max(int((tv[dec] == a).sum()) for a in (1.0, -1.0, 0.0)) if dec.any() else 0
        put("Order of onset and divergence", "base_matched", int(mk.sum()), best, int(dec.sum()) - best)
        for value, val, tv_ in (("Difference transient or persistent", V["difference"], T["tDifference"]),
                                ("Response back to baseline or sustained", V["resp"], T["tResp"])):
            called = np.isfinite(val)
            t_ = tv_[called]
            r1, r2 = int((t_ == 1).sum()), int((t_ == -1).sum())
            put(value, "base_matched", int(called.sum()), max(r1, r2), min(r1, r2))
        for kind, lo_, hi_ in (("Divergence time", V["blo"], V["bhi"]), ("Onset time", V["olo"], V["ohi"])):
            ok = np.isfinite(hi_) & np.isfinite(lo_)
            j = np.searchsorted(days, np.nan_to_num(hi_, nan=days[0]) - 1e-9)
            prev = np.where(j > 0, days[np.maximum(j - 1, 0)], np.nan)
            wide.append(dict(cid=cid, draw=d, value=kind, certified=int(np.isfinite(hi_).sum()),
                             wide=int((ok & (lo_ < prev - 1e-9)).sum()),
                             t1_claims=int(V["t1c"].sum()) if kind == "Divergence time" else 0))
    print(cid, flush=True)

D = pd.DataFrame(rows)
D.to_csv(os.path.join(OUT, "readings_draws.tsv"), sep="\t", index=False)
W = pd.DataFrame(wide)
W.to_csv(os.path.join(OUT, "wide_intervals.tsv"), sep="\t", index=False)
BA = pd.DataFrame(byans)

VD = pd.read_csv(os.path.join(H, "values_draws.tsv"), sep="\t")
VD = VD[VD.method == "kuDIRECT"][["cid", "draw", "call", "n", "right", "wrong"]]
mm = D[D.reading == "main"].merge(VD, on=["cid", "draw", "call"], suffixes=("", "_scorer"))
assert len(mm) == len(VD) == SC.N_ANALYSED * 20 * 8, (len(mm), len(VD))
bad = mm[(mm.n != mm.n_scorer) | (mm.right != mm.right_scorer) | (mm.wrong != mm.wrong_scorer)]
print("main readings against values_draws.tsv: rows", len(mm), "mismatching", len(bad))
assert len(bad) == 0

IDX = np.random.default_rng(20261026).dirichlet(np.ones(len(CIDS)), size=2000)


def pooled(g, by):
    out = []
    for key, gg in TO.groups(g, by):
        c = gg.groupby("cid")[["right", "wrong"]].sum().reindex(CIDS).fillna(0)
        R_, W_ = c.right.to_numpy(float), c.wrong.to_numpy(float)
        rb, wb = (IDX @ R_), (IDX @ W_)
        ok = rb + wb > 0
        pb = 100 * rb[ok] / (rb[ok] + wb[ok])
        key = key if isinstance(key, tuple) else (key,)
        out.append(dict(zip(by, key), n=int(gg.n.sum()), right=int(R_.sum()), wrong=int(W_.sum()),
                        checked_per_repetition=(R_.sum() + W_.sum()) / 20,
                        precision=100 * R_.sum() / (R_.sum() + W_.sum()) if R_.sum() + W_.sum() else np.nan,
                        lo=np.percentile(pb, 2.5) if ok.any() else np.nan, hi=np.percentile(pb, 97.5) if ok.any() else np.nan))
    return pd.DataFrame(out)


S = pooled(D, ["call", "reading"])
S.to_csv(os.path.join(OUT, "readings_pooled.tsv"), sep="\t", index=False)
SA = pooled(BA, ["call", "answer", "reading"])
SA.to_csv(os.path.join(OUT, "welch_last_by_answer.tsv"), sep="\t", index=False)
WS = W.groupby("value")[["certified", "wide", "t1_claims"]].sum().reset_index()
WS.to_csv(os.path.join(OUT, "wide_intervals_summary.tsv"), sep="\t", index=False)

# ------------------------------------------------------------------ order values and the Monte Carlo floor of the order P
MOCK_GROUPS = sorted(pd.read_csv(os.path.join(M, "score_mock_draws_all_groups.tsv"), sep="\t").cid.unique())   # all 8 control groups
assert len(MOCK_GROUPS) == SC.N_MOCK_GROUPS + len(SC.MOCK_NOT_SCORED)
orows, frows = [], []
for name, root, cids in (("held-out", H, CIDS), ("mock", M, MOCK_GROUPS)):
    cnt = Counter()
    for cid in cids:
        for d in range(20):
            r = pd.read_csv(os.path.join(root, cid, f"kudirect_d{d}_test.tsv"), sep="\t",
                            usecols=["onset_divergence_order_call", "onset_first_p", "divergence_first_p",
                                     "same_sampling_interval_p"])
            cnt.update(r.onset_divergence_order_call.astype(str))
            po, pb = r.onset_first_p.astype(float).to_numpy(), r.divergence_first_p.astype(float).to_numpy()
            tested = np.isfinite(po)
            if tested.any():
                p_order = np.minimum(1.0, 2 * np.minimum(po[tested], pb[tested]))
                q = stats.false_discovery_control(p_order)
                frows.append(dict(runs=name, cid=cid, draw=d, tested=int(tested.sum()), p_min=float(p_order.min()),
                                  at_floor=int((p_order <= 2 / 201 + 1e-12).sum()),
                                  share_at_floor=float((p_order <= 2 / 201 + 1e-12).mean()), q_min=float(q.min()),
                                  p_same_min=float(np.nanmin(r.same_sampling_interval_p.astype(float).to_numpy()[tested]))))
    for k, v in sorted(cnt.items()):
        orows.append(dict(runs=name, files=len(cids) * 20, order_value=k, count=int(v)))
O = pd.DataFrame(orows)
O.to_csv(os.path.join(OUT, "order_values.tsv"), sep="\t", index=False)
FL = pd.DataFrame(frows)
FL.to_csv(os.path.join(OUT, "order_floor_runs.tsv"), sep="\t", index=False)
FS = FL.groupby("runs").agg(runs_with_tested=("draw", "size"), smallest_p=("p_min", "min"),
                            largest_share_at_floor=("share_at_floor", "max"), smallest_q=("q_min", "min")).reset_index()
FS["floor"] = 2 / 201
FS["share_needed_at_floor_for_q_le_0.05"] = (2 / 201) / 0.05
FS.to_csv(os.path.join(OUT, "order_floor_summary.tsv"), sep="\t", index=False)

# ------------------------------------------------------------------ contrasts where the held-out half never decides "absent"
B = pd.read_csv(os.path.join(H, "base_rate_draws.tsv"), sep="\t")
B = B[B.cid.isin(CIDS)]
VA = pd.read_csv(os.path.join(H, "values_draws.tsv"), sep="\t")
crow = []
for call in ["Divergence at any time point", "Time points with a difference", "Pre-existing difference"]:
    b = B[B.call == call].groupby("cid")[["n", "right", "wrong"]].sum()
    dd = VA[(VA.call == call) & (VA.method == "kuDIRECT")].groupby("cid")[["right", "wrong"]].sum()
    j = b.join(dd, rsuffix="_kudirect")
    j["absent_share"] = 100 * j.wrong / j.n
    never = j[j.absent_share < 0.1]
    rest = j.drop(never.index)
    tot = (j.right_kudirect + j.wrong_kudirect).sum()
    crow.append(dict(call=call, contrasts_never_absent=",".join(never.index),
                     absent_share_there=",".join(f"{x:.3f}" for x in never.absent_share),
                     kudirect_checked_there=int((never.right_kudirect + never.wrong_kudirect).sum()), kudirect_checked_total=int(tot),
                     share=100 * (never.right_kudirect + never.wrong_kudirect).sum() / tot,
                     precision_other_contrasts=100 * rest.right_kudirect.sum() / (rest.right_kudirect + rest.wrong_kudirect).sum()))
CP = pd.DataFrame(crow)
CP.to_csv(os.path.join(OUT, "contradiction_possible.tsv"), sep="\t", index=False)

# ------------------------------------------------------------------ time values and order: checked calls by contrast and data set
trow = []
for call in ["Divergence time", "Onset time", "Order of onset and divergence"]:
    dd = VA[(VA.call == call) & (VA.method == "kuDIRECT")].groupby("cid")[["n", "right", "wrong"]].sum()
    bb = B[B.call == call].groupby("cid")[["right", "wrong"]].sum()
    tot = (dd.right + dd.wrong).sum()
    for cid, r in dd.iterrows():
        ch = r.right + r.wrong
        br = bb.loc[cid] if cid in bb.index else None
        trow.append(dict(call=call, cid=cid, gse=cid.split("_")[0], returned=int(r.n), checked=int(ch), right=int(r.right),
                         wrong=int(r.wrong), share_of_checked=100 * ch / tot if tot else np.nan,
                         precision=100 * r.right / ch if ch else np.nan,
                         base_rate=100 * br.right / (br.right + br.wrong) if br is not None and (br.right + br.wrong) else np.nan))
TC = pd.DataFrame(trow)
TC.to_csv(os.path.join(OUT, "time_values_by_contrast.tsv"), sep="\t", index=False)

pd.set_option("display.width", 250)
print(S.round(2).to_string(index=False))
print(SA.round(2).to_string(index=False))
print(WS.to_string(index=False))
print(O.to_string(index=False))
print(FS.to_string(index=False))
print(CP.round(2).to_string(index=False))
print(TC.groupby(["call", "gse"])[["checked", "right", "wrong", "share_of_checked"]].sum().round(1).to_string())
