"""Per (contrast, draw): claims of every tool on the test half (classes O, X, T), truth readings R1 (kuDIRECT on the held-out half),
R2 (limma on truth), R3 (the same tool on truth). Writes out/heldout/score_draws.tsv (one row per contrast x draw x
tool x class x reading) and out/heldout/score_summary.txt."""
import glob, os, sys, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy import stats

ROOT = os.path.join(os.environ["HELDOUT_OUT"], "heldout")
ALPHA = 0.05


def rd(cid, tool, d, half):
    p = os.path.join(ROOT, cid, f"{tool}_d{d}_{half}.tsv")
    return pd.read_csv(p, sep="\t", index_col=0) if os.path.exists(p) else None


def sgn(x):
    return np.sign(x)


def half_times(cid, d, half):
    """the sampled times both groups keep in one half of one split (the usable time points of the kuDIRECT run on it)"""
    meta = pd.read_csv(os.path.join(ROOT, cid, "meta.tsv"), sep="\t").set_index("sample")
    sp = pd.read_csv(os.path.join(ROOT, cid, "splits.tsv"), sep="\t")
    m = meta.loc[list(sp[(sp.draw == d) & (sp.half == half)]["sample"])]
    return sorted(set(m[m.group == "control"].time.astype(float)) & set(m[m.group == "case"].time.astype(float)))


def tail_confirmed(r, times):
    """divergence with a confirmed difference at one of the last two usable time points: divergence_call and the time
    points listed in difference_time_call ("difference at 2, 3, 5")"""
    tail = {format(float(t), "g") for t in times[-2:]}
    div = (r.divergence_call.astype(str) == "divergence").to_numpy()
    lab = r.difference_time_call.astype(str).to_numpy()
    listed = np.array([s.startswith("difference at ") and bool(tail & set(s[len("difference at "):].split(", ")))
                       for s in lab], bool)
    return div & listed


# ---------------------------------------------------------------- claims (on one half, by one tool)
def claims_kudirect_and_first_significance(r, times):
    """`times`: the usable time points of the run. returns dict tool -> dict(O=(mask, sign), X=(times or intervals), T=mask) for the first-significance rule and kuDIRECT
    O: three answers, sign +1 onset first, -1 divergence first, 0 same day (same sampling interval)"""
    st = (r.divergence_call.astype(str) == "divergence").to_numpy()
    on, bf = r.first_response_time.to_numpy(float), r.first_difference_time.to_numpy(float)
    conv_O = st & np.isfinite(on) & np.isfinite(bf)
    o = r.onset_divergence_order_call.astype(str).to_numpy()
    d_O = np.isin(o, ["onset first", "divergence first", "same sampling interval"])
    d_sign = np.where(o == "onset first", 1.0, np.where(o == "divergence first", -1.0, 0.0))
    conv_T = st & ~tail_confirmed(r, times)          # divergence without a confirmed difference at the last two time points
    transient = st & (r.difference_persistence_call.astype(str) == "difference transient").to_numpy()
    lo, hi = r.divergence_change_point_lo.to_numpy(float), r.divergence_change_point_hi.to_numpy(float)
    ok = st & np.isfinite(lo) & np.isfinite(hi)
    return {"conventional": dict(O=(conv_O, sgn(bf - on)), X=("point", np.where(st, bf, np.nan)), T=conv_T),
            "kuDIRECT": dict(O=(d_O, d_sign), X=("interval", np.where(ok, lo, np.nan), np.where(ok, hi, np.nan)), T=transient)}


def claims_tools(cid, d, half, index):
    out, fails = {}, []
    c = rd(cid, "cpam", d, half)
    if c is not None:
        c = c.reindex(index)
        cc, co = c.cc_sig.fillna(False).astype(bool).to_numpy(), c.co_sig.fillna(False).astype(bool).to_numpy()
        ccp, cop = c.cc_cp.to_numpy(float), c.co_cp.to_numpy(float)
        O = cc & co & np.isfinite(ccp) & np.isfinite(cop)          # same day kept as 0
        out["cpam"] = dict(O=(O, sgn(ccp - cop)), X=("point", np.where(cc, ccp, np.nan)),
                           T=cc & c.cc_shape.astype(str).isin(["cv", "cx"]).to_numpy())
    else:
        fails.append("cpam")
    t = rd(cid, "trendy", d, half)
    if t is not None:
        t = t.reindex(index)
        okA, okB = (t.intervention_r2 >= 0.5).to_numpy(), (t.dif_r2 >= 0.5).to_numpy()
        ad, dd = t.intervention_dep.to_numpy(float), t.dif_dep.to_numpy(float)
        O = okA & okB & np.isfinite(ad) & np.isfinite(dd)          # same day kept as 0
        f1, fl = t.dif_first.to_numpy(float), t.dif_last.to_numpy(float)
        out["Trendy"] = dict(O=(O, sgn(dd - ad)), X=("point", np.where(okB, dd, np.nan)), T=okB & (f1 != 0) & (f1 == -fl))
    else:
        fails.append("trendy")
    e = rd(cid, "detime", d, half)
    if e is not None:
        e = e.reindex(index)
        ok = (e.llr > 1).to_numpy() & np.isfinite(e.MAP.to_numpy(float))
        out["DEtime"] = dict(X=("point", np.where(ok, e.MAP.to_numpy(float), np.nan)))
        out["DEtime-interval"] = dict(X=("interval", np.where(ok, e.ptl5.to_numpy(float), np.nan),
                                         np.where(ok, e.ptl95.to_numpy(float), np.nan)))
    else:
        fails.append("detime")
    i = rd(cid, "impulse", d, half)
    if i is not None:
        i = i.reindex(index)
        out["ImpulseDE2"] = dict(T=(i.padj < .05).to_numpy() & i.isTransient.fillna(False).astype(bool).to_numpy())
    else:
        fails.append("impulse")
    return out, fails


# ---------------------------------------------------------------- truth readings
def truth_R1(rv, times):
    sv = (rv.divergence_call.astype(str) == "divergence").to_numpy()
    on, bf = rv.first_response_time.to_numpy(float), rv.first_difference_time.to_numpy(float)
    O = np.where(sv & np.isfinite(on) & np.isfinite(bf), sgn(bf - on), np.nan)
    X = np.where(sv, rv.divergence_change_point.to_numpy(float), np.nan)
    still = tail_confirmed(rv, times)
    transient = sv & (rv.difference_persistence_call.astype(str) == "difference transient").to_numpy()
    return dict(O=O, X=X, T=np.where(still, -1.0, np.where(transient, 1.0, 0.0)), Town=None)


def truth_R2(L, times):
    k = len(times)
    first = lambda cols: np.array([next((times[j] for j, cname in cols if q[cname][i] < ALPHA), np.nan) for i in range(len(L))])
    q = {c: L[c].to_numpy(float) for c in L.columns if c.endswith("_q")}
    onset = first([(j, f"onset_{j + 1}_q") for j in range(1, k)])
    div = first([(j, f"gap_{j + 1}_q") for j in range(k)])
    O = np.where(np.isfinite(onset) & np.isfinite(div), sgn(div - onset), np.nan)
    sd = np.sqrt(L.s2_post.to_numpy(float)); df = L.df_total.to_numpy(float); tq = stats.t.ppf(0.95, df)

    def tail(prefix):
        b, se, qq = L[f"{prefix}_coef"].to_numpy(float), L[f"{prefix}_se"].to_numpy(float), L[f"{prefix}_q"].to_numpy(float)
        absent = (np.abs(b) + tq * se) < 2 * sd
        return np.where(qq < ALPHA, -1.0, np.where(absent, 1.0, 0.0))
    return dict(O=O, X=div, T=tail(f"gap_{k}"), Town=tail(f"onset_{k}"))


def truth_self(tool, cl):
    """R3: the tool's own reading on the truth half (claims of the truth run as the truth)"""
    if cl is None:
        return None
    O = None
    if "O" in cl:
        m, s = cl["O"]; O = np.where(m, s, np.nan)
    X = None
    if "X" in cl:
        X = cl["X"][1] if cl["X"][0] == "point" else (cl["X"][1] + cl["X"][2]) / 2
    T = None
    if "T" in cl:
        T = np.where(cl["T"], 1.0, 0.0)          # self-replication of transient: claimed again (1) or not (0)
    return dict(O=O, X=X, T=T, Town=None)


# ---------------------------------------------------------------- verdicts
def score_O(claim, truth):
    # four answers: a call (+1, -1 or 0 = same day) is right when it equals the truth and wrong on every
    # other feature whose truth is decided; *_dir is the score of the directional calls alone (same-day truths left out)
    m, s = claim
    tv, sv = truth[m], s[m]
    dec, dr = np.isfinite(tv), sv != 0
    return dict(n=int(m.sum()), right=int(np.sum(dec & (tv == sv))), wrong=int(np.sum(dec & (tv != sv))),
                n_dir=int(dr.sum()), right_dir=int(np.sum(dr & (tv == sv))), wrong_dir=int(np.sum(dr & (tv == -sv))))


def score_T(mask, truth, selfrep=False):
    tv = truth[mask]
    if selfrep:
        return dict(n=int(mask.sum()), right=int(np.sum(tv == 1)), wrong=0)
    return dict(n=int(mask.sum()), right=int(np.sum(tv == 1)), wrong=int(np.sum(tv == -1)))


def score_X(x, truth_t):
    """pairs (A, B) claimed ordered; verdict against truth times (tie or missing: unsupported)"""
    if x[0] == "point":
        t = x[1]; ok = np.isfinite(t)
        a = t[ok]; tt = truth_t[ok]
        D = np.sign(a[:, None] - a[None, :])          # +1 means A after B
    else:
        lo, hi = x[1], x[2]; ok = np.isfinite(lo) & np.isfinite(hi)
        l, h = lo[ok], hi[ok]; tt = truth_t[ok]
        D = np.where(h[:, None] < l[None, :], -1.0, np.where(l[:, None] > h[None, :], 1.0, 0.0))
    T = np.sign(tt[:, None] - tt[None, :])
    iu = np.triu_indices(len(tt), 1)
    Dc, Tc = D[iu], T[iu]
    claimed = Dc != 0
    known = np.isfinite(Tc) & (Tc != 0)
    return dict(n=int(claimed.sum()), right=int(np.sum(claimed & known & (Tc == Dc))),
                wrong=int(np.sum(claimed & known & (Tc == -Dc))))


rows, fails = [], []
ONLY, QUIET = os.environ.get("HELDOUT_ONLY"), os.environ.get("HELDOUT_QUIET") == "1"     # code checks only
for cdir in sorted(glob.glob(os.path.join(ROOT, "*"))):
    if not os.path.isdir(cdir) or (ONLY and os.path.basename(cdir) != ONLY):
        continue
    cid = os.path.basename(cdir)
    info = pd.read_csv(os.path.join(cdir, "info.tsv"), sep="\t", header=None, index_col=0)[1]
    for d in range(20):
        rt, rv = rd(cid, "kudirect", d, "test"), rd(cid, "kudirect", d, "truth")
        L = rd(cid, "limma", d, "truth")
        if rt is None or rv is None or L is None:
            fails.append((cid, d, "kuDIRECT/limma missing")); continue
        idx = rt.index
        rv, L = rv.reindex(idx), L.reindex(idx)
        times = [float(x) for x in open(os.path.join(cdir, f"limma_d{d}_truth.times")).read().strip().split(",")]
        t_test, t_truth = half_times(cid, d, "test"), half_times(cid, d, "truth")
        test_cl = claims_kudirect_and_first_significance(rt, t_test)
        tc, f = claims_tools(cid, d, "test", idx); test_cl.update(tc); fails += [(cid, d, x + " test") for x in f]
        for vf in sorted(glob.glob(os.path.join(cdir, f"kudirect_variant-*_d{d}_test.tsv"))):
            # descriptive sensitivity variants, excluded from H7.1/H7.2
            var = os.path.basename(vf).split("_d")[0].replace("kudirect_variant-", "")
            test_cl[f"kuDIRECT[{var}]"] = claims_kudirect_and_first_significance(pd.read_csv(vf, sep="\t", index_col=0).reindex(idx), t_test)["kuDIRECT"]
        truth_cl = claims_kudirect_and_first_significance(rv, t_truth)
        tc2, f2 = claims_tools(cid, d, "truth", idx); truth_cl.update(tc2); fails += [(cid, d, x + " truth") for x in f2]
        R = {"R1": truth_R1(rv, t_truth), "R2": truth_R2(L, times)}
        for tool, cl in test_cl.items():
            readings = dict(R, R3=truth_self(tool, truth_cl.get(tool)))
            for rname, tr in readings.items():
                if tr is None:
                    continue
                base = dict(cid=cid, dataset=info["dataset"], log_ratio=str(info.get("log_ratio")) == "True", draw=d, tool=tool, reading=rname)
                if "O" in cl and tr["O"] is not None:
                    rows.append(dict(base, cls="O", **score_O(cl["O"], tr["O"])))
                if "X" in cl and tr["X"] is not None:
                    rows.append(dict(base, cls="X", **score_X(cl["X"], tr["X"])))
                if "T" in cl and tr["T"] is not None:
                    rows.append(dict(base, cls="T", **score_T(cl["T"], tr["T"], selfrep=(rname == "R3"))))
                    if tr.get("Town") is not None:
                        rows.append(dict(base, cls="T_own_group", **score_T(cl["T"], tr["Town"])))
    print(cid, flush=True)

S = pd.DataFrame(rows)
if QUIET:
    print("code check:", len(S), "rows;", sorted(S.tool.unique()), sorted(S.cls.unique()), sorted(S.reading.unique()))
    sys.exit(0)
S.to_csv(os.path.join(ROOT, "score_draws.tsv"), sep="\t", index=False)
pd.DataFrame(fails, columns=["cid", "draw", "what"]).to_csv(os.path.join(ROOT, "score_fails.tsv"), sep="\t", index=False)


def summarise(S, title):
    lines = [f"######## {title}"]
    med = S.groupby(["cls", "reading", "tool", "cid"])[["n", "right", "wrong"]].median().reset_index()
    tot = med.groupby(["cls", "reading", "tool"])[["n", "right", "wrong"]].sum()
    tot["precision"] = tot.right / (tot.right + tot.wrong)
    tot["confirmed_share"] = tot.right / tot.n       # for R3 class T this is the self-replication rate
    lines.append(tot.round(3).to_string())
    verdict = {}
    for cls in ("O", "X", "T"):
        for rname in ("R1", "R2"):
            if (cls, rname) not in {(a, b) for a, b, _ in tot.index}:
                continue
            sub = tot.loc[(cls, rname)]
            if "kuDIRECT" not in sub.index:
                continue
            others = sub.drop(index=[t for t in sub.index if t.startswith("kuDIRECT")])
            others = others[others.n > 0]
            h71 = bool((sub.loc["kuDIRECT", "wrong"] < others.wrong).all()) if len(others) else None
            verdict[f"H7.1 {cls} {rname}"] = (h71, f"kuDIRECT wrong {sub.loc['kuDIRECT', 'wrong']:.1f} vs " +
                                             ", ".join(f"{t} {w:.1f}" for t, w in others.wrong.items()))
            if rname == "R2":
                p = sub.precision.dropna()
                po = p.drop(index=[t for t in p.index if t.startswith("kuDIRECT")])
                h72 = bool(p.get("kuDIRECT", np.nan) >= po.max()) if "kuDIRECT" in p and len(po) else None
                verdict[f"H7.2 {cls} R2"] = (h72, ", ".join(f"{t} {v:.3f}" for t, v in p.items()))
    for k, (v, s) in verdict.items():
        lines.append(f"{k}: {'SUPPORTED' if v else ('NOT' if v is not None else 'not testable')}  ({s})")
    return "\n".join(lines)


txt = [summarise(S, "all 15 contrasts"), summarise(S[~S.log_ratio], "without log-ratio arrays (GSE26400, GSE42641)")]
fs = pd.DataFrame(fails, columns=["cid", "draw", "what"])
txt.append(f"######## failures / missing outputs: {len(fs)}\n" + (fs.groupby("what").size().to_string() if len(fs) else ""))
open(os.path.join(ROOT, "score_summary.txt"), "w", encoding="utf-8").write("\n\n".join(txt))
print("\n\n".join(txt))
