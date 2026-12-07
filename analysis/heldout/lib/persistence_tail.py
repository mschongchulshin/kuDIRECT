"""The persistence test on the held-out data when the difference closes between the last two time points.

Calls: kuDIRECT on the 240 analysed halves with the default tail (the inverse-variance mean of the last two usable
time points; the driver's kudirect step) and with persistence_tail="last" (the last usable time point alone;
runs/heldout_last). The calls are read from difference_persistence_call (difference persistent, difference transient).
Held-out reading at the last time point (the second reading of Supplementary Method 2, as persistence_welch_last.py;
its sums are checked against the persistence_welch_last_draws.tsv): Welch t of intervention against control
at the last common time point of the held-out half, BH across the 1,000 features; difference present q < 0.05 (reproduces difference
persistent, contradicts difference transient); difference absent when |difference| + t_0.95(Welch df) se < 2 pooled SD (reproduces difference
transient, contradicts difference persistent); otherwise undecided.
Closing pattern of a call: in the analysed half the absolute difference (difference of the group means) at the last usable time
point is below half the absolute difference at the second-to-last usable time point.
Writes <out>/additional/tables/persistence_by_run.tsv (per contrast, division, tail, call and pattern), persistence_closing.tsv
(sums), persistence_by_contrast.tsv, persistence_check.tsv.
Usage: python -B persistence_tail.py [processes]"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from additional_common import *  # noqa: F401,F403
from scipy import stats

TAILS = {"mean (default)": "heldout_B200", "last": "heldout_last"}


def bh(p):
    p = np.where(np.isfinite(p), p, 1.0)
    n = len(p)
    o = np.argsort(p, kind="mergesort")
    r = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    q = np.empty(n)
    q[o] = np.minimum(r, 1)
    return q


def one(cid):
    X, meta, sp = load_contrast(cid)
    X.index = X.index.astype(str)
    meta = meta.set_index("sample")
    rows = []
    for d in range(20):
        test = list(sp[(sp.draw == d) & (sp.half == "test")]["sample"])
        truth = list(sp[(sp.draw == d) & (sp.half == "truth")]["sample"])
        mt, mh = meta.loc[test], meta.loc[truth]
        tt = sorted(set(mt[mt.group == "control"].time) & set(mt[mt.group == "case"].time))
        tt = [t for t in tt if ((mt.group == "case") & (mt.time == t)).sum() >= 2 and ((mt.group == "control") & (mt.time == t)).sum() >= 2]
        th = sorted(set(mh[mh.group == "control"].time) & set(mh[mh.group == "case"].time))
        last = th[-1]
        assert last == tt[-1], (cid, d)
        Aa = X[mh.index[(mh.group == "case") & (mh.time == last)]].to_numpy(float)
        Bb = X[mh.index[(mh.group == "control") & (mh.time == last)]].to_numpy(float)
        na, nb = Aa.shape[1], Bb.shape[1]
        va, vb = Aa.var(axis=1, ddof=1) / na, Bb.var(axis=1, ddof=1) / nb
        se = np.sqrt(va + vb)
        dfw = (va + vb) ** 2 / (va ** 2 / (na - 1) + vb ** 2 / (nb - 1))
        diff = Aa.mean(axis=1) - Bb.mean(axis=1)
        q = bh(2 * stats.t.sf(np.abs(diff / se), dfw))
        sdp = np.sqrt((Aa.var(axis=1, ddof=1) * (na - 1) + Bb.var(axis=1, ddof=1) * (nb - 1)) / (na + nb - 2))
        absent = (np.abs(diff) + stats.t.ppf(0.95, dfw) * se) < 2 * sdp
        held = np.where(q < 0.05, "present", np.where(absent, "absent", "undecided"))
        g2 = (X[mt.index[(mt.group == "case") & (mt.time == tt[-2])]].mean(axis=1) - X[mt.index[(mt.group == "control") & (mt.time == tt[-2])]].mean(axis=1)).to_numpy(float)
        g1 = (X[mt.index[(mt.group == "case") & (mt.time == tt[-1])]].mean(axis=1) - X[mt.index[(mt.group == "control") & (mt.time == tt[-1])]].mean(axis=1)).to_numpy(float)
        closing = np.abs(g1) < 0.5 * np.abs(g2)
        for tail, setting in TAILS.items():
            R = pd.read_csv(os.path.join(runs_dir(setting), cid, f"kudirect_d{d}_test.tsv"), sep="\t", index_col=0, low_memory=False)
            R.index = R.index.astype(str)
            R = R.loc[X.index]
            assert sum(c.startswith("decl_") for c in R.columns) == len(tt), (cid, d)
            c3 = R["difference_persistence_call"].astype(str).to_numpy()
            for lab in ("difference persistent", "difference transient"):
                for pat, pm in (("closing", closing), ("other", ~closing)):
                    m = (c3 == lab) & pm
                    rows.append(dict(cid=cid, draw=d, tail_rule=tail, call=lab, pattern=pat,
                                     last_two_time_points=f"{tt[-2]:g},{tt[-1]:g}", calls=int(m.sum()),
                                     held_present=int((m & (held == "present")).sum()),
                                     held_absent=int((m & (held == "absent")).sum()),
                                     held_undecided=int((m & (held == "undecided")).sum()),
                                     median_abs_difference_second_to_last_contradicted=float(np.median(np.abs(g2[m & (held == ("absent" if lab == "difference persistent" else "present"))]))) if (m & (held == ("absent" if lab == "difference persistent" else "present"))).any() else np.nan,
                                     median_abs_difference_last_contradicted=float(np.median(np.abs(g1[m & (held == ("absent" if lab == "difference persistent" else "present"))]))) if (m & (held == ("absent" if lab == "difference persistent" else "present"))).any() else np.nan))
    return rows


def summarise(D, keys):
    S = D.groupby(keys, sort=False)[["calls", "held_present", "held_absent", "held_undecided"]].sum().reset_index()
    pers = S.call == "difference persistent"
    S["reproduced"] = np.where(pers, S.held_present, S.held_absent)
    S["contradicted"] = np.where(pers, S.held_absent, S.held_present)
    S["precision"] = 100 * S.reproduced / (S.reproduced + S.contradicted).where((S.reproduced + S.contradicted) > 0)
    return S


if __name__ == "__main__":
    procs = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    with ProcessPoolExecutor(procs) as ex:
        D = pd.DataFrame([r for x in ex.map(one, CIDS12) for r in x])
    D["gse"] = D.cid.map(gse)
    write_tsv(D, "persistence_by_run.tsv")
    # check against the second reading (welch_last) of the default tail
    Fz = pd.read_csv(os.path.join(HELDOUT, "persistence_welch_last_draws.tsv"), sep="\t")
    Fz = Fz[(Fz.method == "kuDIRECT") & (Fz.truth == "welch_last") & (Fz.call == "Difference transient or persistent")]
    mine = summarise(D[D.tail_rule == "mean (default)"], ["cid", "draw", "call"]).groupby(["cid", "draw"])[["calls", "reproduced", "contradicted"]].sum().reset_index()
    ck = mine.merge(Fz, on=["cid", "draw"], validate="one_to_one")
    eq = int(((ck.calls == ck.n) & (ck.reproduced == ck.right) & (ck.contradicted == ck.wrong)).sum())
    write_tsv(pd.DataFrame([dict(table="persistence_welch_last_draws.tsv (kuDIRECT, welch_last)", rows=len(ck), rows_equal=eq,
                                 reproduced=int(ck.reproduced.sum()), contradicted=int(ck.contradicted.sum()),
                                 scored_reproduced=int(ck.right.sum()), scored_contradicted=int(ck.wrong.sum()))]),
              "persistence_check.tsv")
    print(f"default tail, reading at the last time point: {eq} of {len(ck)} runs equal the table "
          f"({int(ck.reproduced.sum())} reproduced, {int(ck.contradicted.sum())} contradicted)")
    assert eq == len(ck) == 240
    A = pd.concat([summarise(D, ["tail_rule", "call", "pattern"]).assign(scope="all 12 contrasts"),
                   summarise(D, ["tail_rule", "call"]).assign(scope="all 12 contrasts", pattern="all"),
                   summarise(D[D.gse == "GSE42641"], ["tail_rule", "call", "pattern"]).assign(scope="GSE42641"),
                   summarise(D[D.gse == "GSE42641"], ["tail_rule", "call"]).assign(scope="GSE42641", pattern="all"),
                   ], ignore_index=True)
    both = summarise(D, ["tail_rule", "call"]).groupby("tail_rule", sort=False)[["calls", "reproduced", "contradicted", "held_undecided"]].sum().reset_index()
    both["precision"] = 100 * both.reproduced / (both.reproduced + both.contradicted)
    A = pd.concat([A, both.assign(scope="all 12 contrasts", call="difference transient or persistent", pattern="all")], ignore_index=True)
    A = A[["scope", "tail_rule", "call", "pattern", "calls", "reproduced", "contradicted", "held_undecided", "precision"]]
    write_tsv(A, "persistence_closing.tsv")
    Cc = summarise(D, ["gse", "last_two_time_points", "tail_rule", "call", "pattern"])
    write_tsv(Cc, "persistence_by_contrast.tsv")
    med = D[(D.gse == "GSE42641") & (D.tail_rule == "mean (default)") & (D.call == "difference persistent") & (D.pattern == "closing")]
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300)
    print(A.round(2).to_string(index=False))
    print(Cc[(Cc.call == "difference persistent")].round(2).to_string(index=False))
