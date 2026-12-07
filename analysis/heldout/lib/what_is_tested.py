"""What the held-out analysis tests for the divergence time and for the order of onset and divergence.

Calls: kuDIRECT on the 240 analysed halves (the driver's kudirect step) and with 2,000 bootstrap
draws (runs/heldout_B2000); the mock comparisons (runs/mock_B200, runs/mock_B2000).
Held-out readings, written from Supplementary Method 2 and checked against the scoring of the driver (values_draws.tsv and
base_rate_draws.tsv, kuDIRECT rows of the six values scored here, per contrast and division):
  difference at a time point: Welch t of the held-out intervention against control replicates, BH across the 1,000 features of
  the time point; present q < 0.05; absent |difference| + t_0.95(Welch df) se < 2 pooled SD; otherwise undecided.
  divergence time / onset time of the held-out half: the first time point with a present difference / the first of t2..tK at
  which the intervention group differs from its own t1, when every earlier time point is absent (the held-out start; a
  feature without one is not scored).
  a divergence time at or before t1 is scored by the held-out difference at t1 (reproduced when present, contradicted when
  absent); another time value is reproduced when it lies within one sampling interval of the held-out time.
  order of the held-out half: sign(divergence time - onset time): onset first, divergence first, same sampling interval.
Reported:
  A  divergence-time calls: at or before t1 against began in a later interval; checked, reproduced, contradicted of each
     part; how many of the calls at or before t1 are also pre-existing calls of the same feature (same reading);
     the calls began in an interval after t1 by the position of the held-out time (same interval, one later, one earlier);
  B  base rates of the divergence time: as coded (the one sampled time point with most reproduced values, without the
     reading at t1), the constant call at or before t1 scored by the reading at t1, and the best constant call per
     contrast and division when the constant t1 is scored by the reading at t1 (like for like);
  C  order: the calls by answer; the precision of kuDIRECT, of the constant answer same sampling interval on the
     features with a kuDIRECT order call (equal by construction when every call is same) and on every feature the
     held-out half decides; the base rate as coded;
  D  the order test with 200 and 2,000 bootstrap draws: tested features, calls by answer, smallest P and q, features at
     the Monte Carlo floor 2/(B + 1), per run and summed; the same for the mock comparisons.
Writes <out>/additional/tables/divergence_time_parts.tsv, divergence_time_base_rates.tsv, order.tsv, order_B.tsv,
order_B_runs.tsv, what_is_tested_check.tsv.
Usage: python -B what_is_tested.py [processes]"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from additional_common import *  # noqa: F401,F403
from scipy import stats
import table_order as TO  # noqa: E402

A = 0.05
ORD = ["onset first", "divergence first", "same sampling interval"]


def bh(p):
    p = np.asarray(p, float)
    n = len(p)
    o = np.argsort(p)
    r = p[o] * n / np.arange(1, n + 1)
    r = np.minimum.accumulate(r[::-1])[::-1]
    q = np.empty(n)
    q[o] = np.minimum(r, 1.0)
    return q


def welch(a, b):
    na, nb = a.shape[1], b.shape[1]
    va, vb = a.var(1, ddof=1) / na, b.var(1, ddof=1) / nb
    se = np.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (na - 1) + vb ** 2 / (nb - 1))
    diff = a.mean(1) - b.mean(1)
    p = 2 * stats.t.sf(np.abs(diff / se), df)
    p = np.where(np.isfinite(p), p, 1.0)
    q = bh(p)
    sd = np.sqrt((a.var(1, ddof=1) * (na - 1) + b.var(1, ddof=1) * (nb - 1)) / (na + nb - 2))
    absent = (np.abs(diff) + stats.t.ppf(0.95, df) * se) < 2 * sd
    return np.where(q < A, 1, np.where(absent, -1, 0))


def first_index(M):
    return np.where(M.any(1), M.argmax(1), -1)


def start_index(R, offset=0):
    """the held-out start: index of the first present time point (+1) when every earlier one is absent (-1), else -1"""
    out = np.full(R.shape[0], -1)
    for i, r in enumerate(R):
        j = np.flatnonzero(r == 1)
        if len(j) and (r[:j[0]] == -1).all():
            out[i] = j[0] + offset
    return out


def time_outcome(times, v, tidx, t1c=None, t1t=None):
    times = np.asarray(times, float)
    K = len(times)
    has = np.isfinite(v)
    dec = has & (tidx >= 0)
    i = np.clip(tidx, 0, K - 1)
    t = times[i]
    up = np.where(i < K - 1, times[np.minimum(i + 1, K - 1)] - t, t - times[np.maximum(i - 1, 0)])
    dn = np.where(i > 0, t - times[np.maximum(i - 1, 0)], times[np.minimum(i + 1, K - 1)] - t)
    step = np.where(v >= t, up, dn)
    right = dec & (np.abs(v - t) <= step + 1e-9)
    out = np.where(~has, np.nan, np.where(~dec, 0.0, np.where(right, 1.0, -1.0)))
    if t1c is not None:
        out = np.where(has & t1c, t1t.astype(float), out)
    return out


def interval_end(lab):
    v = np.full(len(lab), np.nan)
    kind = np.array([""] * len(lab), dtype=object)
    for i, s in enumerate(lab):
        if s.startswith("began in"):
            v[i] = float(s[s.index(",") + 1:s.index("]")])
            kind[i] = "began"
        elif s.startswith("at or before"):
            v[i] = float(s.split()[-1])
            kind[i] = "t1"
    return v, kind


def read_run(setting, cid, d, index=None):
    R = pd.read_csv(os.path.join(runs_dir(setting), cid, f"kudirect_d{d}_test.tsv"), sep="\t", index_col=0, low_memory=False)
    R.index = R.index.astype(str)
    return R if index is None else R.loc[index]


def order_stats(R, B):
    pof, pbf = R.onset_first_p.to_numpy(float), R.divergence_first_p.to_numpy(float)
    tested = np.isfinite(pof)
    porder = np.minimum(1, 2 * np.minimum(pof, pbf))
    o = R.onset_divergence_order_call.astype(str)
    q = pd.to_numeric(R.onset_divergence_order_q, errors="coerce").to_numpy(float)
    return dict(tested=int(tested.sum()), onset_first=int((o == ORD[0]).sum()), divergence_first=int((o == ORD[1]).sum()),
                same_sampling_interval=int((o == ORD[2]).sum()),
                smallest_p=float(np.nanmin(porder[tested])) if tested.any() else np.nan,
                at_floor=int((porder[tested] <= 2 / (B + 1) + 1e-12).sum()) if tested.any() else 0,
                smallest_q=float(np.nanmin(q)) if np.isfinite(q).any() else np.nan,
                needed_at_floor_for_a_call=int(np.ceil(2 / (A * (B + 1)) * tested.sum())) if tested.any() else 0)


def one(cid):
    X, meta, sp = load_contrast(cid)
    X.index = X.index.astype(str)
    mm = meta.set_index("sample")
    out, base, extra, ob = [], [], [], []
    for d in range(20):
        R = read_run("heldout_B200", cid, d, X.index)
        ids = list(sp[(sp.draw == d) & (sp.half == "truth")]["sample"])
        m = mm.loc[ids]
        days = np.array(sorted(set(m[m.group == "control"].time) & set(m[m.group == "case"].time)), float)

        def cell(group, t):
            return X[m.index[(m.group == group).to_numpy() & (m.time == t).to_numpy()]].to_numpy(float)

        TG = np.column_stack([welch(cell("case", t), cell("control", t)) for t in days])
        TO = np.column_stack([welch(cell("case", t), cell("case", days[0])) for t in days[1:]])
        div_truth = np.where((TG == 1).any(1), 1, np.where((TG == -1).all(1), -1, 0))
        fd = start_index(TG)
        fo = start_index(TO, 1)
        dv = np.where(fd >= 0, days[np.clip(fd, 0, None)], np.nan)
        ov = np.where(fo >= 0, days[np.clip(fo, 0, None)], np.nan)
        Otr = np.where(np.isfinite(dv) & np.isfinite(ov), np.sign(dv - ov), np.nan)
        st = (R.divergence_call.astype(str) == "divergence").to_numpy()
        K = len([c for c in R.columns if c.startswith("decl_")])
        decl = R[[f"decl_{k}" for k in range(1, K + 1)]].fillna(False).astype(bool).to_numpy()
        assert decl.shape[1] == TG.shape[1], (cid, d)
        pre = (R.pre_existing_call.astype(str) == "pre-existing").to_numpy()
        bv, bkind = interval_end(R.divergence_time_call.astype(str).to_numpy())
        ov_, okind = interval_end(R.onset_time_call.astype(str).to_numpy())
        ov_ = np.where(okind == "began", ov_, np.nan)
        o = R.onset_divergence_order_call.astype(str).to_numpy()
        sv = np.select([o == ORD[0], o == ORD[1], o == ORD[2]], [1.0, -1.0, 0.0], np.nan)

        def rec(call, n, r, w, **kw):
            out.append(dict(cid=cid, draw=d, call=call, n=int(n), right=int(r), wrong=int(w), **kw))

        rec("Divergence at any time point", st.sum(), (st & (div_truth == 1)).sum(), (st & (div_truth == -1)).sum())
        rec("Time points with a difference", decl.sum(), (decl & (TG == 1)).sum(), (decl & (TG == -1)).sum())
        rec("Pre-existing difference", pre.sum(), (pre & (TG[:, 0] == 1)).sum(), (pre & (TG[:, 0] == -1)).sum())
        t1c = np.isfinite(bv) & (bv <= days[0] + 1e-9)
        assert (t1c == (bkind == "t1")).all()
        oc = time_outcome(days, bv, fd, t1c, TG[:, 0])
        beg = bkind == "began"
        kidx = np.array([int(np.argmin(np.abs(days - x))) if np.isfinite(x) else -1 for x in bv])
        chk_b = beg & np.isin(oc, [1, -1])
        rec("Divergence time", np.isfinite(bv).sum(), (oc == 1).sum(), (oc == -1).sum(),
            n_t1=int(t1c.sum()), right_t1=int(((oc == 1) & t1c).sum()), wrong_t1=int(((oc == -1) & t1c).sum()),
            n_began=int(beg.sum()), n_began_first_interval=int((beg & (kidx == 1)).sum()),
            n_began_later=int((beg & (kidx > 1)).sum()), right_began=int(((oc == 1) & beg).sum()),
            wrong_began=int(((oc == -1) & beg).sum()),
            t1_also_pre_existing=int((t1c & pre).sum()), pre_existing_calls=int(pre.sum()),
            t1_checked=int((t1c & np.isin(oc, [1, -1])).sum()),
            t1_checked_also_pre_existing=int((t1c & pre & np.isin(oc, [1, -1])).sum()),
            began_right_same_interval=int((chk_b & (oc == 1) & (fd == kidx)).sum()),
            began_right_one_later=int((chk_b & (oc == 1) & (fd == kidx + 1)).sum()),
            began_right_one_earlier=int((chk_b & (oc == 1) & (fd == kidx - 1)).sum()))
        oo = time_outcome(days, ov_, fo)
        on_idx = np.array([int(np.argmin(np.abs(days - x))) if np.isfinite(x) else -1 for x in ov_])
        rec("Onset time", np.isfinite(ov_).sum(), (oo == 1).sum(), (oo == -1).sum(),
            n_first_interval=int((on_idx == 1).sum()), n_later=int((on_idx > 1).sum()))
        mk = np.isfinite(sv)
        decd = mk & np.isfinite(Otr)
        rec("Order of onset and divergence", mk.sum(), (decd & (Otr == sv)).sum(), (decd & (Otr != sv)).sum(),
            n_same=int((sv == 0).sum()), n_directional=int(np.isin(sv, [1, -1]).sum()))

        def b(call, ans, r, w):
            base.append(dict(cid=cid, draw=d, call=call, answer=ans, right=int(r), wrong=int(w)))

        b("Divergence at any time point", "divergence", (div_truth == 1).sum(), (div_truth == -1).sum())
        b("Time points with a difference", "diverged", (TG == 1).sum(), (TG == -1).sum())
        b("Pre-existing difference", "pre-existing", (TG[:, 0] == 1).sum(), (TG[:, 0] == -1).sum())
        for call, tv in (("Divergence time", fd), ("Onset time", fo)):      # as base_rates.py: scored as the values
            best = None
            for k in (range(len(days)) if call == "Divergence time" else range(1, len(days))):
                v = np.full(len(tv), days[k])
                o_ = time_outcome(days, v, tv, v <= days[0] + 1e-9, TG[:, 0]) if call == "Divergence time" else time_outcome(days, v, tv)
                r_, w_ = int((o_ == 1).sum()), int((o_ == -1).sum())
                if best is None or r_ > best[1]:
                    best = (f"{days[k]:g}", r_, w_)
            b(call, *best)
        decO = np.isfinite(Otr)
        rights = [int((Otr == v).sum()) for v in (0.0, 1.0, -1.0)]
        j = int(np.argmax(rights))
        b("Order of onset and divergence", ["same interval", "onset first", "divergence first"][j], rights[j],
          int(decO.sum()) - rights[j])
        # alternatives
        dec = fd >= 0
        e = dict(cid=cid, draw=d, t1_const_right=int((TG[:, 0] == 1).sum()), t1_const_wrong=int((TG[:, 0] == -1).sum()))
        best = (-1.0, None, 0, 0)
        for k in range(len(days)):
            if k == 0:
                r_, w_ = e["t1_const_right"], e["t1_const_wrong"]
            else:
                r_ = int((dec & (np.abs(k - fd) <= 1)).sum())
                w_ = int(dec.sum()) - r_
            prec = r_ / (r_ + w_) if r_ + w_ else -1.0
            if prec > best[0]:
                best = (prec, days[k], r_, w_)
        e.update(like_for_like_time=best[1], like_for_like_right=best[2], like_for_like_wrong=best[3],
                 same_all_decided_right=int((Otr == 0).sum()), same_all_decided_wrong=int(decO.sum()) - int((Otr == 0).sum()),
                 same_on_called_right=int((decd & (Otr == 0)).sum()), same_on_called_wrong=int((decd & (Otr != 0)).sum()),
                 heldout_onset_first=int((Otr == 1).sum()), heldout_divergence_first=int((Otr == -1).sum()))
        extra.append(e)
        for setting, B in (("heldout_B200", 200), ("heldout_B2000", 2000)):
            ob.append(dict(set="analysed halves", cid=cid, draw=d, n_boot=B, **order_stats(read_run(setting, cid, d), B)))
    return out, base, extra, ob


if __name__ == "__main__":
    procs = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    with ProcessPoolExecutor(procs) as ex:
        res = list(ex.map(one, CIDS12))
    O = pd.DataFrame([r for x in res for r in x[0]])
    Bs = pd.DataFrame([r for x in res for r in x[1]])
    E = pd.DataFrame([r for x in res for r in x[2]])
    OB = [r for x in res for r in x[3]]
    for cid in MOCK8:
        for d in range(20):
            for setting, B in (("mock_B200", 200), ("mock_B2000", 2000)):
                OB.append(dict(set="mock comparisons", cid=cid, draw=d, n_boot=B, **order_stats(read_run(setting, cid, d), B)))
    OB = pd.DataFrame(OB)

    # ---- check against the scoring of the driver
    V = pd.read_csv(os.path.join(HELDOUT, "values_draws.tsv"), sep="\t")
    V = V[V.method == "kuDIRECT"]
    ck = O.merge(V, on=["cid", "draw", "call"], suffixes=("", "_scored"), validate="one_to_one")
    FB = pd.read_csv(os.path.join(HELDOUT, "base_rate_draws.tsv"), sep="\t")
    FB = FB[FB.cid.isin(CIDS12)]
    cb = Bs.merge(FB, on=["cid", "draw", "call"], suffixes=("", "_scored"), validate="one_to_one")
    crow = []
    for call, g in TO.groups(ck, "call"):
        crow.append(dict(table="values_draws.tsv (kuDIRECT)", call=call, rows=len(g),
                         rows_equal=int(((g.n == g.n_scored) & (g.right == g.right_scored) & (g.wrong == g.wrong_scored)).sum())))
    for call, g in TO.groups(cb, "call"):
        crow.append(dict(table="base_rate_draws.tsv", call=call, rows=len(g),
                         rows_equal=int(((g.right == g.right_scored) & (g.wrong == g.wrong_scored)).sum())))
    CK = pd.DataFrame(crow)
    write_tsv(CK, "what_is_tested_check.tsv")
    print(CK.to_string(index=False))
    assert (CK.rows == CK.rows_equal).all() and len(ck) == len(O) and len(cb) == len(Bs)

    def pct(r, w):
        return 100 * r / (r + w) if r + w else np.nan

    # ---- A. divergence-time parts
    T = O[O.call == "Divergence time"]
    P = O[O.call == "Pre-existing difference"]
    arow = []
    for scope, g, gp in [("all 12 contrasts", T, P)] + [(c, T[T.cid.map(gse) == c], P[P.cid.map(gse) == c]) for c in sorted(set(T.cid.map(gse)))]:
        s = g.sum(numeric_only=True)
        arow.append(dict(scope=scope, divergence_time_calls=int(s.n), at_or_before_t1=int(s.n_t1), began_after_t1=int(s.n_began),
                         began_in_first_interval=int(s.n_began_first_interval), began_later=int(s.n_began_later),
                         share_at_or_before_t1_pct=100 * s.n_t1 / s.n if s.n else np.nan,
                         checked=int(s.right + s.wrong), reproduced=int(s.right), contradicted=int(s.wrong),
                         precision=pct(s.right, s.wrong),
                         t1_checked=int(s.right_t1 + s.wrong_t1), t1_reproduced=int(s.right_t1), t1_contradicted=int(s.wrong_t1),
                         t1_precision=pct(s.right_t1, s.wrong_t1),
                         share_of_checked_at_or_before_t1_pct=100 * (s.right_t1 + s.wrong_t1) / (s.right + s.wrong) if s.right + s.wrong else np.nan,
                         began_checked=int(s.right_began + s.wrong_began), began_reproduced=int(s.right_began),
                         began_contradicted=int(s.wrong_began), began_precision=pct(s.right_began, s.wrong_began),
                         began_reproduced_same_interval=int(s.began_right_same_interval),
                         began_reproduced_one_interval_later=int(s.began_right_one_later),
                         began_reproduced_one_interval_earlier=int(s.began_right_one_earlier),
                         t1_calls_also_pre_existing=int(s.t1_also_pre_existing),
                         t1_checked_also_pre_existing=int(s.t1_checked_also_pre_existing),
                         pre_existing_calls=int(gp.n.sum()), pre_existing_checked=int(gp.right.sum() + gp.wrong.sum()),
                         pre_existing_reproduced=int(gp.right.sum())))
    AT = pd.DataFrame(arow)
    write_tsv(AT, "divergence_time_parts.tsv")

    # ---- B. base rates of the divergence time
    bt = Bs[Bs.call == "Divergence time"]
    brow = [dict(rule="as coded: the one sampled time point with most reproduced values per contrast and division, scored "
                      "as the values (within one sampling interval of the held-out start; the constant t1 by the reading at t1)",
                 right=int(bt.right.sum()), wrong=int(bt.wrong.sum())),
            dict(rule="constant call at or before t1, scored by the held-out difference at t1 (the pre-existing base rate)",
                 right=int(E.t1_const_right.sum()), wrong=int(E.t1_const_wrong.sum())),
            dict(rule="like for like: best constant call per contrast and division; the constant t1 scored by the held-out difference "
                      "at t1, a later time point within one sampling interval",
                 right=int(E.like_for_like_right.sum()), wrong=int(E.like_for_like_wrong.sum())),
            dict(rule="kuDIRECT divergence time, all calls", right=int(T.right.sum()), wrong=int(T.wrong.sum())),
            dict(rule="kuDIRECT divergence time, calls at or before t1", right=int(T.right_t1.sum()), wrong=int(T.wrong_t1.sum())),
            dict(rule="kuDIRECT divergence time, calls began in an interval after t1", right=int(T.right_began.sum()),
                 wrong=int(T.wrong_began.sum()))]
    BT = pd.DataFrame(brow)
    BT["precision"] = [pct(r, w) for r, w in zip(BT.right, BT.wrong)]
    write_tsv(BT, "divergence_time_base_rates.tsv")

    # ---- C. order
    Od = O[O.call == "Order of onset and divergence"]
    bo = Bs[Bs.call == "Order of onset and divergence"]
    orow = [dict(item="kuDIRECT order calls", n=int(Od.n.sum()), same_sampling_interval=int(Od.n_same.sum()),
                 directional=int(Od.n_directional.sum()), right=int(Od.right.sum()), wrong=int(Od.wrong.sum())),
            dict(item="constant answer same sampling interval on the features with a kuDIRECT order call",
                 right=int(E.same_on_called_right.sum()), wrong=int(E.same_on_called_wrong.sum())),
            dict(item="constant answer same sampling interval on every feature the held-out half decides",
                 right=int(E.same_all_decided_right.sum()), wrong=int(E.same_all_decided_wrong.sum())),
            dict(item="base rate as coded (the most frequent held-out answer per contrast and division)",
                 right=int(bo.right.sum()), wrong=int(bo.wrong.sum())),
            dict(item="held-out answers over every decided feature: onset first", right=int(E.heldout_onset_first.sum())),
            dict(item="held-out answers over every decided feature: divergence first", right=int(E.heldout_divergence_first.sum()))]
    OT = pd.DataFrame(orow)
    OT["precision"] = [pct(r, w) if np.isfinite(w) else np.nan for r, w in zip(OT.right, OT.wrong.astype(float))]
    write_tsv(OT, "order.tsv")

    # ---- D. bootstrap draws
    write_tsv(OB, "order_B_runs.tsv")
    drow = []
    for (s, B), g in OB.groupby(["set", "n_boot"], sort=False):
        i = g.smallest_q.idxmin()
        drow.append(dict(set=s, n_boot=B, runs=len(g), tested=int(g.tested.sum()), onset_first=int(g.onset_first.sum()),
                         divergence_first=int(g.divergence_first.sum()), same_sampling_interval=int(g.same_sampling_interval.sum()),
                         runs_with_directional_call=int(((g.onset_first + g.divergence_first) > 0).sum()),
                         floor_p=2 / (B + 1), smallest_p=float(g.smallest_p.min()),
                         runs_with_smallest_p_at_floor=int((g.smallest_p <= 2 / (B + 1) + 1e-12).sum()),
                         features_at_floor=int(g.at_floor.sum()),
                         largest_share_at_floor_pct=float((100 * g.at_floor / g.tested.where(g.tested > 0)).max()),
                         smallest_q=float(g.smallest_q.min()), smallest_q_run=f"{g.cid[i]} division {g.draw[i]}",
                         smallest_q_run_tested=int(g.tested[i])))
    DT = pd.DataFrame(drow)
    write_tsv(DT, "order_B.tsv")
    pd.set_option("display.width", 280); pd.set_option("display.max_columns", 40)
    print(AT.T.to_string()); print(BT.to_string(index=False)); print(OT.to_string(index=False)); print(DT.T.to_string())
