"""The order within a feature, the order between features, difference transient and back to baseline, scored with the held-out
half read by Welch t, so that every call of Fig. 3a uses one reading."""
import glob
import os

import numpy as np
import pandas as pd
from scipy import stats

_s = open(os.path.join(os.environ["HELDOUT_LIB"], "score_order_transient.py"), encoding="utf-8").read()
exec(_s[:_s.index("rows, fails = [], []")])          # rd, sgn, half_times, claims_kudirect_and_first_significance, claims_tools, score_O/T/X


def welch_reading(Xall, meta, sp, d, idx):
    ids = list(sp[(sp.draw == d) & (sp.half == "truth")]["sample"])
    m = meta.set_index("sample").loc[ids]
    days = sorted(set(m[m.group == "control"].time) & set(m[m.group == "case"].time))
    V = Xall.reindex(idx)
    cell = lambda group, t: V[m.index[(m.group == group).to_numpy() & (m.time == t).to_numpy()]].to_numpy(float)  # noqa: E731

    def tt(a, b):
        va, vb = a.var(1, ddof=1) / a.shape[1], b.var(1, ddof=1) / b.shape[1]
        se = np.sqrt(va + vb)
        dfw = (va + vb) ** 2 / (va ** 2 / (a.shape[1] - 1) + vb ** 2 / (b.shape[1] - 1))
        diff = a.mean(1) - b.mean(1)
        q = stats.false_discovery_control(np.nan_to_num(2 * stats.t.sf(np.abs(diff / se), dfw), nan=1.0))
        sd = np.sqrt((a.var(1, ddof=1) * (a.shape[1] - 1) + b.var(1, ddof=1) * (b.shape[1] - 1)) / (a.shape[1] + b.shape[1] - 2))
        absent = (np.abs(diff) + stats.t.ppf(0.95, dfw) * se) < 2 * sd
        return q, absent

    G = [tt(cell("case", t), cell("control", t)) for t in days]
    O = [tt(cell("case", t), cell("case", days[0])) for t in days[1:]]
    first = lambda QS, ds: np.array([next((ds[j] for j, (q, _) in enumerate(QS) if q[i] < ALPHA), np.nan)  # noqa: E731
                                     for i in range(len(idx))])
    div = first(G, days)
    onset = first(O, days[1:])
    def start(QS, ds):
        """order reference (Fig. 3a): the first present time point at which every earlier one is absent"""
        out = np.full(len(idx), np.nan)
        for i in range(len(idx)):
            for j, (q, absent) in enumerate(QS):
                if q[i] < ALPHA:
                    out[i] = ds[j]
                    break
                if not absent[i]:
                    break
        return out

    sdiv, son = start(G, days), start(O, days[1:])
    Ord = np.where(np.isfinite(son) & np.isfinite(sdiv), sgn(sdiv - son), np.nan)
    tail = lambda qc: np.where(qc[0] < ALPHA, -1.0, np.where(qc[1], 1.0, 0.0))  # noqa: E731
    return dict(O=Ord, X=div, T=tail(G[-1]), Town=tail(O[-1]))


rows = []
for cdir in sorted(glob.glob(os.path.join(ROOT, "*"))):
    if not os.path.isdir(cdir):
        continue
    cid = os.path.basename(cdir)
    Xall = pd.read_csv(os.path.join(cdir, "X.tsv.gz"), sep="\t", index_col=0)
    meta = pd.read_csv(os.path.join(cdir, "meta.tsv"), sep="\t")
    sp = pd.read_csv(os.path.join(cdir, "splits.tsv"), sep="\t")
    for d in range(20):
        rt = rd(cid, "kudirect", d, "test")
        if rt is None:
            continue
        idx = rt.index
        cl = claims_kudirect_and_first_significance(rt, half_times(cid, d, "test"))
        cl.pop("conventional")
        tc, _ = claims_tools(cid, d, "test", idx)
        cl.update(tc)
        tr = welch_reading(Xall, meta, sp, d, idx)
        fx = os.path.join(cdir, f"kudirect_d{d}_test.tsv")
        back = None
        if os.path.exists(fx):
            back = (pd.read_csv(fx, sep="\t", index_col=0).reindex(idx).response_persistence_call == "response back to baseline").to_numpy()
        for tool, c in cl.items():
            base = dict(cid=cid, draw=d, tool=tool)
            if "O" in c:
                rows.append(dict(base, cls="O", **score_O(c["O"], tr["O"])))
            if "X" in c:
                rows.append(dict(base, cls="X", **score_X(c["X"], tr["X"])))
            if "T" in c:
                rows.append(dict(base, cls="T", **score_T(c["T"], tr["T"])))
                if tool != "kuDIRECT":
                    rows.append(dict(base, cls="T_own_group", **score_T(c["T"], tr["Town"])))
        if back is not None:
            rows.append(dict(cid=cid, draw=d, tool="kuDIRECT", cls="T_own_group", **score_T(back, tr["Town"])))
        # the base rate of the order is computed in base_rates.py: the best constant answer of onset first,
        # divergence first and same interval in each contrast and split
    print(cid, flush=True)
D = pd.DataFrame(rows)
D.to_csv(os.path.join(ROOT, "score_welch_draws.tsv"), sep="\t", index=False)
DIR = ["n_dir", "right_dir", "wrong_dir"]                       # order only
M = D.groupby(["cls", "tool", "cid"])[["n", "right", "wrong"] + DIR].median().groupby(["cls", "tool"]).sum(min_count=1)
M["precision"] = (100 * M.right / (M.right + M.wrong)).round(1)
M["precision_dir"] = (100 * M.right_dir / (M.right_dir + M.wrong_dir)).round(1)
M.to_csv(os.path.join(ROOT, "score_welch_summary.tsv"), sep="\t")
print(M.to_string())
