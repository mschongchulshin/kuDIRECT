"""Direction of the reproduced kuDIRECT calls. The held-out readings decide a difference present (Welch q < 0.05) or absent
without its sign, so a call can count as reproduced when the held-out difference has the opposite sign. This script counts,
on the 12 analysed contrasts, the reproduced calls whose held-out difference has the sign of the difference of the analysed half and
those with the opposite sign."""
import glob
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.environ["HELDOUT_LIB"])
import readings_lib as RL  # noqa: E402
import scope as SC  # noqa: E402

H = os.path.join(os.environ["HELDOUT_OUT"], "heldout")
OUT = os.path.join(os.environ["HELDOUT_OUT"], "text")
CIDS = sorted(os.path.basename(c) for c in glob.glob(os.path.join(H, "*")) if os.path.isdir(c) and SC.is_analysed(c))
assert len(CIDS) == SC.N_ANALYSED
rows = []
for cid in CIDS:
    cdir = os.path.join(H, cid)
    X, meta, sp = RL.load_contrast(cdir)
    for d in range(20):
        T, V = RL.split_readings(cdir, d, X, meta, sp)
        R = pd.read_csv(os.path.join(cdir, f"kudirect_d{d}_test.tsv"), sep="\t", index_col=0)
        R.index = R.index.astype(str)
        Vf = X.loc[R.index]
        days = T["days"]
        tid = list(sp[(sp.draw == d) & (sp.half == "test")]["sample"])
        hid = list(sp[(sp.draw == d) & (sp.half == "truth")]["sample"])
        mt, mh = meta.loc[tid], meta.loc[hid]
        grid = sorted(t for t in set(mt.time) if (mt[(mt.time == t) & (mt.group == "case")].shape[0] >= 2)
                      and (mt[(mt.time == t) & (mt.group == "control")].shape[0] >= 2))
        assert np.allclose(grid, days), (cid, d, grid, days)          # kuDIRECT's grid = the held-out time points

        def difference(mm, t):
            a = Vf[mm.index[((mm.group == "case") & (mm.time == t)).to_numpy()]].to_numpy(float)
            b = Vf[mm.index[((mm.group == "control") & (mm.time == t)).to_numpy()]].to_numpy(float)
            return a.mean(1) - b.mean(1)
        GT = np.column_stack([difference(mt, t) for t in days])
        GH = np.column_stack([difference(mh, t) for t in days])
        same = np.sign(GT) == np.sign(GH)
        pres = T["TG"] == 1
        dec = V["decl"]
        u = dec & pres
        p = V["pre"] & (T["T1"] == 1)
        s = V["diverging"] & (T["tdiv"] == 1)
        s_same = s & (pres & same).any(1)
        rows.append(dict(cid=cid, draw=d,
                         tp_reproduced=int(u.sum()), tp_reproduced_same_sign=int((u & same).sum()),
                         tp_contradicted=int((dec & (T["TG"] == -1)).sum()),
                         pre_reproduced=int(p.sum()), pre_reproduced_same_sign=int((p & same[:, 0]).sum()),
                         pre_contradicted=int((V["pre"] & (T["T1"] == -1)).sum()),
                         div_reproduced=int(s.sum()), div_reproduced_same_sign=int(s_same.sum()),
                         div_contradicted=int((V["diverging"] & (T["tdiv"] == -1)).sum())))
    print(cid, flush=True)
D = pd.DataFrame(rows)
D.to_csv(os.path.join(OUT, "sign_check_draws.tsv"), sep="\t", index=False)
VD = pd.read_csv(os.path.join(H, "values_draws.tsv"), sep="\t")
VD = VD[VD.method == "kuDIRECT"].pivot_table(index=["cid", "draw"], columns="call", values=["right", "wrong"])
chk = D.set_index(["cid", "draw"])
assert (chk.tp_reproduced == VD[("right", "Time points with a difference")]).all()
assert (chk.pre_reproduced == VD[("right", "Pre-existing difference")]).all()
assert (chk.div_reproduced == VD[("right", "Divergence at any time point")]).all()
assert (chk.div_contradicted == VD[("wrong", "Divergence at any time point")]).all()
out = []
for key, lab in (("tp", "Time points with a difference"), ("pre", "Pre-existing difference"), ("div", "Divergence at any time point")):
    for scope, g in [("all 12 contrasts", D)] + [(c, D[D.cid.str.startswith(c)]) for c in ("GSE124533", "GSE124689", "GSE39304",
                                                                                           "GSE42641", "GSE47963", "GSE72514")]:
        r, rs, w = g[f"{key}_reproduced"].sum(), g[f"{key}_reproduced_same_sign"].sum(), g[f"{key}_contradicted"].sum()
        out.append(dict(call=lab, scope=scope, reproduced=int(r), reproduced_same_sign=int(rs), reproduced_opposite_sign=int(r - rs),
                        contradicted=int(w), precision=100 * r / (r + w) if r + w else np.nan,
                        precision_opposite_sign_as_contradicted=100 * rs / (r + w) if r + w else np.nan))
S = pd.DataFrame(out)
S.to_csv(os.path.join(OUT, "sign_check.tsv"), sep="\t", index=False)
pd.set_option("display.width", 250)
print(S.round(2).to_string(index=False))
