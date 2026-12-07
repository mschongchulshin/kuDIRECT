"""Per contrast and split d, (a) test_second_intervention() with its defaults on the analysed half (seed d, n_perm 0, warn_first_time_point off),
(b) the held-out reading of every feature: Welch theta(t) tests, the package peak-time test and size test on the
held-out half with 90% intervals. Writes out/effect_modification/<cid>/kudirect_d<d>.tsv and heldout_d<d>.tsv. Usage: effect_modification_run.py [n_procs] [n_jobs]"""
import os, sys, glob, warnings, time
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"
warnings.filterwarnings("ignore")
from multiprocessing import Pool
ROOT = os.path.join(os.environ["HELDOUT_OUT"], "effect_modification")
B_IV = 2000


def welch_theta(V, md, days):
    """theta(t) = delta2 - delta1 per day with Welch SE from the four cells; BH over features per day; absent flag."""
    import numpy as np
    from scipy import stats
    Q, ABS, TH = [], [], []
    for t in days:
        cells = {}
        for g in ("L1", "L2"):
            for a in ("ctrl", "trt"):
                ids = md.index[(md.time == t) & (md.geno == g) & (md.trt == a)]
                cells[(g, a)] = V[list(ids)].to_numpy(float)
        n = {k: v.shape[1] for k, v in cells.items()}
        var = {k: v.var(1, ddof=1) for k, v in cells.items()}
        th = (cells[("L2", "trt")].mean(1) - cells[("L2", "ctrl")].mean(1)) - (cells[("L1", "trt")].mean(1) - cells[("L1", "ctrl")].mean(1))
        vv = {k: var[k] / n[k] for k in cells}
        s2 = sum(vv.values())
        se = np.sqrt(s2)
        with np.errstate(invalid="ignore", divide="ignore"):
            dfw = s2 ** 2 / sum(vv[k] ** 2 / (n[k] - 1) for k in cells)
            p = 2 * stats.t.sf(np.abs(th / se), dfw)
            sd = np.sqrt(sum((n[k] - 1) * var[k] for k in cells) / sum(n[k] - 1 for k in cells))
            absent = (np.abs(th) + stats.t.ppf(0.95, dfw) * se) < 2 * sd
        p = np.nan_to_num(p, nan=1.0)
        Q.append(stats.false_discovery_control(p)); ABS.append(absent); TH.append(th)
    return np.column_stack(Q), np.column_stack(ABS), np.column_stack(TH)


def job(arg):
    t_0 = time.time()
    cid, d = arg
    import numpy as np, pandas as pd
    from kudirect import test_second_intervention
    from kudirect.second_order import _interaction
    from kudirect import peaktime as PT
    from kudirect.profile import size_test
    from kudirect.core import feature_keys, feature_rngs
    from scipy import stats
    out_kd, out_ho = os.path.join(ROOT, cid, f"kudirect_d{d}.tsv"), os.path.join(ROOT, cid, f"heldout_d{d}.tsv")
    if os.path.exists(out_kd) and os.path.exists(out_ho):
        return cid, d, 0.0
    X = pd.read_csv(os.path.join(ROOT, cid, "X.tsv.gz"), sep="\t", index_col=0)
    meta = pd.read_csv(os.path.join(ROOT, cid, "meta.tsv"), sep="\t").set_index("sample")
    sp = pd.read_csv(os.path.join(ROOT, cid, "splits.tsv"), sep="\t")
    A = list(sp[(sp.draw == d) & (sp.half == "analysed")]["sample"])
    H = list(sp[(sp.draw == d) & (sp.half == "heldout")]["sample"])
    r = test_second_intervention(X[A], meta.loc[A], "trt", "geno", "ctrl", "trt", "L1", "L2", time_col="time", seed=d,
                                 warn_first_time_point=False)
    days = list(r.attrs["time_points"])
    kd = r[["difference_changed_call", "changed_difference_time_call", "peak_time_call", "size_changed_call", "size_ratio", "peak_shift"]].copy()
    for j, t in enumerate(r.attrs["time_points"]):
        kd[f"decl_{j + 1}"] = r.attrs["confirmed_time_points"][:, j]
    kd.to_csv(out_kd, sep="\t")
    # ---- held-out half
    mh = meta.loc[H].copy(); mh["__t"] = mh["time"]
    Vh = X[H]
    E, P, info = _interaction(Vh, mh, days, "trt", "geno", ("ctrl", "trt"), ("L1", "L2"),
                              details=True, pool_variance=r.attrs["pool_variance"])
    ho = pd.DataFrame(index=X.index)
    q, ab, th = welch_theta(Vh, mh, days)
    for j in range(len(days)):
        ho[f"wq_{j + 1}"] = q[:, j]; ho[f"wabs_{j + 1}"] = ab[:, j]; ho[f"theta_{j + 1}"] = th[:, j]
    seed = 104729 + d
    pk = PT.peak_time_test(info["difference"], info["difference_seu"], info["s2_post"], info["day_w"], info["df_total"], days,
                           np.ones(len(X), bool), fdr=0.05, seed=seed, ids=X.index)
    for k in ("peak_1", "peak_2", "peak_shift", "margin", "p", "p_later", "p_earlier"):
        ho[f"pk_{k}"] = pk[k]
    t = np.asarray(days, float); difference = np.asarray(info["difference"], float)
    sd = info["difference_seu"] * np.sqrt(np.asarray(info["s2_post"], float)[None] / np.asarray(info["day_w"], float)[None, None])
    df = np.nanmin(np.asarray(info["df_total"], float), axis=1); dfc = np.where(np.isfinite(df), df, 1e6)
    with np.errstate(invalid="ignore", divide="ignore"):
        z = difference / sd
    zz = np.where(np.isfinite(z), z, 0.0); jm = np.abs(zz).argmax(axis=2)
    sgn = np.sign(np.take_along_axis(zz, jm[..., None], axis=2)[..., 0]); sgn = np.where(sgn == 0, 1.0, sgn)
    y = sgn[..., None] * np.where(np.isfinite(difference), difference, 0.0); sdf = np.where(np.isfinite(sd), sd, np.inf)
    keys = feature_keys(X.index)
    lo, hi, plc, pec = (np.full(len(X), np.nan) for _ in range(4))
    idx = np.where(np.isfinite(pk["p"]))[0]
    for c0 in range(0, idx.size, 400):
        ix = idx[c0:c0 + 400]
        gens = feature_rngs(seed, keys[ix])
        Vv = np.sqrt(np.stack([g.chisquare(dd, B_IV) for g, dd in zip(gens, dfc[ix])]) / dfc[ix][:, None])[..., None]
        o = []
        for g in (0, 1):
            eps = np.stack([rr.standard_normal((B_IV, len(t))) for rr in gens])
            o.append(PT.vertex(y[g][ix][:, None, :] + sdf[g][ix][:, None, :] / Vv * eps, t)[0])
        Ds = o[1] - o[0]
        lo[ix] = np.quantile(Ds, 0.05, axis=1); hi[ix] = np.quantile(Ds, 0.95, axis=1)
        m = pk["margin"][ix][:, None]
        plc[ix] = (1 + (Ds <= m).sum(1)) / (B_IV + 1); pec[ix] = (1 + (Ds >= -m).sum(1)) / (B_IV + 1)
    ho["pk_lo90"], ho["pk_hi90"] = lo, hi
    ho["pk_chk_later"], ho["pk_chk_earlier"] = plc, pec
    st = size_test(info["difference"], info["difference_seu"], info["s2_post"], info["day_w"], info["df_total"])
    var = (np.asarray(info["difference_seu"], float) ** 2 * np.asarray(info["s2_post"], float)[None] / np.asarray(info["day_w"], float)[None, None])
    with np.errstate(invalid="ignore", divide="ignore"):
        ok = np.isfinite(difference).all(axis=(0, 2)) & np.isfinite(var).all(axis=(0, 2))
        n2 = np.nansum(difference ** 2, axis=2) - np.nansum(var, axis=2)
        v = np.nansum(4.0 * difference ** 2 * var - 2.0 * var ** 2, axis=2)
        v = np.maximum(v, np.nansum(2.0 * var ** 2, axis=2))
        pos = ok & (n2 > 0).all(axis=0)
        lr = np.full(len(X), np.nan); se = np.full(len(X), np.nan)
        lr[pos] = np.log(n2[1, pos]) - np.log(n2[0, pos])
        se[pos] = np.sqrt(v[1, pos] / n2[1, pos] ** 2 + v[0, pos] / n2[0, pos] ** 2)
        tcrit = stats.t.ppf(0.95, dfc)
        chk = np.nanmax(np.abs(lr / se - st["stat"]))
    assert (not np.isfinite(chk)) or chk < 1e-9, chk
    ho["sz_lr"], ho["sz_lo90"], ho["sz_hi90"] = lr, lr - tcrit * se, lr + tcrit * se
    ho["sz_p"] = st["p"]
    ho.to_csv(out_ho, sep="\t")
    return cid, d, round(time.time() - t_0, 1)


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    cids = [os.path.basename(c) for c in sorted(glob.glob(os.path.join(ROOT, "GSE*"))) if os.path.isdir(c)]
    jobs = [(c, d) for c in cids for d in range(20)]
    if len(sys.argv) > 2:
        jobs = jobs[:int(sys.argv[2])]
    print("START", time.strftime("%Y-%m-%d %H:%M:%S"), "workers", n, flush=True); t_start = time.time()
    with Pool(n) as p:
        for i, o in enumerate(p.imap_unordered(job, jobs), 1):
            print(i, len(jobs), o, flush=True)
    print("END", time.strftime("%Y-%m-%d %H:%M:%S"), "wall-clock seconds", round(time.time() - t_start, 1), flush=True)
    print("done")
