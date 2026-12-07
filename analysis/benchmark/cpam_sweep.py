"""cpam with its adjusted-P threshold swept, for Supplementary Fig. 2 (as limma, edgeR and DESeq2 are swept).

The paper's cpam runs (R/sim_cascade_worker.R tool cpam, R/values_runs_worker.R tool cpam_lvl) computed change points
only for the features below deg_threshold = 0.05 and kept only results(p_threshold = 0.05), so cpam was one point.
R/cpam_sweep_worker.R repeats these runs on the same simulated data sets with the same seed and settings, except
estimate_changepoint(deg_threshold = 0.2) and results(p_threshold = 0.2, remove_null_targets = FALSE), and saves per
feature the adjusted P that results() filters on (q_val_target, p_type p_gam), the change point and the shape. A call at
threshold a is a feature with adjusted P < a and a shape other than "null" (what results(p_threshold = a) returns); the
values are built from these calls by bench/values.py (the construction of every cpam value of Fig. 2) and scored with
the truth and rules of bench/matched_recall.py, over the grid of limma's "threshold swept" curve of the same value.

Stages (python analysis/benchmark/cpam_sweep.py --data DATA --work WORK --stage ...):
  run        the R runs, one process per data set (WORK/runs/<simulation>/<data set>/cpam_sweep.tsv)
  curves     the swept curves (WORK/cpam_curves.tsv) and the check at 0.05 against the workbook's cpam operating point
             and, per feature, against the paper's cpam outputs in DATA (WORK/cpam_check_operating_point.tsv, cpam_check_features.tsv)
  write      a copy of source_data/Source_Data_Supplementary_Fig2.xlsx with the cpam curves as "threshold swept"
             (source_data/Source_Data_Supplementary_Fig2.cpam_swept.xlsx); the original workbook is not changed
  statement  the matched-recall statement of Results 2 from the copy, with and without cpam swept
             (WORK/cpam_statement.tsv)
DATA is the folder of the paper's simulated data sets and outputs of the existing methods (the --methods-from folder of
run_benchmark.py)."""
import argparse
import glob
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from bench import common as C          # noqa: E402  (sets DETIME_ON_SAMPLED_TIMES as the scorer does)
from bench import values as VL         # noqa: E402
from bench.matched_recall import LOGA_A, LOGA_B, LOGA_LAG   # noqa: E402

T = C.DAYS
WORKER = os.path.join(HERE, "R", "cpam_sweep_worker.R")
ROWS_SINGLE = C.ROWS5
ROW_PEAK = "Peak time of the difference changed"
ROWS_LAG = ("Lag between omics layers", "Lag changed by a second intervention")
GRID = {**{r: LOGA_A for r in ROWS_SINGLE}, ROW_PEAK: LOGA_B, **{r: LOGA_LAG for r in ROWS_LAG}}
SOURCE = "cpam rerun with deg_threshold 0.2 and results(p_threshold 0.2), adjusted P swept (analysis/benchmark/cpam_sweep.py)"


def read_sweep(path, index):
    S = pd.read_csv(path, sep="\t", keep_default_na=False, na_values=["NA"])
    S = S.set_index(S.columns[0])
    S.index = S.index.astype(str)
    return S.reindex(index)


def calls(S, pre, a):
    """features cpam calls at threshold a: adjusted P < a and a shape other than null (results(p_threshold = a))"""
    q = pd.to_numeric(S[f"{pre}_q"], errors="coerce").to_numpy(float)
    sh = S[f"{pre}_shape"].astype(object).to_numpy()
    ok = np.array([isinstance(s, str) and s not in ("", "null", "NA") for s in sh])
    with np.errstate(invalid="ignore"):
        return ok & (np.nan_to_num(q, nan=np.inf) < a)


def single_raw(S, a):
    """the canonical cpam table of bench/values.py (cc_sig, cc_cp, cc_shape, co_sig, co_cp, co_shape) at threshold a"""
    out = pd.DataFrame(index=S.index)
    for pre in ("cc", "co"):
        s = calls(S, pre, a)
        out[f"{pre}_sig"] = s
        out[f"{pre}_cp"] = np.where(s, pd.to_numeric(S[f"{pre}_cp"], errors="coerce"), np.nan)
        out[f"{pre}_shape"] = np.where(s, S[f"{pre}_shape"].astype(object), np.nan)
    return out


def lvl_raw(S, a):
    out = pd.DataFrame(index=S.index)
    for g in ("wt", "ko"):
        s = calls(S, g, a)
        out[f"{g}_sig"] = s
        out[f"{g}_cp"] = np.where(s, pd.to_numeric(S[f"{g}_cp"], errors="coerce"), np.nan)
        for c in [c for c in S.columns if c.startswith(f"{g}_lfc_")]:
            out[c] = np.where(s, pd.to_numeric(S[c], errors="coerce"), np.nan)
    return out


def lag_raw(S, a):
    s = calls(S, "cc", a)
    return pd.DataFrame({"cc_sig": s, "cc_cp": np.where(s, pd.to_numeric(S["cc_cp"], errors="coerce"), np.nan)},
                        index=S.index)


# ======================================================================================== run
def jobs(data, work, ns, families=("single", "lvl", "lag")):
    J = []
    for n in ns:
        single, sec2, lagd = C.SET[n]
        w_single = {3: 9.0, 6: 11.0, 30: 17.0}[n]
        for d in C.rep_dirs(data, single):
            J.append((w_single, "single", d, os.path.join(work, "runs", single, os.path.basename(d), "cpam_sweep.tsv"), "cc,co"))
        for d in C.rep_dirs(data, sec2, "B_rep*"):
            J.append((w_single, "lvl", d, os.path.join(work, "runs", sec2, os.path.basename(d), "cpam_sweep.tsv"), ""))
        for p in sorted(glob.glob(os.path.join(data, lagd, "r*_d*_*"))):
            if os.path.isdir(p):
                J.append((1.0, "lag", p, os.path.join(work, "runs", lagd, os.path.basename(p), "cpam_sweep.tsv"), "cc"))
    J = [j for j in J if j[1] in families]
    J.sort(key=lambda j: -j[0])
    return J


def stage_run(a):
    env = dict(os.environ)
    if a.rlib:
        env["R_LIBS"] = a.rlib + (os.pathsep + env["R_LIBS"] if env.get("R_LIBS") else "")
    todo = [j for j in jobs(a.data, a.work, a.n, a.families) if not os.path.exists(j[3])]
    logd = os.path.join(a.work, "logs")
    os.makedirs(logd, exist_ok=True)
    print(f"{len(todo)} cpam runs to do, {a.workers} processes", flush=True)
    t0 = time.time()

    def one(j):
        _, mode, d, out, parts = j
        os.makedirs(os.path.dirname(out), exist_ok=True)
        if os.path.exists(out.replace(".tsv", ".fail")):
            os.remove(out.replace(".tsv", ".fail"))
        cmd = [a.rscript, WORKER, mode, d, out] + ([parts] if parts else [])
        with open(os.path.join(logd, "run.log"), "a", encoding="utf-8") as fh:
            r = subprocess.run(cmd, env=env, capture_output=True, text=True)
            fh.write(f"{time.strftime('%H:%M:%S')} {mode} {d} rc={r.returncode} {r.stderr.strip()[-400:]}\n")
        return out, os.path.exists(out)

    done = fail = 0
    with ThreadPoolExecutor(a.workers) as ex:
        for f in as_completed([ex.submit(one, j) for j in todo]):
            out, ok = f.result()
            done += 1
            fail += not ok
            if done % 25 == 0 or not ok:
                print(f"{done}/{len(todo)} {time.time() - t0:.0f}s fail={fail} {out if not ok else ''}", flush=True)
    print(f"run done: {done} runs, {fail} failed, {time.time() - t0:.0f}s", flush=True)


# ======================================================================================== curves
def yesno(v, tr):
    has, tdef = np.isfinite(np.asarray(v, float)), np.isfinite(np.asarray(tr, float))
    return np.array([has.sum(), (has & tdef).sum(), tdef.sum()], float)


def stage_curves(a):
    rows, feat = [], []
    for n in a.n:
        single, sec2, lagd = C.SET[n]
        # ---------------------------------------------------------------------------- one intervention (rows a to e)
        D = []
        for d in C.rep_dirs(a.data, single):
            Tt, TR, ex = C.single_truth(d)
            S = read_sweep(os.path.join(a.work, "runs", single, os.path.basename(d), "cpam_sweep.tsv"), Tt.index)
            D.append((Tt, TR, ex, S))
            O = VL._read(os.path.join(d, "cpam.tsv"), Tt.index)       # the paper's run (calls at 0.05)
            R = single_raw(S, 0.05)
            for pre in ("cc", "co"):
                o = VL._b(O[f"{pre}_sig"])
                s = R[f"{pre}_sig"].to_numpy(bool)
                both = o & s
                feat.append(dict(replicates=n, data_set=os.path.basename(d), model=pre, paper_calls=int(o.sum()),
                                 new_calls=int(s.sum()), calls_differ=int((o != s).sum()),
                                 cp_differ=int((pd.to_numeric(O[f"{pre}_cp"]).to_numpy()[both] !=
                                                R[f"{pre}_cp"].to_numpy(float)[both]).sum()),
                                 shape_differ=int((O[f"{pre}_shape"].astype(str).to_numpy()[both] !=
                                                   R[f"{pre}_shape"].astype(str).to_numpy()[both]).sum())))
        for row in ROWS_SINGLE:
            for la in list(GRID[row]) + ["exact"]:
                thr = 0.05 if la == "exact" else float(10.0 ** la)
                acc = np.zeros(3)
                for Tt, TR, ex, S in D:
                    V = VL.feature_values({"cpam": single_raw(S, thr)}, T)
                    acc += C.counts(row, "cpam", V[(row, "cpam")], TR, ex)
                rows.append(dict(replicates=n, value=row, threshold=thr, exact=la == "exact",
                                 operating_point=la != "exact" and bool(np.isclose(la, np.log10(0.05))),
                                 made=int(acc[0]), right=int(acc[1]), targets=int(acc[2])))
        print("one intervention done", n, flush=True)
        # ---------------------------------------------------------------------------- peak time of the difference changed (row f)
        D = []
        for d in C.rep_dirs(a.data, sec2, "B_rep*"):
            Tt, TR, cls = C.sec2_truth(d)
            S = read_sweep(os.path.join(a.work, "runs", sec2, os.path.basename(d), "cpam_sweep.tsv"), Tt.index)
            D.append((TR, S))
            O = VL._read(os.path.join(d, "cpam_lvl.tsv"), Tt.index)
            R = lvl_raw(S, 0.05)
            for g in ("wt", "ko"):
                o, s = VL._b(O[f"{g}_sig"]), R[f"{g}_sig"].to_numpy(bool)
                both = o & s
                lc = [c for c in O.columns if c.startswith(f"{g}_lfc_")]
                lfc_d = int(np.sum(~np.isclose(O.loc[both, lc].to_numpy(float), R.loc[both, lc].to_numpy(float),
                                               rtol=1e-9, atol=1e-12, equal_nan=True)))
                feat.append(dict(replicates=n, data_set=os.path.basename(d), model=f"{g} case-control",
                                 paper_calls=int(o.sum()), new_calls=int(s.sum()), calls_differ=int((o != s).sum()),
                                 cp_differ=int((pd.to_numeric(O[f"{g}_cp"]).to_numpy()[both] !=
                                                R[f"{g}_cp"].to_numpy(float)[both]).sum()), lfc_differ=lfc_d))
        for la in list(GRID[ROW_PEAK]) + ["exact"]:
            thr = 0.05 if la == "exact" else float(10.0 ** la)
            acc = np.zeros(3)
            for TR, S in D:
                V = VL.sec2_values({"cpam_lvl": lvl_raw(S, thr)}, T)
                acc += yesno(V[(ROW_PEAK, "cpam")], TR[ROW_PEAK])
            rows.append(dict(replicates=n, value=ROW_PEAK, threshold=thr, exact=la == "exact",
                             operating_point=la != "exact" and bool(np.isclose(la, np.log10(0.05))),
                             made=int(acc[0]), right=int(acc[1]), targets=int(acc[2])))
        print("peak time done", n, flush=True)
        # ---------------------------------------------------------------------------- lag rows (h, i)
        DS = []
        for p in sorted(glob.glob(os.path.join(a.data, lagd, "r*_d*_*"))):
            if not os.path.isdir(p):
                continue
            rep, dd_, g = os.path.basename(p).split("_")
            Tt = pd.read_csv(os.path.join(p, "truth.tsv"), sep="\t").set_index("feature")
            Tt.index = Tt.index.astype(str)
            S = read_sweep(os.path.join(a.work, "runs", lagd, os.path.basename(p), "cpam_sweep.tsv"), Tt.index)
            DS.append(dict(rep=rep, d=int(dd_[1:]), g=g, lay=Tt.layer.to_numpy(), true_lag=0 if g == "a" else int(dd_[1:]),
                           S=S))
            O = VL._read(os.path.join(p, "cpam.tsv"), Tt.index)
            o, s = VL._b(O.cc_sig), calls(S, "cc", 0.05)
            both = o & s
            feat.append(dict(replicates=n, data_set=os.path.basename(p), model="cc", paper_calls=int(o.sum()),
                             new_calls=int(s.sum()), calls_differ=int((o != s).sum()),
                             cp_differ=int((pd.to_numeric(O.cc_cp).to_numpy()[both] !=
                                            pd.to_numeric(S.cc_cp).to_numpy()[both]).sum())))
        MARGIN = VL.grid_margin(T)
        for la in list(GRID[ROWS_LAG[0]]) + ["exact"]:
            thr = 0.05 if la == "exact" else float(10.0 ** la)
            acc_l, acc_c, lags = np.zeros(3), np.zeros(3), {}
            for e in DS:
                tt = VL.divergence_times({"cpam": lag_raw(e["S"], thr)}, T)["cpam"]
                lg = VL.lag_value("cpam", tt[e["lay"] == "ref"], tt[e["lay"] == "other"], T)
                lags[(e["rep"], e["d"], e["g"])] = lg
                sc = VL.score_lag_claim(lg, e["true_lag"], MARGIN)
                acc_l += [sc["decided"], sc["right"], sc["answerable"]]
            for (rep, dval, g), lg_a in lags.items():
                if g != "a" or dval == 1:
                    continue
                lg_b = lags.get((rep, dval, "b"))
                call = VL.lag_changed_value("cpam", lg_a, lg_b, times=T)
                sc = VL.score_lag_changed_claim(call, "unchanged" if dval == 0 else "changed")
                acc_c += [sc["made"], sc["right"], sc["target"]]
            for row, acc in zip(ROWS_LAG, (acc_l, acc_c)):
                rows.append(dict(replicates=n, value=row, threshold=thr, exact=la == "exact",
                                 operating_point=la != "exact" and bool(np.isclose(la, np.log10(0.05))),
                                 made=int(acc[0]), right=int(acc[1]), targets=int(acc[2])))
        print("lag done", n, flush=True)
    CU = pd.DataFrame(rows)
    CU.to_csv(os.path.join(a.work, "cpam_curves.tsv"), sep="\t", index=False)
    pd.DataFrame(feat).to_csv(os.path.join(a.work, "cpam_check_features.tsv"), sep="\t", index=False)
    check_operating_point(a, CU)


def workbook_curves(path=None):
    """{value: {(replicates, method, kind): curve}} of the Supp. Fig. 2 workbook (figures/sourcedata.py)"""
    sys.path.insert(0, os.path.join(REPO, "figures"))
    import sourcedata as fd
    if path is not None:
        fd.FIGURES = dict(fd.FIGURES, SuppFig2=os.path.basename(path))
        fd.DIR = os.path.dirname(path)
        fd._WB.clear()
        fd._PANEL_FIG = None
    out = {}
    for x in "abcdefghi":
        d = fd.load_panel("MatchedRecall_" + x)
        out[d["VALUE"]] = d["CURVES"]
    return out


def check_operating_point(a, CU):
    W = workbook_curves()
    rec = []
    for (value, n), g in CU.groupby(["value", "replicates"]):
        c = W[value].get((n, "cpam", "operating point"))
        if c is None:
            continue
        k = c["operating"][0]
        wb = (int(c["made"][k]), int(c["right"][k]), int(c["targets"]))
        op, ex = g[g.operating_point].iloc[0], g[g.exact].iloc[0]
        rec.append(dict(value=value, replicates=n, workbook_made=wb[0], workbook_right=wb[1], workbook_targets=wb[2],
                        new_made=int(op.made), new_right=int(op.right), new_targets=int(op.targets),
                        swept_made_at_operating_point=int(ex.made), swept_right_at_operating_point=int(ex.right),
                        equal=(int(op.made), int(op.right), int(op.targets)) == wb and
                        (int(ex.made), int(ex.right)) == wb[:2]))
    R = pd.DataFrame(rec)
    R.to_csv(os.path.join(a.work, "cpam_check_operating_point.tsv"), sep="\t", index=False)
    print(R.to_string(index=False), flush=True)
    print("check at 0.05:", "all equal" if R.equal.all() else f"{(~R.equal).sum()} differ", flush=True)
    return R


# ======================================================================================== write the workbook copy
def stage_write(a):
    import openpyxl
    sys.path.insert(0, os.path.join(REPO, "figures"))
    import sourcedata as fd
    fd.patch_openpyxl()
    R = pd.read_csv(os.path.join(a.work, "cpam_check_operating_point.tsv"), sep="\t")
    assert R.equal.all(), "the check at 0.05 failed; nothing written"
    CU = pd.read_csv(os.path.join(a.work, "cpam_curves.tsv"), sep="\t")
    CU = CU[~CU.exact]
    src = os.path.join(REPO, "source_data", "Source_Data_Supplementary_Fig2.xlsx")
    dst = os.path.join(REPO, "source_data", "Source_Data_Supplementary_Fig2.cpam_swept.xlsx")
    wb = openpyxl.load_workbook(src)
    ps, ss, rd = wb["SuppFig2_parameters"], wb["_schema"], wb["README"]
    shead = [c.value for c in ss[1]]
    sch = [dict(zip(shead, [c.value for c in r])) | {"_row": r[0].row} for r in ss.iter_rows(min_row=2)]
    changed = []
    for x in "abcdefghi":
        sheet = f"SuppFig2{x}"
        # cpam entries of CURVES on the parameters sheet
        new = {}
        value = next(r[7].value for r in ps.iter_rows(min_row=2) if r[0].value == sheet and r[1].value == "VALUE")
        for r in ps.iter_rows(min_row=2):
            if r[0].value != sheet or r[1].value != "CURVES" or r[5].value != "json":
                continue
            key = json.loads(r[4].value)["@tuple"]
            if key[1] != "cpam":
                continue
            assert key[2] == "operating point" and r[6].value == 0, key
            ent = json.loads(r[7].value)
            g = CU[(CU.value == value) & (CU.replicates == key[0]) & (CU.made > 0)].sort_values("threshold")
            assert len(g) and g.targets.nunique() == 1 and int(g.targets.iloc[0]) == ent["targets"], (value, key)
            ops = np.flatnonzero(g.operating_point.to_numpy())
            assert len(ops) == 1
            refs = {f: ent[f]["@ref"] for f in ("threshold", "made", "right")}
            new.update({refs["threshold"]: g.threshold.to_numpy(float), refs["made"]: g.made.to_numpy(np.int64),
                        refs["right"]: g.right.to_numpy(np.int64)})
            ent.update(threshold_name="adjusted P", operating=[int(ops[0])], source=SOURCE)
            key[2] = "threshold swept"
            r[3].value = " | ".join(str(v) for v in key)
            r[4].value = json.dumps({"@tuple": key}, ensure_ascii=False, separators=(",", ":"))
            r[7].value = json.dumps(ent, ensure_ascii=False, separators=(",", ":"))
            changed.append((value, key[0], len(g)))
        if not new:
            continue
        # the panel sheet rebuilt in the order of its blocks, the cpam blocks with the swept arrays
        ws = wb[sheet]
        old = [[c.value for c in row] for row in ws.iter_rows()]
        blocks = sorted([s for s in sch if s["where_sheet"] == sheet and s["kind"] in ("array", "frame", "series")],
                        key=lambda s: s["title_row"])
        cells, where = [], {}
        cells.extend(old[:blocks[0]["title_row"] - 1])                 # the sheet title and the blank row
        for s in blocks:
            t0, nr = s["title_row"], s["n_rows"]
            s["_old_end"] = t0 + 1 + nr
            if s["variable"] in new:
                arr = new[s["variable"]]
                meta = {"dtype": str(arr.dtype), "shape": [len(arr)], "ndim": 1}
                title = f"{s['parent']} entry {s['variable'].split('@')[1]} (table, array of shape ({len(arr)},))"
                body = [[i, fd.enc_cell(v.item(), "float" if arr.dtype.kind == "f" else "object")] for i, v in enumerate(arr)]
                head = old[t0]
                s["n_rows"], s["meta"] = len(arr), json.dumps(meta, separators=(",", ":"))
            else:
                title, head, body = old[t0 - 1][0], old[t0], old[t0 + 1:t0 + 1 + nr]
            s["title_row"] = len(cells) + 1
            cells.append([title])
            cells.append(head)
            cells.extend(body)
            cells.append([])
            where[s["variable"]] = (s["title_row"], s["title_row"] + 1 + s["n_rows"],
                                    f"table, array of shape ({s['n_rows']},)" if s["kind"] == "array" else None)
        last = max(b["_old_end"] for b in blocks)
        assert not any(any(v is not None for v in r) for r in old[last:]), sheet      # nothing after the last block
        idx = wb.sheetnames.index(sheet)
        widths = {k: v.width for k, v in ws.column_dimensions.items()}
        wb.remove(ws)
        ws = wb.create_sheet(sheet, idx)
        for k, w in widths.items():
            ws.column_dimensions[k].width = w
        from openpyxl.styles import Font, PatternFill
        bold, fill = Font(bold=True), PatternFill("solid", fgColor="DDE6F0")
        titles = {s["title_row"] for s in blocks}
        for i, r in enumerate(cells, start=1):
            for j, v in enumerate(r, start=1):
                c = ws.cell(row=i, column=j, value=v)
                if i == 1 or i in titles:
                    c.font = bold
                if i - 1 in titles:
                    c.font, c.fill = bold, fill
        for s in blocks:
            row = ss[s["_row"]]
            for j, h in enumerate(shead):
                if h in ("title_row", "n_rows", "meta"):
                    row[j].value = s[h]
        for r in rd.iter_rows(min_row=10):
            if r[0].value == sheet and r[2].value in where:
                first, last, kind = where[r[2].value]
                r[4].value = f"{sheet} rows {first}-{last}"
                if kind:
                    r[3].value = kind
    for r in rd.iter_rows(min_row=10):
        if isinstance(r[5].value, str) and '"operating point" (cpam; kuDIRECT' in r[5].value:
            r[5].value = r[5].value.replace(
                '"threshold swept" (the method\'s own threshold)',
                '"threshold swept" (the method\'s own threshold; cpam: the adjusted P of results(), from a rerun with '
                'estimate_changepoint(deg_threshold = 0.2), so that change points and shapes exist for every feature '
                'below 0.2)').replace('"operating point" (cpam; kuDIRECT', '"operating point" (kuDIRECT')
    wb.save(dst)
    print("written", dst, changed, flush=True)
    # round trip: every variable of the copy equals the original except the cpam entries
    W0, W1 = workbook_curves(src), workbook_curves(dst)
    for value in W0:
        k0 = {k for k in W0[value] if k[1] != "cpam"}
        assert k0 == {k for k in W1[value] if k[1] != "cpam"}, value
        for k in k0:
            for f in ("threshold", "made", "right", "operating", "targets", "threshold_name", "source"):
                assert np.array_equal(np.asarray(W0[value][k][f]), np.asarray(W1[value][k][f])), (value, k, f)
        for k in [k for k in W1[value] if k[1] == "cpam"]:
            c = W1[value][k]
            g = CU[(CU.value == value) & (CU.replicates == k[0]) & (CU.made > 0)].sort_values("threshold")
            assert k[2] == "threshold swept" and np.array_equal(c["made"], g.made) and np.array_equal(c["right"], g.right)
            assert np.array_equal(c["threshold"], g.threshold.to_numpy(float))
    print("round trip ok", flush=True)


# ======================================================================================== statement
FIVE = ["Divergence time", "Onset time", "Order of onset and divergence", "Difference transient or persistent",
        "Response back to baseline or sustained"]


def statement(W):
    """per value and replicate setting (3, 6): kuDIRECT at FDR 0.05 and, per method and curve, the highest precision at a
    threshold with at least as many correct calls as kuDIRECT (the rule of matched_recall_statement.tsv)"""
    out = []
    for value in FIVE:
        for n in (3, 6):
            C_ = W[value]
            k = C_[(n, "kuDIRECT", "FDR swept")]
            i = k["operating"][0]
            km, kr = int(k["made"][i]), int(k["right"][i])
            for (n_, m, kind), c in C_.items():
                if n_ != n or m == "kuDIRECT":
                    continue
                made, right = np.asarray(c["made"], float), np.asarray(c["right"], float)
                ok = (right >= kr) & (made > 0)
                p = 100 * right / np.where(made > 0, made, np.nan)
                j = int(np.nanargmax(np.where(ok, p, np.nan))) if ok.any() else None
                out.append(dict(value=value, replicates=n, kudirect_precision=100 * kr / km, kudirect_right=kr,
                                method=m, curve=kind, best_precision=p[j] if j is not None else np.nan,
                                at_threshold=float(c["threshold"][j]) if j is not None else np.nan,
                                made=int(made[j]) if j is not None else np.nan,
                                right=int(right[j]) if j is not None else np.nan,
                                most_right=int(right.max()) if len(right) else 0))
    return pd.DataFrame(out)


def stage_statement(a):
    src = os.path.join(REPO, "source_data", "Source_Data_Supplementary_Fig2.xlsx")
    dst = os.path.join(REPO, "source_data", "Source_Data_Supplementary_Fig2.cpam_swept.xlsx")
    S0 = statement(workbook_curves(src)).assign(workbook="original")
    S1 = statement(workbook_curves(dst)).assign(workbook="cpam swept")
    S = pd.concat([S0, S1], ignore_index=True)
    S.to_csv(os.path.join(a.work, "cpam_statement.tsv"), sep="\t", index=False)
    for name, s in (("original", S0), ("cpam swept", S1)):
        close = s[((s.method == "limma") & (s.curve == "strongest features kept")) |
                  ((s.method == "ImpulseDE2") & (s.value == "Response back to baseline or sustained"))]
        rest = s.drop(close.index)
        print(f"{name}: range of the others {rest.best_precision.min():.1f}-{rest.best_precision.max():.1f}%, "
              f"came close {close.best_precision.min():.1f}-{close.best_precision.max():.1f}%", flush=True)
    print(S1[S1.method == "cpam"].to_string(index=False), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--stage", nargs="+", default=["run", "curves", "write", "statement"])
    ap.add_argument("--n", nargs="+", type=int, default=[3, 6, 30])
    ap.add_argument("--families", nargs="+", default=["single", "lvl", "lag"], help="R runs of the run stage")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--rscript", default="Rscript")
    ap.add_argument("--rlib", default=None)
    a = ap.parse_args()
    os.makedirs(a.work, exist_ok=True)
    for s in a.stage:
        t0 = time.time()
        {"run": stage_run, "curves": stage_curves, "write": stage_write, "statement": stage_statement}[s](a)
        print(f"stage {s}: {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
