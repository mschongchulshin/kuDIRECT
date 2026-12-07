"""Processing unit as a batch covariate within a genotype: the separate analysis of a layer with
batch_col of the package set to the flow cell, or to the flow cell and lane, of each library, where the design makes
the batch estimable.

The units are those of inputs/processing_per_sample.tsv (flow cell and lane read from the first reads of each sequence
file). A layer and genotype is run when its analysed samples sit on more than one flow cell or lane: lung RNA, blood
RNA and the gut species. Lymph node RNA was sequenced on one lane per genotype. Lung protein and both metabolomes have one
run unit per genotype, within which the two doses were acquired one after the other (processing.py, step s17), so
there is no unit to enter as a batch and nothing is run (batch_col_units.tsv lists the units of every layer and
genotype, and the days with both doses on which the doses share no unit). The package stops when the batch cannot be
separated from the dose by time cells; the message is written in the column `error`.
Each analysis is the separate analysis of the driver (the loader, the settings INTERVENTION_KW and the filter of
constant_features.py) with batch_col added; the row batch_col = none is the analysis without a batch and must equal
layers/ind_first_<layer>_<genotype>.tsv in every call.
Writes sensitivity/batch_col.tsv and sensitivity/batch_col_units.tsv. Usage: python batch_col.py (through
run_influenza.py)"""
import os
import sys
import time
import warnings

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import flu_paths  # noqa: E402
import constant_features as CF  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from kudirect import test_intervention  # noqa: E402
import fit_omics_layers as L  # noqa: E402

TABLES = flu_paths.SENS
P = pd.read_csv(os.path.join(flu_paths.INPUTS, "processing_per_sample.tsv"), sep="\t")
P["sample_id"] = P["sample_id"].astype(str)
CALLS = ["divergence_call", "pre_existing_call", "divergence_time_call", "difference_persistence_call"]

units, rows = [], []
for name, files, lab_col, _t in L.LAYERS:
    V, m, _lab = L.load(files, lab_col)
    for g in L.GENOTYPES:
        mg = m[m.genotype == g].copy()
        pg = P[(P.layer == name) & (P.genotype == g)].set_index("sample_id").reindex(mg.index.astype(str))
        assert pg.run_unit.notna().all(), (name, g)
        mg["run_unit"] = pg.run_unit.values
        sequenced = pg.flowcell_lane.notna().all()
        if sequenced:
            mg["lane"] = pg.flowcell_lane.astype(str).values
            mg["flowcell"] = mg["lane"].str.split(":").str[0]
        cells = mg.groupby(["day", "dose_str"])
        by_day = mg.groupby("day")
        u = dict(layer=name, genotype=g, samples=len(mg), run_units=int(mg.run_unit.nunique()),
                 flow_cells=int(mg.flowcell.nunique()) if sequenced else np.nan,
                 lanes=int(mg.lane.nunique()) if sequenced else np.nan,
                 dose_by_day_cells=int(cells.ngroups),
                 cells_on_more_than_one_unit=int((cells.run_unit.nunique() > 1).sum()),
                 days_doses_share_no_unit=", ".join(
                     str(d) for d, x in by_day
                     if (x.dose_str == "High").any() and (x.dose_str == "Low").any()
                     and not (set(x.run_unit[x.dose_str == "High"]) & set(x.run_unit[x.dose_str == "Low"]))))
        modes = [c for c in ("flowcell", "lane") if sequenced and mg[c].nunique() > 1]
        u["batch_col_run"] = ", ".join(modes) if modes else "not run"
        units.append(u)
        if not modes:
            continue
        kf = CF.keep(V, [mg.index], "separate", name, g)
        path = os.path.join(flu_paths.LAYERS_DIR, f"ind_first_{name}_{g}.tsv")
        first = pd.read_csv(path, sep="\t", nrows=0).columns[0]              # the feature id column
        ref = pd.read_csv(path, sep="\t", low_memory=False, usecols=[first] + CALLS).set_index(first)
        for mode in ["none"] + modes:
            t0 = time.time()
            row = dict(layer=name, genotype=g, batch_col=mode, units=1 if mode == "none" else int(mg[mode].nunique()),
                       features_tested=int(kf.sum()))
            try:
                r = test_intervention(V.loc[kf, mg.index], mg, "dose_str", "Low", "High",
                           **dict(L.INTERVENTION_KW, batch_col=None if mode == "none" else mode))
            except Exception as e:  # noqa: BLE001  (the package stops when the batch is not estimable)
                row["error"] = " ".join(str(e).split())[:400]
                rows.append(row)
                print(name, g, mode, "not estimable:", row["error"], flush=True)
                continue
            if mode == "none":
                assert list(r.index.astype(str)) == list(ref.index.astype(str))
                for c in CALLS:
                    assert (r[c].astype(str).values == ref[c].astype(str).values).all(), (name, g, c)
            scr = (r.divergence_screen_q < 0.05) & r.divergence_change_point.notna()
            gp, dt = r.difference_persistence_call.astype(str), r.divergence_time_call.astype(str)
            t1 = float(mg.day.min())
            row.update(diverging=int((r.divergence_call == "divergence").sum()),
                       pre_existing=int((r.pre_existing_call == "pre-existing").sum()),
                       screened_with_change_point=int(scr.sum()),
                       change_point_on_first_day=int((r.divergence_change_point[scr] == t1).sum()),
                       share_first_day=float((r.divergence_change_point[scr] == t1).mean()) if scr.any() else np.nan,
                       difference_persistent=int((gp == "difference persistent").sum()), difference_transient=int((gp == "difference transient").sum()),
                       undetermined=int((gp == "undetermined").sum()),
                       at_or_before_t1=int(dt.str.startswith("at or before").sum()),
                       began_in=int(dt.str.startswith("began in").sum()), error="", seconds=round(time.time() - t0, 1))
            rows.append(row)
            print(row, flush=True)
U, B = pd.DataFrame(units), pd.DataFrame(rows)
none = B[B.batch_col == "none"].set_index(["layer", "genotype"]).diverging
B["diverging_without_batch"] = [none.get((l, g), np.nan) for l, g in zip(B.layer, B.genotype)]
B["diverging_change_share"] = B.diverging / B.diverging_without_batch - 1
U.to_csv(os.path.join(TABLES, "batch_col_units.tsv"), sep="\t", index=False)
B.to_csv(os.path.join(TABLES, "batch_col.tsv"), sep="\t", index=False)
pd.set_option("display.width", 300); pd.set_option("display.max_colwidth", 80)
print(U.to_string(index=False))
print(B.to_string(index=False))
