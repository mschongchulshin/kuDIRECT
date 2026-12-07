"""The day-1 change points of the joint analysis: how many there are per layer and genotype,
how many carry a significant day-1 difference (pre-existing) or the certified call 'at or before 1', and whether the day-1 difference
keeps its sign on the later days. Differences are High minus Low means of the joint z-scored matrix per day (fit_omics_layers.py section 2).
Writes sensitivity/day1_change_points.tsv and sensitivity/day1_difference_sign.tsv. Usage: python day1_sign.py"""
import os
import sys
import warnings

warnings.filterwarnings("ignore")
import flu_paths  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import fit_omics_layers as L  # noqa: E402

TABLES = flu_paths.SENS
LAYERS_DIR = flu_paths.LAYERS_DIR
REF, LAYS, DAYS = "lung_rna", ("lung_protein", "blood_rna", "lung_metab", "plasma_metab", "gut_species"), range(1, 8)
raw = {n: L.load(f, lc) for n, f, lc, _t in L.LAYERS if n != "mln_rna"}
Zs, keys = [], []
for name, (V, m, lab) in raw.items():
    Z = V.sub(V.mean(axis=1), axis=0).div(V.std(axis=1).replace(0, np.nan), axis=0)
    Z = Z.loc[Z.notna().sum(axis=1) >= 0.7 * Z.shape[1]]
    Z.columns = L.animal_key(Z.columns, m.loc[Z.columns, "genotype"])
    mk = m.loc[V.columns].copy(); mk.index = L.animal_key(mk.index, mk["genotype"])
    keys.append(mk[~mk.index.duplicated()])
    Z.index = [f"{name}:{i}" for i in Z.index]
    Zs.append(Z)
common = sorted(set.intersection(*[set(z.columns) for z in Zs]))
meta = pd.concat(keys); meta = meta[~meta.index.duplicated()].loc[common]
J = pd.concat([z[common] for z in Zs])
rows, pers = [], []
for g in ("WT", "IFNAR_KO"):
    r = pd.read_csv(os.path.join(LAYERS_DIR, f"joint_first_{g}.tsv"), sep="\t", index_col=0, low_memory=False)
    assert set(r.index) <= set(J.index)
    mg = meta[meta.genotype == g]
    X = J.loc[r.index, mg.index]
    Gp = pd.DataFrame({d: X[mg.index[(mg.dose_str == "High") & (mg.day == d)]].mean(axis=1)
                       - X[mg.index[(mg.dose_str == "Low") & (mg.day == d)]].mean(axis=1) for d in DAYS})
    scr = (r.divergence_screen_q < 0.05) & r.divergence_change_point.notna()
    pre = r.pre_existing_call.eq("pre-existing")
    for lay in (REF,) + LAYS:
        k = scr & (r.layer == lay)
        d1 = k & (r.divergence_change_point == 1)
        rows.append(dict(genotype=g, layer=lay, screened_with_change_point=int(k.sum()), change_point_on_day1=int(d1.sum()),
                         share_day1=float(d1.sum() / k.sum()), day1_with_pre_existing_call=int((d1 & pre).sum()),
                         day1_called_at_or_before_1=int((d1 & r.divergence_time_call.astype(str)
                                                         .str.startswith("at or before")).sum())))
        idx = r.index[d1]
        if len(idx):
            Gd = Gp.loc[idx]
            s1 = np.sign(Gd[1])
            row = dict(genotype=g, layer=lay, set="change point on day 1: sign of the day-1 difference", features=len(idx))
            for d in range(2, 8):
                row[f"same_sign_day{d}"] = float((np.sign(Gd[d]) == s1).mean())
            row["same_sign_all_days_2_to_7"] = float(np.all([np.sign(Gd[d]) == s1 for d in range(2, 8)], axis=0).mean())
            pers.append(row)
        idx2 = r.index[k & (r.divergence_change_point == 2)]
        if len(idx2):
            Gd = Gp.loc[idx2]
            s2 = np.sign(Gd[2])
            row = dict(genotype=g, layer=lay, set="change point on day 2 (comparison): sign of the day-2 difference",
                       features=len(idx2), same_sign_day1=float((np.sign(Gd[1]) == s2).mean()))
            for d in range(3, 8):
                row[f"same_sign_day{d}"] = float((np.sign(Gd[d]) == s2).mean())
            pers.append(row)
D1, PR = pd.DataFrame(rows), pd.DataFrame(pers)
D1.to_csv(os.path.join(TABLES, "day1_change_points.tsv"), sep="\t", index=False)
PR.to_csv(os.path.join(TABLES, "day1_difference_sign.tsv"), sep="\t", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 100)
print(D1.round(4).to_string(index=False))
print(PR.round(4).to_string(index=False))
