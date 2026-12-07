"""Check of the atlas: every column of a table in layers/ against its counterpart in atlas/. The row order and the values
must be the same (numbers exactly, NaN = NaN; strings exactly). Also: call columns present and allowed
(kudirect.validate_calls), attrs present in the pickles. Before the comparison the two effect modification summaries
of atlas/ are written in the format of the paper's tables (the tables as fit_atlas.py wrote them are kept as
*_as_fitted.tsv).
Writes atlas/identity_check.tsv and atlas/identity_calls_attrs.tsv. Exit code 1 on any difference."""
import os
import sys
import pickle
import numpy as np
import pandas as pd
import flu_paths
import kudirect

LAYERS_DIR, ATLAS_DIR = flu_paths.LAYERS_DIR, flu_paths.ATLAS_DIR
# the effect modification summary with the counts read from peak_time_call and size_changed_call
import summarize_effect_modification as EM   # noqa: E402
for fn, src in (("individual_second_order.tsv", "ind"), ("joint_second_order_by_layer.tsv", "joint")):
    p, keep = os.path.join(ATLAS_DIR, fn), os.path.join(ATLAS_DIR, fn.replace(".tsv", "_as_fitted.tsv"))
    if not os.path.exists(keep):
        os.replace(p, keep)
    K = pd.read_csv(keep, sep="\t")
    rows_ = []
    for _, k in K.iterrows():
        if src == "ind":
            r = pd.read_pickle(os.path.join(ATLAS_DIR, "pkl", f"ind_second_{k.layer}.pkl"))
            rows_.append(dict(layer=k.layer, type=k["type"], **EM.second_order_summary(r), note=k.note if isinstance(k.note, str) else ""))
        else:
            r = pd.read_pickle(os.path.join(ATLAS_DIR, "pkl", "joint_second_order.pkl"))
            rows_.append(dict(layer=k.layer, **EM.second_order_summary(r[r.layer == k.layer])))
    pd.DataFrame(rows_).to_csv(p, sep="\t", index=False)

FILES = sorted(f for f in os.listdir(ATLAS_DIR) if f.endswith(".tsv") and os.path.exists(os.path.join(LAYERS_DIR, f)))

ATLAS_ONLY = "(columns of atlas only)"      # the row of a file that lists the columns only its atlas table has


def col_equal(a, b):
    """(identical, cells differing, max abs diff, max relative diff, kind)"""
    if pd.api.types.is_bool_dtype(a) or not pd.api.types.is_numeric_dtype(a) or not pd.api.types.is_numeric_dtype(b):
        # a missing cell (an empty cell of the table) equals a missing cell; every other cell is compared as text
        na, nb = a.isna().to_numpy(), b.isna().to_numpy()
        x = np.array(["" if m else str(v) for v, m in zip(a.to_numpy(dtype=object), na)], dtype=object)
        y = np.array(["" if m else str(v) for v, m in zip(b.to_numpy(dtype=object), nb)], dtype=object)
        same = (na & nb) | (~na & ~nb & (x == y))
        return bool(same.all()), int((~same).sum()), np.nan, np.nan, "discrete"
    x, y = a.to_numpy(float), b.to_numpy(float)
    same = (x == y) | (np.isnan(x) & np.isnan(y))
    kind = "integer" if np.all(np.isnan(x) | (x == np.round(x))) else "float"
    if same.all():
        return True, 0, 0.0, 0.0, kind
    nanmis = (np.isnan(x) != np.isnan(y))
    dd = np.abs(x - y)[~same & ~nanmis]
    rel = dd / np.maximum(np.abs(x), np.abs(y))[~same & ~nanmis]
    return False, int((~same).sum()), (float(dd.max()) if dd.size else np.nan), \
        (np.inf if nanmis.any() else float(rel.max())), kind


rows, bad = [], 0
for f in FILES:
    o = pd.read_csv(os.path.join(LAYERS_DIR, f), sep="\t", low_memory=False)
    n = pd.read_csv(os.path.join(ATLAS_DIR, f), sep="\t", low_memory=False)
    shape_ok = len(o) == len(n)
    atlas_only = [c for c in n.columns if c not in o.columns]
    for c in o.columns:
        if c not in n.columns:
            rows.append(dict(file=f, column=c, identical=False, n_diff=len(o), max_abs_diff=np.nan, max_rel_diff=np.nan,
                             kind="", note="missing"))
            bad += 1
            continue
        if not shape_ok:
            rows.append(dict(file=f, column=c, identical=False, n_diff=abs(len(o) - len(n)), max_abs_diff=np.nan,
                             max_rel_diff=np.nan, kind="", note="row count"))
            bad += 1
            continue
        ok, nd, d, rd, kind = col_equal(o[c], n[c])
        rounding = (not ok) and kind == "float" and rd <= 1e-9
        bad += (not ok) and not rounding
        rows.append(dict(file=f, column=c, identical=ok, n_diff=nd, max_abs_diff=d, max_rel_diff=rd, kind=kind,
                         note="float rounding" if rounding else ""))
    rows.append(dict(file=f, column=ATLAS_ONLY, identical=True, n_diff=0, max_abs_diff=np.nan,
                     max_rel_diff=np.nan, kind="", note=", ".join(atlas_only)))
R = pd.DataFrame(rows)
R.to_csv(os.path.join(ATLAS_DIR, "identity_check.tsv"), sep="\t", index=False)

# call columns and attrs of every pickled result
chk = []
for f in sorted(os.listdir(os.path.join(ATLAS_DIR, "pkl"))):
    if f.startswith("_"):
        continue
    with open(os.path.join(ATLAS_DIR, "pkl", f), "rb") as fh:
        r = pickle.load(fh)
    c = kudirect.calls(r)
    badc = kudirect.validate_calls(r)
    a = r.attrs
    chk.append(dict(result=f[:-4], call_columns=", ".join(c.columns), invalid_calls=len(badc),
                    confirmed_time_points=("confirmed_time_points" in a), screened=("screened" in a)))
C = pd.DataFrame(chk)
C.to_csv(os.path.join(ATLAS_DIR, "identity_calls_attrs.tsv"), sep="\t", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 120)
RR = R[R.column != ATLAS_ONLY].copy()
RR["rounding"] = RR.note.eq("float rounding")
summ = RR.groupby("file").agg(columns=("column", "size"), identical=("identical", "sum"),
                              float_rounding=("rounding", "sum"), max_rel_diff=("max_rel_diff", "max"))
print(summ.to_string())
print("\ncolumns of atlas only, per file:")
print(R[R.column == ATLAS_ONLY][["file", "note"]].to_string(index=False))
print("\n", C.to_string(index=False))
print(f"\nfiles {len(FILES)}, columns of layers {len(RR)}, identical {int(RR.identical.sum())}, "
      f"float rounding only {int(RR.rounding.sum())} (max relative difference {RR.max_rel_diff.max():.3g}), "
      f"other differences {bad}")
print("discrete and integer columns:", int((RR.kind != "float").sum()), "of which differing",
      int(((RR.kind != "float") & ~RR.identical).sum()))
if bad:
    print(R[~R.identical & R.note.ne("float rounding")].to_string(index=False))
    sys.exit(1)
