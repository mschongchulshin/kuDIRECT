"""layers/: the two effect modification summary tables in the format of the paper's tables.

Copies the summaries of the separate and joint fits that fit_omics_layers.py wrote to layers_as_fitted/, then writes
individual_second_order.tsv and joint_second_order_by_layer.tsv with the timing and size counts read from
peak_time_call and size_changed_call (summarize_effect_modification.py).
"""
import os
import shutil
import sys

import pandas as pd

import flu_paths  # noqa: E402
import summarize_effect_modification as EM  # noqa: E402

OUT = flu_paths.LAYERS_DIR
AS_FITTED = flu_paths.AS_FITTED_DIR
os.makedirs(AS_FITTED, exist_ok=True)


def read(name):
    return pd.read_csv(os.path.join(OUT, name), sep="\t", index_col=0, low_memory=False)


for fn in ("individual_second_order.tsv", "joint_second_order_by_layer.tsv"):
    shutil.copy2(os.path.join(OUT, fn), os.path.join(AS_FITTED, fn.replace(".tsv", "_as_fitted.tsv")))
K = pd.read_csv(os.path.join(AS_FITTED, "individual_second_order_as_fitted.tsv"), sep="\t")
rows = []
for _, k in K.iterrows():
    r = read(f"ind_second_{k.layer}.tsv")
    rows.append(dict(layer=k.layer, type=k["type"], **EM.second_order_summary(r),
                     note=k.note if isinstance(k.note, str) else ""))
pd.DataFrame(rows).to_csv(os.path.join(OUT, "individual_second_order.tsv"), sep="\t", index=False)
K = pd.read_csv(os.path.join(AS_FITTED, "joint_second_order_by_layer_as_fitted.tsv"), sep="\t")
r = read("joint_second_order.tsv")
rows = [dict(layer=k.layer, **EM.second_order_summary(r[r.layer == k.layer])) for _, k in K.iterrows()]
pd.DataFrame(rows).to_csv(os.path.join(OUT, "joint_second_order_by_layer.tsv"), sep="\t", index=False)
print(pd.read_csv(os.path.join(OUT, "individual_second_order.tsv"), sep="\t").to_string(index=False))
print(pd.read_csv(os.path.join(OUT, "joint_second_order_by_layer.tsv"), sep="\t").to_string(index=False))
