"""The full call atlas, including not significant and not tested, as a workbook for a
Supplementary Table. Reads atlas/call_counts.tsv and call_counts_long.tsv (call_atlas.py) and writes
atlas/call_counts_full.xlsx with three sheets: atlas (one row per value, call and unit, one column per layer and
genotype, total), long (one row per value, call, unit, layer and genotype), notes (sources and column meanings).
Usage: python call_counts_workbook.py"""
import os

import pandas as pd
from openpyxl.styles import Alignment, Font
from openpyxl.utils import get_column_letter

import flu_paths  # noqa: E402
OUT = flu_paths.ATLAS_DIR
W = pd.read_csv(os.path.join(OUT, "call_counts.tsv"), sep="\t")
L = pd.read_csv(os.path.join(OUT, "call_counts_long.tsv"), sep="\t")
LN = {"lung_rna": "Lung RNA", "lung_protein": "Lung protein", "blood_rna": "Blood RNA", "mln_rna": "Lymph node RNA",
      "lung_metab": "Lung metabolome", "plasma_metab": "Plasma metabolome", "gut_species": "Gut microbiome",
      "lung_rna vs lung_protein": "Lung RNA vs lung protein", "total": "Total"}
GN = {"WT": "WT", "IFNAR_KO": "IFNAR-KO", "WT vs IFNAR_KO": "dose × genotype", "IFNAR_KO vs WT": "IFNAR-KO vs WT",
      "receptor": "dose × genotype", "total": ""}


def colname(c):
    if c in ("test", "value", "call", "unit"):
        return c.capitalize()
    layer, geno = c.split("|")
    return (LN.get(layer, layer) + (", " + GN.get(geno, geno) if GN.get(geno, geno) else "")).strip()


A = W.rename(columns={c: colname(c) for c in W.columns})
A["Unit"] = A["Unit"].str.replace(" x ", " × ")
Lg = L.copy()
Lg["layer"] = Lg.layer.map(lambda x: LN.get(x, x))
Lg["genotype"] = Lg.genotype.map(lambda x: GN.get(x, x))
Lg["unit"] = Lg.unit.str.replace(" x ", " × ")
notes = pd.DataFrame({"Item": [
    "Experiment", "Feature-level values", "Effect modification values", "Lag values", "Order of one feature between layers",
    "Feature × time points", "Totals", "Lymph node RNA", "Source"], "Description": [
    "Influenza A virus, 30,000 vs 300 TCID50, wild-type and IFNAR-KO mice, days 1 to 7, seven layers.",
    "Separate analysis of each layer, 30,000 vs 300 TCID50 within each genotype (kudirect.test_intervention); counts of features.",
    "Separate second-order analysis of each layer, dose × genotype (kudirect.test_second_intervention); counts of features.",
    "Joint analysis of six layers; lag of each layer behind lung RNA per genotype (kudirect.test_lag_between_layers) and its "
    "change between the genotypes (kudirect.test_lag_change); counts of layers.",
    "Lung RNA vs lung protein of the same gene symbol on matched animals (kudirect.test_order_between_layers), per genotype "
    "and dose × genotype; "
    "counts of gene pairs.",
    "For time points with a difference and time points of the changed difference: confirmed cells, cells of screened features not "
    "confirmed, and cells of features outside the screen.",
    "Sum over layers and genotypes; they include lymph node RNA.",
    "No day 1 samples in wild-type mice; not in the joint analysis; second-order analysis marked not interpreted.",
    "call_atlas.py on the results of atlas/."]})
p = os.path.join(OUT, "call_counts_full.xlsx")
with pd.ExcelWriter(p, engine="openpyxl") as xw:
    A.to_excel(xw, sheet_name="atlas", index=False)
    Lg.to_excel(xw, sheet_name="long", index=False)
    notes.to_excel(xw, sheet_name="notes", index=False)
    for name, df in (("atlas", A), ("long", Lg), ("notes", notes)):
        ws = xw.sheets[name]
        for j, c in enumerate(df.columns, start=1):
            width = max(len(str(c)), *(len(f"{v:,}" if isinstance(v, (int,)) else str(v)) for v in df[c].head(200)))
            ws.column_dimensions[get_column_letter(j)].width = min(60, max(8, width + 2))
            ws.cell(1, j).font = Font(bold=True)
            ws.cell(1, j).alignment = Alignment(wrap_text=True, vertical="top")
        if name == "atlas":
            for row in ws.iter_rows(min_row=2, min_col=5):
                for cell in row:
                    cell.number_format = "#,##0"
        ws.freeze_panes = "E2" if name == "atlas" else "A2"
chk = pd.read_excel(p, sheet_name="atlas")
assert len(chk) == len(W) and int(chk.iloc[:, 4:].fillna(0).to_numpy().sum()) == int(W.iloc[:, 4:].fillna(0).to_numpy().sum())
print(p, len(W), "rows")
