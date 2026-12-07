"""Results 3 and Supplementary Method 2: the GSE42641 mock comparisons and the mice of their 48 h groups. For every
repetition of the GSE42641 control group: the false divergence calls of kuDIRECT (score_mock_draws.tsv), its
declared time points per time point, the mice of the two mock groups at 48 h (the mouse of an array from its GEO sample
title) and whether the two groups are the two cohorts of sham mice (identifiers 270-274 against 746-752)."""
import gzip
import os

import pandas as pd

M = os.path.join(os.environ["HELDOUT_OUT"], "mock")
OUT = os.path.join(os.environ["HELDOUT_OUT"], "text")
GEO = os.environ["HELDOUT_GEO"]


def titles(g):
    """GSM -> sample title from the header of the series matrix"""
    p = next(q for q in (os.path.join(GEO, f"{g}_series_matrix.txt.gz"), os.path.join(GEO, g, f"{g}_series_matrix.txt.gz"),
                         os.path.join(GEO, "_field", g, f"{g}_series_matrix.txt.gz")) if os.path.exists(q))
    acc, tit = None, None
    with gzip.open(p, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("!series_matrix_table_begin"):
                break
            if line.startswith("!Sample_geo_accession"):
                acc = [x.strip().strip('"') for x in line.rstrip("\r\n").split("\t")[1:]]
            if line.startswith("!Sample_title"):
                tit = [x.strip().strip('"') for x in line.rstrip("\r\n").split("\t")[1:]]
    assert acc and tit and len(acc) == len(tit), g
    return pd.Series(tit, index=acc)


os.makedirs(OUT, exist_ok=True)
cid = "GSE42641_h1n1"
meta = pd.read_csv(os.path.join(M, cid, "meta.tsv"), sep="\t")
meta["orig"] = meta["sample"].str.split("__d").str[0]
meta["d"] = meta["sample"].str.split("__d").str[1].astype(int)
mouse = titles("GSE42641").str.extract(r"_(\d+)_rep", expand=False)
A_IDS, B_IDS = {"270", "271", "273", "274"}, {"746", "748", "752"}
rows = []
draws = pd.read_csv(os.path.join(M, "score_mock_draws.tsv"), sep="\t")
for d in range(20):
    R = pd.read_csv(os.path.join(M, cid, f"kudirect_d{d}_test.tsv"), sep="\t", index_col=0)
    decl = [c for c in R.columns if c.startswith("decl_")]
    per_t = R[decl].astype(str).apply(lambda s: s.str.upper().isin(["TRUE", "1", "1.0"])).sum().to_list()
    g = meta[(meta.d == d) & (meta.time == 48.0)]
    a = set(mouse.reindex(list(g[g.group == "case"].orig)).astype(str))
    b = set(mouse.reindex(list(g[g.group == "control"].orig)).astype(str))
    split = (a <= A_IDS and b <= B_IDS) or (a <= B_IDS and b <= A_IDS)
    calls = int(draws[(draws.cid == cid) & (draws.draw == d) & (draws.call == "Divergence at any time point") &
                      (draws.method == "kuDIRECT")].calls.iloc[0])
    rows.append(dict(draw=d, kuDIRECT_false_divergence=calls, declared_time_points_24_48_72_240=",".join(map(str, per_t)),
                     mice_48h_group1=",".join(sorted(a)), mice_48h_group2=",".join(sorted(b)),
                     groups_48h_are_the_two_cohorts=split))
T4c = pd.DataFrame(rows).sort_values("kuDIRECT_false_divergence", ascending=False)
T4c.to_csv(os.path.join(OUT, "gse42641_cohorts.tsv"), sep="\t", index=False)
pd.set_option("display.width", 250)
print(T4c.head(8).to_string(index=False))
