"""Held-out precision of the divergence time and the onset time for every method that Fig. 2a marks for that time, the
checked values per split, the base rate with its 95% interval and, for every method other than kuDIRECT, the paired
difference kuDIRECT minus method with its 95% interval."""
import os
from decimal import ROUND_HALF_UP, Decimal

import pandas as pd

ROOT = os.path.join(os.environ["HELDOUT_OUT"], "heldout")
MARKDOWN = os.path.join(os.environ["HELDOUT_OUT"], "markdown")
CALLS = ["Divergence time", "Onset time"]
ORDER = ["kuDIRECT", "limma", "edgeR", "DESeq2", "cpam", "DEtime", "ImpulseDE2", "Trendy"]   # column order of Fig. 2a
SAME = None          # the same-feature table of <out>/heldout (set by score_values.py)
SF = pd.read_csv(os.path.join(ROOT, SAME), sep="\t").set_index(["call", "method"]) if SAME else None
P = pd.read_csv(os.path.join(ROOT, "precision_pooled_ci.tsv"), sep="\t")
D = pd.read_csv(os.path.join(ROOT, "precision_paired_difference.tsv"), sep="\t")
# each block keeps only the methods that Fig. 2a marks as returning or building the time (mark > 0,
# inputs/method_marks.tsv); the base rate row is kept in both blocks
_mk = pd.read_csv(os.path.join(os.environ["HELDOUT_INPUTS"], "method_marks.tsv"), sep="\t")
MARK = {(r_, m_): int(v_) for r_, m_, v_ in zip(_mk.row, _mk.method, _mk.mark)}
assert all((c, "kuDIRECT") in MARK for c in CALLS), "the two time rows must be rows of Fig. 2a"


def r1(x):
    """one decimal, half up, from the exact decimal text of x"""
    return Decimal(str(x)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)


rows = []
for call in CALLS:
    p = P[P.call == call].set_index("method")
    d = D[D.call == call].set_index("method")
    for m in [m for m in ORDER if m in p.index and MARK.get((call, m), 0) > 0] + ["base rate"]:
        R, W = int(p.loc[m, "right"]), int(p.loc[m, "wrong"])
        prec = Decimal(100 * R) / Decimal(R + W)
        assert abs(float(prec) - p.loc[m, "precision"]) < 0.006, (call, m)
        chk = Decimal(R + W) / Decimal(20)
        assert abs(float(chk) - p.loc[m, "checked"]) < 0.006, (call, m)
        row = dict(call=call, method=m, precision_pct=prec.quantize(Decimal("0.1"), rounding=ROUND_HALF_UP),
                   checked_per_split=chk.quantize(Decimal("0.1"), rounding=ROUND_HALF_UP), right=R, wrong=W,
                   base_rate_lo_pct="", base_rate_hi_pct="", diff_pts="", diff_lo_pts="", diff_hi_pts="",
                   diff_interval_includes_zero="")
        if SAME:      # the same-feature comparison, kuDIRECT and the method on the features both return
            row.update(same_per_split="", same_kudirect_pct="", same_method_pct="", same_diff_pts="", same_lo_pts="",
                       same_hi_pts="")
            if m not in ("kuDIRECT", "base rate") and (call, m) in SF.index:
                f = SF.loc[(call, m)]
                r1s = lambda x: r1(x) if x == x else ""  # noqa: E731  (nan: no features in common)
                row.update(same_per_split=r1s(f.same_per_split), same_kudirect_pct=r1s(f.kudirect_precision),
                           same_method_pct=r1s(f.method_precision), same_diff_pts=r1s(f.difference),
                           same_lo_pts=r1s(f.lo), same_hi_pts=r1s(f.hi))
        if m == "base rate":
            row.update(base_rate_lo_pct=r1(p.loc[m, "lo"]), base_rate_hi_pct=r1(p.loc[m, "hi"]))
        elif m != "kuDIRECT":
            lo, hi = d.loc[m, "lo"], d.loc[m, "hi"]
            row.update(diff_pts=r1(d.loc[m, "difference"]), diff_lo_pts=r1(lo), diff_hi_pts=r1(hi),
                       diff_interval_includes_zero="yes" if lo <= 0 <= hi else "no")
        rows.append(row)
T = pd.DataFrame(rows)
T.to_csv(os.path.join(ROOT, "heldout_times.tsv"), sep="\t", index=False)
print(T.to_string())


def u(x):
    """text for the md table, Unicode minus, thousands separator"""
    s = f"{x:,}" if isinstance(x, Decimal) else str(x)
    return s.replace("-", "\u2212")


md = ["# Supplementary Table S3-T (working name)", "",
      "Held-out precision of the divergence time and the onset time on the 15 public contrasts.", "",
      "> [직역] 15개 공개 대비에서 분기 시간과 시작 시간의 보류 정밀도.", ""]
for call in CALLS:
    md += [f"**{call}**", "",
           "| Method | Precision (%) | Checked values per split | kuDIRECT minus method (percentage points) | 95% interval of the difference (percentage points) |"
           + (" Same features per split | kuDIRECT and method on the same features (%) | kuDIRECT minus method on the same features (percentage points, 95% interval) |" if SAME else ""),
           "|---|---:|---:|---:|---:|" + ("---:|---:|---:|" if SAME else "")]
    for _, r in T[T.call == call].iterrows():
        prec = u(r.precision_pct)
        if r.method == "base rate":
            prec += f" ({u(r.base_rate_lo_pct)}\u2013{u(r.base_rate_hi_pct)})"
        name = "Base rate" if r.method == "base rate" else r.method
        diff = u(r.diff_pts) if r.diff_pts != "" else ""
        ci = f"{u(r.diff_lo_pts)} to {u(r.diff_hi_pts)}" if r.diff_lo_pts != "" else ""
        line = f"| {name} | {prec} | {u(r.checked_per_split)} | {diff} | {ci} |"
        if SAME:
            sm = (f" {u(r.same_per_split)} | {u(r.same_kudirect_pct)} and {u(r.same_method_pct)} | "
                  f"{u(r.same_diff_pts)} ({u(r.same_lo_pts)} to {u(r.same_hi_pts)}) |") if r.same_per_split != "" else " | | |"
            line += sm
        md.append(line)
    md.append("")
LEG = [
    ("Precision is the share of confirmed values among the values that the held-out half decides, pooled over the 20 "
     "splits of the 15 contrasts.",
     "정밀도는 보류 반쪽이 결정하는 값들 가운데 확인된 값의 비율이며, 15개 대비의 20개 분할에 걸쳐 합쳐진다."),
    ("A time value is confirmed when its nearest sampled time point lies within one sampling interval of the first "
     "significant time point of the held-out half and contradicted when it lies further away.",
     "시간 값은 그것에 가장 가까운 샘플링 시점이 보류 반쪽의 첫 유의 시점의 한 샘플링 간격 안에 놓일 때 확인되고 더 "
     "멀리 놓일 때 반박된다."),
    ("Checked values per split is the number of decided values summed over the contrasts and averaged over the 20 "
     "splits.",
     "분할당 점검된 값은 결정된 값의 수를 대비들에 걸쳐 더하고 20개 분할에 걸쳐 평균한 것이다."),
    ("The base rate gives every feature the sampled time point with the most confirmed values in each contrast and "
     "split, and its 95% interval in parentheses comes from 2,000 resamples of the 15 contrasts with replacement.",
     "기저율은 모든 특징에 각 대비와 분할에서 확인된 값이 가장 많은 샘플링 시점을 주며, 괄호 안의 그것의 95% 구간은 "
     "15개 대비를 복원 추출로 2,000번 재표본한 것에서 나온다."),
    ("The paired difference is the precision of kuDIRECT minus the precision of the method, and its 95% interval comes "
     "from the same 2,000 resamples with both methods taken from the same resample.",
     "짝지은 차이는 kuDIRECT의 정밀도에서 그 방법의 정밀도를 뺀 것이며, 그것의 95% 구간은 두 방법을 같은 재표본에서 "
     "취한 같은 2,000번의 재표본에서 나온다."),
    ("ImpulseDE2 for the onset time is marked in Fig. 2a but was not run on the held-out splits.",
     "시작 시간에 대한 ImpulseDE2는 그림 2a에 표시되어 있으나 보류 분할에서 실행되지 않았다."),
]
if SAME:
    LEG.append(("The comparison on the same features scores kuDIRECT and the method on the features for which both return "
                "a time value in a split, and its 95% interval comes from the same 2,000 resamples of the contrasts.",
                "같은 특징에서의 비교는 한 분할에서 둘 다 시간 값을 반환하는 특징들에서 kuDIRECT와 그 방법을 채점하며, "
                "그것의 95% 구간은 대비들의 같은 2,000번의 재표본에서 나온다."))
for en, ko in LEG:
    md += [en, "", f"> [직역] {ko}", ""]
md += ["Source. heldout/heldout_times.tsv, written by score_values.py (the table part of heldout_times_table.py on "
       "heldout/precision_pooled_ci.tsv and heldout/precision_paired_difference.tsv), with every value built by "
       "values.py and the base rate of base_rates.py.", ""]
with open(os.path.join(MARKDOWN, "heldout_times.md"), "w", encoding="utf-8") as fh:
    fh.write("\n".join(md))
