"""Null simulation with a batch effect for Supplementary Fig. 6 (the simulator of sim_null.py)."""
import numpy as np, pandas as pd

DAYS = np.arange(1, 7)
NREP = 3
# batch-2 samples per group and time point (replicates 0..2): intervention 2 of 3 (r = 1, 2), control 1 of 3 (r = 2)
B2 = {"case": (1, 2), "control": (2,)}


def simulate(seed, size, G=1000, layout="spec"):
    """Two groups (control, case), six time points, three replicates, G null features. Feature g has residual sd
    s_g = 0.3 * lognormal(0, 0.3) (the distribution of the benchmark simulation) and a mean m_g ~ U(6, 10); no intervention
    effect and no time effect. Samples in batch 2 get + size * s_g (the batch effect in units of the feature's residual sd)."""
    rng = np.random.default_rng(seed)
    m = rng.uniform(6, 10, G)
    s = 0.3 * np.exp(rng.normal(0, 0.3, G))
    cols, X, rows = [], [], []
    for group in ("control", "case"):
        for t in DAYS:
            for r in range(NREP):
                b = 2 if r in B2[group] else 1
                if layout == "aligned" and t <= 3:      # at the first three time points the batch lies entirely in one group
                    b = 2 if group == "case" else 1
                X.append(m + s * rng.standard_normal(G) + (size * s if b == 2 else 0.0))
                cols.append(f"{group}_{t}_{r}")
                rows.append((f"{group}_{t}_{r}", group, float(t), f"b{b}"))
    idx = [f"f{i:04d}" for i in range(G)]
    X = pd.DataFrame(np.column_stack(X), index=idx, columns=cols)
    meta = pd.DataFrame(rows, columns=["sample", "group", "time", "batch"]).set_index("sample")
    return X, meta
