"""The four simulations of the benchmark (Fig. 2, Supplementary Figs 1 and 2, Supplementary Method 1).

The number of replicates per group and time point is a simulation argument.
  simulate_single(k, nrep)    seed 5000 + k                              (one intervention)
  simulate_sec2(k, nrep)      seed 2000 + k                              (second intervention)
  simulate_lag(lag, seed, n)  seed 19000 + 100 rep + 10 d + (g == "b")   (lag between layers)
  simulate_order(n, k)        seed 6000 + k                              (order between layers)
The writers (write_single, write_sec2, write_lag, write_order) write the files of one data set."""
import json
import os

import numpy as np
import pandas as pd

DAYS = np.arange(1, 8)

# ======================================================================================== one intervention
CLASSES = [("null", 300), ("shared", 300), ("step", 250), ("bump", 250), ("shared-split", 250), ("div-first", 250),
           ("catch-up", 200), ("pre-existing", 200)]
RESP = ["step", "bump", "shared-split", "div-first", "catch-up"]


def simulate_single(k, nrep):
    NREP = nrep
    rng = np.random.default_rng(5000 + k)
    cls = np.concatenate([[c] * n for c, n in CLASSES])
    G = len(cls)
    m = rng.uniform(6, 10, G)
    s = 0.3 * np.exp(rng.normal(0, 0.3, G))
    A = rng.choice([1.5, 2, 3, 4], G) * s * rng.choice([-1, 1], G)
    case = np.zeros((G, 7))
    ctrl = np.zeros((G, 7))
    tdiv = np.full(G, np.nan)
    ton = np.full(G, np.nan)
    order = np.array([""] * G, dtype=object)
    difference_tr = np.zeros(G, bool)
    back = np.zeros(G, bool)
    for i, c in enumerate(cls):
        d = DAYS
        if c == "shared":
            t = rng.integers(2, 6); case[i] = ctrl[i] = A[i] * (d >= t); ton[i] = t
        elif c == "step":
            t = rng.integers(2, 6); case[i] = A[i] * (d >= t); tdiv[i] = ton[i] = t; order[i] = "neither"
        elif c == "bump":
            t = rng.integers(2, 5); case[i] = A[i] * ((d == t) | (d == t + 1)); tdiv[i] = ton[i] = t
            order[i] = "neither"; difference_tr[i] = True; back[i] = True
        elif c == "shared-split":
            t = rng.integers(2, 4); ctrl[i] = A[i] * (d >= t); case[i] = ctrl[i] + A[i] * (d >= t + 2)
            ton[i] = t; tdiv[i] = t + 2; order[i] = "onset first"
        elif c == "div-first":
            t = rng.integers(2, 4); ctrl[i] = -A[i] * (d >= t); case[i] = A[i] * (d >= t + 2)
            tdiv[i] = t; ton[i] = t + 2; order[i] = "divergence first"
        elif c == "catch-up":
            t = rng.integers(2, 5); case[i] = A[i] * (d >= t); ctrl[i] = A[i] * (d >= t + 2)
            tdiv[i] = ton[i] = t; order[i] = "neither"; difference_tr[i] = True
        elif c == "pre-existing":
            case[i] = A[i] * np.ones(7)
    cols, X = [], []
    for arm, mu in (("control", ctrl), ("case", case)):
        for ti, t in enumerate(DAYS):
            for r in range(NREP):
                X.append(m + mu[:, ti] + s * rng.standard_normal(G))
                cols.append((f"{arm}_{t}_{r}", arm, t))
    idx = [f"f{i:04d}" for i in range(G)]
    X = pd.DataFrame(np.column_stack(X), index=idx, columns=[c[0] for c in cols])
    meta = pd.DataFrame(cols, columns=["sample", "arm", "time"])
    difference = case - ctrl
    truth = pd.DataFrame({"cls": cls, "size": np.abs(A) / s, "tdiv": tdiv, "ton": ton, "order": order,
                          "gap_transient": difference_tr, "back": back}, index=idx)
    for j, t in enumerate(DAYS):
        truth[f"gapday_{t}"] = difference[:, j] != 0
    return X, meta, truth


def write_single(d, k, nrep):
    """X.tsv, meta.tsv, truth.tsv of one data set"""
    os.makedirs(d, exist_ok=True)
    X, meta, truth = simulate_single(k, nrep)
    X.to_csv(os.path.join(d, "X.tsv"), sep="\t")
    meta.to_csv(os.path.join(d, "meta.tsv"), sep="\t", index=False)
    truth.to_csv(os.path.join(d, "truth.tsv"), sep="\t")


# ======================================================================================== second intervention
def step(t, step_time):
    return 1 / (1 + np.exp(-(t - step_time + 0.5) * 4))


def bump(t, c, w=1.2):
    return np.exp(-((t - c) / w) ** 2)


def trend(rng, n):
    """shared time trend: flat, rise or fall at a random day, up to 2 log2 units"""
    kind = rng.integers(0, 3, n)
    amp = rng.uniform(0.3, 2.0, n) * np.where(kind == 2, -1, 1) * (kind > 0)
    step_time = rng.uniform(1.5, 6.5, n)
    return amp[:, None] * step(DAYS[None, :], step_time[:, None])


SEC2_CLASSES = ["none", "same", "timing", "size", "timing and size"]


def simulate_sec2(k, nrep):
    NREP, CLASSES = nrep, SEC2_CLASSES
    rng = np.random.default_rng(2000 + k)
    G = 2000
    m = rng.uniform(6, 10, G)
    s = 0.3 * np.exp(rng.normal(0, 0.3, G))
    h = trend(rng, G)
    g = trend(rng, G)                                       # genotype main effect, same in both doses
    cls = np.repeat(np.arange(5), G // 5)
    amp = rng.choice([3, 4, 6], G) * s * rng.choice([-1, 1], G)
    c0 = rng.uniform(2.5, 3.5, G)
    difference_wt = np.where(cls[:, None] == 0, 0.0, amp[:, None] * bump(DAYS[None, :], c0[:, None]))
    shift = np.isin(cls, [2, 4])[:, None] * 2.0
    scale = np.where(np.isin(cls, [3, 4]), 1.8, 1.0)[:, None]
    difference_ko = np.where(cls[:, None] == 0, 0.0, scale * amp[:, None] * bump(DAYS[None, :], c0[:, None] + shift))
    cols, X = [], []
    for geno in ("WT", "KO"):
        for dose in ("Low", "High"):
            for t_i, t in enumerate(DAYS):
                for r in range(NREP):
                    mu = m + h[:, t_i] + (g[:, t_i] if geno == "KO" else 0)
                    if dose == "High":
                        mu = mu + (difference_ko[:, t_i] if geno == "KO" else difference_wt[:, t_i])
                    X.append(mu + s * rng.standard_normal(G))
                    cols.append((f"{geno}_{dose}_{t}_{r}", dose, geno, t))
    X = pd.DataFrame(np.column_stack(X), index=[f"f{i:04d}" for i in range(G)], columns=[c[0] for c in cols])
    meta = pd.DataFrame(cols, columns=["sample", "dose", "geno", "time"])
    truth = pd.DataFrame({"cls": [CLASSES[c] for c in cls]}, index=X.index)
    # days on which the dose difference differs between genotypes by more than half a residual SD (interaction cascade)
    for j, t in enumerate(DAYS):
        truth[f"changed_{t}"] = np.abs(difference_ko[:, j] - difference_wt[:, j]) > 0.5 * s
    return X, meta, truth


def write_sec2(d, k, nrep):
    """X.tsv, meta.tsv, truth.tsv and truth_days.tsv (the same truth table, the file the scorer reads)"""
    os.makedirs(d, exist_ok=True)
    X, meta, truth = simulate_sec2(k, nrep)
    X.to_csv(os.path.join(d, "X.tsv"), sep="\t")
    meta.to_csv(os.path.join(d, "meta.tsv"), sep="\t", index=False)
    truth.to_csv(os.path.join(d, "truth.tsv"), sep="\t")
    truth.to_csv(os.path.join(d, "truth_days.tsv"), sep="\t")


# ======================================================================================== lag between layers
R_RESP, Z_FLAT, NREP_SET = 40, 160, 34
SD = {"ref": 1.0, "other": 1.5}


def lag_seed(rep, d, g):
    """the seed of the lag data set of repeat rep, lag d and genotype g"""
    return 19000 + 100 * rep + 10 * d + (g == "b")


def simulate_lag(lag, seed, n):
    N = n
    rng = np.random.default_rng(seed)
    meta = pd.DataFrame([(a, d, f"{a}_{d}_{r}") for a in ("control", "case") for d in DAYS for r in range(N)],
                        columns=["arm", "time", "sample"])
    case, tm = (meta.arm == "case").to_numpy(), meta.time.to_numpy()
    start_time = rng.choice([2, 3, 4], R_RESP)
    amp = rng.uniform(0.5, 2.0, R_RESP) * rng.choice([-1, 1], R_RESP)
    bump = rng.random(R_RESP) < 0.4
    dur = rng.choice([2, 3], R_RESP)
    rows, idx, lay, tdiv = [], [], [], []
    for name in ("ref", "other"):
        perm = rng.permutation(R_RESP) if name == "other" else np.arange(R_RESP)
        for k in range(R_RESP + Z_FLAT):
            mu = np.zeros(len(meta))
            if k < R_RESP:
                j = perm[k]
                t = start_time[j] if name == "ref" else int(np.clip(start_time[j] + lag + np.rint(rng.normal(0, 1)), 2, 7))
                on = case & (tm >= t)
                if bump[j]:
                    on &= tm < t + dur[j]
                mu = np.where(on, amp[j] * SD[name], 0.0)
                tdiv.append(t)
            else:
                tdiv.append(np.nan)
            rows.append(mu + SD[name] * rng.standard_normal(len(meta)))
            idx.append(f"{name}:f{k:03d}")
            lay.append(name)
    X = pd.DataFrame(np.vstack(rows), index=idx, columns=meta["sample"])
    truth = pd.DataFrame({"feature": idx, "layer": lay, "tdiv": tdiv})
    return X, meta, truth


def write_lag(p, rep, d, g, n):
    """X.tsv, meta.tsv, truth.tsv, layer.tsv of one lag data set"""
    os.makedirs(p, exist_ok=True)
    X, meta, truth = simulate_lag(0 if g == "a" else d, lag_seed(rep, d, g), n)
    X.to_csv(os.path.join(p, "X.tsv"), sep="\t")
    meta.to_csv(os.path.join(p, "meta.tsv"), sep="\t", index=False)
    truth.to_csv(os.path.join(p, "truth.tsv"), sep="\t", index=False)
    truth[["feature", "layer"]].to_csv(os.path.join(p, "layer.tsv"), sep="\t", index=False)


# ======================================================================================== order between layers
DELAYS = np.array([-2, -1, 0, 1, 2, 3])
ANSWERS = ("B later", "B earlier", "same sampling interval")


def allocation(total, weights):
    """Largest-remainder allocation: preserve totals, including small smoke runs."""
    exact = total * np.asarray(weights, dtype=float) / np.sum(weights)
    counts = np.floor(exact).astype(int)
    counts[np.argsort(-(exact - counts), kind="stable")[:total - counts.sum()]] += 1
    return counts


def simulate_order(n, k, n_pairs=2000):
    rng = np.random.default_rng(6000 + k)
    days = np.arange(1, 8)
    counts = allocation(n_pairs, [300, 200, 200, 1300])
    cls = np.repeat(["null", "A only", "B only", "both"], counts)
    d = np.full(n_pairs, np.nan)
    both = cls == "both"
    d[both] = np.repeat(DELAYS, allocation(counts[3], np.ones(len(DELAYS))))
    # Shuffle the class/delay assignment so feature order carries no timing signal.
    perm = rng.permutation(n_pairs)
    cls, d = cls[perm], d[perm]
    means = rng.uniform(6, 10, (n_pairs, 2))
    sd = 0.3 * np.exp(rng.normal(0, 0.3, (n_pairs, 2)))
    sizes = rng.choice([1.5, 2, 3, 4], (n_pairs, 2))
    signs = rng.choice([-1, 1], n_pairs)
    rho = rng.choice([0., 0.3, 0.6], n_pairs)
    shape = rng.choice(["step", "bump"], n_pairs, p=[0.6, 0.4])
    duration = rng.integers(2, 4, n_pairs)
    start_a, start_b = np.full(n_pairs, np.nan), np.full(n_pairs, np.nan)
    for i, c in enumerate(cls):
        if c == "both":
            a = rng.integers(2, 8)
            while not 2 <= a + d[i] <= 7:
                a = rng.integers(2, 8)
            start_a[i], start_b[i] = a, a + d[i]
        elif c == "A only":
            start_a[i] = rng.integers(2, 8)
        elif c == "B only":
            start_b[i] = rng.integers(2, 8)
    mu = np.zeros((n_pairs, 2, len(days)))
    for layer, starts in enumerate([start_a, start_b]):
        active = days[None, :] >= starts[:, None]
        active &= (shape[:, None] == "step") | (days[None, :] < starts[:, None] + duration[:, None])
        mu[:, layer, :] = active * (sizes[:, layer] * sd[:, layer] * signs)[:, None]
    samples, arrays = [], []
    for group in ("ref", "alt"):
        for j, day in enumerate(days):
            for rep in range(n):
                sample = f"{group}_d{day}_r{rep}"
                samples.append((sample, sample, group, day))
                z = rng.standard_normal((n_pairs, 2))
                z[:, 1] = rho * z[:, 0] + np.sqrt(1 - rho**2) * z[:, 1]
                arrays.append(means + sd * z + (mu[:, :, j] if group == "alt" else 0))
    data = np.stack(arrays, axis=2)
    pair_ids = pd.Index([f"p{i:04d}" for i in range(n_pairs)], name="pair")
    a_ids = [f"a{i:04d}" for i in range(n_pairs)]
    b_ids = [f"b{i:04d}" for i in range(n_pairs)]
    columns = [s[0] for s in samples]
    A = pd.DataFrame(data[:, 0], index=pd.Index(a_ids, name="feature"), columns=columns)
    B = pd.DataFrame(data[:, 1], index=pd.Index(b_ids, name="feature"), columns=columns)
    meta = pd.DataFrame(samples, columns=["sample", "individual", "group", "day"])
    pairs = pd.DataFrame({"a": a_ids, "b": b_ids}, index=pair_ids)
    answer = np.full(n_pairs, "", dtype=object)
    answer[d >= 1], answer[d <= -1], answer[d == 0] = ANSWERS
    truth = pd.DataFrame(dict(cls=cls, d=d, start_a=start_a, start_b=start_b,
                              rho=rho, true_answer=answer, shape=shape,
                              bump_duration=duration, size_a=sizes[:, 0], size_b=sizes[:, 1],
                              sign=signs, mean_a=means[:, 0], mean_b=means[:, 1],
                              sd_a=sd[:, 0], sd_b=sd[:, 1]), index=pair_ids)
    return A, B, meta, pairs, truth


def write_order(folder, n, k, pairs=2000):
    """A.tsv.gz, B.tsv.gz, meta.tsv, pairs.tsv, truth.tsv, simulation.json of one data set"""
    os.makedirs(folder, exist_ok=True)
    A, B, meta, pairs_, truth = simulate_order(n, k, pairs)
    for name, frame in [("A.tsv.gz", A), ("B.tsv.gz", B), ("meta.tsv", meta), ("pairs.tsv", pairs_), ("truth.tsv", truth)]:
        frame.to_csv(os.path.join(folder, name), sep="\t", index=name != "meta.tsv")
    with open(os.path.join(folder, "simulation.json"), "w", encoding="utf-8") as f:
        f.write(json.dumps(dict(n=n, dataset=k, pairs=pairs, seed=6000 + k, days=list(range(1, 8)), start_range=[2, 7],
                                delays=DELAYS.tolist(), bump_days=[2, 3]), indent=2))
