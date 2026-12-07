# -*- coding: utf-8 -*-
"""Influenza experiment of the paper (Fig. 1c,d, Fig. 5, Supplementary Fig. 5, Results 5, Methods M6 and M7): runs the
analysis scripts of the paper in their order on the processed data folder and writes the tables that the figure recipes
and the text read.

    python run_influenza.py --data DIR --out DIR [--workers N] [--steps s01 s02 ...] [--list] [--skip-data-check]
                            [--keep-constant]

--data     the processed data folder (data/influenza_processed of the deposit); the sixteen files listed in
           inputs/data_files.tsv are read and checked by size and SHA-256 before anything runs
--out      the output folder; a full run needs a new or empty folder
--workers  worker processes of the three steps that run analyses in parallel (fit_atlas.py, extra_q_values.py,
           peak_sign.py); default 8; the results do not depend on it
--keep-constant  keep the features that are constant or unmeasured within a genotype. By default they are dropped
           before every test (steps/constant_features.py); their counts per analysis, layer and genotype are
           written to layers/constant_features.tsv in both modes
--steps    run only these steps (ids of --list) into an existing output folder, for debugging; the earlier steps must have
           run there, and s03 must directly follow s01 (it copies two tables as s01 wrote them)

Outputs (README.md maps them to the figure panels and the numbers of the text):
    layers/         separate analyses of the seven layers, joint analysis of six layers, lags, lag changes, genotype
                    shifts, order of one feature between lung RNA and lung protein
    atlas/          the same analyses with call columns and pickled results (pkl/), the call atlas, the examples of
                    Fig. 5c-q, the design and feature tables of Fig. 5a
    sensitivity/    day-1 and library-GC sensitivity analyses of the lags, day-1 change points, processing tables
    design/         samples.tsv, every sample with its use in the separate and the joint analyses (written by the driver)
    layers_as_fitted/  four tables of layers/ as s01 wrote them, copied before s02 and s03 write them in the format
                    of the paper's tables
    logs/           one log per step;  run_info.json  package, data, inputs, steps, seconds and every output with SHA-256

Package: kudirect of this repository, installed (pip install -e . in the repository root) or found in src/ of the
repository when it is not installed. The driver stops if the kudirect it imports differs from src/kudirect of the
repository, and every step checks that it imports the same copy. No step calls R. Every seed and number of draws is that
(inputs/seeds.tsv, whose texts are checked against the step scripts before anything runs).
"""
import sys
sys.dont_write_bytecode = True

import argparse  # noqa: E402
import csv  # noqa: E402
import datetime  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import platform  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]                                   # the repository root
STEPS_DIR = HERE / "steps"
INPUTS = HERE / "inputs"
LAYERS = ["lung_rna", "lung_protein", "blood_rna", "mln_rna", "lung_metab", "plasma_metab", "gut_species"]
JOINT = ["lung_protein", "lung_rna", "blood_rna", "lung_metab", "plasma_metab", "gut_species"]
GENOS = ["WT", "IFNAR_KO"]
ORDER = ["WT", "IFNAR_KO", "receptor"]
SUBFOLDERS = ["design", "layers", "layers_as_fitted", "atlas", "sensitivity", "summary"]


def _layers(*names):
    return ["layers/" + n for n in names]


def _atlas(*names, pkl=False):
    out = ["atlas/" + n + ".tsv" for n in names]
    return out + (["atlas/pkl/" + n + ".pkl" for n in names] if pkl else [])


def _copy(src, dst):
    def action(out):
        (out / dst).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(out / src, out / dst)
        return f"copied {src} -> {dst}"
    return action


# id, script, arguments, outputs (relative to --out), action after the step, what the step does
STEPS = [
    ("s00", "design_samples.py", [], ["design/samples.tsv"], None,
     "sample table: every sample, its use in the separate and joint analyses"),
    ("s01", "fit_omics_layers.py", [],
     _layers(*[f"ind_first_{l}_{g}.tsv" for l in LAYERS for g in GENOS], *[f"ind_second_{l}.tsv" for l in LAYERS],
         "individual_first_order.tsv", "individual_second_order.tsv", "joint_first_WT.tsv", "joint_first_IFNAR_KO.tsv",
         "joint_first_WT.pkl", "joint_first_IFNAR_KO.pkl",
         "joint_first_order.tsv", "alone_on_joint_animals.tsv", "joint_vs_alone_calls.tsv", "joint_second_order.tsv",
         "joint_second_order_by_layer.tsv", "joint_lag_vs_lung_rna.tsv", "joint_cross_layer_agreement.tsv",
         "constant_features.tsv"),
     [_copy("layers/joint_lag_vs_lung_rna.tsv", "layers_as_fitted/joint_lag_vs_lung_rna.tsv"),
      _copy("layers/joint_cross_layer_agreement.tsv", "layers_as_fitted/joint_cross_layer_agreement.tsv")],
     "separate analyses (7 layers x 2 genotypes), effect modification per layer, joint analysis of 6 layers, each layer "
     "alone on the joint rows, lags behind lung RNA"),
    ("s02", "summarize_cross_layer_agreement.py", [],
     _layers("joint_lag_vs_lung_rna.tsv", "joint_cross_layer_agreement.tsv"), None,
     "lag table and gene-level agreement table rewritten in the format of the paper's tables"),
    ("s03", "format_effect_modification_summaries.py", [],
     _layers("individual_second_order.tsv", "joint_second_order_by_layer.tsv")
     + ["layers_as_fitted/individual_second_order_as_fitted.tsv",
        "layers_as_fitted/joint_second_order_by_layer_as_fitted.tsv"], None,
     "the two effect modification summaries rewritten in the format of the paper's tables"),
    ("s04", "joint_lag_difference.py", [], _layers("joint_lag_difference.tsv"), None,
     "lag change between the genotypes (2,000 resamples, seed 20261012)"),
    ("s05", "joint_genotype_shift.py", [], _layers("joint_genotype_shift.tsv"), None,
     "genotype shifts of the change points (2,000 resamples, seed 11) and lag change without day-1 change points"),
    ("s06", "test_lung_layer_order.py", [], _layers(*[f"layer_order_{a}.tsv" for a in ORDER], "layer_order_summary.tsv",
                                                "layer_order_constant_features.tsv"),
     None, "order of one feature between lung RNA and lung protein (2,000 draws, seed 0)"),
    ("s07", "fit_atlas.py", [],
     _atlas(*[f"ind_first_{l}_{g}" for l in LAYERS for g in GENOS], *[f"ind_second_{l}" for l in LAYERS],
         *[f"joint_first_{g}" for g in GENOS], "joint_second_order", *[f"layer_order_{a}" for a in ORDER],
         *[f"layer_lag_{g}" for g in GENOS], "joint_lag_difference", pkl=True)
     + [f"atlas/pkl/_alone_{l}_{g}.pkl" for g in GENOS for l in JOINT]
     + _atlas("individual_first_order", "individual_second_order", "joint_first_order", "alone_on_joint_animals",
           "joint_vs_alone_calls", "joint_second_order_by_layer", "layer_order_summary", "joint_lag_vs_lung_rna",
           "constant_features", "layer_order_constant_features"), None,
     "the same analyses with call columns and pickled results (process pool), lags and lag change"),
    ("s08", "check_atlas_identity.py", [],
     _atlas("identity_check", "identity_calls_attrs", "individual_second_order", "joint_second_order_by_layer",
         "individual_second_order_as_fitted", "joint_second_order_by_layer_as_fitted"), None,
     "every column of layers/ against atlas/ (stops on any difference); summaries in the paper's format"),
    ("s09", "extra_q_values.py", [],
     _atlas(*[f"qextra_first_{l}_{g}" for l in LAYERS for g in GENOS], *[f"qextra_second_{l}" for l in LAYERS]), None,
     "the pre-existing q and the effect modification screen q (used for calls, not returned)"),
    ("s10", "peak_sign.py", [], _atlas(*[f"qextra_peaksign_{l}" for l in LAYERS]), None,
     "sign of the difference at its peak in each genotype"),
    ("s11", "call_atlas.py", [],
     _atlas("call_counts_long", "call_counts_long_interpreted", "call_counts_detail", "call_counts", "call_counts_testable_both",
         "call_counts_interpreted", "examples", "design_mice",
         "design_mice_by_layer", "layer_features"), [_copy("atlas/examples.tsv", "atlas/examples_lung.tsv")],
     "call counts of the 15 values (Fig. 5b, Supplementary Fig. 5), design (Fig. 5a), the lung example of each value"),
    ("s12", "select_examples.py", [],
     ["atlas/examples.tsv", "atlas/examples_all_layers.tsv", "atlas/examples_selected_check.tsv",
      "atlas/layer_assignment.tsv", "atlas/layer_assignment_check.txt"], None,
     "the examples of Fig. 5c-q: the selected example of each value (inputs/examples_selected.tsv) when the run "
     "returns its call, otherwise the example from the layer assignment (examples_all_layers.tsv: every layer in at "
     "least one panel, the divergence time on an expressed feature)"),
    ("s13", "call_counts_workbook.py", [], ["atlas/call_counts_full.xlsx"], None, "the call atlas as a workbook"),
    ("s14", "day1_variants.py", [],
     ["sensitivity/lag_day1_variants.tsv", "sensitivity/lag_change_day1_variants.tsv",
      "sensitivity/change_point_days.tsv"], None,
     "lags and lag changes without the features whose change point, or whose half-peak time, is on day 1 "
     "(both layers, lung RNA only, tested layer only)"),
    ("s15", "gc_adjusted.py", [],
     ["sensitivity/gc_separate_lung_rna_ko.tsv", "sensitivity/gc_effect_modification_lung_rna.tsv",
      "sensitivity/gc_joint_change_points.tsv", "sensitivity/gc_joint_lags.tsv", "sensitivity/gc_joint_lag_change.tsv",
      "sensitivity/gc_calls_first_lung_rna_IFNAR_KO.tsv", "sensitivity/gc_calls_second_lung_rna.tsv",
      "sensitivity/gc_constant_features.tsv"],
     None, "IFNAR-KO lung RNA corrected for library GC (and spliced-read share): separate, effect modification, joint "
           "analysis, lags and lag changes"),
    ("s16", "day1_sign.py", [], ["sensitivity/day1_change_points.tsv", "sensitivity/day1_difference_sign.tsv"], None,
     "day-1 change points of the joint analysis and the sign of their day-1 difference on later days"),
    ("s17", "processing.py", [], ["sensitivity/processing.tsv", "sensitivity/processing_by_day.tsv"], None,
     "processing units of every layer and genotype and the days on which the two doses sit on different units"),
    ("s18", "noday1.py", [],
     ["sensitivity/noday1_lags.tsv", "sensitivity/noday1_lag_change.tsv", "sensitivity/noday1_change_points.tsv",
      "sensitivity/noday1_constant_features.tsv"], None,
     "joint analysis, lags and lag changes without the samples of day 1 in every layer"),
    ("s19", "batch_col.py", [],
     ["sensitivity/batch_col.tsv", "sensitivity/batch_col_units.tsv"], None,
     "separate analyses of the RNA and gut layers with the flow cell or the lane as batch_col, where estimable"),
    ("s20", "results_tables.py", [],
     ["summary/separate_by_layer.tsv", "summary/ranges.tsv", "summary/persistence.tsv",
      "summary/dated_divergences.tsv", "summary/joint_vs_alone.tsv", "summary/effect_modification.tsv",
      "summary/effect_modification_gc.tsv", "summary/lags.tsv", "summary/lag_changes.tsv",
      "summary/layer_order.tsv", "summary/constant_features.tsv"], None,
     "the tables behind the numbers of Results 5: counts and shares per layer and genotype with and without the "
     "analyses that are not interpreted, persistence, dated divergences, joint against alone, effect modification "
     "with and without the library-GC correction, lags and lag changes of every variant"),
    ("s21", "persistence_tail.py", [],
     ["summary/persistence_tail_last.tsv", "summary/persistence_tail_last_totals.tsv"], None,
     "persistence test of the separate analyses with the last usable time point alone (persistence_tail=\"last\") "
     "against the default"),
]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def stat_sig(path):
    """(modification time in ns, size) of a file, None if it does not exist."""
    try:
        st = path.stat()
    except FileNotFoundError:
        return None
    return st.st_mtime_ns, st.st_size


def read_tsv(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def check_package(allow_other):
    """The kudirect imported: the installed package, or src/ of the repository when none is installed. It must equal
    src/kudirect of the repository file by file (another install, or another copy found first, would change results)."""
    try:
        import kudirect
        how = "installed package"
    except ImportError:
        sys.path.insert(0, str(REPO / "src"))
        import kudirect
        how = "src/ of the repository (not installed)"
    pkg = Path(kudirect.__file__).resolve().parent
    files = {p.name: sha256(p) for p in sorted(pkg.glob("*.py"))}
    repo_pkg = REPO / "src" / "kudirect"
    differ = []
    if repo_pkg.is_dir():
        ref = {p.name: sha256(p) for p in sorted(repo_pkg.glob("*.py"))}
        differ = sorted(n for n in set(ref) | set(files) if ref.get(n) != files.get(n))
    if differ and not allow_other:
        sys.exit(f"kudirect {getattr(kudirect, '__version__', '?')} was imported from {pkg}, which differs from "
                 f"src/kudirect of this repository in {', '.join(differ)}. Install the repository (pip install -e . in "
                 f"{REPO}) or put its src/ first on PYTHONPATH, or give --allow-other-kudirect to run with that copy.")
    return kudirect, pkg, files, how, differ


def check_data(data, skip):
    rows, bad = [], []
    for r in read_tsv(INPUTS / "data_files.tsv"):
        p = data / r["file"]
        got = dict(file=r["file"], expected_bytes=int(r["bytes"]), expected_sha256=r["sha256"])
        if not p.is_file():
            bad.append(f"{r['file']}: missing")
            got.update(found=False)
        else:
            got.update(found=True, bytes=p.stat().st_size, sha256=sha256(p))
            if got["bytes"] != got["expected_bytes"] or got["sha256"] != got["expected_sha256"]:
                bad.append(f"{r['file']}: size or SHA-256 differs from inputs/data_files.tsv")
        rows.append(got)
    if bad:
        msg = "data folder check: " + "; ".join(bad)
        if not skip:
            sys.exit(msg + " (give --skip-data-check to run anyway; the results will not be those of the paper)")
        print("WARNING " + msg, flush=True)
    return rows, bad


def check_seeds():
    rows = read_tsv(INPUTS / "seeds.tsv")
    for r in rows:
        text = (REPO / r["script"]).read_text(encoding="utf-8")
        if r["text_in_script"] not in text:
            sys.exit(f"inputs/seeds.tsv: '{r['text_in_script']}' is not in {r['script']}")
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description="influenza analysis of the paper (see the module docstring and README.md)")
    ap.add_argument("--data", help="processed data folder (data/influenza_processed of the deposit)")
    ap.add_argument("--out", help="output folder")
    ap.add_argument("--workers", type=int, default=8, help="worker processes of fit_atlas, extra_q_values, peak_sign (8)")
    ap.add_argument("--steps", nargs="*", default=None, help="run only these step ids into an existing output folder")
    ap.add_argument("--list", action="store_true", help="list the steps and exit")
    ap.add_argument("--skip-data-check", action="store_true", help="run even if a data file differs from data_files.tsv")
    ap.add_argument("--keep-constant", action="store_true",
                    help="keep the features constant or unmeasured within a genotype (default: dropped before every test)")
    ap.add_argument("--allow-other-kudirect", action="store_true",
                    help="run with a kudirect that differs from src/kudirect of this repository")
    args = ap.parse_args(argv)
    if args.list:
        for sid, script, a, outs, _post, what in STEPS:
            print(f"{sid}  {script} {' '.join(a)}".rstrip() + f"\n      {what}; {len(outs)} outputs")
        return 0
    if not args.data or not args.out:
        ap.error("--data and --out are required")
    if args.workers < 1:
        ap.error("--workers must be at least 1")
    started = datetime.datetime.now().isoformat(timespec="seconds")
    t_start = time.time()
    data, out = Path(args.data).resolve(), Path(args.out).resolve()
    if not data.is_dir():
        sys.exit(f"--data {data} is not a folder")
    ids = [s[0] for s in STEPS]
    if args.steps:
        unknown = [s for s in args.steps if s not in ids]
        if unknown:
            sys.exit(f"unknown step ids {unknown}; --list shows the steps")
        run = [s for s in STEPS if s[0] in args.steps]
    else:
        busy = [d for d in SUBFOLDERS if (out / d).is_dir() and any((out / d).iterdir())]
        if busy:
            sys.exit(f"{out} already holds outputs ({', '.join(busy)}); give a new or empty folder, or --steps")
        run = STEPS

    kudirect, pkg, pkg_files, how, differ = check_package(args.allow_other_kudirect)
    data_rows, data_bad = check_data(data, args.skip_data_check)
    print(f"data folder {data}: {len(data_rows)} files checked, {len(data_bad)} differ", flush=True)
    seeds = check_seeds()
    print(f"seeds: {len(seeds)} settings found in their scripts (inputs/seeds.tsv)", flush=True)

    out.mkdir(parents=True, exist_ok=True)
    logs = out / "logs"
    logs.mkdir(exist_ok=True)
    env = dict(os.environ)
    env.update(KUDIRECT_FLU_DATA=str(data), KUDIRECT_FLU_OUT=str(out), KUDIRECT_FLU_INPUTS=str(INPUTS),
               KUDIRECT_FLU_WORKERS=str(args.workers), KUDIRECT_FLU_PKG=str(pkg),
               KUDIRECT_FLU_CONSTANT="keep" if args.keep_constant else "drop",
               PYTHONPATH=os.pathsep.join([str(pkg.parent)] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])),
               PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1", MPLBACKEND="Agg", OMP_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")

    done, failed = [], None
    for sid, script, a, outs, post, what in run:
        log = logs / f"{sid}_{Path(script).stem}.log"
        print(f"{sid} {script} {' '.join(a)}".rstrip() + " ...", end="", flush=True)
        before = {o: stat_sig(out / o) for o in outs}
        t0 = time.time()
        with open(log, "w", encoding="utf-8") as fh:
            rc = subprocess.run([sys.executable, "-B", str(STEPS_DIR / script), *a], cwd=str(out), env=env,
                                stdout=fh, stderr=subprocess.STDOUT).returncode
        secs = round(time.time() - t0, 1)
        # an output must exist after the step, and a file that existed before must have been rewritten (a copy made by
        # the step keeps the time of its source, so only files that existed before are checked for a new time)
        after = {o: stat_sig(out / o) for o in outs}
        missing = [o for o in outs if after[o] is None or (before[o] is not None and after[o] == before[o])]
        notes = [p(out) for p in (post or [])] if rc == 0 and not missing else []
        done.append(dict(step=sid, script=script, arguments=a, seconds=secs, exit_code=rc, outputs=outs,
                         missing_or_not_rewritten=missing, after_step=notes, log=str(log.relative_to(out)), what=what))
        print(f" exit {rc}, {secs} s" + (f", {len(missing)} outputs missing" if missing else ""), flush=True)
        if rc != 0 or missing:
            failed = sid
            tail = log.read_text(encoding="utf-8", errors="replace").splitlines()[-25:]
            print("\n".join(["--- last lines of " + str(log)] + tail), flush=True)
            break

    import numpy, pandas, scipy  # noqa: E401  (versions for run_info.json)
    try:
        import openpyxl
        openpyxl_version = openpyxl.__version__
    except ImportError:
        openpyxl_version = None
    outputs = []
    for d in SUBFOLDERS:
        for p in sorted((out / d).rglob("*")) if (out / d).is_dir() else []:
            if p.is_file():
                outputs.append(dict(path=p.relative_to(out).as_posix(), bytes=p.stat().st_size, sha256=sha256(p)))
    pkg_hash = hashlib.sha256()
    for name, h in sorted(pkg_files.items()):
        pkg_hash.update(name.encode() + bytes.fromhex(h))
    info = dict(
        driver=Path(__file__).name, driver_sha256=sha256(Path(__file__)),
        command=" ".join([sys.executable] + sys.argv), started=started,
        finished=datetime.datetime.now().isoformat(timespec="seconds"), seconds=round(time.time() - t_start, 1),
        status="failed at " + failed if failed else ("complete" if run is STEPS else "steps " + " ".join(args.steps)),
        workers=args.workers, constant_features="kept" if args.keep_constant else "dropped before every test",
        data_folder=str(data), data_files=data_rows, data_files_differing=data_bad,
        package=dict(name="kudirect", version=kudirect.__version__, path=str(pkg), imported_as=how,
                     files=pkg_files, combined_sha256=pkg_hash.hexdigest(), differs_from_repository_src=differ),
        python=sys.version, numpy=numpy.__version__, pandas=pandas.__version__, scipy=scipy.__version__,
        openpyxl=openpyxl_version, platform=platform.platform(), r="not used",
        inputs={p.name: sha256(p) for p in sorted(INPUTS.glob("*")) if p.is_file()},
        step_scripts={p.name: sha256(p) for p in sorted(STEPS_DIR.glob("*.py"))},
        seeds=seeds, steps=done, outputs=outputs)
    name = "run_info.json" if run is STEPS else "run_info_steps.json"
    (out / name).write_text(json.dumps(info, indent=1, default=str), encoding="utf-8")
    print(f"{info['status']}: {len(done)} steps, {len(outputs)} output files, {info['seconds']} s -> {out / name}",
          flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
