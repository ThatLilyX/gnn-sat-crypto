"""
Solver-only evaluation harness: scores RLAF policy checkpoints and baselines on a fixed CNF test set over several
solver seeds. The GNN runs on the CPU, so this works on a laptop.

Writes one CSV per configuration (one row per instance and seed) to --out, and summary.md, a markdown table built
from every CSV in --out. Configurations whose CSV already exists are skipped (use --force to rerun), so new
checkpoints can be added to an existing table later. Ratios are relative to `plain`, which is always run.

Configurations:
  plain          unmodified Glucose 4.2.1, called as RLAF calls it (-rnd-freq=0.0 -K=0.1)
  rnd_init       the same with -rnd-init (random initial VSIDS activities)
  random_w       guided Glucose, weights w ~ LogNormal(0, 0.1) i.i.d. per variable, Glucose's default polarity
  cms_gj_on      CryptoMiniSat 5 defaults: XOR recovery + Gauss-Jordan elimination (may switch itself off)
  cms_gj_forced  the same with --autodisablegauss 0 (Gauss-Jordan never switched off)
  cms_gj_off     CryptoMiniSat 5 with --maxnummatrices 0 (XORs are still recovered, but no Gauss-Jordan matrix)
  policy=<ckpt>  guided Glucose with the policy's mode, as in evaluate_guided_solver.py (GIN checkpoints work too)
  core=<run_dir>[:alpha]
                 guided Glucose with a supervised core model's predictions (<run_dir>/preds_<split>.npz,
                 <split> = the test CNFs' folder name, from coretask/train.py or coretask/predict.py):
                 w = 1 + alpha * p_core, Glucose's default polarity; alpha defaults to 0.1, the value that worked
                 best with the true core labels (scripts/oracle_core_weights.py)

Glucose with -rnd-freq=0.0 is deterministic for plain and policy runs, so their seeds give identical results; the
seed matters for rnd_init, random_w (it also draws the weights) and CryptoMiniSat.

Usage (from RLAF/):
  python eval_harness.py --test "data/paper/test20/*.cnf" --out results/test20 --seeds 1 2 3 4 5 \\
      --configs plain rnd_init random_w cms_gj_on cms_gj_off "policy=runs/smoke_crypto22_try1/iter=1.pt"
"""
import argparse
import glob
import os
import random
import re
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import torch
from torch_geometric.loader import DataLoader

from src.data.dataset import DimacsCNFDataset
from src.model.model import load_checkpoint
from src.policy import policy
from src.solving.solver import SOLVER_BIN_PATHS, dimacs_from_file, stdout_to_results_dict

BASELINES = ["plain", "rnd_init", "random_w", "cms_gj_on", "cms_gj_forced", "cms_gj_off"]
GLUCOSE_PARAMS = ["-rnd-freq=0.0", "-K=0.1"]  # configs/config_train_rlaf.yaml and config_eval_*.yaml
CMS_EXTRA = {"cms_gj_on": [], "cms_gj_forced": ["--autodisablegauss", "0"], "cms_gj_off": ["--maxnummatrices", "0"]}
SOLVED = {"SATISFIABLE", "UNSATISFIABLE"}


def find_cms(arg: str | None) -> str | None:
    for cand in [arg, os.environ.get("CMS_BIN"), shutil.which("cryptominisat5"), "solvers/cryptominisat/cryptominisat5"]:
        if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return None


def core_config(config: str) -> tuple[str, float]:
    run_dir, _, alpha = config.split("=", 1)[1].partition(":")
    return run_dir.rstrip("/"), float(alpha or 0.1)


def core_var_params(config: str, files: list[str]) -> list[np.ndarray]:
    run_dir, alpha = core_config(config)
    split = os.path.basename(os.path.dirname(os.path.abspath(files[0])))  # data/paper/val22/*.cnf -> val22
    preds = np.load(os.path.join(run_dir, f"preds_{split}.npz"))
    var_params = []
    for path in files:
        p = preds[os.path.basename(path)].astype(np.float64)
        assert len(p) == num_vars(path), f"{run_dir}: {len(p)} predictions for {path}"
        var_params.append(np.stack([np.zeros(len(p)), 1.0 + alpha * p], axis=1))
    return var_params


def config_name(config: str) -> str:
    if config.startswith("core="):
        run_dir, alpha = core_config(config)
        return f"core-{os.path.basename(run_dir)}-a{alpha:g}"
    if not config.startswith("policy="):
        return config
    ckpt = config.split("=", 1)[1]
    run = os.path.basename(os.path.dirname(os.path.abspath(ckpt)))
    return f"policy-{run}-{os.path.splitext(os.path.basename(ckpt))[0]}"


def num_vars(path: str) -> int:
    with open(path) as fp:
        for line in fp:
            if line.startswith("p cnf"):
                return int(line.split()[2])
    raise ValueError(f"No 'p cnf' header in {path}")


def policy_var_params(ckpt: str, pattern: str, files: list[str]) -> tuple[list[np.ndarray], list[float]]:
    """ Mode of the policy for each instance (batch size 1, CPU) and the GNN forward time per instance. """
    model, transform, model_cfg = load_checkpoint(ckpt, var_output=True)
    model.eval()
    dataset = DimacsCNFDataset(path=pattern, transform=transform, keep_clauses=False)
    assert list(dataset.id_to_file.values()) == files
    loader = DataLoader(dataset, batch_size=1, shuffle=False)
    var_params, gnn_s = [], []
    with torch.no_grad():
        for i, data in enumerate(loader):
            if i == 0:
                model(data)  # warm-up
            t0 = time.perf_counter()
            y_var = model(data)
            vp = policy.mode(y_var=y_var, scale_sigma=model_cfg.scale_sigma)[0]
            gnn_s.append(time.perf_counter() - t0)
            var_params.append(vp.numpy().astype(np.float64))
    return var_params, gnn_s


def run_glucose(path: str, var_params: np.ndarray | None, seed: int, extra: list[str], timeout: float) -> dict:
    binary = SOLVER_BIN_PATHS["glucose" if var_params is None else "glucose_weighted"]
    cmd = [binary, f"-rnd-seed={seed}", f"-cpu-lim={int(timeout)}", *GLUCOSE_PARAMS, *extra]
    dimacs = dimacs_from_file(path, var_params)
    t0 = time.perf_counter()
    try:
        out = subprocess.run(cmd, input=dimacs, capture_output=True, timeout=timeout + 60).stdout.decode()
    except subprocess.TimeoutExpired:
        out = ""
    wall = time.perf_counter() - t0
    s = stdout_to_results_dict(out)
    return {"decisions": s.get("decisions"), "conflicts": s.get("conflicts"), "propagations": s.get("propagations"),
            "cpu_s": s.get("CPU time"), "wall_s": wall, "result": s.get("Result", "UNKNOWN")}


def _first(pattern: str, text: str) -> float | None:
    m = re.search(pattern, text, flags=re.MULTILINE)
    return float(m.group(1)) if m else None


def _cms_count(pattern: str, text: str) -> float | None:
    """ CryptoMiniSat prints some counts with a unit suffix, e.g. 'propagations : 365K'. """
    m = re.search(pattern, text, flags=re.MULTILINE)
    return float(m.group(1)) * {"": 1, "K": 1e3, "M": 1e6, "G": 1e9}[m.group(2)] if m else None


def run_cms(cms: str, path: str, seed: int, extra: list[str], timeout: float) -> dict:
    cmd = [cms, "--seed", str(seed), "--maxtime", str(int(timeout)), *extra, path]
    t0 = time.perf_counter()
    try:
        out = subprocess.run(cmd, capture_output=True, timeout=timeout + 60).stdout.decode()
    except subprocess.TimeoutExpired:
        out = ""
    wall = time.perf_counter() - t0
    m = re.search(r"^s (\S+)", out, flags=re.MULTILINE)
    return {"decisions": _first(r"^c decisions\s+:\s+(\d+)", out),
            "conflicts": _first(r"^c conflicts\s+:\s+(\d+)", out),
            "propagations": _cms_count(r"^c propagations\s+:\s+([\d.]+)([KMG]?)", out),
            "cpu_s": _first(r"^c Total time \(this thread\)\s*:\s*([\d.]+)", out),
            "wall_s": wall, "result": m.group(1) if m else "UNKNOWN"}


def run_config(config: str, pattern: str, files: list[str], seeds: list[int], workers: int, timeout: float,
               cms: str | None, out_csv: str) -> None:
    name = config_name(config)
    var_params, gnn_s = [None] * len(files), [np.nan] * len(files)
    if config.startswith("policy="):
        var_params, gnn_s = policy_var_params(config.split("=", 1)[1], pattern, files)
        print(f"[{name}] GNN forward on CPU: mean {np.mean(gnn_s):.3f} s per instance")
    elif config.startswith("core="):
        var_params = core_var_params(config, files)
    elif config not in BASELINES:
        raise ValueError(f"Unknown configuration {config}")
    if config.startswith("cms") and cms is None:
        raise FileNotFoundError("CryptoMiniSat binary not found: pass --cms, set CMS_BIN or put cryptominisat5 on PATH")

    def task(i: int, seed: int) -> dict:
        path = files[i]
        if config == "plain" or config.startswith(("policy=", "core=")):
            res = run_glucose(path, var_params[i], seed, [], timeout)
        elif config == "rnd_init":
            res = run_glucose(path, None, seed, ["-rnd-init"], timeout)
        elif config == "random_w":
            n = num_vars(path)
            rng = np.random.default_rng([seed, i])
            vp = np.stack([np.zeros(n), rng.lognormal(0.0, 0.1, n)], axis=1)
            res = run_glucose(path, vp, seed, [], timeout)
        else:
            res = run_cms(cms, path, seed, CMS_EXTRA[config], timeout)
        return {"config": name, "seed": seed, "instance": os.path.basename(path), "gnn_s": gnn_s[i], **res}

    jobs = [(i, s) for s in seeds for i in range(len(files))]
    random.Random(0).shuffle(jobs)  # interleave instances and seeds so slow phases of the machine spread evenly
    rows, t0 = [], time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(task, i, s) for i, s in jobs]
        for k, fut in enumerate(as_completed(futures), 1):
            rows.append(fut.result())
            if k % max(1, len(jobs) // 5) == 0:
                print(f"[{name}] {k}/{len(jobs)} runs, {time.perf_counter() - t0:.0f} s")
    df = pd.DataFrame(rows).sort_values(["instance", "seed"])
    df["timeout"] = ~df["result"].isin(SOLVED)
    df.to_csv(out_csv, index=False)
    print(f"[{name}] wrote {out_csv} ({len(df)} runs, {int(df['timeout'].sum())} timeouts)")


def summarize(out_dir: str) -> str:
    frames = {os.path.splitext(os.path.basename(f))[0]: pd.read_csv(f) for f in glob.glob(os.path.join(out_dir, "*.csv"))}
    plain = frames["plain"][["instance", "seed", "decisions", "wall_s"]]
    order = [c for c in BASELINES if c in frames] + sorted(c for c in frames if c not in BASELINES)
    lines = [
        "| config | runs | timeouts | mean decisions | median decisions | mean wall s | median wall s | mean solver CPU s "
        "| decisions / plain | wall / plain | fewer decisions than plain |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name in order:
        df = frames[name]
        both = df.merge(plain, on=["instance", "seed"], suffixes=("", "_plain"))
        # A timed-out run reports no decisions; compare only pairs where both runs finished, so the two means
        # cover the same instances.
        both = both.dropna(subset=["decisions", "decisions_plain"])
        per_inst = both.groupby("instance")[["decisions", "decisions_plain"]].mean()
        better = (per_inst["decisions"] < per_inst["decisions_plain"]).mean()
        lines.append(
            f"| {name} | {len(df)} | {int(df['timeout'].sum())} | {df['decisions'].mean():,.0f} | "
            f"{df['decisions'].median():,.0f} | {df['wall_s'].mean():.3f} | {df['wall_s'].median():.3f} | "
            f"{df['cpu_s'].mean():.3f} | {both['decisions'].mean() / both['decisions_plain'].mean():.2f}x | "
            f"{both['wall_s'].mean() / both['wall_s_plain'].mean():.2f}x | {better:.0%} |"
        )
    seeds = sorted(frames["plain"]["seed"].unique())
    notes = [
        "",
        f"{frames['plain']['instance'].nunique()} instances x seeds {seeds}. Wall = one solver process per run "
        "(start-up, parsing, solving), runs executed in parallel. Ratios are ratios of means over the same "
        "(instance, seed) pairs where both runs finished. CryptoMiniSat counts decisions differently from Glucose, so compare it on time.",
    ]
    for name in order:
        if frames[name]["gnn_s"].notna().any():
            notes.append(f"{name}: GNN forward (CPU, batch size 1) adds {frames[name]['gnn_s'].mean():.3f} s per "
                         "instance on top of the solver time.")
    table = "\n".join(lines + notes) + "\n"
    with open(os.path.join(out_dir, "summary.md"), "w") as fp:
        fp.write(table)
    return table


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test", required=True, help="glob of test CNFs, e.g. 'data/paper/test20/*.cnf'")
    ap.add_argument("--configs", nargs="+", default=BASELINES)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--out", required=True, help="output directory (CSV per configuration + summary.md)")
    ap.add_argument("--workers", type=int, default=8, help="parallel solver runs (keep <= performance cores)")
    ap.add_argument("--timeout", type=float, default=300, help="per-run limit in seconds (CPU for Glucose)")
    ap.add_argument("--cms", default=None, help="cryptominisat5 binary (default: $CMS_BIN, PATH, solvers/cryptominisat/)")
    ap.add_argument("--force", action="store_true", help="rerun configurations whose CSV already exists")
    args = ap.parse_args()

    files = sorted(glob.glob(args.test))
    if not files:
        raise SystemExit(f"No CNFs match {args.test}")
    os.makedirs(args.out, exist_ok=True)
    cms = find_cms(args.cms)
    configs = list(dict.fromkeys(["plain"] + args.configs))
    for config in configs:
        out_csv = os.path.join(args.out, f"{config_name(config)}.csv")
        if os.path.exists(out_csv) and not args.force:
            print(f"[{config_name(config)}] {out_csv} exists, skipping (--force to rerun)")
            continue
        run_config(config, args.test, files, args.seeds, args.workers, args.timeout, cms, out_csv)
    print(summarize(args.out))


if __name__ == "__main__":
    main()
