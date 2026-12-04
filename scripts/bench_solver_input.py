"""Solver-phase throughput of one GRPO iteration at the paper's scale (N=100 instances x M=40 samples = 4000 guided
Glucose calls through RLAF's compute_solver_stats), with workers receiving pickled clause lists (before) vs CNF
file paths (after). Modes alternate within each worker count; decisions must be identical in both modes.

Run from RLAF/:  python scripts/bench_solver_input.py "data/smoke/train22_100/*.cnf" --workers 8 12 16 --reps 2
"""
import argparse
import os
import pickle
import sys
import time

import numpy as np
import torch
from omegaconf import OmegaConf
from torch_geometric.loader import DataLoader

sys.path.insert(0, os.getcwd())
from src.data.dataset import DimacsCNFDataset  # noqa: E402
from src.data.transform import AddNodeFeatures  # noqa: E402
from src.model.model import init_model  # noqa: E402
from src.policy.evaluate import sample_var_params, compute_solver_stats  # noqa: E402

PARAMS = {"solver": "glucose", "cpu-lim": 60, "rnd-freq": 0.0, "K": 0.1}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pattern")
    ap.add_argument("--samples", type=int, default=40)
    ap.add_argument("--workers", type=int, nargs="+", default=[8, 12, 16])
    ap.add_argument("--reps", type=int, default=2)
    args = ap.parse_args()
    torch.manual_seed(0)

    cfg = OmegaConf.load("configs/config_train_rlaf.yaml")
    transform = AddNodeFeatures()
    model = init_model(cfg, transform)
    ds = DimacsCNFDataset(path=args.pattern, transform=transform)  # keeps clause lists for the "before" mode
    data_list = sample_var_params(model=model, loader=DataLoader(ds, batch_size=20), num_samples=args.samples,
                                  device="cpu", scale_sigma=0.1)

    # parent-side cost per call: pickling one task's arguments
    vp = data_list[0]["var"].var_params.numpy()[:, 0]
    for name, cnf in [("clauses", ds.cnf_list[0]), ("paths", os.path.abspath(ds.id_to_file[0]))]:
        t0 = time.perf_counter()
        for _ in range(200):
            blob = pickle.dumps((0, 0, cnf, vp, PARAMS))
        print(f"pickled task arguments ({name}): {len(blob) / 1024:.1f} KB, "
              f"{(time.perf_counter() - t0) / 200 * 1e3:.2f} ms per call")

    rows, stats_by_mode = [], {}
    for w in args.workers:
        res = {"clauses": [], "paths": []}
        for _ in range(args.reps):
            for mode in ["clauses", "paths"]:
                t0 = time.perf_counter()
                stats = compute_solver_stats(dataset=ds, data_list=data_list, num_workers=w,
                                             pass_paths=(mode == "paths"), **PARAMS)
                dt = time.perf_counter() - t0
                res[mode].append((len(stats) / dt, w * dt / len(stats) * 1e3, stats["CPU time"].mean() * 1e3))
                stats_by_mode[mode] = stats.sort_values(["cnf_id", "sample_id"])["decisions"].to_numpy()
        c, p = np.mean(res["clauses"], axis=0), np.mean(res["paths"], axis=0)
        rows.append(f"| {w} | {c[0]:.0f} | {p[0]:.0f} | {p[0] / c[0]:.2f}x | {c[1]:.0f} -> {p[1]:.0f} | "
                    f"{c[2]:.0f} / {p[2]:.0f} |")
    same = np.array_equal(stats_by_mode["clauses"], stats_by_mode["paths"])
    print(f"\n{len(data_list)} CNFs x M={args.samples}; mean of {args.reps} runs per cell; "
          f"identical decisions in both modes: {same}\n")
    print("| workers | calls/s, clause lists (before) | calls/s, file paths (after) | speedup "
          "| worker-ms per call | Glucose CPU ms per call (before / after) |")
    print("|---|---|---|---|---|---|")
    print("\n".join(rows))


if __name__ == "__main__":
    main()
