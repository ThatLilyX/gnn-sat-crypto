"""Benchmark the non-GNN-training parts of one GRPO iteration at the paper's scale (N=100, M=40),
using RLAF's own functions: dataset loading, policy sampling (GNN forward) and the solver phase
(compute_solver_stats -> joblib -> guided Glucose subprocesses) for several worker counts.

Run from RLAF/:  python scripts/bench_iteration.py "data/smoke/train22_100/*.cnf" --workers 4 8 12 16
"""
import argparse
import os
import sys
import time

import numpy as np
import psutil
import torch
from omegaconf import OmegaConf
from torch_geometric.loader import DataLoader

sys.path.insert(0, os.getcwd())
from src.data.dataset import DimacsCNFDataset  # noqa: E402
from src.data.transform import AddNodeFeatures  # noqa: E402
from src.model.model import init_model  # noqa: E402
from src.policy.evaluate import sample_var_params, compute_solver_stats  # noqa: E402

PARAMS = {"solver": "glucose", "cpu-lim": 60, "rnd-freq": 0.0, "K": 0.1}


def rss_gb():
    return psutil.Process().memory_info().rss / 1024 ** 3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pattern")
    ap.add_argument("--samples", type=int, default=40)
    ap.add_argument("--workers", type=int, nargs="+", default=[12])
    args = ap.parse_args()
    torch.manual_seed(0)

    cfg = OmegaConf.load("configs/config_train_rlaf.yaml")
    transform = AddNodeFeatures()
    model = init_model(cfg, transform)

    r0, t0 = rss_gb(), time.perf_counter()
    ds = DimacsCNFDataset(path=args.pattern, transform=transform)
    t_load, r_load = time.perf_counter() - t0, rss_gb() - r0
    n = len(ds)
    edges = np.mean([d["cls", "lit"].edge_index.shape[1] for d in ds.data_list])
    print(f"dataset: {n} CNFs, mean {edges:,.0f} literal-clause edges; load+convert {t_load:.1f}s "
          f"({1e3 * t_load / n:.0f} ms/CNF); RSS +{r_load:.2f} GB ({1e3 * r_load / n:.1f} MB/CNF)")

    loader = DataLoader(ds, batch_size=20, shuffle=False)
    t0 = time.perf_counter()
    data_list = sample_var_params(model=model, loader=loader, num_samples=args.samples, device="cpu",
                                  scale_sigma=0.1)
    t_sample = time.perf_counter() - t0
    print(f"policy sampling (GNN forward, CPU, {n} graphs x M={args.samples}): {t_sample:.1f}s")

    for w in args.workers:
        t0 = time.perf_counter()
        stats = compute_solver_stats(dataset=ds, data_list=data_list, num_workers=w, **PARAMS)
        dt = time.perf_counter() - t0
        calls = len(stats)
        print(f"solver phase: workers={w:2d} calls={calls} wall={dt:.1f}s -> {calls / dt:.1f} calls/s, "
              f"{w * dt / calls * 1e3:.0f} worker-ms/call; glucose CPU mean {stats['CPU time'].mean() * 1e3:.0f} ms, "
              f"decisions mean {stats['decisions'].mean():,.0f}, timeouts/unknown "
              f"{int((stats.get('Result') != 'UNSATISFIABLE').sum())}")


if __name__ == "__main__":
    main()
