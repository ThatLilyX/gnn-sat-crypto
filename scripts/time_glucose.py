"""Time plain (and randomly-weighted) Glucose calls exactly the way RLAF makes them.

Run from the RLAF/ directory (solver paths in src/solving/solver.py are relative):
    cd RLAF && python scripts/time_glucose.py "data/smoke/probe22/*.cnf" [--weighted] [--jobs 1 8 12 16]

Per-call wall time includes the subprocess launch + DIMACS serialisation, like training does.
"""
import argparse
import glob
import os
import sys
import time

import numpy as np
from joblib import Parallel, delayed
from pysat.formula import CNF

sys.path.insert(0, os.getcwd())
from src.solving.solver import solve_cnf  # noqa: E402

PARAMS = {"cpu-lim": 60, "rnd-freq": 0.0, "K": 0.1}  # config_train_rlaf.yaml solver.params


def one_call(clauses, nv, weighted, seed):
    var_params = None
    if weighted:
        rng = np.random.default_rng(seed)
        # same shape as the policy's samples: [num_vars, 2] = (polarity in {0,1}, weight > 0)
        # weights ~ LogNormal(0, 0.1): what an untrained policy (zero-init output layer) samples
        var_params = np.stack([rng.integers(0, 2, nv), rng.lognormal(0.0, 0.1, nv)], axis=1)
    t0 = time.perf_counter()
    stats = solve_cnf(clauses, var_params, seed=1, solver="glucose", **PARAMS)
    stats["wall"] = time.perf_counter() - t0
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pattern")
    ap.add_argument("--weighted", action="store_true")
    ap.add_argument("--jobs", type=int, nargs="*", default=[1])
    ap.add_argument("--repeat", type=int, default=1, help="calls per CNF (throughput runs)")
    args = ap.parse_args()

    files = sorted(glob.glob(args.pattern))
    cnfs = [CNF(from_file=f) for f in files]
    print(f"{len(files)} CNFs from {args.pattern}; vars mean {np.mean([c.nv for c in cnfs]):.0f}, "
          f"clauses mean {np.mean([len(c.clauses) for c in cnfs]):.0f}; weighted={args.weighted}")

    for jobs in args.jobs:
        tasks = [(c.clauses, c.nv, args.weighted, 1000 * r + i)
                 for r in range(args.repeat) for i, c in enumerate(cnfs)]
        t0 = time.perf_counter()
        res = Parallel(n_jobs=jobs)(delayed(one_call)(*t) for t in tasks)
        elapsed = time.perf_counter() - t0
        dec = np.array([r.get("decisions", np.nan) for r in res])
        cpu = np.array([r.get("CPU time", np.nan) for r in res])
        wall = np.array([r["wall"] for r in res])
        results = {}
        for r in res:
            results[r.get("Result", "?")] = results.get(r.get("Result", "?"), 0) + 1
        print(f"jobs={jobs:2d} calls={len(res)} elapsed={elapsed:.2f}s throughput={len(res)/elapsed:.1f} calls/s | "
              f"per-call wall mean {wall.mean():.3f}s median {np.median(wall):.3f}s max {wall.max():.3f}s | "
              f"glucose CPU mean {np.nanmean(cpu):.3f}s | decisions mean {np.nanmean(dec):,.0f} "
              f"median {np.nanmedian(dec):,.0f} | results {results}")


if __name__ == "__main__":
    main()
