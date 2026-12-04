"""Per-call cost of the guided Glucose with vs without the leftover `printf("%f\n", weight)` in
core/Dimacs.h (one stdout line per variable), measured through RLAF's own solve_cnf. Plain Glucose with
the same search (all weights 1, default polarity => identical decisions) gives the guided solver's total
overhead. Binaries are interleaved per call to cancel drift.

Run from RLAF/:
    python scripts/printf_overhead.py <noprint_glucose_static> "data/smoke/train22/*.cnf" --reps 5
"""
import argparse
import glob
import os
import sys
import time

import numpy as np
from pysat.formula import CNF

sys.path.insert(0, os.getcwd())
import src.solving.solver as S  # noqa: E402

PARAMS = {"cpu-lim": 60, "rnd-freq": 0.0, "K": 0.1}


def call(clauses, vp, weighted_bin):
    S.SOLVER_BIN_PATHS["glucose_weighted"] = weighted_bin
    t0 = time.perf_counter()
    s = S.solve_cnf(clauses, vp, seed=1, solver="glucose", **PARAMS)
    return time.perf_counter() - t0, s["CPU time"], s["decisions"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("noprint_bin")
    ap.add_argument("pattern")
    ap.add_argument("--reps", type=int, default=5)
    args = ap.parse_args()
    orig = S.SOLVER_BIN_PATHS["glucose_weighted"]
    cnfs = [CNF(from_file=f) for f in sorted(glob.glob(args.pattern))]
    for mode in ["w=1,p=0 (same search as plain)", "random p, w~LogNormal(0,0.1)"]:
        res = {"plain": [], "guided (with printf)": [], "guided (printf removed)": []}
        for r in range(args.reps):
            for i, c in enumerate(cnfs):
                n = c.nv
                if mode.startswith("w=1"):
                    vp = np.stack([np.zeros(n), np.ones(n)], 1)
                else:
                    rng = np.random.default_rng(1000 * r + i)
                    vp = np.stack([rng.integers(0, 2, n), rng.lognormal(0.0, 0.1, n)], 1)
                if mode.startswith("w=1"):
                    res["plain"].append(call(c.clauses, None, orig))
                res["guided (with printf)"].append(call(c.clauses, vp, orig))
                res["guided (printf removed)"].append(call(c.clauses, vp, args.noprint_bin))
        print(f"\n{len(cnfs)} CNFs x {args.reps} reps, {mode}")
        print("| binary | mean wall per call (ms) | mean Glucose CPU (ms) | mean decisions |\n|---|---|---|---|")
        for k, v in res.items():
            if v:
                v = np.array(v)
                print(f"| {k} | {1e3 * v[:, 0].mean():.1f} | {1e3 * v[:, 1].mean():.1f} | {v[:, 2].mean():,.0f} |")


if __name__ == "__main__":
    main()
