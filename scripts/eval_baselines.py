"""Solver-only baselines on a CNF set, called exactly as RLAF calls the solvers (src/solving/solver.py).

Configurations (polarity p in {0,1}: 1 = try the positive literal first; w = variable weight):
  plain        : unmodified Glucose (solvers/glucose)
  w=1,p=0      : guided Glucose, all weights 1, Glucose's default polarity -> should reproduce `plain`
  p=1,w=0.99   : guided Glucose with every polarity flipped to "true first" and uniform weights.
                 (An untrained RLAF GNN outputs one constant (rho, mu) = out_lin2.bias for all variables,
                 since only out_lin2.weight is zero-initialised; its mode polarity is 0 or 1 depending on
                 the sign of that random bias -- 0 for seed 0 -- with uniform w = exp(mu - 0.01).)
  random(xS)   : a *sample* from the untrained policy: p ~ Bernoulli(0.5), w ~ LogNormal(0, 0.1),
                 averaged over S seeds per instance

Run from RLAF/:  python scripts/eval_baselines.py "data/smoke/test20/*.cnf" --seeds 5
"""
import argparse
import glob
import os
import sys

import numpy as np
from pysat.formula import CNF

sys.path.insert(0, os.getcwd())
from src.solving.solver import solve_cnf  # noqa: E402

PARAMS = {"cpu-lim": 36000, "rnd-freq": 0.0, "K": 0.1}  # configs/config_eval_*.yaml


def run(clauses, var_params):
    s = solve_cnf(clauses, var_params, seed=1, solver="glucose", **PARAMS)
    return s["decisions"], s["CPU time"], s.get("Result")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pattern")
    ap.add_argument("--seeds", type=int, default=5)
    args = ap.parse_args()
    files = sorted(glob.glob(args.pattern))
    rows = {k: [] for k in ["plain", "w=1,p=0", "p=1,w=0.99", f"random(x{args.seeds})"]}
    for f in files:
        cnf = CNF(from_file=f)
        n = cnf.nv
        rows["plain"].append(run(cnf.clauses, None))
        rows["w=1,p=0"].append(run(cnf.clauses, np.stack([np.zeros(n), np.ones(n)], 1)))
        rows["p=1,w=0.99"].append(run(cnf.clauses, np.stack([np.ones(n), np.full(n, np.exp(-0.01))], 1)))
        rs = []
        for seed in range(args.seeds):
            rng = np.random.default_rng(seed)
            vp = np.stack([rng.integers(0, 2, n), rng.lognormal(0.0, 0.1, n)], 1)
            rs.append(run(cnf.clauses, vp))
        rows[f"random(x{args.seeds})"].append((np.mean([r[0] for r in rs]), np.mean([r[1] for r in rs]), rs[0][2]))
    plain_dec = np.array([r[0] for r in rows["plain"]])
    print(f"{len(files)} instances from {args.pattern}\n")
    print("| config | mean decisions | median decisions | mean CPU time (s) | decisions vs plain (mean of per-instance ratios) |")
    print("|---|---|---|---|---|")
    for k, v in rows.items():
        dec = np.array([r[0] for r in v])
        cpu = np.array([r[1] for r in v])
        print(f"| {k} | {dec.mean():,.0f} | {np.median(dec):,.0f} | {cpu.mean():.3f} | {np.mean(dec / plain_dec):.2f}x |")
    same = all(a[0] == b[0] for a, b in zip(rows["plain"], rows["w=1,p=0"]))
    print(f"\nw=1,p=0 reproduces plain Glucose decisions on every instance: {same}")


if __name__ == "__main__":
    main()
