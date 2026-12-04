"""Upper-bound check for the supervised track: guide Glucose with the TRUE UNSAT-core labels.

If even perfect core predictions don't beat random weights, training a GNN to predict the core is pointless.
Weights: w = 1 + alpha * core (paper Eq. 21 with p_core = the label); polarity = Glucose default (p = 0).
"+tb" variants multiply by LogNormal(0, 0.01) noise to break ties inside the core / non-core classes
(Glucose otherwise breaks ties by variable index, which is a bad order on Grain-of-Salt numbering).
Run from the repo root after scripts/gen_core_labels.py:
    python scripts/oracle_core_weights.py "data/paper/test20/*.cnf" --out logs/oracle_core_test20.csv
"""
import argparse, glob, os, sys
from multiprocessing import Pool
import numpy as np
import pandas as pd
from pysat.formula import CNF

sys.path.insert(0, os.getcwd())
from src.solving.solver import solve_cnf  # noqa: E402

PARAMS = {"cpu-lim": 36000, "rnd-freq": 0.0, "K": 0.1}  # as in configs/config_eval_*.yaml
SEEDS = 3


def configs(core: np.ndarray, n: int):
    """Yield (name, var_params) pairs; var_params columns are [polarity, weight]."""
    p0 = np.zeros(n)
    yield "plain", None
    for s in range(SEEDS):
        yield f"random#{s}", np.stack([p0, np.random.default_rng(s).lognormal(0.0, 0.1, n)], 1)
    for a in [0.01, 0.1, 1.0]:
        yield f"oracle a={a}", np.stack([p0, 1 + a * core], 1)
        for s in range(SEEDS):
            tb = np.random.default_rng(100 + s).lognormal(0.0, 0.01, n)
            yield f"oracle a={a}+tb#{s}", np.stack([p0, (1 + a * core) * tb], 1)
    for s in range(SEEDS):  # sanity check: core variables pushed LAST should hurt
        tb = np.random.default_rng(100 + s).lognormal(0.0, 0.01, n)
        yield f"anti-oracle a=0.1+tb#{s}", np.stack([p0, (1 + 0.1 * (1 - core)) * tb], 1)


def run_file(path: str) -> list[dict]:
    """Run every configuration on one CNF and return one row per run."""
    cnf = CNF(from_file=path)
    core = np.load(path + ".core_vars.npy")
    rows = []
    for name, vp in configs(core, cnf.nv):
        s = solve_cnf(cnf.clauses, vp, seed=1, solver="glucose", **PARAMS)
        rows.append(dict(file=os.path.basename(path), config=name, decisions=s["decisions"], cpu=s["CPU time"]))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pattern")
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    files = sorted(glob.glob(a.pattern))
    with Pool(a.workers) as pool:
        df = pd.DataFrame([r for rows in pool.map(run_file, files) for r in rows])
    df.to_csv(a.out, index=False)
    df["group"] = df.config.str.replace(r"#\d+$", "", regex=True)
    per = df.groupby(["file", "group"]).decisions.mean().unstack()  # average seeds within an instance
    ratio = per.div(per["plain"], axis=0)
    out = pd.DataFrame({"median ratio vs plain": ratio.median(), "mean ratio": ratio.mean(),
                        "median decisions": per.median()}).sort_values("median ratio vs plain")
    print(f"{len(files)} instances\n" + out.round(3).to_string())
    print("\nfraction of instances where config beats random (fewer decisions):")
    print((per.lt(per["random"], axis=0)).mean().round(2).to_string())


if __name__ == "__main__":
    main()
