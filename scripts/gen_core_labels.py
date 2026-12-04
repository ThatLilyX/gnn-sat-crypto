"""Compute UNSAT-core variable labels (CaDiCaL proof -> drat-trim core) for CNF files, in parallel.

Labels are cached next to each CNF as <file>.core_vars.npy (what LabeledDataset reads), and a per-file
summary CSV is written. Run from the repo root:
    python scripts/gen_core_labels.py "data/paper/train22/*.cnf" --num 4000 --out logs/core_labels_train22.csv
"""
import argparse, glob, os, sys, time
from multiprocessing import Pool
import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
from src.solving.core import get_core_vars


def label(path: str) -> dict:
    """Label one CNF; return its core statistics (or the error)."""
    t = time.time()
    try:
        core = get_core_vars(path, cache=True, keep_aux_files=False)
        return dict(file=os.path.basename(path), n_vars=len(core), n_core=int(core.sum()),
                    frac=float(core.mean()), sec=time.time() - t, error="")
    except Exception as e:  # keep going; report failures in the CSV
        return dict(file=os.path.basename(path), n_vars=0, n_core=0, frac=np.nan, sec=time.time() - t, error=str(e))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pattern")
    ap.add_argument("--num", type=int, default=0, help="first N files in sorted order (0 = all)")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    files = sorted(glob.glob(a.pattern))
    files = files[: a.num] if a.num else files
    t = time.time()
    with Pool(a.workers) as pool:
        rows = pool.map(label, files, chunksize=8)
    df = pd.DataFrame(rows)
    df.to_csv(a.out, index=False)
    ok = df[df.error == ""]
    print(f"{len(ok)}/{len(df)} labelled in {time.time() - t:.1f} s with {a.workers} workers; {len(df) - len(ok)} errors")
    print(ok[["n_vars", "n_core", "frac", "sec"]].describe().round(3).to_string())


if __name__ == "__main__":
    main()
