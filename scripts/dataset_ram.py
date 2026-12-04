"""RSS per CNF of RLAF's DimacsCNFDataset with and without the pysat clause lists (keep_clauses=True is the
upstream behaviour; train_rlaf.py on branch `variants` uses keep_clauses=False), on the first --num paper-scale
CRYPTO(22) training instances, with the transform train_rlaf.py uses. Each mode runs in a fresh process.

Run from RLAF/:  python scripts/dataset_ram.py "data/paper/train22/*.cnf" --num 2000
"""
import argparse
import glob
import os
import subprocess
import sys
import time


def measure(pattern: str, num: int, keep: bool):
    import psutil
    sys.path.insert(0, os.getcwd())
    from src.data.dataset import DimacsCNFDataset
    from src.data.transform import AddNodeFeatures

    files = sorted(glob.glob(pattern))[:num]
    tmp = os.path.join(os.environ.get("TMPDIR", "/tmp"), f"dataset_ram_{os.getpid()}")
    os.makedirs(tmp)
    for f in files:
        os.symlink(os.path.abspath(f), os.path.join(tmp, os.path.basename(f)))
    proc = psutil.Process()
    base = proc.memory_info().rss
    t0 = time.perf_counter()
    ds = DimacsCNFDataset(f"{tmp}/*.cnf", transform=AddNodeFeatures(), keep_clauses=keep)
    dt = time.perf_counter() - t0
    per_cnf = (proc.memory_info().rss - base) / len(ds)
    print(f"keep_clauses={keep}: {len(ds)} CNFs, +{per_cnf / 1e6:.2f} MB RSS per CNF, {dt / len(ds) * 1e3:.1f} ms "
          f"per CNF to load -> about {per_cnf * 20000 / 1e9:.0f} GB and {dt / len(ds) * 20000 / 60:.1f} min "
          f"for 20,000 CNFs", flush=True)
    for f in os.listdir(tmp):
        os.remove(os.path.join(tmp, f))
    os.rmdir(tmp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pattern")
    ap.add_argument("--num", type=int, default=2000)
    ap.add_argument("--mode", choices=["keep", "drop"])
    args = ap.parse_args()
    if args.mode:
        measure(args.pattern, args.num, keep=(args.mode == "keep"))
        return
    for mode in ["keep", "drop"]:
        subprocess.run([sys.executable, __file__, args.pattern, "--num", str(args.num), "--mode", mode], check=True)


if __name__ == "__main__":
    main()
