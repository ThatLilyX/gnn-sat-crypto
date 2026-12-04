"""Peak memory of one GRPO training step's GNN forward + backward on a batch of 20 paper-scale CRYPTO(22) graphs
(the paper's batch size), on CPU in fp32. An upper bound for the GPU, where autocast keeps most saved activations
in fp16. Run once per aggregation, each in a fresh process:

Run from RLAF/:  python scripts/mem_train_step.py "data/paper/train22/*.cnf" --aggr mean
"""
import argparse
import glob
import os
import sys
import threading
import time

import psutil
import torch
from hydra import compose, initialize
from torch_geometric.loader import DataLoader

sys.path.insert(0, os.getcwd())
from src.data.dataset import DimacsCNFDataset  # noqa: E402
from src.data.transform import AddNodeFeatures  # noqa: E402
from src.model.model import init_model  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pattern")
    ap.add_argument("--aggr", default="mean", choices=["mean", "gin"])
    ap.add_argument("--batch", type=int, default=20)
    args = ap.parse_args()
    torch.manual_seed(0)

    files = sorted(glob.glob(args.pattern))[:args.batch]
    tmp = os.path.join(os.environ.get("TMPDIR", "/tmp"), f"mem_step_{os.getpid()}")
    os.makedirs(tmp)
    for f in files:
        os.symlink(os.path.abspath(f), os.path.join(tmp, os.path.basename(f)))
    ds = DimacsCNFDataset(f"{tmp}/*.cnf", transform=AddNodeFeatures(), keep_clauses=False)
    batch = next(iter(DataLoader(ds, batch_size=args.batch)))
    with initialize(version_base=None, config_path="../configs"):
        cfg = compose(config_name="config_train_rlaf",
                      overrides=["model.aggr=gin"] if args.aggr == "gin" else [])
    model = init_model(cfg, AddNodeFeatures())
    torch.nn.init.normal_(model.out_lin2.weight, std=0.01)  # non-zero output so gradients reach every layer

    proc, peak, stop = psutil.Process(), [0], threading.Event()

    def sample():
        while not stop.is_set():
            peak[0] = max(peak[0], proc.memory_info().rss)
            time.sleep(0.005)

    base = proc.memory_info().rss
    t = threading.Thread(target=sample, daemon=True)
    t.start()
    t0 = time.perf_counter()
    y = model(batch)
    (y[:, 0].sigmoid().sum() + y[:, 1].sum()).backward()
    dt = time.perf_counter() - t0
    stop.set()
    t.join()
    n_cls, n_lit = batch["cls"].num_nodes, batch["lit"].num_nodes
    print(f"aggr={args.aggr}: batch of {args.batch} graphs ({n_cls:,} clause + {n_lit:,} literal nodes, "
          f"{batch['cls', 'lit'].edge_index.shape[1]:,} edges): forward+backward {dt:.1f} s on CPU, "
          f"peak RSS +{(peak[0] - base) / 2**30:.2f} GB over the loaded model and data (fp32)")
    for f in os.listdir(tmp):
        os.remove(os.path.join(tmp, f))
    os.rmdir(tmp)


if __name__ == "__main__":
    main()
