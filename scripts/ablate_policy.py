"""Split a checkpoint's mode policy into its polarity part and its weight part (plus the same split for
a random untrained-policy sample). Run from RLAF/:
    python scripts/ablate_policy.py runs/<model>/iter=1.pt "data/smoke/test20/*.cnf"
"""
import os, sys
import numpy as np
import torch
from torch_geometric.loader import DataLoader
sys.path.insert(0, os.getcwd())
from src.data.dataset import DimacsCNFDataset
from src.model.model import load_checkpoint
from src.policy.evaluate import sample_var_params
from src.solving.solver import solve_cnf

ckpt, pattern = sys.argv[1], sys.argv[2]
model, transform, cfg = load_checkpoint(ckpt)
ds = DimacsCNFDataset(path=pattern, transform=transform)
data_list = sample_var_params(model, DataLoader(ds, batch_size=200), num_samples=1, use_mode=True, scale_sigma=0.1)
P = {"cpu-lim": 36000, "rnd-freq": 0.0, "K": 0.1}
rows = {"plain": [], "policy (p,w)": [], "policy p, w=1": [], "p=0, policy w": [],
        "random p, w=1 (x5)": [], "p=0, random w (x5)": []}
for d in data_list:
    cnf = ds.cnf_list[d.cnf_id.item()]
    vp = d["var"].var_params[:, 0].numpy()  # [num_vars, 2] = (polarity, weight)
    n = vp.shape[0]
    run = lambda v: solve_cnf(cnf.clauses, v, seed=1, solver="glucose", **P)["decisions"]
    rows["plain"].append(run(None))
    rows["policy (p,w)"].append(run(vp))
    rows["policy p, w=1"].append(run(np.stack([vp[:, 0], np.ones(n)], 1)))
    rows["p=0, policy w"].append(run(np.stack([np.zeros(n), vp[:, 1]], 1)))
    rows["random p, w=1 (x5)"].append(np.mean([run(np.stack([np.random.default_rng(s).integers(0, 2, n), np.ones(n)], 1)) for s in range(5)]))
    rows["p=0, random w (x5)"].append(np.mean([run(np.stack([np.zeros(n), np.random.default_rng(s).lognormal(0, 0.1, n)], 1)) for s in range(5)]))
    print(f"  {os.path.basename(ds.id_to_file[d.cnf_id.item()])}: share p=1 {vp[:, 0].mean():.2f}, w range [{vp[:, 1].min():.3f}, {vp[:, 1].max():.3f}]")
plain = np.array(rows["plain"], float)
print("\n| config | mean decisions | vs plain (mean per-instance ratio) |\n|---|---|---|")
for k, v in rows.items():
    v = np.array(v, float)
    print(f"| {k} | {v.mean():,.0f} | {np.mean(v / plain):.2f}x |")
