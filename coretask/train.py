"""Train one model on UNSAT-core prediction and report AUROC / average precision.

Run from the repo root (labels from scripts/gen_core_labels.py must exist):
    python -m coretask.train --model gin --seed 0
    python -m coretask.train --model mean --seed 0 --channels 64 --layers 4 --train-n 200 --epochs 2   # quick check

Writes runs/core/<model>_s<seed>/: best.pt (best validation AP), metrics.json (val per epoch + test),
and preds_test20.npz (per-variable core probability for every test instance, for the solver evaluation).

Resumable: after every epoch the full training state goes to last.pt, and a rerun with the same arguments
continues from it, so a preempted spot GPU loses at most one epoch. A run whose metrics.json exists is
skipped.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch_geometric.loader import DataLoader
from torchmetrics.functional import auroc, average_precision

from coretask.data import build_split
from coretask.models import MODELS, CoreGNN

SPLITS = {  # name -> (CNF pattern, number of files; 0 = all)
    "train22": ("data/paper/train22/*.cnf", 4000),
    "val22": ("data/paper/val22/*.cnf", 0),
    "test20": ("data/paper/test20/*.cnf", 0),
}


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def evaluate(model: CoreGNN, loader: DataLoader, device: str) -> tuple[dict, list[tuple[str, np.ndarray]]]:
    """Loss, AUROC and AP over all variables of all formulas, plus per-formula probabilities."""
    model.eval()
    logits, ys, per_file = [], [], []
    for batch in loader:
        batch = batch.to(device)
        out = model(batch).float().cpu()
        logits.append(out)
        ys.append(batch["var"].y.cpu())
        prob = torch.sigmoid(out).numpy()
        ptr = batch["var"].ptr.cpu().numpy()
        per_file += [(f, prob[ptr[i]:ptr[i + 1]]) for i, f in enumerate(batch.file)]
    logit, y = torch.cat(logits), torch.cat(ys)
    metrics = {
        "loss": F.binary_cross_entropy_with_logits(logit, y).item(),
        "auroc": auroc(logit, y.int(), task="binary").item(),
        "ap": average_precision(logit, y.int(), task="binary").item(),
        "core_frac": y.mean().item(),  # AP of a random ranking
    }
    return metrics, per_file


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=MODELS, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--channels", type=int, default=128)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--train-n", type=int, default=0, help="use only the first N training graphs (0 = all)")
    ap.add_argument("--cache", default="data/core_cache")
    ap.add_argument("--out", default="runs/core")
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    if os.path.exists(f"{args.out}/{args.model}_s{args.seed}/metrics.json"):
        print(f"{args.model}_s{args.seed}: already finished, skipping")
        return
    seed_everything(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # The anf model needs the algebraic graph (equation nodes + role features) and not the pe/xor extras,
    # so it gets its own graph cache; the other five share the pe+xor cache.
    anf = args.model == "anf"
    suffix = "_anf" if anf else ""
    data = {s: build_split(p, f"{args.cache}/{s}{suffix}.pt", n, args.workers,
                           with_pe=not anf, with_xor=not anf, with_anf=anf)
            for s, (p, n) in SPLITS.items()}
    train = data["train22"][: args.train_n] if args.train_n else data["train22"]
    loaders = {
        "train": DataLoader(train, batch_size=args.batch, shuffle=True),
        "val": DataLoader(data["val22"], batch_size=args.batch),
        "test": DataLoader(data["test20"], batch_size=args.batch),
    }

    model = CoreGNN(args.model, args.channels, args.layers).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = args.epochs * len(loaders["train"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.05)
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler(enabled=use_amp)

    run_dir = f"{args.out}/{args.model}_s{args.seed}"
    os.makedirs(run_dir, exist_ok=True)
    log = {"args": vars(args), "params": n_params, "device": device, "epochs": []}
    best_ap, t0, start = -1.0, time.time(), 1
    last_path = f"{run_dir}/last.pt"
    if os.path.exists(last_path):
        state = torch.load(last_path, map_location=device, weights_only=False)
        assert state["args"] == vars(args), f"{last_path} was written with different arguments"
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        scaler.load_state_dict(state["scaler"])
        log, best_ap, start = state["log"], state["best_ap"], state["epoch"] + 1
        random.setstate(state["rng"]["python"])
        np.random.set_state(state["rng"]["numpy"])
        torch.set_rng_state(state["rng"]["torch"].cpu())  # map_location moved it to the GPU
        if state["rng"]["cuda"] is not None:
            torch.cuda.set_rng_state_all([s.cpu() for s in state["rng"]["cuda"]])
        t0 -= log["epochs"][-1]["minutes"] * 60
        print(f"resuming {run_dir} after epoch {state['epoch']}")
    print(f"{args.model}: {n_params:,} parameters, {len(train)} train graphs, device {device}")

    for epoch in range(start, args.epochs + 1):
        model.train()
        losses = []
        for batch in loaders["train"]:
            batch = batch.to(device)
            with torch.autocast(device_type="cuda", enabled=use_amp):
                loss = F.binary_cross_entropy_with_logits(model(batch).float(), batch["var"].y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            losses.append(loss.item())
        val, _ = evaluate(model, loaders["val"], device)
        val.update(epoch=epoch, train_loss=float(np.mean(losses)), minutes=(time.time() - t0) / 60)
        log["epochs"].append(val)
        print(f"epoch {epoch:3d}  train {val['train_loss']:.4f}  val loss {val['loss']:.4f}  "
              f"AUROC {val['auroc']:.4f}  AP {val['ap']:.4f}  ({val['minutes']:.1f} min)", flush=True)
        if val["ap"] > best_ap:
            best_ap = val["ap"]
            torch.save(model.state_dict(), f"{run_dir}/best.pt")
        rng = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
               "cuda": torch.cuda.get_rng_state_all() if device == "cuda" else None}
        state = {"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                 "scaler": scaler.state_dict(), "epoch": epoch, "best_ap": best_ap, "log": log,
                 "args": vars(args), "rng": rng}
        torch.save(state, last_path + ".tmp")
        os.replace(last_path + ".tmp", last_path)  # atomic: a preemption mid-save keeps the old last.pt

    model.load_state_dict(torch.load(f"{run_dir}/best.pt", map_location=device))
    test, per_file = evaluate(model, loaders["test"], device)
    log["test20"] = test
    log["best_val_ap"] = best_ap
    np.savez_compressed(f"{run_dir}/preds_test20.npz", **{f: p for f, p in per_file})
    with open(f"{run_dir}/metrics.json", "w") as f:
        json.dump(log, f, indent=1)
    print(f"test20: AUROC {test['auroc']:.4f}  AP {test['ap']:.4f}  (core fraction {test['core_frac']:.3f})")


if __name__ == "__main__":
    main()
