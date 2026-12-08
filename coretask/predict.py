"""Core probabilities from trained models for any CNF set, for the solver evaluation (eval_harness.py core=...).

    python -m coretask.predict --split val22 --runs runs/core/*_s*
    python -m coretask.predict --split test10 --pattern 'data/paper/test10/*.cnf' --runs runs/core/mean_s0

For every run directory, loads best.pt with the architecture in its metrics.json and writes
<run>/preds_<split>.npz (one array of per-variable probabilities per CNF basename). If the CNFs have core labels,
AUROC and AP go to <run>/metrics_<split>.json; the harder test sets (CRYPTO(18) to (10)) have none, which is fine:
the solver needs only the probabilities. Graphs are cached in data/core_cache/<split>.pt. Existing outputs are
skipped unless --force.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch
from torch_geometric.loader import DataLoader
from torchmetrics.functional import auroc, average_precision

from coretask.data import build_split
from coretask.models import CoreGNN


@torch.no_grad()
def predict(model: CoreGNN, loader: DataLoader, device: str) -> tuple[dict[str, np.ndarray], dict | None]:
    """Per-file probabilities, and AUROC / AP over all variables when the graphs carry labels."""
    model.eval()
    per_file, logits, ys = {}, [], []
    for batch in loader:
        batch = batch.to(device)
        out = model(batch).float().cpu()
        prob = torch.sigmoid(out).numpy()
        ptr = batch["var"].ptr.cpu().numpy()
        per_file.update({f: prob[ptr[i]:ptr[i + 1]] for i, f in enumerate(batch.file)})
        if "y" in batch["var"]:
            logits.append(out)
            ys.append(batch["var"].y.cpu())
    if not ys:
        return per_file, None
    logit, y = torch.cat(logits), torch.cat(ys).int()
    metrics = {"auroc": auroc(logit, y, task="binary").item(), "ap": average_precision(logit, y, task="binary").item(),
               "core_frac": y.float().mean().item(), "files": len(per_file)}
    return per_file, metrics


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, help="name for the outputs, e.g. val22 or test10")
    ap.add_argument("--pattern", default=None, help="CNF glob (default: data/paper/<split>/*.cnf)")
    ap.add_argument("--runs", nargs="+", required=True, help="run directories with best.pt and metrics.json")
    ap.add_argument("--cache", default="data/core_cache")
    ap.add_argument("--workers", type=int, default=12, help="processes for building the graphs")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--anf", action="store_true",
                    help="build the algebraic graph (equation nodes + role features) for the anf model; "
                         "all --runs must then be anf models")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    suffix = "_anf" if args.anf else ""
    graphs = build_split(args.pattern or f"data/paper/{args.split}/*.cnf",
                         f"{args.cache}/{args.split}{suffix}.pt", 0, args.workers,
                         with_pe=not args.anf, with_xor=not args.anf, with_anf=args.anf)
    for run_dir in args.runs:
        out = f"{run_dir}/preds_{args.split}.npz"
        if os.path.exists(out) and not args.force:
            print(f"{out} exists, skipping")
            continue
        run_args = json.load(open(f"{run_dir}/metrics.json"))["args"]
        model = CoreGNN(run_args["model"], run_args["channels"], run_args["layers"]).to(device)
        model.load_state_dict(torch.load(f"{run_dir}/best.pt", map_location=device, weights_only=True))
        # The training batch size, in the same file order: RNI's evaluation noise is drawn once per batch, so
        # this is what makes its predictions match the ones coretask/train.py saved.
        loader = DataLoader(graphs, batch_size=run_args["batch"])
        per_file, metrics = predict(model, loader, device)
        np.savez_compressed(out, **per_file)
        line = f"{run_dir}: {len(per_file)} files -> {out}"
        if metrics is not None:
            json.dump(metrics, open(f"{run_dir}/metrics_{args.split}.json", "w"), indent=1)
            line += f"  AUROC {metrics['auroc']:.4f}  AP {metrics['ap']:.4f}"
        print(line, flush=True)


if __name__ == "__main__":
    main()
