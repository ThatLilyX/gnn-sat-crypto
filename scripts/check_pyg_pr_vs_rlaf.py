"""Check that the PyG contrib PR reproduces RLAF's original GNN layer.

Compares `LiteralClauseConv` and `from_dimacs` from the PyG PR
(ThatLilyX/pytorch_geometric, branch contrib-sat-literal-clause) against RLAF's own
`GNNLayer` (src/model/modules.py, built on torch_sparse) and `cnf_to_pyg` +
`AddNodeFeatures`, on real CRYPTO(20) HiTag2 instances.

The PR's two files are loaded straight from the PyG checkout, so this runs in the RLAF
environment (torch 2.5, PyG 2.4, torch_sparse) without installing the PR.

RLAF orders the two literals of variable v as (-v, +v); the PR orders them (+v, -v).
Swapping every pair maps one order to the other.

Run from the repo root:
    python -m scripts.check_pyg_pr_vs_rlaf --pyg ~/Coding/pytorch_geometric --num 4
"""
import argparse
import glob
import importlib.util
import os

import torch
from torch_geometric.data import Batch

from src.data.cnf import cnf_to_pyg
from src.data.transform import AddNodeFeatures
from src.model.modules import FeatureEncoder, GNNLayer

# RLAF parameter names -> PR parameter names (same tensors, different module names).
RENAME = {"cls_up": "clause_mlp", "lit_up": "literal_mlp", "cls_norm": "clause_norm", "lit_norm": "literal_norm"}


def load_module(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pyg", default=os.path.expanduser("~/Coding/pytorch_geometric"))
    parser.add_argument("--num", type=int, default=4, help="number of CRYPTO(20) instances")
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--channels", type=int, default=64)
    args = parser.parse_args()

    contrib = os.path.join(args.pyg, "torch_geometric", "contrib")
    cnf = load_module("pr_cnf", os.path.join(contrib, "utils", "cnf.py"))
    conv_mod = load_module("pr_conv", os.path.join(contrib, "nn", "conv", "literal_clause_conv.py"))

    files = sorted(glob.glob("data/paper/test20/*.cnf"))[: args.num]
    assert files, "no CNFs in data/paper/test20/"
    ours = Batch.from_data_list([cnf.from_dimacs(f) for f in files])
    theirs = []
    for f in files:
        clauses, num_vars = cnf.parse_dimacs(open(f).read())
        theirs.append(AddNodeFeatures()(cnf_to_pyg(clauses, num_var=num_vars)))
    theirs = Batch.from_data_list(theirs)

    swap = torch.arange(ours["literal"].num_nodes).view(-1, 2).flip(1).reshape(-1)
    assert torch.allclose(ours["literal"].x[swap], theirs["lit"].x), "literal features differ"
    assert torch.allclose(ours["clause"].x, theirs["cls"].x), "clause features differ"
    print(f"graphs: identical degree features on {len(files)} instances, "
          f"{ours['clause'].num_nodes} clauses, {ours['literal'].num_nodes} literals")

    torch.manual_seed(0)
    encoder = FeatureEncoder(1, args.channels).eval()
    with torch.no_grad():
        h_lit, h_cls = encoder(theirs["lit"].x), encoder(theirs["cls"].x)
        a_lit, a_cls = h_lit[swap], h_cls  # the same start, in the PR's literal order
        edge_index = ours["literal", "in", "clause"].edge_index
        for _ in range(args.layers):
            rlaf = GNNLayer(args.channels, aggr="mean").eval()
            conv = conv_mod.LiteralClauseConv(args.channels, aggr="mean").eval()
            state = {}
            for key, value in rlaf.state_dict().items():
                for old, new in RENAME.items():
                    key = key.replace(old, new)
                state[key] = value
            conv.load_state_dict(state)  # strict: fails on any missing or extra parameter
            h_lit, h_cls = rlaf(h_lit, h_cls, theirs)
            a_lit, a_cls = conv(a_lit, a_cls, edge_index)
    diff_lit = (a_lit[swap] - h_lit).abs().max().item()
    diff_cls = (a_cls - h_cls).abs().max().item()
    print(f"layers: {args.layers} stacked layers with RLAF's weights, max |diff| "
          f"literals {diff_lit:.1e}, clauses {diff_cls:.1e}")
    assert max(diff_lit, diff_cls) < 1e-5


if __name__ == "__main__":
    main()
