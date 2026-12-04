"""Check that coretask's plain-PyG code reproduces RLAF's original code (which uses torch_sparse) exactly.

Run from the repo root:  python -m pytest tests/test_layers.py -q
Needs the CRYPTO test instances in data/paper/test20/ and RLAF's dependencies (torch_sparse) installed.
"""
import glob

import pytest
import torch
from pysat.formula import CNF
from torch_geometric.data import Batch

from coretask.data import cnf_to_graph, find_xors
from coretask.layers import FeatureEncoder, GINLayer, MeanLayer
from src.data.cnf import cnf_to_pyg
from src.data.transform import AddNodeFeatures
from src.model.modules import FeatureEncoder as RlafEncoder, GINLayer as RlafGIN, GNNLayer as RlafLayer
from tools.count_xors import find_xors as rlaf_find_xors

FILES = sorted(glob.glob("data/paper/test20/*.cnf"))[:8]
CHANNELS = 64


@pytest.fixture(scope="module")
def instances():
    assert FILES, "no CNFs in data/paper/test20/"
    return [CNF(from_file=f) for f in FILES]


def rlaf_graph(cnf):
    return AddNodeFeatures()(cnf_to_pyg(cnf.clauses, num_var=cnf.nv))


def test_graph_matches_rlaf(instances):
    """Same edges (same order) and the same log-degree features as RLAF's cnf_to_pyg + AddNodeFeatures."""
    for cnf in instances:
        ours, theirs = cnf_to_graph(cnf.clauses, cnf.nv), rlaf_graph(cnf)
        assert torch.equal(ours["cls", "lit"].edge_index, theirs["cls", "lit"].edge_index)
        for t in ("cls", "lit"):
            assert ours[t].num_nodes == theirs[t].num_nodes
            assert torch.allclose(ours[t].x, theirs[t].x)


def test_xor_detection_matches(instances):
    for cnf in instances:
        assert sorted(find_xors(cnf.clauses)) == sorted(rlaf_find_xors(cnf.clauses))


@pytest.mark.parametrize("ours_cls,theirs_cls,kwargs", [
    (MeanLayer, RlafLayer, {"aggr": "mean"}),
    (GINLayer, RlafGIN, {}),
])
def test_layer_matches_rlaf(instances, ours_cls, theirs_cls, kwargs):
    """Load RLAF's random weights into our layer; both must give the same outputs on a batch of real graphs."""
    torch.manual_seed(0)
    theirs = theirs_cls(CHANNELS, **kwargs).eval()
    ours = ours_cls(CHANNELS).eval()
    ours.load_state_dict(theirs.state_dict())  # same parameter names: loads with no missing or extra keys
    enc_theirs = RlafEncoder(1, CHANNELS).eval()
    enc_ours = FeatureEncoder(1, CHANNELS).eval()
    enc_ours.load_state_dict(enc_theirs.state_dict())

    batch = Batch.from_data_list([rlaf_graph(c) for c in instances])
    with torch.no_grad():
        h = [enc_ours(batch["lit"].x), enc_ours(batch["cls"].x)]
        g = [enc_theirs(batch["lit"].x), enc_theirs(batch["cls"].x)]
        assert torch.allclose(h[0], g[0]) and torch.allclose(h[1], g[1])
        for _ in range(4):  # several layers deep, so small differences would compound
            h = ours(h[0], h[1], batch)
            g = theirs(g[0], g[1], batch)
    for a, b in zip(h, g):
        assert torch.allclose(a, b, atol=1e-5), f"max abs diff {(a - b).abs().max().item():.2e}"
