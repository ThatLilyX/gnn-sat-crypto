"""Parse the algebraic structure out of a real Grain-of-Salt HiTag2 CNF and check it against the counts
read straight from the file, so the graph builder can trust coretask/anf.parse_anf."""
import glob
import os

import pytest

from coretask.anf import parse_anf, _parse_var_desc

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _a_cnf() -> str:
    hits = sorted(glob.glob(os.path.join(HERE, "data/paper/test10/*.cnf")))
    if not hits:
        pytest.skip("no CRYPTO(10) CNFs present")
    return hits[0]


def test_var_desc_kinds():
    assert _parse_var_desc(1, "sr[0][0]").kind == "sr"
    u = _parse_var_desc(9, "sr[0][8] (real unknown)")
    assert u.kind == "sr" and u.is_unknown and u.register == 0 and u.time == 8
    assert _parse_var_desc(105, "f[0][0]").kind == "filter"
    assert _parse_var_desc(200, "output[3]").kind == "output" and _parse_var_desc(200, "output[3]").index == 3
    lc = _parse_var_desc(441, "sr[0][4]+sr[0][5]+sr[0][8]+sr[0][18]+sr[0][24]+sr[0][25]")
    assert lc.kind == "lincomb" and len(lc.factors) == 6 and (0, 18) in lc.factors
    xc = _parse_var_desc(442, "cut-xor-var+sr[0][32]+sr[0][43]+sr[0][44]+sr[0][45]+sr[0][49]")
    assert xc.kind == "xorcut" and len(xc.factors) == 5


def test_parse_real_instance_matches_header():
    a = parse_anf(_a_cnf())
    # every variable in 1..n_vars is described, and the clause count matches the p line
    assert len(a.vars) == a.n_vars
    assert len(a.clauses) == a.n_clauses
    # HiTag2 has a 48-bit secret; the generator marks exactly those as real unknowns
    assert len(a.real_unknowns) == 48
    # the kinds partition the variables
    kinds = {}
    for info in a.vars.values():
        kinds[info.kind] = kinds.get(info.kind, 0) + 1
    assert sum(kinds.values()) == a.n_vars
    assert kinds.get("filter", 0) > 0 and kinds.get("output", 0) > 0
    # var 1 is the first state bit
    assert a.vars[1].kind == "sr" and a.vars[1].register == 0 and a.vars[1].time == 0


def test_clauses_group_consistently():
    a = parse_anf(_a_cnf())
    # Grain-of-Salt prints one leading help-bit clause before its first "c group" line, so a tiny
    # number of clauses are ungrouped; every other clause belongs to exactly one equation group.
    ungrouped = [i for i, (gid, _) in enumerate(a.clauses) if gid is None]
    assert len(ungrouped) <= 2 and ungrouped == list(range(len(ungrouped)))  # only leading ones
    grouped = sum(len(g.clauses) for g in a.groups.values())
    assert grouped + len(ungrouped) == a.n_clauses
    # an output relation is among the equation groups
    assert any(g.label.startswith("output[") for g in a.groups.values())


def test_lincomb_and_xorcut_factors_are_state_bits():
    a = parse_anf(_a_cnf())
    for info in a.vars.values():
        if info.kind in ("lincomb", "xorcut"):
            assert info.factors, f"var {info.var} ({info.kind}) has no state-bit factors"


def test_anf_graph_and_forward():
    """The ANF graph attaches to the literal-clause graph, and the anf model runs on a batch of two."""
    import torch
    from torch_geometric.loader import DataLoader
    from coretask.data import load_instance, ANF_ROLE_DIM, ANF_EQN_DIM
    from coretask.models import CoreGNN, MODELS

    assert "anf" in MODELS
    files = sorted(glob.glob(os.path.join(HERE, "data/paper/test10/*.cnf")))[:2]
    if len(files) < 2:
        pytest.skip("need two CRYPTO(10) CNFs")
    graphs = [load_instance(f, with_pe=False, with_xor=False, with_anf=True) for f in files]
    g0 = graphs[0]
    assert g0["lit"].anf.shape == (2 * g0["var"].num_nodes, ANF_ROLE_DIM)
    assert g0["eqn"].x.shape[1] == ANF_EQN_DIM and g0["eqn"].num_nodes > 0
    assert g0["eqn", "lit"].edge_index.shape[0] == 2
    # the real-unknown flag (column 5) is set for exactly the 48 secret bits, on both of each one's literals
    assert int(g0["lit"].anf[:, 5].sum().item()) == 2 * 48

    model = CoreGNN("anf", channels=32, num_layers=2).eval()
    batch = next(iter(DataLoader(graphs, batch_size=2)))
    with torch.no_grad():
        out = model(batch)
    assert out.shape[0] == sum(g["var"].num_nodes for g in graphs)
    assert torch.isfinite(out).all()
