"""Data for the UNSAT-core prediction task: CNF file -> PyG HeteroData with labels and optional extras.

Graph (RLAF's literal-clause graph, Selsam et al. 2019):
  * node types "lit" (2 per variable, interleaved: index 2(v-1) is -v, 2(v-1)+1 is +v) and "cls" (1 per clause);
  * edges ("cls", "lit") when the literal occurs in the clause; the x <-> -x pairing is implicit in the
    interleaved order and used by the layers (flip_lit_emb);
  * node features: log(1 + degree), RLAF's only feature.
Extras, computed once and cached:
  * "var".y          : 1 if the variable is in the UNSAT core (CaDiCaL proof -> drat-trim core), else 0;
  * "lit".pe         : Laplacian positional encoding of the literal graph (for the GPS model);
  * "xor" nodes      : one per XOR constraint fully encoded in the CNF, linked to both literals of each of its
                       variables, with features [log(1 + size), right-hand side] (for the XOR-aware model).
"""
from __future__ import annotations

import glob
import math
import os
from functools import partial
from multiprocessing import Pool

import numpy as np
import torch
from pysat.formula import CNF
from torch_geometric.data import HeteroData

from torch_geometric.utils import coalesce, degree

PE_DIM = 16          # number of Laplacian eigenvectors kept
MIN_CORE_VARS = 7    # instances with a smaller core are degenerate (4 of 4,000 training instances)

# ANF (algebraic) graph, for the "anf" model (coretask/anf.py recovers the structure from the CNF comments):
ANF_ROLE_DIM = 7     # per variable: [is_sr, is_filter, is_output, is_lincomb, is_xorcut, is_real_unknown, clock]
ANF_EQN_DIM = 7      # per equation group: one-hot [sr-feedback, filter, output, help, other] + [log clauses, log vars]
_ANF_KIND = {"sr": 0, "filter": 1, "output": 2, "lincomb": 3, "xorcut": 4}
_ANF_EQN_CAT = {"sr": 0, "f": 1, "output": 2, "help": 3}  # label's first token -> one-hot slot; else "other" (4)


def cnf_to_graph(clauses: list[list[int]], num_var: int) -> HeteroData:
    """Literal-clause graph of a CNF (as RLAF's cnf_to_pyg + AddNodeFeatures build it).

    Literal v > 0 gets index 2(v-1)+1 and -v gets 2(v-1). Features are log(1 + degree) for both node types.
    """
    lits = np.concatenate([np.asarray(c) for c in clauses])
    cls = np.repeat(np.arange(len(clauses)), [len(c) for c in clauses])
    lit_idx = 2 * (np.abs(lits) - 1) + (lits > 0)
    edge_index = coalesce(torch.tensor(np.stack([cls, lit_idx]), dtype=torch.long))  # sorted, duplicates removed
    data = HeteroData()
    data["cls"].num_nodes, data["lit"].num_nodes = len(clauses), 2 * num_var
    data["cls", "lit"].edge_index = edge_index
    data["cls"].x = torch.log1p(degree(edge_index[0], len(clauses))).unsqueeze(1)
    data["lit"].x = torch.log1p(degree(edge_index[1], 2 * num_var)).unsqueeze(1)
    return data


def find_xors(clauses: list[list[int]]) -> list[tuple[int, ...]]:
    """Variable sets of XORs fully encoded in the CNF (from tools/count_xors.py).

    A k-variable XOR is encoded by the 2^(k-1) clauses over exactly those variables whose number of negated
    literals has one fixed parity; group clauses by variable set and keep complete groups (k >= 2).
    """
    groups: dict[tuple[int, ...], tuple[set, set]] = {}
    for clause in clauses:
        variables = tuple(sorted(abs(l) for l in clause))
        if len(variables) < 2 or len(set(variables)) != len(variables):
            continue
        groups.setdefault(variables, (set(), set()))[sum(l < 0 for l in clause) % 2].add(tuple(sorted(clause)))
    return [v for v, by_parity in groups.items() for same in by_parity if len(same) == 2 ** (len(v) - 1)]


def find_xor_constraints(clauses: list[list[int]]) -> list[tuple[tuple[int, ...], int]]:
    """Return (variables, rhs) for every XOR  x1 ^ ... ^ xk = rhs  fully encoded by 2^(k-1) clauses.

    A clause rules out exactly one assignment of its variables, whose parity equals its number of negated
    literals (mod 2). An XOR's clauses all rule out the wrong parity, so rhs = 1 - that parity.
    """
    by_vars: dict[tuple[int, ...], list[list[int]]] = {}
    for c in clauses:
        by_vars.setdefault(tuple(sorted(abs(l) for l in c)), []).append(c)
    out = []
    for variables in find_xors(clauses):
        negs = {sum(l < 0 for l in c) % 2 for c in by_vars[variables]}
        for parity in negs:  # normally one parity; both would mean the formula is trivially UNSAT
            out.append((variables, 1 - parity))
    return out


def literal_laplacian_pe(edge_index: torch.Tensor, num_lit: int, k: int = PE_DIM) -> torch.Tensor:
    """Eigenvectors of the normalized Laplacian of the literal graph, smallest non-trivial first.

    Literal graph: two literals are adjacent if they share a clause, and x is adjacent to -x. It has about
    1,060 nodes on CRYPTO instances, so a dense eigendecomposition takes well under a second.
    """
    cls, lit = edge_index.numpy()
    num_cls = int(cls.max()) + 1
    B = np.zeros((num_cls, num_lit), dtype=np.float32)
    B[cls, lit] = 1.0
    A = (B.T @ B > 0).astype(np.float32)
    np.fill_diagonal(A, 0.0)
    idx = np.arange(0, num_lit, 2)
    A[idx, idx + 1] = A[idx + 1, idx] = 1.0
    deg = A.sum(1)
    d = np.where(deg > 0, deg ** -0.5, 0.0)
    L = np.eye(num_lit, dtype=np.float32) - d[:, None] * A * d[None, :]
    _, vecs = np.linalg.eigh(L)
    pe = vecs[:, 1:k + 1]
    if pe.shape[1] < k:
        pe = np.pad(pe, ((0, 0), (0, k - pe.shape[1])))
    return torch.from_numpy(pe.astype(np.float32))


def anf_structure(path: str, num_var: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Algebraic structure of one Grain-of-Salt CNF, from its comments (coretask/anf.parse_anf).

    Returns (lit_role, eqn_x, eqn_lit_edge):
      lit_role      [2*num_var, ANF_ROLE_DIM]  each variable's role, duplicated to its two literals;
      eqn_x         [num_eqn, ANF_EQN_DIM]      one row per equation group (sorted by group id);
      eqn_lit_edge  [2, E]                      ("eqn","lit") edges: an equation to both literals of every
                                                variable appearing in its clauses.
    """
    from coretask.anf import parse_anf
    a = parse_anf(path)
    if a.n_vars != num_var:
        raise ValueError(f"{path}: ANF dict has {a.n_vars} vars, CNF header has {num_var}")

    times = [i.time for i in a.vars.values() if i.kind in ("sr", "filter") and i.time is not None]
    tmax = max(times) if times else 1
    role = torch.zeros(num_var, ANF_ROLE_DIM)
    for v, info in a.vars.items():
        role[v - 1, _ANF_KIND[info.kind]] = 1.0
        if info.is_unknown:
            role[v - 1, 5] = 1.0
        if info.time is not None:
            role[v - 1, 6] = info.time / tmax
    lit_role = role.repeat_interleave(2, dim=0)  # literal 2(v-1) is -v, 2(v-1)+1 is +v; both take v's role

    eqn_x, src, dst = [], [], []
    for ei, (_, g) in enumerate(sorted(a.groups.items())):
        row = torch.zeros(ANF_EQN_DIM)
        row[_ANF_EQN_CAT.get(g.label.split("[")[0].split()[0], 4)] = 1.0
        vars_in = {abs(l) for ci in g.clauses for l in a.clauses[ci][1]}
        row[5] = math.log1p(len(g.clauses))
        row[6] = math.log1p(len(vars_in))
        eqn_x.append(row)
        for v in vars_in:
            src += [ei, ei]
            dst += [2 * (v - 1), 2 * (v - 1) + 1]
    eqn_x = torch.stack(eqn_x) if eqn_x else torch.zeros(0, ANF_EQN_DIM)
    edge = torch.tensor([src, dst], dtype=torch.long).reshape(2, -1)
    return lit_role, eqn_x, edge


def load_instance(path: str, with_pe: bool = True, with_xor: bool = True, with_anf: bool = False) -> HeteroData | None:
    """Build the graph for one CNF; None if its core is degenerate (fewer than MIN_CORE_VARS).

    The core labels come from <path>.core_vars.npy (scripts/gen_core_labels.py). Without that file the graph has
    no "var".y and is never dropped: enough for prediction on the unlabelled harder test sets."""
    cnf = CNF(from_file=path)
    data = cnf_to_graph(cnf.clauses, cnf.nv)
    data["var"].num_nodes = cnf.nv
    if os.path.exists(path + ".core_vars.npy"):
        core = np.load(path + ".core_vars.npy")
        if core.sum() < MIN_CORE_VARS:
            return None
        data["var"].y = torch.tensor(core, dtype=torch.float32)
    if with_pe:
        data["lit"].pe = literal_laplacian_pe(data["cls", "lit"].edge_index, data["lit"].num_nodes)
    if with_xor:
        xors = find_xor_constraints(cnf.clauses)
        src, dst = [], []
        for i, (variables, _) in enumerate(xors):
            for v in variables:
                src += [i, i]
                dst += [2 * (v - 1), 2 * (v - 1) + 1]  # both literals: an XOR does not prefer a sign
        data["xor"].num_nodes = len(xors)
        data["xor"].x = torch.tensor([[np.log1p(len(v)), rhs] for v, rhs in xors], dtype=torch.float32).reshape(-1, 2)
        data["xor", "lit"].edge_index = torch.tensor([src, dst], dtype=torch.long).reshape(2, -1)
    if with_anf:
        lit_role, eqn_x, eqn_edge = anf_structure(path, cnf.nv)
        data["lit"].anf = lit_role
        data["eqn"].num_nodes = eqn_x.shape[0]
        data["eqn"].x = eqn_x
        data["eqn", "lit"].edge_index = eqn_edge
    data.file = os.path.basename(path)
    return data


def _one_thread() -> None:
    """Pool initializer: one BLAS thread per worker (without it the parallel eigendecompositions oversubscribe
    the CPU, ~8 s per graph instead of ~0.3 s), and the file_system tensor-sharing strategy so returning graphs
    does not pass a file descriptor per tensor -- the default fd strategy exhausts a low `ulimit -n` (1024 on
    the spot VM) once many workers run beside other jobs, which hangs the Pool with 'received 0 items of
    ancdata'."""
    from threadpoolctl import threadpool_limits
    threadpool_limits(1)
    torch.multiprocessing.set_sharing_strategy("file_system")


def build_split(pattern: str, cache_path: str, num: int = 0, workers: int = 8,
                with_pe: bool = True, with_xor: bool = True, with_anf: bool = False) -> list[HeteroData]:
    """Load (or build and cache) every graph matching `pattern`; `num` keeps the first N files.

    The graph extras (pe, xor, anf) must match the model being trained; give each extra set its own cache_path."""
    if os.path.exists(cache_path):
        return torch.load(cache_path, weights_only=False)
    files = sorted(glob.glob(pattern))
    files = files[:num] if num else files
    torch.multiprocessing.set_sharing_strategy("file_system")  # main side, to match the workers (see _one_thread)
    loader = partial(load_instance, with_pe=with_pe, with_xor=with_xor, with_anf=with_anf)
    with Pool(workers, initializer=_one_thread) as pool:
        graphs = [g for g in pool.map(loader, files, chunksize=16) if g is not None]
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    torch.save(graphs, cache_path)
    print(f"{cache_path}: {len(graphs)} graphs ({len(files) - len(graphs)} degenerate dropped)")
    return graphs
