"""Colour refinement on the literal-clause graph (LCG) of CNF formulas: standard 1-WL, and a variant that mirrors
RLAF's mean-aggregation layer.

Graph and update order mirror the RLAF GNN (src/model/modules.py, GNNLayer):
  * nodes: 2n literal nodes (index 2(v-1) = -v, 2(v-1)+1 = +v, as in src/data/cnf.py) and m clause nodes;
  * edges: clause -- literal membership, plus the literal <-> negation pairing (flip_lit_emb);
  * one round = one GNN layer: clauses refine from (own colour, their literals' colours), then literals refine from
    (own colour, the negation's colour, the just-refined colours of their clauses).

--mode wl      standard 1-WL: neighbour colours as a multiset, i.e. what a sum aggregation (GIN) can see.
--mode mean    RLAF's GNNLayer with aggr=[mean]: neighbour colours as a normalised histogram (the colour
               proportions), so two neighbourhoods with the same proportions look alike whatever their size.
--init type    node type only, the textbook 1-WL start (default for --mode wl).
--init degree  RLAF's input features (src/data/transform.py, AddNodeFeatures): log(1 + number of clauses that contain
               the literal) and log(1 + clause size), i.e. the degree (default for --mode mean). These are the only
               node inputs; one encoder serves both node types, which never share an aggregation.
A node's own colour is always part of its update (RLAF concatenates h_cls / h_lit and adds a residual), so with the
degree in the colour a mean also sees the multiset: (degree, proportions) determines it.
--compare runs 1-WL (type), mean (degree) = RLAF, and mean (type) = RLAF without the degree features on every file,
and compares their stable partitions with 1-WL's (plus sum (degree) = GIN on RLAF's features, in the summary).

A variable's colour is the ordered pair (colour(-v), colour(+v)), matching h_var = cat([h_lit[0::2], h_lit[1::2]]) in
src/model/model.py. Variables in the same colour class receive identical policy distributions from any such GNN.

Run from RLAF/:
    python tools/wl_refine.py data/smoke/train22/*.cnf [--mode wl|mean] [--init type|degree] [--orbits]
    python tools/wl_refine.py data/paper/val22/*.cnf --compare --summary [--jobs 8]
"""
import argparse
import os
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import reduce
from math import gcd
from multiprocessing import Pool

from pysat.formula import CNF

VARIANTS = {  # name: (mode, init)
    "1-WL": ("wl", "type"),
    "mean": ("mean", "degree"),           # RLAF's layer on RLAF's input features
    "mean, no degree": ("mean", "type"),  # the same without the degree features
    "sum, degree": ("wl", "degree"),      # GIN on RLAF's input features
}


@dataclass
class LCG:
    n: int
    cls_lits: list  # literal indices of each clause
    lit_cls: list  # clause indices of each literal
    relevant: list  # variable occurs in >= 1 non-unit clause, i.e. the solver can branch on it


def load(path: str) -> LCG:
    cnf = CNF(from_file=path)
    n, clauses = cnf.nv, [sorted(set(c)) for c in cnf.clauses]
    lit_idx = lambda l: 2 * (abs(l) - 1) + (1 if l > 0 else 0)  # noqa: E731
    cls_lits = [[lit_idx(l) for l in c] for c in clauses]
    lit_cls = [[] for _ in range(2 * n)]
    for j, lits in enumerate(cls_lits):
        for i in lits:
            lit_cls[i].append(j)
    relevant = [False] * n
    for c in clauses:
        if len(c) > 1:
            for l in c:
                relevant[abs(l) - 1] = True
    return LCG(n, cls_lits, lit_cls, relevant)


def relabel(signatures):
    table = {}
    return [table.setdefault(s, len(table)) for s in signatures], len(table)


def neighbours(colours: list, mode: str) -> tuple:
    """What the aggregation can see of the neighbour colours: the multiset (sum, 1-WL) or the proportions (mean:
    counts divided by their gcd, so {a, a, b} and {a, a, a, a, b, b} look the same)."""
    counts = Counter(colours)
    if mode == "mean":
        g = reduce(gcd, counts.values(), 0)
        return tuple(sorted((c, k // g) for c, k in counts.items()))
    return tuple(sorted(counts.items()))


@dataclass
class Refinement:
    rounds: int  # rounds that split some class; the round after them changes nothing
    lit_col: list
    cls_col: list
    var_hist: list  # variable colours before round 1 (index 0) and after each round

    def var_col(self, layers: int | None = None) -> list:
        return self.var_hist[-1] if layers is None else self.var_hist[min(layers, len(self.var_hist) - 1)]


def var_colours(lit_col: list, n: int) -> list:
    return [(lit_col[2 * i], lit_col[2 * i + 1]) for i in range(n)]


def refine(g: LCG, mode: str = "wl", init: str = "type") -> Refinement:
    if init == "degree":
        lit_col, n_lit = relabel(len(c) for c in g.lit_cls)
        cls_col, n_cls = relabel(len(lits) for lits in g.cls_lits)
    else:
        lit_col, n_lit = [0] * (2 * g.n), 1
        cls_col, n_cls = [0] * len(g.cls_lits), 1
    hist = [var_colours(lit_col, g.n)]
    while True:
        # clauses from their literals' current colours, then literals from the new clause colours (RLAF's order)
        cls_col, new_cls = relabel((cls_col[j], neighbours([lit_col[i] for i in lits], mode))
                                   for j, lits in enumerate(g.cls_lits))
        lit_col, new_lit = relabel((lit_col[i], lit_col[i ^ 1], neighbours([cls_col[j] for j in cls], mode))
                                   for i, cls in enumerate(g.lit_cls))
        hist.append(var_colours(lit_col, g.n))
        if new_lit == n_lit and new_cls == n_cls:  # the new colours refine the old ones, so no new class = stable
            break
        n_lit, n_cls = new_lit, new_cls
    return Refinement(len(hist) - 2, lit_col, cls_col, hist)


def tied_share(var_col: list, relevant: list | None = None) -> float:
    """Share of variables (or of the relevant ones) whose colour class holds another variable."""
    sizes = Counter(var_col)
    idx = range(len(var_col)) if relevant is None else [i for i, r in enumerate(relevant) if r]
    return sum(sizes[var_col[i]] > 1 for i in idx) / max(len(idx), 1)


def same_partition(a: list, b: list) -> bool:
    return len(set(a)) == len(set(b)) == len(set(zip(a, b)))


def tied_beyond(ref: list, var_col: list, relevant: list) -> list:
    """Relevant variables whose colour class also holds a variable that the reference (1-WL) separates from them."""
    ref_in_class = defaultdict(set)
    for r, c in zip(ref, var_col):
        ref_in_class[c].add(r)
    return [i for i, c in enumerate(var_col) if relevant[i] and len(ref_in_class[c]) > 1]


def describe(g: LCG, v: int) -> str:
    def side(i):
        sizes = Counter(len(g.cls_lits[j]) for j in g.lit_cls[i])
        return f"{sum(sizes.values())} clauses (sizes {', '.join(f'{s}: {k}' for s, k in sorted(sizes.items()))})"
    return f"+x{v + 1} in {side(2 * v + 1)}, -x{v + 1} in {side(2 * v)}"


def example(g: LCG, ref: Refinement, res: Refinement, beyond: list):
    """The smallest pair (by literal degrees) that `res` ties but 1-WL separates, and the 1-WL round that splits it."""
    deg = lambda v: len(g.lit_cls[2 * v]) + len(g.lit_cls[2 * v + 1])  # noqa: E731
    by_class = defaultdict(list)
    for v, c in enumerate(res.var_col()):
        by_class[c].append(v)
    best = None
    for u in beyond:
        for w in by_class[res.var_col()[u]]:
            if ref.var_col()[w] != ref.var_col()[u] and (best is None or deg(u) + deg(w) < best[0]):
                best = (deg(u) + deg(w), u, w)
    _, u, w = best
    split = next(r for r, cols in enumerate(ref.var_hist) if cols[u] != cols[w])
    return (deg(u) + deg(w), f"x{u + 1} and x{w + 1}: 1-WL separates them in round {split}; "
                             f"{describe(g, u)}; {describe(g, w)}")


def compare(path: str) -> dict:
    g = load(path)
    res = {name: refine(g, mode, init) for name, (mode, init) in VARIANTS.items()}
    ref = res["1-WL"]
    row = {"file": os.path.basename(path), "n": g.n, "n_rel": sum(g.relevant), "examples": {}}
    for name, r in res.items():
        beyond = tied_beyond(ref.var_col(), r.var_col(), g.relevant)
        row[name] = {
            "rounds": r.rounds,
            "classes": len(set(r.var_col())),
            "tied": tied_share(r.var_col()),
            "tied_rel": tied_share(r.var_col(), g.relevant),
            "same_vars": same_partition(ref.var_col(), r.var_col()),
            "same_nodes": same_partition(ref.lit_col, r.lit_col) and same_partition(ref.cls_col, r.cls_col),
            "beyond": len(beyond),
        }
        if beyond:
            row["examples"][name] = example(g, ref, r, beyond)
    return row


def print_compare(rows: list, summary: bool):
    names = ["1-WL", "mean", "mean, no degree"]

    def cells(r, key, fmt):  # one value per variant, "a / b / c"
        return " / ".join(format(r[k][key], fmt) for k in names)

    print("| instance | vars | vars in a non-unit clause | rounds to stable: 1-WL / mean / mean w/o degree | "
          "vars tied | non-unit vars tied | mean partition = 1-WL (vars, all nodes) | "
          "non-unit vars tied but separated by 1-WL: mean / mean w/o degree |")
    print("|---" * 8 + "|")
    for r in rows:
        m, yes = r["mean"], {True: "yes", False: "NO"}
        print(f"| {r['file']} | {r['n']} | {r['n_rel']} | {cells(r, 'rounds', 'd')} | {cells(r, 'tied', '.1%')} | "
              f"{cells(r, 'tied_rel', '.1%')} | {yes[m['same_vars']]}, {yes[m['same_nodes']]} | "
              f"{m['beyond']} / {r['mean, no degree']['beyond']} |")
    if summary:
        k = len(rows)
        print(f"\nSummary over {k} instances:")
        for name in VARIANTS:
            rs = [r[name] for r in rows]
            rounds, classes = [x["rounds"] for x in rs], [x["classes"] for x in rs]
            print(f"- {name}: stable after {min(rounds)}-{max(rounds)} rounds; {min(classes)}-{max(classes)} "
                  f"variable colour classes; vars tied {avg(rs, 'tied'):.1%}, "
                  f"vars in a non-unit clause tied {avg(rs, 'tied_rel'):.1%} (max {max(x['tied_rel'] for x in rs):.1%}); "
                  f"partition = 1-WL on {sum(x['same_vars'] for x in rs)}/{k} (variables), "
                  f"{sum(x['same_nodes'] for x in rs)}/{k} (all nodes); non-unit vars tied but separated by 1-WL: "
                  f"{sum(x['beyond'] for x in rs)} in total, {sum(x['beyond'] for x in rs) / k:.1f} per instance")
    for name in VARIANTS:
        found = [(r["examples"][name], r["file"]) for r in rows if name in r["examples"]]
        if found:
            (_, text), file = min(found)
            print(f"\nSmallest example for '{name}' ({file}): {text}")


def avg(rs: list, key: str) -> float:
    return sum(x[key] for x in rs) / len(rs)


def orbit_share(path):
    """Share of variables whose positive literal shares an automorphism orbit (nauty) with another
    variable's positive literal: the part of the 1-WL ties that NO graph model could break."""
    from pynauty import Graph, autgrp
    cnf = CNF(from_file=path)
    n, clauses = cnf.nv, [sorted(set(c)) for c in cnf.clauses]
    lit_idx = lambda l: 2 * (abs(l) - 1) + (1 if l > 0 else 0)  # noqa: E731
    adj = {i: [i ^ 1] for i in range(0, 2 * n, 2)}  # negation edges
    for j, c in enumerate(clauses):
        adj[2 * n + j] = [lit_idx(l) for l in c]
    g = Graph(2 * n + len(clauses), directed=False, adjacency_dict=adj,
              vertex_coloring=[set(range(2 * n)), set(range(2 * n, 2 * n + len(clauses)))])
    orbits = autgrp(g)[3]
    sizes = Counter(orbits[2 * i + 1] for i in range(n))
    return sum(c for c in sizes.values() if c > 1) / n, len(sizes)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--mode", choices=["wl", "mean"], default="wl")
    ap.add_argument("--init", choices=["type", "degree"], default=None,
                    help="initial colours (default: type for --mode wl, degree for --mode mean)")
    ap.add_argument("--layers", type=int, default=10, help="GNN depth to report (RLAF uses 10)")
    ap.add_argument("--orbits", action="store_true", help="also compute exact automorphism orbits (needs pynauty)")
    ap.add_argument("--compare", action="store_true", help="compare 1-WL, mean and mean without degree features")
    ap.add_argument("--summary", action="store_true", help="with --compare: add totals over all files")
    ap.add_argument("--jobs", type=int, default=1, help="with --compare: files processed in parallel")
    args = ap.parse_args()

    if args.compare:
        with Pool(args.jobs) as pool:
            rows = pool.map(compare, args.files, chunksize=1)
        print_compare(rows, args.summary)
        return

    init = args.init or ("type" if args.mode == "wl" else "degree")
    head = (f"| instance | vars | clauses | rounds to stable ({args.mode}, {init} init) | var colour classes | "
            f"share of vars in non-singleton class (stable) | largest class | same after {args.layers} rounds | "
            f"same, among vars in >=1 non-unit clause |")
    print(head + (" share in non-singleton automorphism orbit |" if args.orbits else ""))
    print("|---" * (10 if args.orbits else 9) + "|")
    for f in args.files:
        g = load(f)
        r = refine(g, args.mode, init)
        sizes = Counter(r.var_col())
        row = (f"| {os.path.basename(f)} | {g.n} | {len(g.cls_lits)} | {r.rounds} | {len(sizes)} | "
               f"{tied_share(r.var_col()):.1%} | {max(sizes.values())} | {tied_share(r.var_col(args.layers)):.1%} | "
               f"{tied_share(r.var_col(), g.relevant):.1%} (of {sum(g.relevant)}) |")
        if args.orbits:
            row += f" {orbit_share(f)[0]:.1%} |"
        print(row)


if __name__ == "__main__":
    main()
