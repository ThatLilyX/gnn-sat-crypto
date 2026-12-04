"""1-WL colour refinement figures.

Writes into blog/figures/:
  fig04_wl_refinement.gif   1-WL on a toy CNF, one frame per round, until the colours stop changing
  fig04_wl_refinement.png   the same rounds as a static strip, plus the mean-without-degree control
  fig10_wl_diagnostic.png   the Nov 20 diagnostic on 300 real HiTag2 instances (numbers from notes/SETUP_NOTES.md)

The refinement below is a short copy of tools/wl_refine.py's `refine` that also records node colours per round;
the script asserts that its final variable partition equals the one tools/wl_refine.py computes.

Run from RLAF/:  ../.venv/bin/python blog/figures/scripts/make_wl_figures.py
"""
import os
import sys
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

import style as S
from make_diagrams import draw_lcg, clause_text

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "tools")))
from wl_refine import LCG, refine  # noqa: E402  (read-only use of the repo's tool, as a cross-check)

S.apply()

# x1 and x2 play the same role (swap them and the formula is unchanged); x4 occurs only in a unit clause.
WL_CNF = [[1, 2], [-1, 3], [-2, 3], [-3, 4], [-4]]
WL_N = 4


def lit_index(l):
    return 2 * (abs(l) - 1) + (1 if l > 0 else 0)


def make_lcg(cnf, n):
    cls_lits = [[lit_index(l) for l in sorted(set(c))] for c in cnf]
    lit_cls = [[] for _ in range(2 * n)]
    for j, lits in enumerate(cls_lits):
        for i in lits:
            lit_cls[i].append(j)
    relevant = [False] * n
    for c in cnf:
        if len(c) > 1:
            for l in c:
                relevant[abs(l) - 1] = True
    return LCG(n, cls_lits, lit_cls, relevant)


def relabel(sigs):
    table = {}
    return [table.setdefault(s, len(table)) for s in sigs]


def neighbours(cols, mode):
    counts = Counter(cols)
    if mode == "mean":
        from functools import reduce
        from math import gcd
        g = reduce(gcd, counts.values(), 0)
        return tuple(sorted((c, k // g) for c, k in counts.items()))
    return tuple(sorted(counts.items()))


def refine_history(g, mode="wl"):
    """Node colours (literals, clauses) before round 1 and after each round, until stable. Node-type init."""
    lit, cls = [0] * (2 * g.n), [0] * len(g.cls_lits)
    hist = [(lit, cls)]
    while True:
        cls = relabel((cls[j], neighbours([lit[i] for i in lits], mode)) for j, lits in enumerate(g.cls_lits))
        lit = relabel((lit[i], lit[i ^ 1], neighbours([cls[j] for j in cs], mode)) for i, cs in enumerate(g.lit_cls))
        if len(set(lit)) == len(set(hist[-1][0])) and len(set(cls)) == len(set(hist[-1][1])):
            break
        hist.append((lit, cls))
    return hist


def colour_rounds(hist):
    """Stable colours across rounds: when a class splits, its largest part keeps the parent's colour."""
    pool = list(S.CLASS_COLOURS)
    nxt = 0
    out = []
    prev = None
    for lit, cls in hist:
        nodes = [("l", c) for c in lit] + [("c", c) for c in cls]
        cmap = {}
        if prev is None:
            cmap = {("l", 0): S.GREY if False else pool[0], ("c", 0): pool[1]}
            nxt = 2
        else:
            members = {}
            for i, key in enumerate(nodes):
                members.setdefault(key, []).append(i)
            by_parent = {}
            for key, idx in members.items():
                by_parent.setdefault(prev_nodes[idx[0]], []).append((len(idx), -idx[0], key))
            for parent, kids in by_parent.items():
                kids.sort(reverse=True)
                cmap[kids[0][2]] = prev[parent]
                for _, _, key in kids[1:]:
                    cmap[key] = pool[nxt % len(pool)]
                    nxt += 1
        out.append([cmap[k] for k in nodes])
        prev, prev_nodes = cmap, nodes
    return out


def var_classes(lit):
    return len({(lit[2 * i], lit[2 * i + 1]) for i in range(len(lit) // 2)})


def lit_of_index(i):
    v = i // 2 + 1
    return v if i % 2 else -v


def draw_round(ax, colours, title):
    nl = 2 * WL_N
    lit_colour = {lit_of_index(i): colours[i] for i in range(nl)}
    cls_colour = {j: colours[nl + j] for j in range(len(WL_CNF))}
    draw_lcg(ax, cnf=WL_CNF, n=WL_N, lit_colour=lit_colour, cls_colour=cls_colour,
             labels_below=[clause_text(c) for c in WL_CNF])
    ax.set_xlim(-0.5, 6.5)
    ax.set_ylim(-0.95, 1.6)
    ax.set_title(title, fontsize=10.5)


def main():
    g = make_lcg(WL_CNF, WL_N)
    hist = refine_history(g, "wl")
    ref = refine(g, "wl", "type")
    final = hist[-1][0]
    ours = [(final[2 * i], final[2 * i + 1]) for i in range(WL_N)]
    assert len(set(ours)) == len(set(ref.var_col())) == len(set(zip(ours, ref.var_col()))), "partition mismatch"
    cols = colour_rounds(hist)
    titles = []
    for r, (lit, cls) in enumerate(hist):
        head = "Round 0: colour = node type only" if r == 0 else f"Round {r}"
        pl = lambda k, word: f"{k} {word}" + ("" if k == 1 else ("es" if word.endswith("s") else "s"))  # noqa: E731
        titles.append(f"{head}  ·  {pl(len(set(lit)), 'literal colour')}, {pl(len(set(cls)), 'clause colour')}, "
                      f"{pl(var_classes(lit), 'variable class')}")
    titles[-1] += "  (stable)"

    # GIF
    fig, ax = plt.subplots(figsize=(8, 3.9))

    def frame(k):
        ax.clear()
        draw_round(ax, cols[k], titles[k])
        if k == len(hist) - 1:
            ax.text(3.0, 1.55, "x1 and x2 stay tied: swapping them leaves φ unchanged (a true symmetry)",
                    ha="center", fontsize=9.5, color=S.TEXT2)
        return []

    anim = FuncAnimation(fig, frame, frames=len(hist), interval=2000)
    path = f"{S.OUT}/fig04_wl_refinement.gif"
    anim.save(path, writer=PillowWriter(fps=0.5), dpi=110)
    print("wrote", path)
    plt.close(fig)

    # static strip: every round, then the mean-without-degree control
    mean_hist = refine_history(g, "mean")
    k = len(hist) + 1
    fig, axes = plt.subplots(k, 1, figsize=(8, 3.0 * k))
    for r in range(len(hist)):
        draw_round(axes[r], cols[r], titles[r])
    mean_cols = colour_rounds(mean_hist)[-1]
    draw_round(axes[-1], mean_cols, f"Control: mean aggregation without degree features  ·  "
                                    f"{var_classes(mean_hist[-1][0])} variable class after any number of rounds")
    S.save(fig, "fig04_wl_refinement.png")

    # fig10: diagnostic on real instances (SETUP_NOTES.md, "does RLAF's mean aggregation reach the 1-WL partition?")
    sets = ["val22 (200 instances)", "test20 (100 instances)"]
    all_vars = [27.2, 24.7]          # share of variables tied, 1-WL = RLAF mean with degree features
    branchable = [0.0, 0.0]          # same, among variables in at least one non-unit clause
    no_degree = [100.0, 100.0]       # RLAF mean without the degree features: every variable tied
    x = np.arange(len(sets))
    w = 0.25
    fig, ax = plt.subplots(figsize=(8, 3.8))
    bars = [
        (x - w, all_vars, S.LIT, "1-WL = RLAF mean GNN with degree features: all variables"),
        (x, branchable, S.CLS, "same, only variables the solver can branch on (in a non-unit clause)"),
        (x + w, no_degree, S.GREY, "mean GNN without degree features: all variables"),
    ]
    for xs, ys, c, lab in bars:
        ax.bar(xs, ys, w * 0.92, color=c, label=lab)
        for xi, yi in zip(xs, ys):
            ax.text(xi, yi + 2, f"{yi:.1f}%" if yi else "0%", ha="center", fontsize=9.5)
    ax.set_xticks(x, sets)
    ax.set_ylabel("variables sharing a colour class (%)")
    ax.set_ylim(0, 112)
    ax.grid(axis="y", color=S.LIGHT, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.12), fontsize=9.5)
    ax.set_title("1-WL leaves no branchable variable tied on HiTag2 CRYPTO(n)", loc="left")
    S.save(fig, "fig10_wl_diagnostic.png")


if __name__ == "__main__":
    main()
