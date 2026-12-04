"""Concept figures that need no experimental results.

Writes into blog/figures/:
  fig01_pipeline.png         CNF -> literal-clause graph -> GNN -> weights -> Glucose, with both training signals
  fig02_lcg_toy.png          the literal-clause graph of a 3-clause toy CNF
  fig03_message_passing.gif  one GNN layer as two half-steps on the toy graph (and a static .png of the last frame)
  fig05_mean_vs_sum.png      why a mean can't count neighbours, and why the degree feature fixes it
  fig06_wl_limit.png         the textbook graph pair 1-WL cannot tell apart (motivates RNI)
  fig07_gps_block.png        one GPS layer: local message passing + global attention
  fig08_laplacian_pe.png     Laplacian positional encodings on the toy graph
  fig09_xor_graph.png        one 3-variable XOR as CNF clauses vs as a single XOR node

Run from RLAF/:  ../.venv/bin/python blog/figures/scripts/make_diagrams.py
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import FancyBboxPatch, Circle, Rectangle

import style as S

S.apply()

# Toy CNF used throughout: (x1 v -x2) ^ (x2 v x3) ^ (-x1 v -x3)
TOY = [[1, -2], [2, 3], [-1, -3]]
NVAR = 3


def lit_name(l):
    return f"x{abs(l)}" if l > 0 else f"¬x{abs(l)}"


def lcg_layout(n=NVAR, m=len(TOY), width=6.0):
    """Literals on top (x_i next to -x_i), clauses below."""
    lits = []
    for v in range(1, n + 1):
        lits += [v, -v]
    lx = np.linspace(0, width, len(lits))
    pos = {("lit", l): (x, 1.0) for l, x in zip(lits, lx)}
    cx = np.linspace(width * 0.15, width * 0.85, m)
    for j, x in enumerate(cx):
        pos[("cls", j)] = (x, 0.0)
    return pos, lits


def draw_lcg(ax, cnf=TOY, n=NVAR, lit_colour=None, cls_colour=None, edge_alpha=1.0, neg_alpha=1.0,
             show_names=True, node_r=0.24, labels_below=None, name_colour="white"):
    pos, lits = lcg_layout(n, len(cnf))
    # membership edges
    for j, c in enumerate(cnf):
        for l in c:
            (x0, y0), (x1, y1) = pos[("lit", l)], pos[("cls", j)]
            ax.plot([x0, x1], [y0, y1], color=S.GREY, lw=1.4, alpha=edge_alpha, zorder=1)
    # negation pairing as dashed arcs above the literal row
    for v in range(1, n + 1):
        (x0, y0), (x1, _) = pos[("lit", v)], pos[("lit", -v)]
        t = np.linspace(0, np.pi, 30)
        xs = (x0 + x1) / 2 + (x1 - x0) / 2 * np.cos(t)
        ys = y0 + 0.28 * np.sin(t) + node_r * 0.6
        ax.plot(xs, ys, color=S.TEXT2, lw=1.2, ls=(0, (3, 2)), alpha=neg_alpha, zorder=1)
    for l in lits:
        x, y = pos[("lit", l)]
        fc = S.LIT if lit_colour is None else lit_colour.get(l, S.LIT)
        ax.add_patch(Circle((x, y), node_r, fc=fc, ec="white", lw=2, zorder=3))
        if show_names:
            ax.text(x, y, lit_name(l), ha="center", va="center", color=name_colour,
                    fontsize=10 if l > 0 else 8.5, fontweight="bold", zorder=4)
    for j, c in enumerate(cnf):
        x, y = pos[("cls", j)]
        fc = S.CLS if cls_colour is None else cls_colour.get(j, S.CLS)
        ax.add_patch(Rectangle((x - node_r, y - node_r), 2 * node_r, 2 * node_r, fc=fc, ec="white", lw=2, zorder=3))
        if show_names:
            ax.text(x, y, f"c{j + 1}", ha="center", va="center", color=name_colour, fontsize=10, fontweight="bold",
                    zorder=4)
            if labels_below:
                ax.text(x, y - 0.42, labels_below[j], ha="center", va="top", fontsize=9, color=S.TEXT2)
    ax.set_xlim(-0.5, 6.5)
    ax.set_ylim(-0.8, 1.6)
    ax.set_aspect("equal")
    ax.axis("off")
    return pos


def clause_text(c):
    return "(" + " ∨ ".join(lit_name(l) for l in c) + ")"


# ---------------------------------------------------------------- fig01 pipeline
def fig_pipeline():
    fig, ax = plt.subplots(figsize=(11, 3.6))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 3.6)
    ax.axis("off")
    boxes = [
        (0.1, "HiTag2 instance\n(CNF, all UNSAT)", S.LIGHT, S.TEXT),
        (2.3, "Literal–clause\ngraph", S.LIGHT, S.TEXT),
        (4.5, "GNN\n(one forward pass)", S.CLS, "white"),
        (6.7, "a weight w_x\nper variable", S.LIGHT, S.TEXT),
        (8.9, "Glucose\n(unchanged)", S.LIT, "white"),
    ]
    y, h, w = 2.0, 1.1, 1.95
    for x, label, fc, tc in boxes:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=fc, ec="none"))
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=10, color=tc, fontweight="bold")
    for (x0, *_), (x1, *_) in zip(boxes[:-1], boxes[1:]):
        ax.annotate("", xy=(x1 - 0.03, y + h / 2), xytext=(x0 + w + 0.03, y + h / 2),
                    arrowprops=dict(arrowstyle="-|>", color=S.TEXT2, lw=1.6))
    ax.text(10.05, 1.6, "# decisions\n= cost", ha="left", va="center", fontsize=9.5, color=S.TEXT2)
    ax.annotate("", xy=(9.85, 1.07), xytext=(9.85, 1.98), arrowprops=dict(arrowstyle="-|>", color=S.LIT, lw=1.5))
    # training signals
    ax.add_patch(FancyBboxPatch((2.0, 0.15), 4.5, 0.9, boxstyle="round,pad=0.02,rounding_size=0.1",
                                fc="white", ec=S.CLS, lw=1.5, ls="--"))
    ax.text(4.25, 0.6, "Main track — supervised: UNSAT-core labels\n(CaDiCaL + drat-trim, computed once) → BCE loss",
            ha="center", va="center", fontsize=9.5, color=S.TEXT)
    ax.annotate("", xy=(5.45, 1.97), xytext=(5.45, 1.07), arrowprops=dict(arrowstyle="-|>", color=S.CLS, lw=1.5))
    ax.add_patch(FancyBboxPatch((6.75, 0.15), 4.1, 0.9, boxstyle="round,pad=0.02,rounding_size=0.1",
                                fc="white", ec=S.LIT, lw=1.5, ls=":"))
    ax.text(8.8, 0.6, "Optional — RL (RLAF): reward = −#decisions,\ntrained with GRPO",
            ha="center", va="center", fontsize=9.5, color=S.TEXT)
    ax.annotate("", xy=(6.25, 2.0), xytext=(7.4, 1.07),
                arrowprops=dict(arrowstyle="-|>", color=S.LIT, lw=1.5, connectionstyle="arc3,rad=-0.25"))
    ax.text(0.1, 3.45, "The GNN runs once per instance; the solver stays complete and correct — only its branching "
                       "order changes.", fontsize=10, color=S.TEXT2)
    S.save(fig, "fig01_pipeline.png")


# ---------------------------------------------------------------- fig02 toy LCG
def fig_lcg_toy():
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    draw_lcg(ax, labels_below=[clause_text(c) for c in TOY])
    ax.set_title("φ = (x1 ∨ ¬x2) ∧ (x2 ∨ x3) ∧ (¬x1 ∨ ¬x3)", fontsize=12)
    ax.plot([], [], color=S.GREY, lw=1.4, label="literal ∈ clause")
    ax.plot([], [], color=S.TEXT2, lw=1.2, ls=(0, (3, 2)), label="x ↔ ¬x (negation pair)")
    ax.scatter([], [], marker="o", s=120, color=S.LIT, label="literal node (2 per variable)")
    ax.scatter([], [], marker="s", s=120, color=S.CLS, label="clause node")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=2, fontsize=9.5)
    S.save(fig, "fig02_lcg_toy.png")


# ---------------------------------------------------------------- fig03 message passing GIF
def fig_message_passing():
    titles = [
        "Start: every node holds a vector h (input: log(1 + degree))",
        "Half-step 1: each clause aggregates its literals",
        "Half-step 2: each literal aggregates its clauses + its negation",
        "That is one layer. RLAF stacks L = 10 of them.",
    ]
    fig, ax = plt.subplots(figsize=(7.5, 3.6))

    def frame(k):
        ax.clear()
        pos, lits = lcg_layout()
        dim = 0.25
        if k == 0:
            draw_lcg(ax)
        elif k == 1:
            draw_lcg(ax, edge_alpha=0.15, neg_alpha=0.15,
                     lit_colour={l: S.LIT for l in lits})
            for j, c in enumerate(TOY):
                for l in c:
                    (x0, y0), (x1, y1) = pos[("lit", l)], pos[("cls", j)]
                    ax.annotate("", xy=(x1, y1 + 0.24), xytext=(x0, y0 - 0.24),
                                arrowprops=dict(arrowstyle="-|>", color=S.CLS, lw=2.2))
        elif k == 2:
            draw_lcg(ax, edge_alpha=0.15, neg_alpha=dim)
            for j, c in enumerate(TOY):
                for l in c:
                    (x0, y0), (x1, y1) = pos[("cls", j)], pos[("lit", l)]
                    ax.annotate("", xy=(x1, y1 - 0.24), xytext=(x0, y0 + 0.24),
                                arrowprops=dict(arrowstyle="-|>", color=S.LIT, lw=2.2))
            for v in range(1, NVAR + 1):
                (x0, y0), (x1, _) = pos[("lit", v)], pos[("lit", -v)]
                ax.annotate("", xy=(x1, y0 + 0.24), xytext=(x0, y0 + 0.24),
                            arrowprops=dict(arrowstyle="<|-|>", color=S.TEXT, lw=1.6,
                                            connectionstyle="arc3,rad=-0.6"))
        else:
            draw_lcg(ax)
            ax.text(3.0, -0.65, "after L layers, each node has 'seen' everything within L hops",
                    ha="center", fontsize=10, color=S.TEXT2)
        ax.set_ylim(-0.8, 1.95)
        ax.set_title(titles[k], fontsize=11)
        return []

    anim = FuncAnimation(fig, frame, frames=len(titles), interval=1800, blit=False)
    path = f"{S.OUT}/fig03_message_passing.gif"
    anim.save(path, writer=PillowWriter(fps=1 / 1.8), dpi=110)
    print("wrote", path)
    frame(2)
    S.save(fig, "fig03_message_passing.png")


# ---------------------------------------------------------------- fig05 mean vs sum
def fig_mean_vs_sum():
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.4))
    for ax, neigh, title in [(axes[0], ["a", "b"], "neighbours {a, b}"),
                             (axes[1], ["a", "a", "b", "b"], "neighbours {a, a, b, b}")]:
        ax.set_xlim(-1.6, 1.6)
        ax.set_ylim(-1.9, 1.5)
        ax.set_aspect("equal")
        ax.axis("off")
        ang = np.linspace(np.pi / 2, np.pi / 2 + 2 * np.pi, len(neigh), endpoint=False)
        for a, lab in zip(ang, neigh):
            x, y = 1.05 * np.cos(a), 1.05 * np.sin(a)
            ax.plot([0, x], [0, y], color=S.GREY, lw=1.4, zorder=1)
            ax.add_patch(Circle((x, y), 0.22, fc=S.LIT if lab == "a" else S.CLS, ec="white", lw=2, zorder=3))
            ax.text(x, y, lab, ha="center", va="center", color="white", fontweight="bold", zorder=4)
        ax.add_patch(Circle((0, 0), 0.26, fc=S.TEXT2, ec="white", lw=2, zorder=3))
        ax.text(0, 0, "v", ha="center", va="center", color="white", fontweight="bold", zorder=4)
        k = len(neigh) // 2
        ax.set_title(title, fontsize=11)
        ax.text(0, -1.45, f"mean = ½a + ½b     sum = {k if k > 1 else ''}a + {k if k > 1 else ''}b".replace("  ", " "),
                ha="center", fontsize=10.5)
        ax.text(0, -1.8, f"degree = {len(neigh)}", ha="center", fontsize=10, color=S.TEXT2)
    fig.suptitle("Mean sees proportions; sum (GIN) sees the multiset. Mean + the degree also recovers the multiset.",
                 fontsize=10.5, y=0.02)
    S.save(fig, "fig05_mean_vs_sum.png")


# ---------------------------------------------------------------- fig06 1-WL limit
def fig_wl_limit():
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.3))

    def ring(ax, centres, k, r):
        for cx, cy in centres:
            ang = np.linspace(np.pi / 2, np.pi / 2 + 2 * np.pi, k, endpoint=False)
            pts = [(cx + r * np.cos(a), cy + r * np.sin(a)) for a in ang]
            for i in range(k):
                (x0, y0), (x1, y1) = pts[i], pts[(i + 1) % k]
                ax.plot([x0, x1], [y0, y1], color=S.GREY, lw=1.6, zorder=1)
            for x, y in pts:
                ax.add_patch(Circle((x, y), 0.17, fc=S.LIT, ec="white", lw=2, zorder=3))

    ring(axes[0], [(-0.9, 0), (0.9, 0)], 3, 0.7)
    ring(axes[1], [(0, 0)], 6, 1.0)
    for ax, t in zip(axes, ["two triangles", "one hexagon"]):
        ax.set_xlim(-1.8, 1.8)
        ax.set_ylim(-1.4, 1.3)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(t, fontsize=11)
    fig.suptitle("Every node has degree 2, so 1-WL (and any message-passing GNN) gives every node the same colour\n"
                 "in both graphs: it cannot tell them apart. Random node features (RNI) break such ties.",
                 fontsize=10, y=0.06)
    S.save(fig, "fig06_wl_limit.png")


# ---------------------------------------------------------------- fig07 GPS block
def fig_gps_block():
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.set_xlim(0, 9)
    ax.set_ylim(0, 3.6)
    ax.axis("off")

    def box(x, y, w, h, text, fc, tc="white"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.1", fc=fc, ec="none"))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=tc, fontsize=10.5, fontweight="bold")

    def arrow(x0, y0, x1, y1):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=S.TEXT2, lw=1.5))

    box(0.1, 1.35, 1.6, 0.9, "node features\n‖ Laplacian PE", S.LIGHT, S.TEXT)
    box(2.2, 2.25, 2.9, 0.9, "local MPNN\n(neighbours only)", S.CLS)
    box(2.2, 0.45, 2.9, 0.9, "global attention\n(every node ↔ every node)", S.LIT)
    ax.add_patch(Circle((5.6, 1.8), 0.25, fc=S.LIGHT, ec="none"))
    ax.text(5.6, 1.8, "+", ha="center", va="center", fontsize=16, color=S.TEXT)
    box(6.3, 1.35, 1.2, 0.9, "MLP", S.TEXT2)
    box(8.0, 1.35, 0.9, 0.9, "h'", S.LIGHT, S.TEXT)
    arrow(1.7, 1.9, 2.18, 2.6)
    arrow(1.7, 1.7, 2.18, 0.9)
    arrow(5.1, 2.7, 5.4, 1.95)
    arrow(5.1, 0.9, 5.4, 1.65)
    arrow(5.85, 1.8, 6.28, 1.8)
    arrow(7.5, 1.8, 7.98, 1.8)
    ax.text(4.5, 3.45, "One GPS layer [Rampášek et al.]: h' = MLP( MPNN(h) + Attention(h) ), with residuals and norms",
            ha="center", fontsize=10, color=S.TEXT2)
    S.save(fig, "fig07_gps_block.png")


# ---------------------------------------------------------------- fig08 Laplacian PE
def fig_laplacian_pe():
    # The 3-clause toy graph is a 9-cycle, whose Laplacian has only repeated eigenvalues; one extra clause breaks
    # the symmetry so that single eigenvectors are well defined (up to sign).
    cnf = TOY + [[1, 2, 3]]
    pos, lits = lcg_layout(NVAR, len(cnf))
    nodes = [("lit", l) for l in lits] + [("cls", j) for j in range(len(cnf))]
    idx = {n: i for i, n in enumerate(nodes)}
    A = np.zeros((len(nodes), len(nodes)))
    for j, c in enumerate(cnf):
        for l in c:
            A[idx[("lit", l)], idx[("cls", j)]] = A[idx[("cls", j)], idx[("lit", l)]] = 1
    for v in range(1, NVAR + 1):
        A[idx[("lit", v)], idx[("lit", -v)]] = A[idx[("lit", -v)], idx[("lit", v)]] = 1
    d = A.sum(1)
    L = np.eye(len(nodes)) - A / np.sqrt(np.outer(d, d))  # symmetric normalised Laplacian
    vals, vecs = np.linalg.eigh(L)
    cmap = plt.get_cmap("coolwarm")
    # first two non-trivial eigenvectors whose eigenvalue is not shared (a shared eigenvalue makes the
    # eigenvector itself ambiguous: any rotation within its eigenspace is equally valid)
    simple = [k for k in range(1, len(vals)) if min(abs(vals[k] - vals[j]) for j in range(len(vals)) if j != k) > 1e-6]
    fig, axes = plt.subplots(1, 2, figsize=(11, 2.9))
    for ax, k in zip(axes, simple[:2]):
        v = vecs[:, k]
        v = v / np.abs(v).max()
        colour = lambda n: cmap(0.5 + 0.45 * v[idx[n]])  # noqa: E731
        draw_lcg(ax, cnf=cnf, lit_colour={l: colour(("lit", l)) for l in lits},
                 cls_colour={j: colour(("cls", j)) for j in range(len(cnf))}, name_colour=S.TEXT)
        ax.set_ylim(-0.45, 1.5)
        ax.set_title(f"eigenvector {k + 1} of the Laplacian (λ = {vals[k]:.2f})", fontsize=11)
    fig.suptitle("Laplacian PE: each node gets its entries in the first few eigenvectors as extra input features.\n"
                 "Colour = sign and size of the entry (blue negative, red positive). The sign of an eigenvector "
                 "is arbitrary, so models train with random sign flips.", fontsize=9.5, y=0.16)
    S.save(fig, "fig08_laplacian_pe.png")


# ---------------------------------------------------------------- fig09 XOR graph
def fig_xor_graph():
    xor_cnf = [[1, 2, 3], [1, -2, -3], [-1, 2, -3], [-1, -2, 3]]
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.3), gridspec_kw=dict(width_ratios=[1.35, 1]))
    draw_lcg(axes[0], cnf=xor_cnf, n=3)
    axes[0].set_xlim(-0.5, 6.5)
    axes[0].set_ylim(-0.75, 1.5)
    axes[0].set_title("CNF literal–clause graph: 4 clause nodes, 12 edges", fontsize=11)
    axes[0].text(3.0, -0.6, "x1 ⊕ x2 ⊕ x3 = 1 written as 4 clauses (each forbids one even-parity assignment)",
                 ha="center", fontsize=9, color=S.TEXT2)

    ax = axes[1]
    ax.set_xlim(-0.5, 4.5)
    ax.set_ylim(-0.75, 1.5)
    ax.set_aspect("equal")
    ax.axis("off")
    vx = [0.5, 2.0, 3.5]
    for i, x in enumerate(vx):
        ax.plot([x, 2.0], [1.0, 0.0], color=S.GREY, lw=1.6, zorder=1)
        ax.add_patch(Circle((x, 1.0), 0.26, fc=S.LIT, ec="white", lw=2, zorder=3))
        ax.text(x, 1.0, f"x{i + 1}", ha="center", va="center", color="white", fontweight="bold", zorder=4)
    ax.add_patch(Circle((2.0, 0.0), 0.3, fc=S.XOR, ec="white", lw=2, zorder=3))
    ax.text(2.0, 0.0, "⊕", ha="center", va="center", color="white", fontsize=16, fontweight="bold", zorder=4)
    ax.text(2.0, -0.45, "XOR node (parity = 1)", ha="center", va="top", fontsize=9.5, color=S.TEXT2)
    ax.set_title("XOR-aware graph: 1 XOR node, 3 edges", fontsize=11)
    fig.suptitle("In our HiTag2 instances a typical XOR has 7 variables: 64 clause nodes in the CNF graph, "
                 "one node in the XOR-aware graph.", fontsize=10, y=0.02)
    S.save(fig, "fig09_xor_graph.png")


if __name__ == "__main__":
    fig_pipeline()
    fig_lcg_toy()
    fig_message_passing()
    fig_mean_vs_sum()
    fig_wl_limit()
    fig_gps_block()
    fig_laplacian_pe()
    fig_xor_graph()
