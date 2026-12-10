"""Data figures for the blog post, each built from a logged result.

Writes into blog/figures/:
  fig10_wl_diagnostic.png  1-WL on real instances: separated / tied-but-irrelevant / tied-and-branchable
                           (numbers from notes/SETUP_NOTES.md, "does RLAF's mean aggregation reach the 1-WL partition?")
  fig11_baselines.png      per-instance decision ratios vs plain Glucose for random weights and the core-label oracle
                           (from logs/oracle_core_test20.csv: 100 CRYPTO(20) instances, 3 seeds per randomised config)
  fig14_xor_share.png      what the clauses of a CRYPTO(20) instance are (from logs/xor_count.log, test20 row)

Run from RLAF/:  ../.venv/bin/python blog/figures/scripts/make_data_figures.py
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import style as S

S.apply()
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))

INK = S.TEXT
MUTED = "#c9c9c9"
ACCENT = S.VIOLET   # "the ceiling" / the point of the figure; not a node-type colour


def fig_baselines():
    d = pd.read_csv(os.path.join(ROOT, "logs", "oracle_core_test20.csv"))
    d["cfg"] = d.config.str.split("#").str[0]
    per = d.groupby(["file", "cfg"]).decisions.mean().unstack()
    ratio = per.div(per["plain"], axis=0)
    rows = [  # (config, label, colour)
        ("plain", "Plain Glucose (variable-index order)", S.GREY),
        ("anti-oracle a=0.1+tb", "True core labels, core variables last", S.GREY),
        ("oracle a=1.0", "True core labels, ties broken by index", S.GREY),
        ("random", "Random weights", INK),
        ("oracle a=1.0+tb", "True core labels, ties broken at random", ACCENT),
    ]
    fig, ax = plt.subplots(figsize=(8.6, 3.9))
    rng = np.random.default_rng(0)
    for y, (cfg, label, c) in enumerate(rows[::-1]):
        r = ratio[cfg].to_numpy()
        ax.scatter(r, y + rng.uniform(-0.17, 0.17, len(r)), s=9, color=c, alpha=0.45, lw=0)
        m = np.median(r)
        ax.plot([m, m], [y - 0.3, y + 0.3], color=c, lw=2.5, solid_capstyle="round")
        ax.text(1.62, y, f"{m:.2f}×", va="center", ha="right", fontsize=11, color=INK,
                fontweight="bold" if c == ACCENT else "normal")
    ax.set_yticks(range(len(rows)), [r[1] for r in rows[::-1]])
    ax.set_xscale("log")
    ax.set_xlim(0.04, 1.65)
    ticks = [0.05, 0.1, 0.2, 0.5, 1.0]
    ax.set_xticks(ticks, [f"{t:g}×" for t in ticks])
    ax.minorticks_off()
    ax.axvline(1.0, color=S.TEXT2, lw=0.8, ls=(0, (2, 2)))
    ax.grid(axis="x", color=S.LIGHT, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("decisions relative to plain Glucose, per instance (log scale; lower is better)", color=S.TEXT2)
    ax.text(1.62, -0.75, "median", ha="right", fontsize=9, color=S.TEXT2)
    ax.set_ylim(-0.9, len(rows) - 0.5)
    ax.set_title("Random weights already cut decisions 4×; perfect core labels cut them 6×", loc="left", fontsize=12)
    fig.text(0.0, -0.02, "100 CRYPTO(20) instances; one dot per instance (mean over 3 seeds for the randomised rows).",
             fontsize=8.8, color=S.TEXT2, va="top")
    S.save(fig, "fig11_baselines.png")


def fig_wl_diagnostic():
    # share of variables, in %: separated by 1-WL, tied but never branched on, tied and branchable
    rows = [
        ("Validation set, CRYPTO(22)\n200 instances", 72.8, 27.2, 0.0),
        ("Test set, CRYPTO(20)\n100 instances", 75.3, 24.7, 0.0),
        ("Control: mean GNN\nwithout degree features", 0.0, 0.0, 100.0),
    ]
    fig, ax = plt.subplots(figsize=(8.6, 3.0))
    for y, (label, sep, idle, bad) in enumerate(rows[::-1]):
        left = 0
        for v, c, hatch in [(sep, S.LIT, None), (idle, MUTED, None), (bad, "#ec4647", None)]:
            if v:
                ax.barh(y, v, 0.56, left=left, color=c, edgecolor="white", lw=2, hatch=hatch)
                ax.text(left + v / 2, y, f"{v:.0f}%" if v >= 10 else "", ha="center", va="center", fontsize=10.5,
                        color="white" if c != MUTED else INK)
            left += v
    for y in (1, 2):
        ax.text(101, y, "0% tied and\nbranchable", va="center", fontsize=9.5, color="#c0392b")
    ax.set_yticks(range(len(rows)), [r[0] for r in rows[::-1]])
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (S.LIT, MUTED, "#ec4647")]
    ax.legend(handles, ["separated from every other variable", "tied, but never branched on (unused or fixed)",
                        "tied and branchable (information the GNN cannot recover)"],
              loc="upper left", bbox_to_anchor=(0, -0.16), ncol=1, fontsize=9.5)
    ax.set_title("1-WL separates every variable the solver can branch on", loc="left", fontsize=12)
    S.save(fig, "fig10_wl_diagnostic.png")


def fig_xor_share():
    # test20 row of logs/xor_count.log: mean XOR count per size, 8,760 clauses per instance
    clauses = 8760
    xors = {2: 10.2, 3: 30.0, 4: 10.8, 5: 11.5, 6: 10.3, 7: 93.4}
    from_xor = {k: n * 2 ** (k - 1) for k, n in xors.items()}
    seven = from_xor[7]
    other_xor = sum(v for k, v in from_xor.items() if k != 7)
    plain = clauses - seven - other_xor
    parts = [(seven, S.XOR, "clauses of 7-variable XORs\n(93 XORs × 64 clauses)"),
             (other_xor, "#7fdcc9", "clauses of\nsmaller XORs"),
             (plain, MUTED, "all other\nclauses")]
    fig, ax = plt.subplots(figsize=(8.6, 1.6))
    left = 0
    for v, c, label in parts:
        pct = 100 * v / clauses
        ax.barh(0, pct, 0.6, left=left, color=c, edgecolor="white", lw=2)
        ax.text(left + pct / 2, 0, f"{pct:.0f}%", ha="center", va="center", fontsize=12, fontweight="bold",
                color="white" if c == S.XOR else INK)
        ax.text(left + pct / 2, -0.52, label, ha="center", va="top", fontsize=9.5, color=S.TEXT2)
        left += pct
    ax.set_xlim(0, 100)
    ax.set_ylim(-1.05, 0.4)
    ax.axis("off")
    ax.set_title(f"77% of the {clauses:,} clauses in a CRYPTO(20) instance encode XOR equations", loc="left",
                 fontsize=12)
    S.save(fig, "fig14_xor_share.png")


if __name__ == "__main__":
    fig_baselines()
    fig_wl_diagnostic()
    fig_xor_share()
