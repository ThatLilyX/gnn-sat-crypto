"""fig11_baselines_prelim.png: the Nov 20 evaluation harness on 100 x CRYPTO(20), 5 solver seeds (500 runs per row).

Numbers are copied from notes/SETUP_NOTES.md, "2. Evaluation harness" (source: results/harness_test20/summary.md).
They are ratios of means over the same (instance, seed) pairs, relative to plain Glucose.
PRELIMINARY: the two learned rows are RLAF policies after only 2 GRPO iterations (one training seed).
CryptoMiniSat counts decisions differently, so it appears only in the wall-time panel.
Wall time is one solver process and excludes the GNN forward pass (about 0.25 s on the Mac CPU).

Run from RLAF/:  ../.venv/bin/python blog/figures/scripts/make_baselines_chart.py
"""
import matplotlib.pyplot as plt

import style as S

S.apply()

# (label, mean decisions, decisions/plain, wall/plain, group)
ROWS = [
    ("plain Glucose", 45692, 1.00, 1.00, "plain"),
    ("Glucose -rnd-init", 11983, 0.26, 0.20, "nolearn"),
    ("guided Glucose, random weights", 11117, 0.24, 0.18, "nolearn"),
    ("CryptoMiniSat (Gauss–Jordan on)", None, None, 0.43, "cms"),
    ("RLAF mean GNN, 2 GRPO iterations*", 5507, 0.12, 0.13, "learned"),
    ("RLAF GIN, 2 GRPO iterations*", 5839, 0.13, 0.13, "learned"),
]
COLOUR = {"plain": S.GREY, "nolearn": S.LIT, "cms": S.XOR, "learned": S.CLS}
NAMES = {"plain": "unguided reference", "nolearn": "random order, no learning", "cms": "XOR-aware solver",
         "learned": "learned guidance (preliminary)"}


def panel(ax, key, title, rows):
    rows = [r for r in rows if r[key] is not None]
    ys = list(range(len(rows)))[::-1]
    for y, r in zip(ys, rows):
        hatch = "///" if r[4] == "learned" else None
        ax.barh(y, r[key], 0.62, color=COLOUR[r[4]], hatch=hatch, edgecolor="white", lw=0)
        ax.text(r[key] + 0.02, y, f"{r[key]:.2f}×", va="center", fontsize=10)
    ax.set_yticks(ys, [r[0] for r in rows])
    ax.set_xlim(0, 1.18)
    ax.axvline(1.0, color=S.TEXT2, lw=0.8, ls=(0, (2, 2)))
    ax.set_title(title, loc="left", fontsize=11)
    ax.grid(axis="x", color=S.LIGHT, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)


def main():
    fig, axes = plt.subplots(2, 1, figsize=(8.5, 6.4), gridspec_kw=dict(height_ratios=[5, 6]))
    panel(axes[0], 2, "Decisions relative to plain Glucose (lower is better)", ROWS)
    panel(axes[1], 3, "Solver wall time relative to plain Glucose (excludes the GNN pass)", ROWS)
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLOUR[g], hatch="///" if g == "learned" else None,
                             ec="white", lw=0) for g in NAMES]
    fig.legend(handles, NAMES.values(), loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.07), fontsize=9.5)
    fig.text(0.0, -0.12, "100 CRYPTO(20) instances × 5 solver seeds; ratios of means. *Preliminary: 2-iteration "
                         "smoke-test checkpoints,\none training seed. Plain Glucose: 45,692 mean decisions. "
                         "CryptoMiniSat counts decisions differently, so it is compared on time only.",
             fontsize=8.8, color=S.TEXT2, va="top")
    fig.tight_layout()
    S.save(fig, "fig11_baselines_prelim.png")


if __name__ == "__main__":
    main()
