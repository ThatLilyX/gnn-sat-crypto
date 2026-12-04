"""Results figures (PENDING: run once the experiments have written their CSVs).

Inputs (paths relative to RLAF/; override with --core / --solver):

  blog/figures/data/core_metrics.csv   one row per (model, seed), scored on the held-out test instances
      model   one of: mean, gin, gps, xor_hetero, rni   (other names are plotted after these, in file order)
      seed    training seed (int)
      auroc   core-membership AUROC over all variables of all test instances
      ap      average precision, same pooling

  blog/figures/data/solver_eval.csv    one row per (config, instance, solver seed); eval_harness.py's per-run CSVs
                                       concatenated, with a `config` column added
      config     plain, rnd_init, random_w, cms_gj_on, or a model name from core_metrics.csv (e.g. gin, or gin_s2)
      instance   CNF file name
      seed       solver seed
      decisions  Glucose decisions
      wall_s     solver wall time in seconds (optional; used only for the CryptoMiniSat note)

Outputs (blog/figures/):
  fig12_core_auroc_ap.png   AUROC and AP per model: one dot per training seed, thick line = mean over seeds
  fig13_solver_ratio.png    median per-run decision ratio to plain Glucose on the same (instance, seed),
                            with the 25-75% range, for baselines and every model

Run from RLAF/:  ../.venv/bin/python blog/figures/scripts/make_results_figures.py
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import style as S

S.apply()

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
MODEL_ORDER = ["mean", "gin", "gps", "xor_hetero", "rni"]
MODEL_NAMES = {"mean": "RLAF mean MPNN", "gin": "GIN", "gps": "GPS + LapPE", "xor_hetero": "XOR-aware hetero",
               "rni": "RNI"}
BASELINES = {"rnd_init": "Glucose -rnd-init", "random_w": "random weights"}


def ordered(names):
    names = list(dict.fromkeys(names))
    return [m for m in MODEL_ORDER if m in names] + [m for m in names if m not in MODEL_ORDER]


def fig_core(path):
    df = pd.read_csv(path)
    models = ordered(df["model"])
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=False)
    for ax, metric, label in [(axes[0], "auroc", "AUROC"), (axes[1], "ap", "average precision")]:
        for i, m in enumerate(models):
            vals = df.loc[df["model"] == m, metric].to_numpy()
            colour = S.CLS if m != "mean" else S.GREY
            ax.scatter(np.full(len(vals), i), vals, s=18, color=colour, alpha=0.55, zorder=3, lw=0)
            ax.plot([i - 0.22, i + 0.22], [vals.mean()] * 2, color=colour, lw=3, solid_capstyle="round", zorder=4)
            ax.text(i + 0.27, vals.mean(), f"{vals.mean():.3f}", ha="left", va="center", fontsize=9)
        ax.set_xticks(range(len(models)), [MODEL_NAMES.get(m, m) for m in models], rotation=20, ha="right")
        ax.set_xlim(-0.5, len(models) - 0.2)
        lo = max(0.0, df[metric].min() - 0.05)
        ax.set_ylim(lo, min(1.0, df[metric].max() + 0.05))
        ax.set_title(label, loc="left")
        ax.grid(axis="y", color=S.LIGHT, lw=0.8)
        ax.set_axisbelow(True)
    fig.text(0, -0.2, "Thick line: mean over training seeds; dots: individual seeds. Y-axes are zoomed to the data.",
             fontsize=9, color=S.TEXT2)
    S.save(fig, "fig12_core_auroc_ap.png")


def fig_solver(path):
    df = pd.read_csv(path)
    plain = df[df["config"] == "plain"].set_index(["instance", "seed"])["decisions"]
    rows = []
    configs = [c for c in BASELINES if c in set(df["config"])] + ordered(
        [c for c in df["config"] if c not in BASELINES and c != "plain" and not c.startswith("cms")])
    for c in configs:
        d = df[df["config"] == c].set_index(["instance", "seed"])["decisions"]
        r = (d / plain.reindex(d.index)).dropna()
        rows.append((c, r.median(), r.quantile(0.25), r.quantile(0.75), len(r)))
    fig, ax = plt.subplots(figsize=(8.5, 0.55 * len(rows) + 1.2))
    ys = list(range(len(rows)))[::-1]
    for y, (c, med, q1, q3, n) in zip(ys, rows):
        colour = S.LIT if c in BASELINES else S.CLS
        ax.barh(y, med, 0.6, color=colour)
        ax.plot([q1, q3], [y, y], color=S.TEXT, lw=1.5)
        ax.text(max(q3, med) + 0.01, y, f"{med:.2f}×", va="center", fontsize=9.5)
    ax.set_yticks(ys, [BASELINES.get(c, MODEL_NAMES.get(c, c)) for c, *_ in rows])
    ax.axvline(1.0, color=S.TEXT2, lw=0.8, ls=(0, (2, 2)))
    ax.set_xlabel("decisions relative to plain Glucose (median per run; line = 25–75%)")
    ax.grid(axis="x", color=S.LIGHT, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    S.save(fig, "fig13_solver_ratio.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--core", default=os.path.join(DATA, "core_metrics.csv"))
    ap.add_argument("--solver", default=os.path.join(DATA, "solver_eval.csv"))
    args = ap.parse_args()
    for path, fn in [(args.core, fig_core), (args.solver, fig_solver)]:
        if os.path.exists(path):
            fn(path)
        else:
            print("missing (results pending):", path)
