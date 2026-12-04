"""Shared style for every figure in the blog post, so the figures read as one set.

Colours are the dataviz skill's validated categorical slots (blue, orange, aqua) plus neutral greys.
Roles, used the same way in every figure:
  LIT   literal nodes / no-learning baselines        blue
  CLS   clause nodes / learned GNN guidance          orange
  XOR   XOR nodes / CryptoMiniSat                    aqua
  GREY  plain Glucose, context, edges
"""
import os

import matplotlib as mpl
import matplotlib.pyplot as plt

OUT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

BLUE = "#257de0"
ORANGE = "#f47230"
AQUA = "#00b894"
VIOLET = "#6a4ce2"
GREY = "#9a9a9a"
LIGHT = "#e6e6e6"
TEXT = "#191919"
TEXT2 = "#666666"
SURFACE = "#ffffff"

LIT, CLS, XOR = BLUE, ORANGE, AQUA

# Colour-refinement classes (WL figures): a qualitative set that stays readable for up to 8 classes.
CLASS_COLOURS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647",
                 "#8fbcef", "#f9b38f", "#7fdcc9", "#c9c9c9"]


def apply():
    mpl.rcParams.update({
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "text.color": TEXT,
        "axes.labelcolor": TEXT,
        "axes.edgecolor": "#bdbdbd",
        "axes.linewidth": 0.8,
        "xtick.color": TEXT2,
        "ytick.color": TEXT2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titleweight": "bold",
        "axes.titlesize": 12,
        "legend.frameon": False,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.15,
    })


def save(fig, name):
    path = os.path.join(OUT, name)
    fig.savefig(path)
    plt.close(fig)
    print("wrote", path)
    return path
