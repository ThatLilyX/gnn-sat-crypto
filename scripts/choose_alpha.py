"""Pick the core-weight scale alpha on validation: the alpha with the lowest mean decisions / plain, averaged
over every trained run, from an eval_harness.py output folder that holds plain.csv and core-<run>-a<alpha>.csv.

    python scripts/choose_alpha.py results/alpha_val22      # prints the alpha; writes alpha_choice.md there

One alpha for all models (not one per model), so no architecture gets extra tuning.
"""
import glob
import os
import re
import sys

import pandas as pd

out_dir = sys.argv[1]
plain = pd.read_csv(os.path.join(out_dir, "plain.csv"))[["instance", "seed", "decisions"]]
rows = []
for f in glob.glob(os.path.join(out_dir, "core-*.csv")):
    run, alpha = re.fullmatch(r"core-(.+)-a([0-9.e-]+)\.csv", os.path.basename(f)).groups()
    both = pd.read_csv(f).merge(plain, on=["instance", "seed"], suffixes=("", "_plain"))
    rows.append({"model": run.rsplit("_s", 1)[0], "run": run, "alpha": float(alpha),
                 "ratio": both["decisions"].mean() / both["decisions_plain"].mean()})
df = pd.DataFrame(rows)
table = df.pivot_table(index="alpha", columns="model", values="ratio", aggfunc="mean")
table["all runs"] = df.groupby("alpha")["ratio"].mean()
best = float(table["all runs"].idxmin())
with open(os.path.join(out_dir, "alpha_choice.md"), "w") as fp:
    fp.write(f"Mean decisions / plain on {plain['instance'].nunique()} validation instances, averaged over seeds "
             f"of each model. Chosen alpha = {best:g} (lowest 'all runs').\n\n")
    fp.write("| alpha | " + " | ".join(table.columns) + " |\n|" + "---|" * (len(table.columns) + 1) + "\n")
    for alpha, row in table.iterrows():
        fp.write(f"| {alpha:g} | " + " | ".join(f"{v:.3f}x" for v in row) + " |\n")
print(f"{best:g}")
