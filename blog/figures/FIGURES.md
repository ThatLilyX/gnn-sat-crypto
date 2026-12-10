# Figures for the blog post

All scripts live in `blog/figures/scripts/` and share `style.py` (one palette and type style across figures: blue =
literals / no-learning baselines, orange = clauses / learned GNN guidance, aqua = XOR nodes / CryptoMiniSat, grey =
plain Glucose and context). Run them from `blog/figures/scripts/` with the repo venv:

```bash
cd RLAF/blog/figures/scripts
PY=../../../../.venv/bin/python
$PY make_diagrams.py          # fig01–03, 05–09
$PY make_wl_figures.py        # fig04, fig10 (imports tools/wl_refine.py read-only as a cross-check)
$PY make_baselines_chart.py   # fig11
$PY make_results_figures.py   # fig12, fig13 — once data/core_metrics.csv and data/solver_eval.csv exist
```

Every figure was made for this post. Fig07 is a schematic redrawn after the GPS paper [14]; the caption credits it.
For Medium, upload the PNGs (and the two GIFs). Medium plays GIFs inline.

| # in post | file | purpose | status | script |
|---|---|---|---|---|
| Fig. 1 | `fig01_pipeline.png` | Pipeline: CNF → LCG → GNN → weights → Glucose, with the supervised (main) and RL (optional) training signals | done | `make_diagrams.py` |
| Fig. 2 | `fig11_baselines_prelim.png` | Nov 20 harness: decisions and wall time vs plain Glucose for `-rnd-init`, random weights, CryptoMiniSat, and the 2-iteration RLAF policies (labelled preliminary) | done (preliminary numbers from the Nov 20 evaluation-harness run) | `make_baselines_chart.py` |
| Fig. 3 | `fig02_lcg_toy.png` | Literal–clause graph of a 3-clause toy CNF | done | `make_diagrams.py` |
| Fig. 4 | `fig03_message_passing.gif` (+ `.png` still) | One RLAF layer as two half-steps (clauses ← literals, then literals ← clauses + negation) | done | `make_diagrams.py` |
| Fig. 5 | `fig04_wl_refinement.gif` (+ `.png` strip with the mean-without-degree control) | 1-WL colour refinement round by round on a toy CNF; x1/x2 stay tied as a true symmetry; x4 only in a unit clause | done | `make_wl_figures.py` |
| Fig. 6 | `fig05_mean_vs_sum.png` | Mean sees proportions, sum sees the multiset; degree closes the gap | done | `make_diagrams.py` |
| Fig. 7 | `fig10_wl_diagnostic.png` | Real-data 1-WL diagnostic: share of tied variables (all / branchable / mean without degree) on val22 and test20 | done (numbers from the mean-vs-1-WL add-on run) | `make_wl_figures.py` |
| Fig. 8 | `fig07_gps_block.png` | One GPS layer: local MPNN + global attention + MLP (redrawn after [14]) | done | `make_diagrams.py` |
| Fig. 9 | `fig08_laplacian_pe.png` | Two Laplacian eigenvectors on a small LCG as node colours | done | `make_diagrams.py` |
| Fig. 10 | `fig09_xor_graph.png` | One 3-variable XOR as 4 clause nodes vs 1 XOR node | done; **update if the final XOR-graph design differs** (XOR node linked to variables here) | `make_diagrams.py` |
| Fig. 11 | `fig06_wl_limit.png` | Two triangles vs hexagon: the textbook pair 1-WL cannot separate (motivates RNI) | done | `make_diagrams.py` |
| Fig. 12 | `fig12_core_auroc_ap.png` | AUROC and AP per model, one dot per training seed, line = mean | **pending results** (script done and tested on synthetic data) | `make_results_figures.py` |
| Fig. 13 | `fig13_solver_ratio.png` | Median per-run decision ratio vs plain Glucose (25–75% range) for baselines and every model | **pending results** (script done and tested on synthetic data) | `make_results_figures.py` |
| (optional) | `fig14_auroc_vs_solver.png` | Scatter: core AUROC vs solver decision ratio, one point per (model, seed). Answers "is core prediction a good proxy?" | pending results; not scripted yet | add to `make_results_figures.py` |
| (optional) | `fig15_training_curves.png` | Validation loss / AUROC per epoch per model | pending results; not scripted yet | — |

## Input formats for the pending figures

`make_results_figures.py` documents both CSVs in its docstring. In short:

- `blog/figures/data/core_metrics.csv`: columns `model, seed, auroc, ap`. Model names `mean, gin, gps, xor_hetero, rni`
  get display names and a fixed order; other names are appended.
- `blog/figures/data/solver_eval.csv`: `eval_harness.py`'s per-run CSVs concatenated with a `config` column:
  `config, instance, seed, decisions[, wall_s]`. Must include `config == "plain"`; ratios are per (instance, seed).
  CryptoMiniSat rows (`cms*`) are skipped because its decisions are not comparable.

## Numbers behind the "done" data figures

- Fig. 2 / `fig11`: Nov 20 evaluation-harness run (100 × CRYPTO(20), seeds 1–5): plain 45,692 mean decisions;
  decisions/plain 0.26 (`-rnd-init`), 0.24 (random w), 0.12 (mean, iter 1), 0.13 (GIN, iter 1); wall/plain 0.20,
  0.18, 0.43 (CMS GJ on), 0.13, 0.13.
- Fig. 7 / `fig10`: the mean-vs-1-WL add-on run, "does RLAF's mean aggregation reach the 1-WL partition?" table: vars tied
  27.2% (val22, 200) and 24.7% (test20, 100); non-unit vars tied 0%; mean without degree 100%.
