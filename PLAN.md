# Plan: GNN architectures for SAT-solver guidance on HiTag2 (Dec 4 → Dec 10, 2026)

Solo CS224W final project (type 1: real-world application → Medium blog post + Google Colab).
Due **Thu Dec 10, 11:59pm PT**; target submitting Dec 10 afternoon.

## Goal

Compare GNN architectures for guiding a SAT solver on HiTag2 key-recovery instances (Grain-of-Salt CRYPTO(n)).
**Decided Dec 4: no RL (GRPO) training at all**, in the experiments or the notebook. The project compares graph
models only, all trained on supervised UNSAT-core prediction. RLAF stays as the method we build on and cite.

**Why supervised core prediction.** Every CRYPTO(n) instance is UNSAT, and the Nov 20 ablation showed the
solver gain comes only from the variable weights (branching order), not polarity. Variables in the UNSAT core
are the ones a short refutation branches on, so predicting core membership is a node-classification task on
the literal–clause graph. Labels are computed once per instance (CaDiCaL + drat-trim), so training needs no
solver calls. RLAF already ships this path: `train_supervised.py dataset.target=core`.

## Models (same task, data and budget)

| # | Model | Question | Status |
|---|---|---|---|
| 1 | NeuroSAT-style mean MPNN (RLAF's GNN) | baseline | exists |
| 2 | GIN (sum + MLP) | does more expressive aggregation help? | exists (`model.aggr=gin`) |
| 3 | GPS graph transformer (`GPSConv` + Laplacian PE) | does long-range attention across rounds help? | to build |
| 4 | XOR-aware heterogeneous graph (`HeteroConv`) | does a better input graph beat a better architecture? | to build (`tools/count_xors.py` finds XORs) |
| 5 | Random node features (RNI) | does symmetry breaking beyond 1-WL help? | stretch |

The Nov 20 1-WL diagnostic (`tools/wl_refine.py`) predicts #2 and #5 won't help; the experiments test that.

## Metrics

1. Core prediction: AUROC and average precision on held-out instances.
2. Solver: predictions → Glucose weights; median decisions vs plain Glucose on 100 × CRYPTO(20).
   Baselines: plain Glucose, `glucose -rnd-init` (5 seeds), random weights, CryptoMiniSat.

## Schedule

| Day | Work | Done when |
|---|---|---|
| Fri 12/4 | Private repo. Build CaDiCaL + drat-trim, fix `src/solving/core.py` path, generate core labels for ~2K CRYPTO(22). **Gate:** label balance; if nearly all variables are in the core, switch to a proof-frequency label. Check GCP GPU quota. | labels checked |
| Sat 12/5 | One PyG training loop for core prediction; add GPS and XOR-hetero; debug all on a small set (Mac) | 4 models train |
| Sun 12/6 | Real training: 4 models × 3 seeds on GPU (Colab or GCP L4, < $50) | results table 1 |
| Mon 12/7 | Solver evaluation + baselines; WL figure. | results table 2, figures |
| Tue 12/8 | Colab notebook, tested end to end on a fresh runtime | runs top to bottom |
| Wed 12/9 | Blog post (Markdown → Medium draft): figures, PyG snippets, refs [1], [2] | Medium draft |
| Thu 12/10 | Buffer, polish, publish dataset; submit draft link + Medium account name + Colab link | submitted |

Cut: Simon transfer (SAT4CryptoBench), CryptoMiniSat with GNN guidance.

## Submission requirements (handout §1.5, §4.1, §4.4, §6)

- Blog post (50): motivation & data/task (10), model explanation (10), insights + results (10), figures (10),
  code snippets (10). ~10 min read. Starts with "By Lihua (Lily) Xiong as part of the Stanford CS224W course
  project." Share the **draft** link; do not publish.
- Colab (25): code correctness & design (15), documentation (10). Must contain all code to reproduce the
  blog's results (preprocessing, model, train/eval) with comments per cell. Graders can't open a private
  repo, so model/train/eval code lives inline in the notebook.
- Medium account name (5).
- Data must be public: host a small slice (~2K train + 100 test CNFs + labels) on Hugging Face.
- Credit RLAF (MIT, Tönshoff & Grohe) in README and post.

## Risks

- **Core-supervised guidance was weak in the paper.** On CRYPTO, RLAF beat a GNN trained to predict the core
  (paper Fig. 4), and the best scaling was w = 1 + 0.01·p_core (Table 5), which keeps weights nearly uniform.
  Mitigations: (a) our question is *relative* (architecture A vs B on the same objective), so a weak objective
  still ranks architectures; (b) the Nov 20 ablation showed weight *ranking* drives the gain (weights spanning
  0.986–0.988 cut decisions 7×), so tune the scaling on validation (solver-only, cheap) and report against random
  weights and `-rnd-init`, not only plain Glucose.
- **Labels uninformative** (nearly all variables in the core): checked Dec 4; fallback is proof-frequency labels.

## Compute

$50 GCP student credits. A paper-scale RLAF run (K=2000, N=100, M=40) is ~$35–85 on a g2-standard-32, so
RL is dropped. All training and GNN inference run on a GPU (GCP L4 or Colab); solvers, label
generation and graph preprocessing are CPU-only.
