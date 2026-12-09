# GNN architectures for SAT-solver guidance on cryptanalysis (CS224W, Fall 2026)

Lihua (Lily) Xiong's Stanford CS224W course project. It compares GNN architectures for guiding the Glucose
SAT solver on HiTag2 key-recovery instances. See [`PLAN.md`](PLAN.md) for the plan and
[`notes/SETUP_NOTES.md`](notes/SETUP_NOTES.md) for setup, measurements and findings so far.

Built on **RLAF** by Jan Tönshoff and Martin Grohe, *Learning from Algorithm Feedback: One-Shot SAT Solver
Guidance with GNNs* (ICLR 2026, [arXiv:2505.16053](https://arxiv.org/abs/2505.16053)),
[toenshoff/RLAF](https://github.com/toenshoff/RLAF), MIT license (see `LICENSE`). Upstream history is kept
on `main`; this project's work is on `variants`.

| Path | What |
|---|---|
| `src/model/modules.py` | GNN layers, including the GIN variant (`model.aggr=gin`) |
| `eval_harness.py` | Solver-only evaluation: plain Glucose, `-rnd-init`, random weights, CryptoMiniSat |
| `tools/` | `wl_refine.py` (1-WL colour refinement), `count_xors.py` |
| `scripts/` | Benchmarks, data generation and macOS builds; run from the repo root |
| `lambda/` | Linux GPU instance setup |
| `logs/` | Logs behind the numbers in `notes/SETUP_NOTES.md` |

## Third-party components & licenses

This repository aggregates several independently-licensed programs, each keeping its own
license file. **My own additions** (`coretask/`, `tools/`, `scripts/`, and other project code)
and the **RLAF** base I build on are MIT-licensed; three bundled components are **GPLv3**. The
top-level [`LICENSE`](LICENSE) is MIT and covers my code together with RLAF — it does *not*
relicense the GPLv3 components below, which remain under their own terms.

| Component | Path | License | Copyright |
|---|---|---|---|
| RLAF (base framework) | `/` (`LICENSE`) | MIT | © 2025 toenshoff (Jan Tönshoff & Martin Grohe) |
| My project additions | `coretask/`, `tools/`, `scripts/` | MIT | © 2026 Lily Xiong |
| Glucose | `solvers/glucose/` | MIT | © 2023 Gilles Audemard |
| Glucose (weighted) | `solvers/glucose_weighted/` | MIT | © 2023 Gilles Audemard |
| CaDiCaL | `third_party/cadical/` | MIT | © Biere et al. |
| DRAT-trim | `third_party/drat-trim/` | MIT | © 2014–2016 Heule & Wetzler (UT Austin) |
| Grain-of-Salt — `espresso/` | `third_party/grainofsalt/` (`LICENSE-MIT`) | MIT | — |
| **march** | `solvers/march/` | **GPLv3** | — |
| **march (weighted)** | `solvers/march_weighted/` | **GPLv3** | — |
| **Grain-of-Salt — `generator/`** | `third_party/grainofsalt/` (`LICENSE-GPL`) | **GPLv3** | — |

These programs are used as **separate executables** (invoked as subprocesses), not linked into
the Python code, so the MIT-licensed code is not a derivative work of the GPLv3 tools and keeps
its MIT license. The CNFs and solver statistics they produce are data, not covered by the GPL.
The GPLv3 components are shipped here as **source**, which is what GPLv3 requires; anyone
redistributing them must keep their `COPYING` / `LICENSE-GPL` files and provide the corresponding
source. Reproducing RLAF or Glucose source verbatim elsewhere must carry the MIT notice.

The paper's guided-solver results use **Glucose** (MIT); **march** is a secondary
branching-heuristic solver and is not needed to reproduce the blog's numbers.

---

*Upstream README follows.*

## RLAF

## Setup
We recommend using the package manager [`conda`](https://docs.conda.io/en/latest/). Once installed run
```bash
conda create -n rlaf python=3.12
conda activate rlaf
```

Install all dependencies via
```bash
pip install -e .
pip install torch-scatter torch-sparse -f https://data.pyg.org/whl/torch-2.5.0+cu124.html
```
Replace `cu124` with your cuda version or `cpu` when working without an nvidia gpu.

Build sat solvers from source. Ensure that the version of gcc is at least 10 or higher:
```bash
bash build_solvers.sh
```

Download the data.zip at [this](https://figshare.com/s/5153ef90859327932238) link. Place it in the RLAF-Supplement directory and unzip:
```bash
unzip data.zip
```

## Training

To train our main RLAF-guided glucose models run the following
```bash
python train_rlaf.py model_name=GNN_Glucose_3SAT solver.solver=glucose dataset.train_path=data/training/3sat/*/*.cnf dataset.val_path=data/validation/3sat/*/*.cnf optim.lr=0.0001 training.kl_penalty=0.1
python train_rlaf.py model_name=GNN_Glucose_Coloring solver.solver=glucose dataset.train_path=data/training/coloring/*/*.cnf dataset.val_path=data/validation/coloring/*/*.cnf optim.lr=0.00005 training.kl_penalty=1.1
python train_rlaf.py model_name=GNN_Glucose_Crypto solver.solver=glucose dataset.train_path=data/training/crypto/*.cnf dataset.val_path=data/validation/crypto/*.cnf optim.lr=0.00005 training.kl_penalty=0.1
```

To train our main RLAF-guided march models run the following
```bash
python train_rlaf.py model_name=GNN_March_3SAT solver.solver=march dataset.train_path=data/training/3sat/*/*.cnf dataset.val_path=data/validation/3sat/*/*.cnf optim.lr=0.0001 training.kl_penalty=1.0
python train_rlaf.py model_name=GNN_March_Coloring solver.solver=march dataset.train_path=data/training/coloring/*/*.cnf dataset.val_path=data/validation/coloring/*/*.cnf optim.lr=0.00001 training.kl_penalty=0.1
python train_rlaf.py model_name=GNN_March_Crypto solver.solver=march dataset.train_path=data/training/crypto/*.cnf dataset.val_path=data/validation/crypto/*.cnf optim.lr=0.00001 training.kl_penalty=0.1
```

Training the supervised models:
```bash
python train_supervised.py model_name=GNN_Backbone_3SAT target=backbone dataset.train_path=data/training/3sat/sat/*.cnf dataset.val_path=data/validation/3sat/sat/*.cnf
python train_supervised.py model_name=GNN_Core_Coloring target=core dataset.train_path=data/training/coloring/*/*.cnf dataset.val_path=data/validation/coloring/unsat/*.cnf
python train_supervised.py model_name=GNN_Core_Crypto target=core dataset.train_path=data/training/crypto/*.cnf dataset.val_path=data/validation/crypto/*.cnf
```

## Evaluation

Run the following script to evaluate the RLAF-guided Glucose solver on 3SAT problems with 450 variables:
```bash
python evaluate_guided_solver.py model_name=GNN_Glucose_3SAT dataset.eval_path=data/test/3sat/450/*.cnf
```
The instance-wise results will be written to a file (`solver_stats.csv`) in the model dir.

To evaluate the supervised models use the `ìs_supervised` flag:
```bash
python evaluate_guided_solver.py model_name=GNN_Backbone_3SAT dataset.eval_path=data/test/3sat/450/*.cnf is_supervised=True pred_scale=10.0
```

To evaluate the base solver run the following script:
```bash
python evaluate_base_solver.py solver.solver=glucose dataset.eval_path=data/test/3sat/450/*.cnf
```
The instance-wise results will be written to the file `runs/glucose/solver_stats.csv`.