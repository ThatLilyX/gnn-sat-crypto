# GNN architectures w/ RLAF for SAT-solver guidance on HiTag2 cryptanalysis (CS224W, Fall 2026)

Lihua (Lily) Xiong's Stanford CS224W course project. It asks whether a **supervised** GNN — trained
to predict which variables sit in a proof's UNSAT core — can guide the Glucose SAT solver on HiTag2
key-recovery instances as well as **RLAF**'s reinforcement-learning guidance, and whether more
**expressive GNN designs** (architectures, and XOR-aware / ANF source graphs) help. The headline result
is this **supervised core-prediction vs. RLAF** comparison.

Built on **RLAF** by Jan Tönshoff and Martin Grohe, *Learning from Algorithm Feedback: One-Shot SAT
Solver Guidance with GNNs* (ICLR 2026, [arXiv:2505.16053](https://arxiv.org/abs/2505.16053)),
[toenshoff/RLAF](https://github.com/toenshoff/RLAF), MIT license (see `LICENSE`). Upstream history is
kept on `main`; this project's work is on `variants`.

Blog: [What Speeds up a SAT Solver Most on Cryptanalysis Instances - a More Expressive GNN, a Different Source Graph, or RLAF Training?](https://gnn-sat-crypto-blog.vercel.app/post.html)

## Repository layout

**Added by this project** (the contribution — all on `variants`):

| Path | What |
|---|---|
| `coretask/` | This project's supervised code: models, graph construction, training, prediction |
| `coretask/anf.py` | Builds the **ANF algebraic graph** from each CNF — recovers the cipher's equations from the Grain-of-Salt comment lines (pure text, no solver) |
| `coretask/data.py` | CNF → graph construction, including the **XOR-aware graph** (`find_xor_constraints`) |
| `coretask/models.py` | The GNN architectures on the CNF graph (`mean`, `gin`, `gps`, `rni`) and the two source-graph layers (`XORLayer`, `ANFLayer`) |
| `coretask/train.py` · `predict.py` | Supervised core-prediction training and per-variable prediction |
| `scripts/` | Data generation, core labelling, benchmark runners and macOS builds (run from the repo root) |
| `tools/` | `wl_refine.py` (1-WL colour refinement), `count_xors.py` |
| `eval_harness.py` | Solver-only evaluation: plain Glucose, `-rnd-init`, random weights, CryptoMiniSat |

**From the RLAF base** (upstream code this project builds on and compares against):

| Path | What |
|---|---|
| `train_rlaf.py` · `train_supervised.py` | RLAF's own RL / supervised training entry points (the RLAF side of the comparison) |
| `src/model/modules.py` | RLAF's GNN layers, including the GIN variant (`model.aggr=gin`) |
| `solvers/`, `third_party/` | Bundled SAT solvers and tools (Glucose, CaDiCaL, drat-trim, Grain-of-Salt, march) |
| `lambda/` | Linux GPU instance setup |
| `logs/` | Run logs behind the reported numbers |

## Setup

Create the conda environment and install dependencies (one environment serves both RLAF and this
project's `coretask/`):
```bash
conda create -n rlaf python=3.12
conda activate rlaf
pip install -e .
pip install torch-scatter torch-sparse -f https://data.pyg.org/whl/torch-2.5.0+cu124.html   # cu124 → your CUDA version, or cpu
```

Build the solvers (requires gcc ≥ 10):
```bash
bash build_solvers.sh                      # Glucose (+ the other upstream solvers)
bash scripts/build_core_tools_macos.sh     # macOS only: native CaDiCaL + drat-trim → solvers/cadical/darwin/
```
Core labelling uses **CaDiCaL** (DRAT proof) → **drat-trim** (core extraction); `src/solving/core.py`
finds them automatically (override with `CADICAL_BIN` / `DRATTRIM_BIN`). The shipped
`solvers/cadical/` binaries are x86-64 Linux, hence the macOS build above.

Data: this project's HiTag2 dataset is on Hugging Face (step 1 below). RLAF's original
3SAT / coloring / crypto data is a **separate** download — `data.zip` from
[figshare](https://figshare.com/s/5153ef90859327932238), unzipped in place — and is needed only to
reproduce the upstream RLAF experiments.

## This project: supervised core-prediction vs. RLAF

Two ways to turn a GNN into solver guidance, compared head-to-head on HiTag2:

- **Supervised.** Label each training instance with its UNSAT core (the variables a
  proof actually needs), train a GNN to predict every variable's core probability `p_core`, and turn
  those predictions into Glucose branching weights `w = 1 + α·p_core`. No solver in the training loop.
- **RLAF.** Reinforcement learning from algorithm feedback — the GNN's weights are rewarded
  by how much they speed the solver up (`train_rlaf.py`;
  [Running the RLAF comparison](#6-running-the-rlaf-comparison) below).

The project's **headline result is this supervised-vs-RLAF comparison**; on top of it, the supervised
side sweeps a grid of GNN designs. All commands run from the repo root (`RLAF/`) inside the `rlaf`
conda environment from [Setup](#setup).

**Six supervised designs on a source-graph × architecture grid.** The sweep varies two independent
dimensions — the **source graph** built from each instance (3 choices) and the **GNN architecture**
run on it (4 choices), a 3 × 4 space of 12 combinations. It tests **6 of the 12**: all four
architectures on the plain CNF graph, plus the two richer source graphs with the baseline `mean`
architecture. Cells below are the `--model` flags; `—` is an untested combination.

| source graph ↓ \ GNN arch → | `mean` | `gin` (sum) | `gps` (attention) | `rni` (random feats) |
|---|---|---|---|---|
| **CNF** (literal–clause) | `mean` | `gin` | `gps` | `rni` |
| **XOR-aware** ([`coretask/data.py`](coretask/data.py)) | `xor` | — | — | — |
| **ANF algebraic** ([`coretask/anf.py`](coretask/anf.py)) | `anf` | — | — | — |

The three source graphs are the plain CNF (literal–clause) graph, the **XOR-aware** graph (CNF plus
one node per XOR constraint recovered from the clauses), and the **ANF algebraic** graph (the
cipher's own equation graph — one node per LFSR feedback relation / filter / output bit). The two
richer graphs reuse the `mean` backbone — they add their extra nodes, then message-pass as mean — so
they isolate the effect of the *graph* from the effect of the *architecture*.

Building the ANF source graph is this project's main graph-level contribution:
[`coretask/anf.py`](coretask/anf.py) constructs it straight from a CNF, recovering the cipher's
equations from the comment lines Grain-of-Salt writes into every instance (the full variable
dictionary and `c group <g> <label>` lines) by pure text parsing with no solver call. Both richer
graphs are built from the same CNF files — no extra data.

> **Data availability.** The full dataset — every split plus the UNSAT-core labels, ~8.9 GB — is
> published at
> **[huggingface.co/datasets/lilyxiong624/gnn-sat-crypto-hitag2](https://huggingface.co/datasets/lilyxiong624/gnn-sat-crypto-hitag2)**.
> You can download it directly (step 1) or regenerate it from fixed seeds with the commands below.

### 1. Generate CRYPTO data (or download it)

Download the published dataset into `data/paper/` (skips steps 1–2 entirely). Each split is a
`<split>.tar.gz` archive that extracts in place (the CNFs carry the ANF algebra in their comments,
so this also covers the ANF source graph):
```bash
python - <<'PY'
from huggingface_hub import hf_hub_download
import tarfile, os
REPO = "lilyxiong624/gnn-sat-crypto-hitag2"
os.makedirs("data/paper", exist_ok=True)
for s in ["train22","val22","test20","test18","test15","test12","test10","train15","val15"]:
    tgz = hf_hub_download(REPO, f"{s}.tar.gz", repo_type="dataset")
    tarfile.open(tgz).extractall("data/paper")
PY
```

Or regenerate it. Paper-scale HiTag2 instances (train: 20k × CRYPTO(22); val: 200 × CRYPTO(22);
test: 100 each of CRYPTO(20/15/10)), written to `data/paper/{train22,val22,test20,test15,test10}`:
```bash
bash scripts/gen_paper_data.sh
```
Or generate one set directly — `gen_crypto.sh <num_vars> <count> <seed> <out_dir>`:
```bash
bash scripts/gen_crypto.sh 22 20000 0 data/paper/train22
```

### 2. Generate UNSAT-core labels

**Skip this step if you downloaded the dataset** — the published archives already include the
`<file>.core_vars.npy` labels for the splits the pipeline uses (`train22`, `val22`, `test20`), so
training can start straight away. Run this step only to label CRYPTO instances you generated
yourself in step 1.

Labels are cached next to each CNF as `<file>.core_vars.npy` (what the dataset loader reads); a
per-file summary CSV is also written. Label the training and validation splits:
```bash
python scripts/gen_core_labels.py "data/paper/train22/*.cnf" --num 4000 --out logs/core_labels_train22.csv
python scripts/gen_core_labels.py "data/paper/val22/*.cnf"              --out logs/core_labels_val22.csv
```
`--num 4000` labels the first 4000 instances (0 = all); `--workers` defaults to all cores.

### 3. 1-WL expressivity check

Before training anything, a graph-theory diagnostic bounds what the architecture axis can possibly
buy: a 1-WL colour-refinement pass on the literal–clause graph
([`tools/wl_refine.py`](tools/wl_refine.py)) counts how many variables **no** such GNN can tell apart.
`--compare` runs standard 1-WL, RLAF's mean layer (with and without the degree features) and GIN (sum)
on each instance and compares their stable partitions:
```bash
python tools/wl_refine.py data/paper/val22/*.cnf  --compare --summary --jobs 8
python tools/wl_refine.py data/paper/test20/*.cnf --compare --summary --jobs 8
```
A single variant instead of the comparison — standard 1-WL from the textbook node-type start, or
RLAF's mean layer on its degree features — with the true automorphism orbits as the ground-truth
ceiling:
```bash
python tools/wl_refine.py data/paper/val22/*.cnf --mode wl   --init type     --orbits
python tools/wl_refine.py data/paper/val22/*.cnf --mode mean --init degree
```

### 4. Train the supervised core-prediction GNNs

Each run writes `runs/core/<model>_s<seed>/` with `best.pt`, `metrics.json` (test20 AUROC/AP), and
`preds_test20.npz`. Defaults: 20 epochs, 128 channels, 6 layers (`coretask/train.py`). Runs are
resumable and skip any seed already finished.

Train all six designs across 3 seeds — the architecture variants plus the two source-graph changes:
```bash
bash scripts/run_all_core.sh     # mean, gin, gps, rni, and the XOR-aware source graph — 3 seeds each
bash scripts/run_anf.sh          # ANF source graph — needs its own graph cache, 3 seeds
```
A single run (also handy for a quick smoke test):
```bash
python -m coretask.train --model mean --seed 0
python -m coretask.train --model mean --seed 0 --channels 64 --layers 4 --train-n 200 --epochs 2   # quick check
```

### 5. Predict and evaluate the guided solver

Write per-variable predictions for a split, then run the guided-solver harness (it chooses one α on
`val22`, then scores every model on the test sets):
```bash
python -m coretask.predict --split val22  --runs runs/core/*_s*
python -m coretask.predict --split test20 --runs runs/core/*_s*
bash scripts/run_core_eval.sh      # α-selection on val22 + guided Glucose on CRYPTO(20…10); logs/core_eval.log
```
Baselines and the label-based oracle: `scripts/eval_baselines.py`, `scripts/oracle_core_weights.py`.

### 6. Running the RLAF comparison

The other half of the project trains the GNN RLAF's way — reinforcement learning (GRPO) that rewards
fewer solver decisions — instead of on supervised core labels, so the two training signals can be
compared. These runs call `train_rlaf.py` (upstream, unchanged) through this project's wrapper
[`scripts/run_rl_train.sh`](scripts/run_rl_train.sh) with the configs in `configs/`; they use the same
CRYPTO data from step 1 (`data/paper/...`) and a GPU (trained on an L4). Each run resumes after a spot
preemption — it continues from `<run>/last.pt` and skips a run already marked `DONE`.

Train the two base RL policies (identical settings, only the layer differs, so they compare directly):
```bash
bash scripts/run_rl_train.sh config_rl_short runs/rl_mean_s0   # mean backbone, 200-iteration GRPO
bash scripts/run_rl_train.sh config_rl_gin   runs/rl_gin_s0    # GIN backbone
```

**Fine-tuning step — the best guide overall.** `config_rl_ft15` continues GRPO from the mean policy's
`best.pt` on the harder CRYPTO(15) instances ([`configs/config_rl_ft15.yaml`](configs/config_rl_ft15.yaml)).
It is the one model that pulls clearly ahead on the hardest test set — **0.44× plain decisions on
CRYPTO(10)**, against 0.67× for the un-fine-tuned mean policy:
```bash
bash scripts/run_rl_train.sh config_rl_ft15 runs/rl_mean_ft15  # fine-tune the mean policy on CRYPTO(15)
```
Or launch every RL run at once, each in its own tmux session sharing the GPU:
```bash
bash scripts/start_rl_queue.sh
```

Score every RL policy (mean, GIN, fine-tune) on all five test sets with
[`scripts/run_rl_eval.sh`](scripts/run_rl_eval.sh). An RL policy sets Glucose's weights directly, so
there is no α to choose:
```bash
bash scripts/run_rl_eval.sh     # → results/rlcmp_test{20,18,15,12,10}
```

## Third-party components & licenses

This repository aggregates several independently-licensed programs, each keeping its own
license file. **My own additions** (`coretask/`, `tools/`, `scripts/`, and other project code)
and the **RLAF** base I build on are MIT-licensed; three bundled components are **GPLv3**. The
top-level [`LICENSE`](LICENSE) is MIT and covers my code together with RLAF — it does *not*
relicense the GPLv3 components below, which remain under their own terms.

| Component | Path | License | Copyright |
|---|---|---|---|
| RLAF (base framework) | `/` (`LICENSE`) | MIT | © 2025 toenshoff (Jan Tönshoff & Martin Grohe) |
| My project additions | `coretask/`, `tools/`, `scripts/` | MIT | © 2026 ThatLilyX |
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
