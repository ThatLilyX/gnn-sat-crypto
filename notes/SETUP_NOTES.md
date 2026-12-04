> **Moved into the repo on 2026-12-04.** These notes were written in the workspace `cs224w-rlaf/`, next to `RLAF/`.
> The workspace's `scripts/` and `logs/` now live at `RLAF/scripts/` and `RLAF/logs/`. Run the Python scripts from the repo root as
> `python scripts/<name>.py`; the shell scripts still expect `third_party/` next to the repo.

# RLAF on HiTag2 CRYPTO(n): macOS smoke test and follow-up

2026-11-20 · Apple M4 Max (12 performance + 4 efficiency cores), 64 GB RAM, macOS 26.6.2 (arm64) ·
set up and run by Claude for Lily's CS224W project. Every number below comes from a file in `logs/` or
`RLAF/results/`.

The follow-up (GIN, evaluation harness, XOR count, Lambda readiness) comes first. The smoke-test notes start
at "Smoke test summary"; where the follow-up changed something there, the old text says so.

## Follow-up: GIN, evaluation harness, XOR count, Lambda readiness (branch `variants`)

### Summary

- **GIN** (`model.aggr=gin`) trains. After 2 GRPO iterations it is level with the mean-aggregation
  baseline: validation decisions 14,628 → 1,481 (mean: 14,761 → 1,655), and 5,839 vs 5,507 mean decisions
  on the 100-instance test set, which is within noise.
- **Harness** (`eval_harness.py`; 100 × CRYPTO(20), 5 seeds):
  - Plain Glucose needs 45,692 mean decisions.
  - Without learning, `-rnd-init` needs 0.26× and random weights 0.24×.
  - CryptoMiniSat takes 0.43× plain Glucose's wall time. Gauss–Jordan on or off makes no difference.
  - The two 2-iteration policies need 0.12–0.13×, about half of what random weights need.
- **XORs:** a pattern detector finds 160–180 complete XOR encodings per instance, mostly over 7 variables.
  Their clauses make up 76% of all clauses.
- **Throughput:** solver workers now get file paths instead of pickled clause lists.
  - calls/s at 8/12/16 workers: 133/146/149 before, 154/170/175 after (+16%).
  - The parent's 0.9 ms of pickling per call is gone.
  - The 20K training set needs 18 GB of RAM instead of 53 GB.
- **Lambda:**
  - `lambda/setup.sh` sets up a fresh instance. Steps 1, 3, 4 and 5 passed in an x86-64 Ubuntu 22.04
    container. The GPU steps (2, 6, 7) can only run on the real box.
  - `configs/config_timing_lambda.yaml` runs 20 paper-scale GRPO iterations. It logs per-phase times, peak
    RAM and peak GPU memory.
  - The paper-scale data is generated and packed into `transfer/crypto_paper.tar.zst` (601 MB).
- **Left with Lily:** the structural variant (XOR-aware graph or RNI) is not built, and where the code lives
  is not decided. Nothing was pushed, and no repos, forks or PRs were created.

### Commits

RLAF branch `variants`, off `macos-smoke` (`cd0fcde`), local only:

| commit | change |
|---|---|
| `3de5a67` | GIN variant of the GNN layer (`model.aggr=gin`) |
| `ef30287` | Solver workers get CNF file paths instead of pickled clause lists; `DimacsCNFDataset(keep_clauses=False)` |
| `7b10c6b` | `eval_harness.py` and `tools/count_xors.py` |
| `1331dd7` | `src/profiling.py` (per-phase times, peak RAM and GPU memory), `lambda/setup.sh`, `configs/config_timing_lambda.yaml` |
| `3baef0d` | Harness config `cms_gj_forced` |
| `3cbd86b` | `lambda/setup.sh`: Grain-of-Salt build on glibc (found by the container test); non-interactive apt |
| `7d7493e` | Timing commands use `python -u` and write a log file |
| `01dc099` | `tools/wl_refine.py` (moved from `scripts/`) with `--mode mean` and `--compare` (second follow-up; see the mean-vs-1-WL add-on) |

Outside the repo:
- New scripts: `scripts/gen_paper_data.sh`, `bench_solver_input.py`, `mem_train_step.py` and
  `dataset_ram.py` (see the scripts table).
- `third_party/cms-v5.18.0/`: CryptoMiniSat release binaries.
- `transfer/`: the data tarball and git bundle for the Lambda box.
- Data and results: `RLAF/data/paper/` and `RLAF/results/harness_test20/`.

### 1. GIN variant (`src/model/modules.py::GINLayer`)

`model.aggr=gin` replaces every `GNNLayer` with a `GINLayer`. Everything else is unchanged: d=256, L=10, the
input encoder, the output head and the training settings. Both layers use the same update shape: a 2-layer
SiLU MLP, a residual connection and LayerNorm, clauses first, then literals.

| | baseline (`aggr: [mean]`) | GIN-ε (`model.aggr=gin`), Xu et al. 2019 |
|---|---|---|
| clause update | `c ← LN(c + MLP([c ‖ mean_{l∈c} l]))` | `c ← LN(c + MLP((1+ε_c)·c + Σ_{l∈c} l))` |
| literal update | `l ← LN(l + MLP([l ‖ ¬l ‖ mean_{c∋l} c]))` | `l ← LN(l + MLP([(1+ε_l)·l + Σ_{c∋l} c ‖ ¬l]))` |
| ε | – | learnable, one per node type and layer, starts at 0 |
| parameters | 5.00M | 3.69M |

- **Fewer parameters.** GIN adds the node's own embedding into the sum instead of concatenating it, so each
  MLP's first layer takes d fewer inputs.
- **Negation kept as an input.** The negated literal stays a concatenated input, as in the baseline. It is a
  one-to-one pairing, not a neighbourhood, so it is not summed with the clause messages.
- **Shared adjacency.** `cached_adjacency()` builds the clause↔literal adjacency once per batch and both
  layer types reuse it.

2-iteration check (`logs/train_gin_try1.log`). It is the smoke command from "Commands that worked" step 5
plus `model.aggr=gin model_name=smoke_crypto22_gin`, so N=20, M=40, 50 steps, CPU.

| | GIN | mean (smoke run) |
|---|---|---|
| validation mean decisions (5 instances), iteration 0 → 1 | 14,628 → 1,481 | 14,761 → 1,655 |
| train mean decisions (sampled), iterations 0 / 1 | 2,979 / 3,068 | 2,992 / 3,010 |
| solver phase, 800 calls | 5.5 / 7.6 s | 5.1 / 6.5 s |
| GNN update, 50 steps, CPU | 554 / 549 s | 518 / 528 s |
| whole run | 1,135 s | 1,079 s |
| peak RSS, main / process tree | 11.3 / 13.8 GB | 13.1 / 16.1 GB |

- **The GIN update was slower here only because of load.** Paper-data generation and the XOR count ran on
  the same Mac for the first 13 of its 19 minutes. In isolation, one forward + backward on a paper-scale
  batch takes 9.4 s for GIN and 12.6 s for mean (`logs/mem_train_step.log`).
- **On the harness test set** (section 2), GIN's iteration-1 checkpoint needs 5,839 mean decisions against
  5,507 for mean. Per instance, GIN needs fewer decisions on 36% of them (geometric-mean ratio 1.06, range
  0.70–1.70). After 2 iterations that is noise, not a result.

### 2. Evaluation harness (`eval_harness.py`)

The harness is solver-only and runs on the Mac or the Lambda box. One command scores baselines and policy
checkpoints on a fixed test set over several solver seeds:
- It writes `<out>/<config>.csv`, one row per (instance, seed). Each row has decisions, conflicts,
  propagations, solver CPU s, wall s, the result, a timeout flag and, for policies, the GNN forward time.
- It rebuilds `<out>/summary.md` from every CSV in `<out>`, so configs can be added later.
- An existing CSV is reused unless `--force` is given. `plain` is always included as the reference.

| config | what runs |
|---|---|
| `plain` | Glucose 4.2.1 as RLAF calls it (`-rnd-freq=0.0 -K=0.1`) |
| `rnd_init` | the same plus `-rnd-init` (random initial VSIDS activities) |
| `random_w` | guided Glucose, default polarity, w ~ LogNormal(0, 0.1) i.i.d. per variable, drawn per (seed, instance) |
| `cms_gj_on` | CryptoMiniSat 5.18.0 defaults: XOR recovery + Gauss–Jordan elimination (which may switch itself off) |
| `cms_gj_forced` | the same with `--autodisablegauss 0` |
| `cms_gj_off` | `--maxnummatrices 0`: XORs are still recovered, but there is no Gauss–Jordan matrix |
| `policy=<ckpt>` | guided Glucose with the policy's mode, as in `evaluate_guided_solver.py`. Mean and GIN checkpoints both work. The GNN forward runs on CPU at batch size 1 and is timed separately. |

- Every run is its own solver process. `--timeout` is passed as Glucose `-cpu-lim` and CryptoMiniSat
  `--maxtime`.
- `--workers` runs jobs in parallel, in shuffled order so that no config always gets the busiest slots.
- CryptoMiniSat is found via `--cms`, `$CMS_BIN`, the PATH, then `solvers/cryptominisat/cryptominisat5`.
  `lambda/setup.sh` puts it there. On the Mac that path is a symlink to
  `third_party/cms-v5.18.0/mac-arm64/cryptominisat5`.

```bash
cd RLAF && source ../.venv/bin/activate
python eval_harness.py --test "data/paper/test20/*.cnf" --out results/harness_test20 --seeds 1 2 3 4 5 \
  --workers 8 --timeout 300 --configs plain rnd_init random_w cms_gj_on cms_gj_forced cms_gj_off \
  "policy=runs/smoke_crypto22_try1/iter=1.pt" "policy=runs/smoke_crypto22_gin/iter=1.pt"
```

Results: 100 × CRYPTO(20) (the paper's test set, seed 2) × seeds 1–5 = 500 runs per config, 8 in
parallel. Sources: `RLAF/results/harness_test20/summary.md` and the CSVs; `logs/harness_test20.log`.

| config | timeouts | mean decisions | median decisions | mean wall s | median wall s | mean solver CPU s | decisions / plain | wall / plain | fewer decisions than plain |
|---|---|---|---|---|---|---|---|---|---|
| plain Glucose | 0 | 45,692 | 36,894 | 0.918 | 0.621 | 0.903 | 1.00× | 1.00× | – |
| Glucose `-rnd-init` | 0 | 11,983 | 9,938 | 0.188 | 0.145 | 0.175 | 0.26× | 0.20× | 100% |
| guided Glucose, random w | 0 | 11,117 | 8,484 | 0.169 | 0.124 | 0.152 | 0.24× | 0.18× | 100% |
| CryptoMiniSat, GJ on (default) | 0 | 10,908 | 10,324 | 0.398 | 0.394 | 0.391 | 0.24× | 0.43× | 99% |
| CryptoMiniSat, GJ forced | 0 | 10,908 | 10,324 | 0.399 | 0.394 | 0.392 | 0.24× | 0.44× | 99% |
| CryptoMiniSat, GJ off | 0 | 10,897 | 10,843 | 0.393 | 0.387 | 0.383 | 0.24× | 0.43× | 100% |
| RLAF policy, GIN, iteration 1 | 0 | 5,839 | 4,973 | 0.123 | 0.112 | 0.075 | 0.13× | 0.13× | 100% |
| RLAF policy, mean, iteration 1 | 0 | 5,507 | 4,698 | 0.120 | 0.110 | 0.068 | 0.12× | 0.13× | 100% |

- **Plain Glucose matches the paper roughly.** Its mean of 45,692 decisions compares with 51,294 in the
  paper's Table 1 for CRYPTO(20).
- **Seeds only matter for some configs.** With `-rnd-freq=0`, plain Glucose and the policies give identical
  decisions for all 5 seeds. Only `rnd_init`, `random_w` and CryptoMiniSat vary with the seed.
- **How the ratios are computed.** Ratios are ratios of means over the same (instance, seed) pairs.
  Geometric means of the per-run ratios tell the same story: `rnd_init` 0.25×, `random_w` 0.22×, mean
  policy 0.12×, GIN 0.13×.
- **Learning beats the best no-learning baseline.** Against random weights, the mean policy needs 0.50× the
  decisions and needs fewer on 97% of runs.
- **Wall time excludes the GNN.** Wall time is one solver process (start, parse, solve). The GNN forward
  adds 0.25 s per instance on the Mac's CPU at batch size 1 (mean 0.248 s, GIN 0.244 s), which is more than
  the solver time at this size. The paper reports about 0.11 s on an H100.
- **CryptoMiniSat: compare it on time, not decisions** (it counts decisions differently).
  - It needs 0.43× plain Glucose's wall time, but 2.3× that of guided Glucose with random weights.
  - Gauss–Jordan makes no difference. `cms_gj_forced` gives exactly the same decisions as `cms_gj_on` on all
    500 runs, so GJ was active.
  - Per run, GJ on vs off is a coin flip: GJ needs fewer decisions in 47% of runs (geometric-mean ratio
    on/off 1.12, range 0.56–8.15; wall 1.03×).
- **CryptoMiniSat's decisions differ slightly between the Mac and Linux binaries.** On the first test20
  instance with seed 1 they were 8,814 vs 8,602; the Linux run was emulated and had no time limit. Plain
  Glucose gave the same 47,465 on both. Re-run the CryptoMiniSat baselines on the machine whose numbers are
  reported.

### 3. XOR count (`tools/count_xors.py`, `logs/xor_count.log`)

Grain-of-Salt with `--karnaugh 8` writes HiTag2's XOR equations as plain CNF. A k-variable XOR becomes the
2^(k-1) clauses over those k variables that have one parity of negations.

The detector groups clauses by variable set and counts every group that has all 2^(k-1) clauses of one
parity (k ≥ 2; k = 2 is an equivalence). It misses XORs whose encoding was shortened or split across
helper variables, so it is a lower bound. CryptoMiniSat's own recovery runs after its preprocessing (e.g.
variable elimination) with a minimum size of 3, so its count is not directly comparable.

Findings:
- **160–180 complete XORs per instance**, mostly over 7 variables (89–111 per instance, 64 clauses each).
  The rest are about 10 binary equivalences, 20–30 three-variable XORs, and 10–15 each of sizes 4–6.
- **They cover 76% of all clauses** and about 40% of the variables that occur in clauses.
- **The share barely changes with n.** Harder instances (smaller n) have more clauses and slightly more
  XORs.
- **What this means for the graph.** Each 7-variable XOR appears as 64 separate clause nodes over the same 7
  variables, and about three quarters of all clause nodes are pieces of XORs. This bears on the
  structural-variant decision.

```bash
cd RLAF && python tools/count_xors.py "data/paper/val22/*.cnf" "data/paper/test20/*.cnf" \
  "data/paper/test15/*.cnf" "data/paper/test10/*.cnf" --cms solvers/cryptominisat/cryptominisat5
```

| set | mean clauses | XORs found per instance (min–max) | by size: mean count per instance | clauses in XORs | variables in XORs | CryptoMiniSat recovers (mean size) |
|---|---|---|---|---|---|---|
| val22 (200) | 8,413 | 162.1 (150–176) | 2: 10.1, 3: 29.8, 4: 11.2, 5: 11.3, 6: 10.5, 7: 89.2 | 76.7% | 39.0% | 127.3 (6.0) |
| test20 (100) | 8,760 | 166.1 (154–177) | 2: 10.2, 3: 30.0, 4: 10.8, 5: 11.5, 6: 10.3, 7: 93.4 | 76.7% | 39.4% | 136.1 (6.1) |
| test15 (100) | 9,662 | 174.3 (164–187) | 2: 9.1, 3: 27.8, 4: 10.6, 5: 12.4, 6: 11.2, 7: 103.2 | 76.4% | 40.2% | 152.4 (6.1) |
| test10 (100) | 10,506 | 177.7 (165–187) | 2: 9.5, 3: 19.3, 4: 9.7, 5: 13.7, 6: 14.3, 7: 111.1 | 75.8% | 40.3% | 161.3 (6.2) |

### 4. Lambda readiness (1× A10 24 GB, 30 vCPUs, 226 GiB RAM, x86-64 Ubuntu)

#### 4a. Solver throughput: file paths instead of pickled clause lists

**Before:** for every solver call, the parent pickled the instance's pysat clause list (419 KB) and sent it to
a joblib worker. The worker then rebuilt the DIMACS text in Python.

**After:** the worker gets the CNF's absolute path. `solve_cnf_file` reads the file's bytes and replaces its
`p cnf` header line with `p cnf <vars> <clauses>` plus the `c weight` line (`dimacs_from_file` in
`src/solving/solver.py`). It then pipes the bytes to Glucose.
- `compute_solver_stats(pass_paths=True)` is now the default. `pass_paths=False` keeps the old behaviour
  for the benchmark.
- Both training datasets load with `keep_clauses=False`, which keeps only the PyG graphs.
- Decisions are identical in both modes, so this is a pure speed-up.

Benchmark (`scripts/bench_solver_input.py`, `logs/bench_solver_input.log`): one paper-scale solver phase,
i.e. 100 CRYPTO(22) instances × M=40 = 4,000 guided Glucose calls through `compute_solver_stats`, with the
untrained policy. The modes alternate, with 2 runs per cell.

| workers | calls/s before | calls/s after | speed-up | worker-ms per call, before → after | Glucose CPU ms per call |
|---|---|---|---|---|---|
| 8 | 133 | 154 | 1.16× | 60 → 52 | 45 |
| 12 | 146 | 170 | 1.16× | 82 → 71 | 57 |
| 16 | 149 | 175 | 1.17× | 107 → 92 | 62 / 61 |

- **Parent cost per call:** 419 KB and 0.88 ms of pickling before, 4.5 KB and about 0 ms after. This removes
  the parent-process ceiling of roughly 300–500 calls/s estimated in the smoke test, so all 28 workers on
  the Lambda box can be used.
- **Dataset RAM** (first 2,000 CRYPTO(22) training instances; `scripts/dataset_ram.py`,
  `logs/dataset_ram.log`): 2.66 MB per CNF before and 0.89 MB after. So 20K instances take about 18 GB
  instead of about 53 GB. Loading takes 6.9 ms instead of 8.1 ms per CNF, about 2.3 min for 20K on the Mac.
- **What remains per call:** Glucose itself (45–62 ms CPU) and process start-up. Worker-ms per call grows
  with the worker count because the Mac's last 4 cores are efficiency cores and the calls contend for
  memory bandwidth.

#### 4b. `lambda/setup.sh`

Run it from the cloned repo on a fresh instance. It uses `sudo` for apt; the default `ubuntu` user on
Lambda has passwordless sudo.

| step | what it does | tested |
|---|---|---|
| 1 | apt: build-essential, zlib1g-dev, zstd, curl, git, file. Prints nproc, RAM and `nvidia-smi`. | container ✔ |
| 2 | uv + Python 3.12 venv in `.venv`: torch 2.5.0+cu124 (pytorch.org index), torch-scatter 2.1.2 and torch-sparse 0.6.18 (data.pyg.org wheels for torch 2.5.0+cu124), everything else pinned as on the Mac | resolution only (`uv pip compile` for x86_64-linux, Python 3.12): the torch and PyG cu124 wheels exist, triton 3.1.0 comes with torch, and every other pin resolves with binary wheels for the packages with native code (hydra's `antlr4-python3-runtime` is a pure-Python sdist, as on the Mac) |
| 3 | Glucose + guided Glucose (`make rs`, static); March (optional) | container ✔: static x86-64 ELF; plain Glucose gives the Mac's decisions |
| 4 | CryptoMiniSat 5.18.0 linux-amd64 release binary, sha256-checked, into `solvers/cryptominisat/` | container ✔ |
| 5 | Data: unpack `DATA_TAR`; or with `GENERATE_DATA=1`, build Grain-of-Salt at the pinned commit and generate with the paper's seeds. Then check the file counts. | container ✔ with `GENERATE_DATA=1 NUM_TRAIN=30`; GNU tar 1.34 unpacks a `.tar.zst` made with the Mac command below |
| 6 | torch sees the GPU, and a torch_sparse matmul runs on it | needs the GPU |
| 7 | one short GRPO iteration (N=20, M=40) on val22, validating on test20; log in `runs/lambda_setup_check.log` | needs the GPU |

- **Container test** (`logs/docker_setup_test.log`):
  - Setup: `ubuntu:22.04` for linux/amd64, emulated by the Docker Desktop that was already on the Mac.
    Steps 1, 3, 4 and 5 took 110 s.
  - Output: the generated test20, val22 and first 30 training instances are byte-identical to the Mac's (md5
    of the concatenated files, ignoring Grain-of-Salt's command-line comment).
  - Bug found: Grain-of-Salt didn't build on glibc (`uint` undeclared). Commit `3cbd86b` fixes it.
- **Options:** `STEPS="2 6 7"` runs only some steps. Use `CU=cu121` if the driver is too old for the
  CUDA 12.4 wheels (step 6 says so). `NUM_TRAIN` sets the size of a generated training set.
- **Re-running is safe:** an existing venv, CryptoMiniSat binary and data are reused. If apt reports a
  lock right after boot (unattended upgrades), wait a minute and run the script again.

#### 4c. Timing run (`configs/config_timing_lambda.yaml`, `src/profiling.py`)

The config is the paper's CRYPTO + Glucose setting for 20 iterations:
- N=100, M=40, S=50, batch 20, clip 0.2, KL 0.1, lr 5e-5, AMP, d=256, L=10;
- the 20K training set and 200 validation instances, validating every 5 iterations as a full run does;
- 28 solver workers; only `best.pt` is saved.

Per iteration, the run appends a row to `runs/<model_name>/timing.csv`:
- times for the phases: total, validation, policy sampling, solving, batch build, GNN update and checkpoint;
- the number of solver calls;
- peak RSS of the main process and of the whole process tree, sampled every 0.5 s;
- peak GPU memory, allocated and reserved.

The same values go to wandb as `timing/*`. At the end the run writes `timing_summary.json`: setup times,
mean phase times without the warm-up iteration 0, mean validation time, and `projected_full_run_h` for
K=2000. A 3-iteration CPU check of the profiler is in `logs/profiler_check.log`.

```bash
# on the instance, after setup.sh; inside tmux so a dropped ssh connection doesn't kill the run
cd ~/RLAF && source .venv/bin/activate && mkdir -p runs
WANDB_MODE=offline python -u train_rlaf.py --config-name config_timing_lambda 2>&1 | tee runs/timing_mean.log
WANDB_MODE=offline python -u train_rlaf.py --config-name config_timing_lambda model.aggr=gin \
  model_name=timing_crypto22_gin 2>&1 | tee runs/timing_gin.log
```

Run the two one after the other, not at the same time: each uses 28 solver workers.

What to expect (estimates, not measured):
- Loading the 20K training set takes about 3–4 min.
- Each iteration takes about 30–60 s: 4,000 solver calls on 28 workers, plus 50 GNN steps on the A10.
- So each run takes about 15–30 min, and the two runs about an hour including setup.
- Host RAM: about 18 GB for the dataset plus a few GB for training and workers, far below 226 GiB.
- GPU memory should fit in 24 GB:
  - One forward + backward on a paper-scale batch of 20 CRYPTO(22) graphs (169K clause + 21K literal
    nodes, 1.02M edges) peaks at +12.0 GB (mean) and +10.7 GB (GIN) on CPU in fp32
    (`scripts/mem_train_step.py`, `logs/mem_train_step.log`).
  - Under AMP most saved activations are fp16.
  - The `peak_gpu_allocated_gb` column will show the real figure.

Copy the results back to the Mac (run directories with `timing.csv`, `timing_summary.json` and `best.pt`,
plus the two logs):

```bash
cd ~/Coding/cs224w-rlaf && scp -r "ubuntu@<instance-ip>:RLAF/runs/timing_*" RLAF/runs/
```

Terminate the instance afterwards: Lambda bills while it runs, idle or not.

#### 4d. Paper-scale data and copying to the instance

`scripts/gen_paper_data.sh` generated the paper's sets on the Mac in 770 s (`logs/gen_paper_data.log`), into
`RLAF/data/paper/`:

| set | n | instances | seed | size |
|---|---|---|---|---|
| `train22` | 22 | 20,000 | 0 | 8.09 GB (404 KB per CNF) |
| `val22` | 22 | 200 | 1 | 81 MB |
| `test20` / `test15` / `test10` | 20 / 15 / 10 | 100 each | 2 | 42 / 46 / 50 MB |

- **Side files.** Each directory also has `expected/` with Grain-of-Salt's `.output` files, which RLAF does
  not use.
- **Prefix property.** Grain-of-Salt draws from one random stream per `--seed`, so a shorter run with the
  same seed gives the first instances of a longer one. `data/smoke/train22_100` equals the first 100
  instances of `train22`.
- **Packed data:** `transfer/crypto_paper.tar.zst`, 601.5 MB (8.31 GB unpacked; zstd -10, 20 s). sha256
  `cae86a6eb69668fc78047caf8e926084c23878e303478e23fb545bd1284dd857`.
- **Code:** `transfer/rlaf.bundle` (779 KB, `variants` at `01dc099`) is a git bundle of `main`,
  `macos-smoke` and `variants`. It
  needs no remote, so nothing gets pushed. Re-create it after new commits.

```bash
# on the Mac (both files already exist; these commands refresh them)
cd ~/Coding/cs224w-rlaf
COPYFILE_DISABLE=1 tar --no-mac-metadata --no-xattrs -C RLAF/data -cf - paper \
  | zstd -T0 -10 -f -o transfer/crypto_paper.tar.zst
git -C RLAF bundle create ../transfer/rlaf.bundle main macos-smoke variants
scp transfer/rlaf.bundle transfer/crypto_paper.tar.zst ubuntu@<instance-ip>:~/

# on the instance
git clone -b variants ~/rlaf.bundle ~/RLAF
cd ~/RLAF && DATA_TAR=~/crypto_paper.tar.zst bash lambda/setup.sh 2>&1 | tee ~/setup.log
```

- **Why the tar flags.** They keep macOS metadata out of the archive. Without them, GNU tar prints an
  "unknown extended header keyword" warning for every file.
- **If the upload is slow,** run `GENERATE_DATA=1 bash lambda/setup.sh` instead of passing `DATA_TAR`. It
  builds Grain-of-Salt and generates the same files on the instance, in an estimated 15–20 min (the Mac
  took 770 s).

### Open items from the follow-up

- **Lily's decisions:** the structural variant (XOR-aware graph or RNI) is not built, and where the code
  lives is not decided.
- **Not run on a GPU:** setup steps 2, 6 and 7, and the timing runs. The first hour on the instance will
  show whether the GPU estimates hold.
- **CryptoMiniSat numbers are machine-specific:** its decisions differ slightly between the Mac and Linux
  binaries, and its timings depend on the machine. Re-run the CryptoMiniSat baselines wherever the reported
  numbers come from.
- **GIN vs mean is not a result yet:** the harness numbers come from 2-iteration checkpoints.

## Smoke test summary

- **What ran end to end on the Mac:** Grain-of-Salt generated CRYPTO(n) instances. RLAF then ran 2 GRPO
  iterations with the paper's group size M=40, batch size 20 and 50 steps per iteration (N=20 formulas per
  iteration instead of 100), wrote checkpoints, and was evaluated against plain Glucose on 10 CRYPTO(20)
  test instances. Everything ran on CPU after a few small build and config fixes (no sudo, no Homebrew installs).
- **Measured on the Mac:**
  - Plain Glucose takes 0.19 s per CRYPTO(22) call and 0.70 s per CRYPTO(20) call.
  - One GRPO iteration (800 solver calls) takes about 535 s. Of that, 518–528 s is the 50-step GNN update
    on CPU (10.4 s per step); the solver phase is only 5–6.5 s.
  - Peak memory (RSS) is 13.1 GB for the training process and 16.1 GB for the whole process tree.
- **Full paper run on CRYPTO** (K=2000 iterations, N=100, M=40):
  - About 320 h (13 days) on this Mac, so the Mac is not an option. At `macos-smoke` the 20K-instance
    training set alone also needed about 52 GB of RAM (18 GB on `variants`).
  - About 20 h (bottom-up estimate 14–22 h) on a VM with 1× L4 GPU and 32 vCPUs. The paper reports
    24–48 h on 1× H100 + 48 cores, so plan for 1–2 days per run. The Lambda timing run (follow-up, 4c)
    replaces this estimate with a measurement.
- **Recommended VM (superseded):** this was `g2-standard-32` on GCP (1× L4 24 GB, 32 vCPU, 128 GB RAM).
  Lily has since chosen a Lambda 1× A10 (24 GB, 30 vCPUs, 226 GiB RAM); see the follow-up, section 4.
- **Two findings that matter for the project** (small samples; details below):
  1. **Plain Glucose is a weak baseline on CRYPTO.**
     - The gain comes from the variable *weights*, which set Glucose's initial branching order (VSIDS
       activity). Polarity has no effect.
     - Glucose's own `-rnd-init` (random initial activity, no learning) already needs 0.28× the decisions
       of plain Glucose. The policy after only 2 GRPO iterations needs 0.15×.
     - Report `glucose -rnd-init` (over several seeds) next to plain Glucose.
  2. **1-WL already separates every variable the solver can branch on.**
     - 24–33% of variables do share a 1-WL color class, but all of them are unused variables or occur only
       in a single unit clause.
     - Those classes are exactly the automorphism orbits, i.e. true symmetries.
     - So on this distribution, a more expressive GNN cannot tell apart any more variables.
     - RLAF's mean aggregation reaches exactly this partition, thanks to its log-degree input features
       (310 instances, 2–3 rounds). Without those features the mean would tie every variable.
- **Blockers:** none for the smoke test. For the full run:
  - GPU quota on GCP (moot with Lambda).
  - About 52 GB of RAM for 20K CNFs (fixed on `variants`: 18 GB).
  - The supervised fallback's core-label code needs a path fix and CaDiCaL/drat-trim builds. Otherwise it
    silently produces all-zero labels.

## Workspace layout

```
cs224w-rlaf/
├── SETUP_NOTES.md                 this file
├── RLAF/                          toenshoff/RLAF @ 47408f5d342acff71b0b888dac10346c4c446afb (2025-06-23, "fix readme")
│   │                              + local branch macos-smoke: 1 commit cd0fcde (CPU timing in evaluation)
│   │                              + local branch variants (off macos-smoke): 8 commits (follow-ups)
│   ├── data/smoke/                generated CNFs: train22 (20), val22 (5), test20 (10), train22_100 (100), probe{22,20,18,15} (8 each)
│   ├── data/paper/                paper-scale CNFs: train22 (20,000), val22 (200), test{20,15,10} (100 each)
│   ├── runs/smoke_crypto22_try1/  best.pt, iter=0.pt, iter=1.pt, config.yaml, eval CSV
│   ├── runs/smoke_crypto22_gin/   the same for the GIN 2-iteration check
│   ├── runs/glucose/              plain-Glucose eval CSV
│   ├── results/harness_test20/    eval_harness.py output: one CSV per config + summary.md
│   ├── solvers/cryptominisat/     symlink to the macOS CryptoMiniSat binary (for eval_harness.py)
│   └── wandb/                     offline wandb runs (sync later with `wandb sync`)
├── third_party/grainofsalt/       msoos/grainofsalt @ 3d3d5331b6ccd1c5facd6fdba7b5dde78dd3859b (GPL-3.0)
│                                  + local branch macos-build: 1 commit 91128b0 (6 one-line source fixes)
├── third_party/conda-gos/         conda-forge prefix with Boost 1.84 + GMP (only used to build Grain-of-Salt)
├── third_party/cms-v5.18.0/       CryptoMiniSat 5.18.0 release tarballs (mac-arm64, linux-amd64) + unpacked mac-arm64/
├── transfer/                      for the Lambda box: crypto_paper.tar.zst (data), rlaf.bundle (git bundle of RLAF)
├── .venv/                         Python 3.12.9 venv (uv) with the RLAF dependencies
├── requirements-macos.lock.txt    `uv pip freeze` of .venv
├── scripts/                       helpers written for this test (listed below)
└── logs/                          raw outputs behind the numbers here
```

- Nothing was pushed, forked or opened as a PR.
- The workspace sits inside the uncommitted git repo at `~/Coding`; nothing was committed there.
- `RLAF/.git/info/exclude` ignores `/data/`, `/runs/`, `/outputs/`, `/wandb/`, `/results/`,
  `solvers/cryptominisat/`, `*.egg-info/` and solver build products. The patterns are anchored to the repo
  root, so `src/data/` is still tracked.

Scripts (in `scripts/`):

| script | purpose |
|---|---|
| `build_solvers_macos.sh` | macOS replacement for `RLAF/build_solvers.sh` (Glucose, guided Glucose, March) |
| `build_grainofsalt_macos.sh` | conda Boost/GMP + CMake flags for Grain-of-Salt |
| `gen_crypto.sh n num seed out_dir` | Grain-of-Salt with the paper's flags; writes into `RLAF/<out_dir>` |
| `time_glucose.py` | per-call Glucose cost through RLAF's own `solve_cnf`, for any worker count |
| `bench_iteration.py` | paper-scale (N=100, M=40) dataset load, policy sampling and solver phase |
| `run_with_mem.py` | wall time plus peak RSS of a whole process tree |
| `eval_baselines.py` | plain Glucose, guided Glucose with fixed or random parameters |
| `ablate_policy.py` | splits a checkpoint's effect into polarity and weights |
| `printf_overhead.py` | per-call cost of guided Glucose with vs without its leftover weight `printf` |
| `gen_paper_data.sh` | follow-up: the paper's train/val/test sets into `RLAF/data/paper/` (770 s) |
| `bench_solver_input.py` | follow-up: solver-phase calls/s with pickled clause lists vs file paths |
| `mem_train_step.py` | follow-up: peak memory of one GNN forward + backward on a paper-scale batch (`--aggr mean\|gin`) |
| `dataset_ram.py` | follow-up: RAM per CNF of `DimacsCNFDataset` with and without clause lists |

In the repo (branch `variants`): `eval_harness.py`, `tools/count_xors.py`, `lambda/setup.sh`,
`configs/config_timing_lambda.yaml` (see the follow-up), and `tools/wl_refine.py`. The last one was
`scripts/wl_refine.py`: 1-WL and RLAF-mean color refinement on the literal-clause graph, `--compare`
against 1-WL, and `--orbits` for exact automorphism orbits (pynauty).

## Commands that worked

```bash
# 1. clone (nothing pushed)
cd ~/Coding/cs224w-rlaf
git clone https://github.com/toenshoff/RLAF.git RLAF        # HEAD 47408f5

# 2. python env (reused an existing uv-managed CPython 3.12.9 from ~/.local/share/uv/python)
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install "torch==2.5.0" "numpy==1.26.4" "scipy==1.14.1" "joblib==1.4.2" "torch_geometric==2.4.0" \
  "pandas==2.2.2" hydra-core wandb tqdm seaborn python-sat cnfgen torchmetrics psutil
uv pip install torch-scatter torch-sparse -f https://data.pyg.org/whl/torch-2.5.0+cpu.html   # prebuilt macOS wheels
uv pip install pynauty                                       # only for the WL/orbit add-on

# 3. solvers: Glucose + guided Glucose (make r, copied to glucose_static) and March (clang)
bash scripts/build_solvers_macos.sh

# 4. Grain-of-Salt + data (paper flags: --outputs 56 --base-shift 8 --crypto hitag2 --karnaugh 8 --probBits n)
scripts/build_grainofsalt_macos.sh                           # ~5 s once the conda prefix exists
scripts/gen_crypto.sh 22 20  0 data/smoke/train22            # paper's train distribution and seed
scripts/gen_crypto.sh 22 5   1 data/smoke/val22              # paper's val seed
scripts/gen_crypto.sh 20 10  2 data/smoke/test20             # paper's easiest test set and test seed
scripts/gen_crypto.sh 22 100 0 data/smoke/train22_100        # for the N=100 benchmark

# 5. smoke training: 2 GRPO iterations, paper hyperparameters except N=20, K=2, val every iteration
cd RLAF
WANDB_MODE=offline python ../scripts/run_with_mem.py -- python train_rlaf.py model_name=smoke_crypto22_try1 \
  solver.solver=glucose 'dataset.train_path=data/smoke/train22/*.cnf' 'dataset.val_path=data/smoke/val22/*.cnf' \
  optim.lr=0.00005 training.kl_penalty=0.1 training.iterations=2 training.cnf_per_iter=20 \
  training.num_samples=40 loader.batch_size=20 solver.num_workers=12 val_interval=1 ckpt_interval=1

# 6. evaluation on CRYPTO(20) (solver calls run one at a time for clean timings)
python evaluate_base_solver.py solver.solver=glucose 'dataset.eval_path=data/smoke/test20/*.cnf' solver.num_workers=1
python evaluate_guided_solver.py 'checkpoint="runs/smoke_crypto22_try1/iter=1.pt"' \
  'dataset.eval_path=data/smoke/test20/*.cnf' solver.num_workers=1 save_file=solver_stats_test20_iter1.csv
python ../scripts/eval_baselines.py "data/smoke/test20/*.cnf" --seeds 5
python ../scripts/ablate_policy.py 'runs/smoke_crypto22_try1/iter=1.pt' "data/smoke/test20/*.cnf"

# 7. benchmarks and the WL add-on
python ../scripts/time_glucose.py "data/smoke/test20/*.cnf" --jobs 1
python ../scripts/bench_iteration.py "data/smoke/train22_100/*.cnf" --workers 4 8 12 16
python tools/wl_refine.py $(ls data/smoke/train22/*.cnf | head -5) $(ls data/smoke/test20/*.cnf | head -5) --orbits
#   (was scripts/wl_refine.py, run from the workspace root; moved into the repo on variants)
```

Notes on these commands:
- Quote globs (zsh would expand them).
- Hydra needs the nested quotes when a value contains `=` (as in `iter=1.pt`).
- With 20 formulas per iteration and batch size 20 there is one batch, so the 50 steps are 50 epochs of one
  batch. The GNN update therefore costs exactly what one paper iteration costs (paper: 5 batches × 10 epochs).

Paper-scale data. This has now been generated: `scripts/gen_paper_data.sh` writes it to `RLAF/data/paper/`
in 770 s, and it is packed for the Lambda box (see the follow-up, 4d). Grain-of-Salt takes about 38 ms per
instance, and each CNF is about 400 KB, so 20K come to about 8 GB:

```bash
scripts/gen_crypto.sh 22 20000 0 data/paper/train22
scripts/gen_crypto.sh 22 200   1 data/paper/val22
for n in 20 15 10; do scripts/gen_crypto.sh $n 100 2 data/paper/test$n; done
```

- The RLAF figshare `data.zip` is behind a bot challenge, so generating the data is the way to get it.
- Generation is deterministic per seed: a clean rebuild regenerated byte-identical clauses.
- So the paper's flags and seeds should reproduce their instances, if their Grain-of-Salt version matches.
  This is unverified because their files could not be downloaded.

## Versions

| component | version |
|---|---|
| Python | 3.12.9 |
| torch | 2.5.0 (CPU/MPS build; no CUDA on macOS) |
| torch_geometric | 2.4.0 |
| torch-scatter / torch-sparse | 2.1.2 / 0.6.18 (macOS universal2 wheels from data.pyg.org) |
| numpy / scipy / pandas / joblib | 1.26.4 / 1.14.1 / 2.2.2 / 1.4.2 (pinned as in setup.py) |
| hydra-core / omegaconf / wandb | 1.3.8 / 2.3.1 / 0.31.1 (unpinned upstream) |
| python-sat / torchmetrics / pynauty | 1.9.dev24 / 1.9.0 / 2.8.8.1 |
| Glucose | 4.2.1 (bundled in RLAF, plain + guided) |
| toolchain | Apple clang 21.0.0, CMake 4.0.2 (already installed), GNU make 3.81 |
| Grain-of-Salt deps | Boost 1.84.0 + GMP 6.3.0 from conda-forge in `third_party/conda-gos` (239 MB) |
| CryptoMiniSat (follow-up, harness only) | 5.18.0 release binaries from github.com/msoos/cryptominisat. sha256 mac-arm64 `8b425995fa1f2262605b8c7ef11591d528eb40c833701144c224d1814f380419`, linux-amd64 `928409e6edf4e0eaa991b52c5aaeb0c410e1d7d78c781c671b329cb8544838ba` |
| Lambda venv (follow-up, `lambda/setup.sh`) | Python 3.12, torch 2.5.0+cu124, torch-scatter 2.1.2+pt25cu124, torch-sparse 0.6.18+pt25cu124, triton 3.1.0; the other packages as above |

- Installed: nothing via Homebrew or sudo. Python packages went into `.venv` (753 MB); Boost and GMP went
  into the conda prefix.
- Follow-up: nothing new installed on the Mac. The CryptoMiniSat binaries were downloaded into
  `third_party/`, and the `ubuntu:22.04` image was pulled into the existing Docker Desktop for the
  container test.
- Skipped from setup.py: `triton==3.1.0` (no macOS wheel, never imported) and `jupyter`.
- `psutil` and `pynauty` are extra, used only for measurement.

## How RLAF works

- **Solver interface:** there are no Python bindings. `src/solving/solver.py::solve_cnf` works like this:
  - It serializes the CNF to DIMACS in Python.
  - It adds one comment line `c weight ±w_1 … ±w_n` (sign = polarity, absolute value = weight).
  - It runs `solvers/glucose_weighted/simp/glucose_static` as a subprocess on stdin, with
    `-rnd-seed=1 -cpu-lim=60 -rnd-freq=0.0 -K=0.1`.
  - It parses decisions, conflicts, propagations, restarts and CPU time from stdout.
  - Without weights it runs the unmodified `solvers/glucose`.
- **Guided Glucose:** its parser reads the `c weight` line. Each variable gets an initial polarity from the
  sign and an initial VSIDS activity equal to w, and every activity bump is multiplied by w. Phase saving
  stays on.
- **Policy:**
  - A GNN on the literal–clause graph: 10 layers, d=256, mean aggregation, log(1+degree) input features.
  - Each layer updates clauses from their literals, then literals from themselves, their negation and their
    clauses.
  - Per variable it outputs (ρ, μ). Polarity ~ Bernoulli(σ(ρ)) and weight ~ LogNormal(μ, 0.1).
  - Only the last layer's *weight* is zero-initialized, not its bias. So the untrained policy gives every
    variable the same (ρ, μ), i.e. uniform weights.
- **Training** (`train_rlaf.py`, `src/training/grpo.py`). Each GRPO iteration:
  - Samples N formulas and M parameterizations per formula (one forward pass).
  - Runs N·M solver calls in parallel with joblib (`solver.num_workers` processes).
  - Normalizes the decision counts within each formula's group to get advantages.
  - Takes 50 AdamW steps on the clipped objective with a KL penalty to the previous policy.
  - Validates (policy mode, one call per formula) every `val_interval` iterations and saves `best.pt` when
    mean validation decisions improve.
- **Evaluation:** `evaluate_guided_solver.py` uses the policy mode and adds the GNN forward time.
  `evaluate_base_solver.py` runs plain Glucose.

## Paper settings for CRYPTO + Glucose (arXiv 2505.16053v1, Table 3)

| setting | value |
|---|---|
| GRPO iterations K | 2000 |
| formulas per iteration N | 100 |
| samples per formula M | 40 |
| SGD steps per iteration | 50 |
| weight-distribution σ | 0.1 |
| clip ratio ε | 0.2 |
| KL penalty β | 0.1 |
| batch size | 20 |
| learning rate | 5e-5 (5-iteration warm-up, then constant) |
| weight decay | 0 |
| GNN | d=256, L=10 |
| data | train 20K × CRYPTO(22) (seed 0), val 200 × CRYPTO(22) (seed 1), test 100 each of CRYPTO(20/15/10) (seed 2) |
| hardware | 1× H100, Xeon 8468 (48 cores), 128 GB RAM; "total runtime of all training runs is between 24h and 48h" |

**README vs paper Table 3.** For Glucose + CRYPTO they agree (lr 5e-5, KL 0.1), and that is what I used.
They disagree elsewhere:

| run | README | Table 3 |
|---|---|---|
| March CRYPTO, lr | 1e-5 | 1e-4 |
| March 3-SAT, lr | 1e-4 | 5e-5 |
| Glucose 3-Col, KL | 1.1 | 1.0 |
| March 3-SAT, clip ratio | 0.2 (config default, not overridden) | 0.1 |

## Results

### Cost per Glucose call (plain Glucose, one call at a time, RLAF's flags; `logs/glucose_per_call.log`)

| set | instances | vars | clauses | mean s | median s | max s | mean decisions |
|---|---|---|---|---|---|---|---|
| CRYPTO(22), train seed 0 | 20 | 528 | 8,364 | 0.188 | 0.166 | 0.564 | 14,067 |
| CRYPTO(20), test seed 2 | 10 | 534 | 8,786 | 0.700 | 0.534 | 1.544 | 42,408 |
| CRYPTO(18), probe | 8 | 536 | 9,035 | 1.95 | 1.91 | 2.89 | 97,868 |
| CRYPTO(15), probe | 8 | 544 | 9,615 | 3.81 | 3.64 | 6.02 | 192,687 |

- All instances are UNSAT.
- The paper's Table 1 (Xeon 8468, 100 instances) gives 51,294 decisions / 1.16 s for CRYPTO(20) and
  225,447 / 5.74 s for CRYPTO(15). So the instances look right, and an M4 Max performance core is about
  1.5× faster per call.
- I picked n=22 for training (the paper's training distribution) and n=20 for test.
- Guided Glucose with the untrained policy's random samples needs about 3.0–3.4K decisions and 36–53 ms of
  Glucose CPU time per CRYPTO(22) call (more under parallel load).

### Smoke training run (`logs/train_try1.log`)

Settings: N=20, M=40 (800 solver calls per iteration), 12 solver workers, CPU.

| phase | iteration 0 | iteration 1 |
|---|---|---|
| validation, 5 instances, policy mode: time | 2.8 s | 2.6 s |
| validation mean decisions | 14,761 | 1,655 |
| solver phase, 800 calls | 5.1 s | 6.5 s |
| train mean decisions (sampled) | 2,992 | 3,010 |
| GNN update, 50 AdamW steps, batch 20, CPU fp32 | 518 s | 528 s |

- The whole run took 1,079 s, i.e. about 535 s per iteration including startup and policy sampling
  (about 4 s for 20 graphs).
- Peak RSS: 13.1 GB for the main process, 16.1 GB for the process tree (main, 12 loky workers, Glucose
  children).
- There is no CUDA, and torch_sparse/torch_scatter have no MPS kernels, so the GNN runs on CPU.
  `use_amp=True` is CUDA-only autocast, so it is a no-op here.

### Paper-scale iteration benchmark (N=100, M=40, untrained policy, CRYPTO(22); `logs/bench_iteration_N100_M40.log`)

| solver workers | wall time for 4000 calls | calls/s | worker-ms per call | Glucose CPU ms per call |
|---|---|---|---|---|
| 4 | 53.6 s | 75 | 54 | 40 |
| 8 | 31.7 s | 126 | 63 | 45 |
| 12 | 27.1 s | 148 | 81 | 51 |
| 16 (incl. 4 efficiency cores) | 22.6 s | 177 | 91 | 53 |

- Policy sampling (GNN forward on CPU for 100 graphs): 20.9 s.
- Dataset: mean 50,374 literal–clause edges per CNF. Loading and conversion takes 6 ms per CNF and
  **2.6 MB of RSS per CNF** (pysat clause lists plus PyG graphs), so 20K CNFs take about 2 min and **about
  52 GB of RAM**. On `variants` the clause lists are dropped: 0.89 MB per CNF, about 18 GB for 20K
  (follow-up, 4a).
- Per-call overhead on top of Glucose itself, at `macos-smoke`. On `variants` the first two items are gone
  (follow-up, 4a).
  - The parent process pickles the whole clause list for every call: 434 KB, 1.9 ms.
  - The worker builds a 208 KB DIMACS string in Python: 6.6 ms.
  - Spawning and exiting the Glucose process: 2.9 ms.

### Evaluation on 10 CRYPTO(20) test instances

Solver calls ran one at a time; cpu-lim 36000, rnd-freq 0, K 0.1. Logs: `logs/eval_*`, `logs/rnd_init_test20.log`.

| solver / policy | mean decisions | median decisions | mean solver CPU (s) | decisions vs plain Glucose |
|---|---|---|---|---|
| plain Glucose (`evaluate_base_solver.py`) | 42,408 | 34,934 | 0.70 | 1.00× |
| Glucose `-rnd-init`, 5 seeds (no learning) | 11,799 | – | – | 0.28× |
| guided Glucose, random sample from untrained policy, 5 seeds | 15,152 | 12,122 | 0.18 | 0.37× |
| **RLAF policy after 2 GRPO iterations** (`evaluate_guided_solver.py`, mode) | **6,214** | 4,658 | 0.07 | **0.15×** (fewer decisions on 10/10) |

- The GNN forward on the Mac's CPU takes 2.24 s for the batch of 10 graphs. The script charges the whole
  batch time to each instance, so its `time` column reads 2.31 s against 0.70 s for plain Glucose.
- On the paper's H100 the forward takes about 0.11 s on CRYPTO (Table 5).
- This is a pipeline check, not a result: 2 iterations, one training seed, 10 test instances.

### What drives the gain (`logs/ablate_policy_test20.log`, `logs/eval_baselines_test20.log`)

Same 10 instances.

| configuration | mean decisions | vs plain |
|---|---|---|
| guided Glucose, all w=1, default polarity (sanity check) | 42,408 | identical to plain on all 10 instances (0.3% off on average over the 20 train instances: float tie-breaking) |
| guided Glucose, all polarities flipped, uniform w | 43,190 | 1.00× |
| 2-iteration policy: its polarities, w=1 | 42,408 | 1.00× |
| 2-iteration policy: default polarity, its weights | 5,929 | 0.14× |
| 2-iteration policy: polarities and weights | 6,214 | 0.15× |
| random polarity, w=1 (5 seeds) | 42,693 | 1.01× |
| default polarity, random w ~ LogNormal(0, 0.1) (5 seeds) | 11,877 | 0.29× |

- **Polarity does nothing** on these UNSAT instances (phase saving is on).
- **All of the effect comes through the weights**, mainly the *ranking* they give to the initial VSIDS
  activities. The 2-iteration policy's weights span only 0.986–0.988, yet cut decisions 7×.
- Glucose's default initial order (variable index) is unusually bad on Grain-of-Salt numbering. Any random
  initial order (`-rnd-init` or random weights) gives about 3.5× fewer decisions.
- After 2 iterations the policy beats a random order by about 2×, and its validation decisions dropped 9×
  after a single update. So learning does contribute, and quickly.
- For the blog/evaluation: report `glucose -rnd-init` (several seeds) next to plain Glucose. Read the
  paper's CRYPTO(20) gain (51,294 → 3,541 decisions, 14.5×) against it too; if the 0.28× ratio holds at
  scale, that is about 4× over `-rnd-init`. The follow-up harness confirms the ratio on the paper's 100
  test instances × 5 seeds: `-rnd-init` 0.26×, random weights 0.24× (follow-up, section 2).
- Small caution: guided Glucose is chaotic. Uniform w=0.987 instead of 1.0 changed validation decisions by
  about 1% (14,761 vs 14,573) through floating-point tie-breaking. Use ≥100 test instances and several
  seeds when comparing variants.

### Add-on: 1-WL color refinement on the literal–clause graph (`RLAF/tools/wl_refine.py`, `logs/wl_refine.log`)

The script was `scripts/wl_refine.py`. It moved into the repo on `variants` (commit `01dc099`), and its
default mode reproduces the table below exactly.

The graph and update order match the RLAF GNN:
- Literal and clause nodes, clause–literal edges, and literal–negation pairing.
- Each round updates clauses from their literals, then literals from (own color, negation's color,
  multiset of clause colors).
- Initial colors are the node type only, with standard multiset aggregation.
- A variable's color is the ordered pair (color(¬v), color(v)), as in RLAF's output head.

RLAF's mean aggregation with log-degree inputs is no stronger than this. So the partition is an upper
bound on which variables the RLAF GNN can tell apart. The next add-on checks that it is not weaker either:
on these instances it reaches exactly this partition.

| instance | vars | clauses | rounds to stable | variable color classes | share of vars in a non-singleton class (stable) | largest class | same after 10 rounds | same, among vars in ≥1 non-unit clause | share in a non-singleton automorphism orbit (nauty) |
|---|---|---|---|---|---|---|---|---|---|
| hitag2-22-…-0x046df951c7895d-6 | 529 | 8,426 | 3 | 389 | 27.0% | 50 | 27.0% | 0.0% (of 386) | 27.0% |
| hitag2-22-…-0x1f17ef0a1f0e56-7 | 530 | 8,377 | 3 | 387 | 27.5% | 52 | 27.5% | 0.0% (of 384) | 27.5% |
| hitag2-22-…-0x1fab7900d3996a-19 | 525 | 7,809 | 3 | 357 | 32.6% | 61 | 32.6% | 0.0% (of 354) | 32.6% |
| hitag2-22-…-0x228a66f3924106-20 | 527 | 8,263 | 3 | 380 | 28.5% | 57 | 28.5% | 0.0% (of 377) | 28.5% |
| hitag2-22-…-0x24a0ac55692e2d-3 | 532 | 8,660 | 3 | 394 | 26.5% | 55 | 26.5% | 0.0% (of 391) | 26.5% |
| hitag2-20-…-0x17a234eadcae86-3 | 532 | 8,784 | 3 | 405 | 24.4% | 46 | 24.4% | 0.0% (of 402) | 24.4% |
| hitag2-20-…-0x28622a0b826e73-1 | 533 | 8,722 | 3 | 406 | 24.4% | 52 | 24.4% | 0.0% (of 403) | 24.4% |
| hitag2-20-…-0x41258f5ada280f-2 | 537 | 8,961 | 3 | 408 | 24.6% | 50 | 24.6% | 0.0% (of 405) | 24.6% |
| hitag2-20-…-0x57ec8f53bbeff6-10 | 534 | 8,685 | 3 | 399 | 25.8% | 58 | 25.8% | 0.0% (of 396) | 25.8% |
| hitag2-20-…-0xaed62188b5c910-7 | 532 | 8,540 | 3 | 400 | 25.4% | 53 | 25.4% | 0.0% (of 397) | 25.4% |

- **24.4–32.6% of variables end up in a non-singleton color class** (largest class: 46–61 variables).
  Refinement stabilizes after 3 rounds, so RLAF's 10 layers are more than enough depth.
- **Every tied variable is irrelevant to branching.** The ties are variables that are declared but occur in
  no clause, and variables whose only occurrence is a single unit clause (help bits and facts, fixed at
  decision level 0). Among variables in at least one non-unit clause, 0% are tied, on all 10 instances.
- **The ties are true symmetries.** The 1-WL classes equal the exact automorphism orbits from nauty on all
  10 instances, so no permutation-equivariant model can separate them.
- **Implication for the GNN-variant plan:** on CRYPTO(n), going beyond 1-WL cannot make more variables
  distinguishable. Variant gains would have to come from inductive bias or optimization (aggregation,
  attention, global context) or from symmetry breaking. If the story is expressivity, look for a
  distribution where 1-WL leaves branchable variables tied.
- I wrote my own short script instead of using sakupeltonen/sat-expressivity, so the graph matches RLAF's
  encoding exactly. Sanity-checked on hand-made CNFs, including the two-triangles vs hexagon case where
  1-WL fails.

### Add-on: does RLAF's mean aggregation reach the 1-WL partition? (`RLAF/tools/wl_refine.py --compare`, `logs/wl_mean_compare.log`)

In general a mean is weaker than 1-WL. It sees the *proportions* of the neighbour colours, not the
multiset, so {a, b} and {a, a, b, b} look alike; GIN's sum sees the multiset. `--mode mean` mirrors
RLAF's `GNNLayer` as closely as a colour refinement can:
- **Clause update:** a clause takes (own colour, normalised histogram of its literals' colours).
- **Literal update:** a literal takes (own colour, the negated literal's colour, normalised histogram of
  its clauses' new colours). Clauses go first, then literals, as in RLAF.
- **Initial colours:** RLAF's actual input features (`AddNodeFeatures`): log(1 + degree) for literals and
  log(1 + size) for clauses. These are the only node inputs. One encoder serves both node types, which
  doesn't matter because they never share an aggregation.
- **Exact histogram:** the normalised histogram is computed exactly, as neighbour counts divided by their
  gcd.

Two controls run on the same graphs: the mean without the degree features (start from node types only),
and the sum with them (GIN on RLAF's inputs).

```bash
cd RLAF && python tools/wl_refine.py data/paper/val22/*.cnf --compare --summary --jobs 8
# the same for data/paper/test20 and the add-on's 10 instances; 14 s for all 310
```

| instances | rounds to stable: 1-WL / mean / mean w/o degree | variable colour classes: 1-WL and mean / mean w/o degree | vars tied: 1-WL and mean / mean w/o degree | vars in a non-unit clause tied: mean / mean w/o degree | mean partition = 1-WL's |
|---|---|---|---|---|---|
| the 1-WL add-on's 10 (`data/smoke`) | 3 / 2–3 / 3 | 357–408 / 4 | 26.7% / 100% | 0% / 100% | 10/10 |
| `data/paper/val22`, all 200 | 3 / 2–3 / 3 | 353–417 / 4 | 27.2% / 100% | 0% / 100% | 200/200 |
| `data/paper/test20`, all 100 | 3 / 2–3 / 3 | 377–432 / 4 | 24.7% / 100% | 0% / 100% | 100/100 |

- **No gap on these instances.** With RLAF's input features, the mean refinement gives exactly the 1-WL
  partition on all 310 instances, for every literal, clause and variable.
  - It stabilises after 2–3 rounds, well within RLAF's L=10. 1-WL from node types takes 3, because the
    mean starts with the degrees.
  - No variable in a non-unit clause is tied.
- **Why this holds on any graph.** A node's own colour is part of every update (RLAF concatenates `h` and
  adds a residual), and the initial colour holds the degree. The degree and the proportions together give
  the multiset, so a mean that starts from degrees refines exactly like 1-WL; the run confirms it. GIN's
  sum from the same features also gives the 1-WL partition on all 310 instances.
- **The degree feature is what closes the gap.** Without it, the mean collapses to the same 4 variable
  classes on every instance. They are exactly (negative literal used?, positive literal used?): both
  polarities, positive-only, negative-only, unused. Every variable is tied, about 390 per instance in
  non-unit clauses, all of which 1-WL separates. The cause: without degrees, a unit clause and a
  7-literal XOR clause have the same literal-colour proportions, and so does every other clause.
- **Smallest example** (hitag2-22-…-0x1fab7900d3996a-19, x131 vs x170):
  - x131: +x131 is in three binary clauses; −x131 is in one ternary clause.
  - x170: +x170 is in one binary and one ternary clause; −x170 is in two binary clauses.
  - Without degrees, both look the same to a mean: every clause has the same colour, so each literal's
    neighbourhood is "100% clause".
  - 1-WL separates the two in round 1 (different multisets of clause sizes). RLAF's degree inputs separate
    them before any layer runs.
- **For the blog post:** on CRYPTO(n), RLAF's mean GNN is as expressive as 1-WL and GIN. That holds because
  of its log-degree input features, not despite the mean. So GIN cannot gain expressivity here, only
  inductive bias or optimisation behaviour.
- **Caveat:** as with 1-WL, this is an upper bound on what the trained GNN separates. Whether its MLPs
  actually decode the degree from log(1 + deg) through 10 layers depends on training.

## Cost extrapolation: the paper's CRYPTO run (K=2000, N=100, M=40)

That run makes 8M solver calls and 100K SGD steps, plus 200 validation calls every 5 iterations.

**This Mac (built from measured components at paper scale):**

| component | per iteration | source |
|---|---|---|
| GNN update, 50 steps on CPU | ≈ 520 s | smoke run (518 / 528 s) |
| policy sampling, 100 graphs | ≈ 21 s | benchmark |
| solver phase, 4000 calls, 16 workers | ≈ 23 s | benchmark |
| validation (200 graphs + 200 calls) every 5 iterations, amortized | ≈ 9 s | benchmark, scaled |
| **total** | **≈ 575 s** | → 2000 iterations ≈ **320 h ≈ 13 days** |

- Memory would be about 52 GB (dataset) + 13 GB (training) + about 3 GB (workers), which is more than
  64 GB. **Not feasible on the Mac.** On `variants` the dataset takes about 18 GB, so memory would fit, but
  13 days of CPU time still rules the Mac out.
- Even a 10× smaller run (K=200 on a 5K-instance subset) would take about 32 h.

**GPU VM (estimated for `g2-standard-32`: 1× L4, 32 vCPUs = 16 physical cores):**

| component | per iteration | assumption |
|---|---|---|
| GNN update, 50 steps | 4–8 s | about 2.5 TFLOP per step (forward + backward, batch of 20 graphs ≈ 190K nodes and 1M edges) at 15–30 TFLOP/s effective on L4 with AMP. The Mac CPU achieved 0.24 TFLOP/s. Not measured: no GPU was available. |
| policy sampling and validation forward | 1–2 s | |
| solver phase, 4000 calls | 15–25 s | 80–130 worker-ms per call (the Mac's 54–91 ms with about 1.5× slower server cores) over about 20 core-equivalents (16 cores + hyperthreading) |
| collation, host↔GPU copies, pandas | 3–5 s | |
| **total** | **≈ 25–40 s** | → 2000 iterations ≈ **14–22 h**, plus about 15 min setup (data generation and loading) |

- The paper reports 24–48 h on an H100 + 48-core machine, so **budget 1–2 days per full run**.
- At on-demand list prices a g2-standard-32 costs roughly $1.5–2/h; check the current GCP price list.
  That is about $35–85 per full run. Spot is cheaper, but see the resume caveat below.
- **Baseline + 3 variants at full K:** about 80–190 VM-hours. Sequentially that is 3.5–8 days, which still
  fits before Dec 10 if started right after the Nov 24 go/no-go. Parallel runs need GPU quota.
- Halving K halves the cost.

**How many cores help.** The solver phase is CPU-bound and embarrassingly parallel. On the Mac, going
from 4 to 8, 12 and 16 workers took it from 54 s to 32, 27 and 23 s. Scaling is sublinear for three reasons:
- Per-call Python and process overhead (15–40 ms) grows with contention.
- The last 4 Mac cores are efficiency cores.
- At `macos-smoke`, the single parent process pickles a 434 KB clause list per call (1.9 ms). That caps
  throughput at very roughly 300–500 calls/s, i.e. a floor of about 8–13 s per iteration however many
  cores there are. **Fixed on `variants`:** workers now receive file paths (4.5 KB, about 0 ms), for +16%
  calls/s at 8–16 workers (follow-up, 4a).

So **up to about 32 vCPUs pays off clearly**. With the file-path change, more cores keep helping until
Glucose itself and process start-up dominate. Once the GNN is on a GPU, the solver phase is the largest part
of an iteration, so a bigger GPU buys little for the baseline.

## GCP VM recommendation (superseded: Lily chose a Lambda 1× A10; see the follow-up, section 4)

| use | shape | why |
|---|---|---|
| Full RLAF baseline (1 run) | **`g2-standard-32`**: 1× L4 24 GB, 32 vCPU, 128 GB RAM; 150 GB pd-balanced boot disk; Deep Learning VM image (Ubuntu 22.04, CUDA 12.x); `solver.num_workers=30`, `ckpt_interval=25` | The solver phase dominates and wants about 32 vCPUs. 128 GB fits the 20K-CNF dataset (about 52 GB) plus workers. The GNN needs a GPU, and 24 GB leaves headroom (the CPU run peaked at 13 GB RSS in fp32). |
| 2–3 GNN variants | the same shape, one VM per concurrent run (needs GPU quota for 3–4 L4s in one region; request it now, new projects often have 0–1). Alternatively, one VM running variants back to back with K=500–1000 each. | Runs are independent and cost is linear in K. Two runs can share one bigger VM (e.g. `g2-standard-48`: 4× L4, 48 vCPU, 192 GB) because their CPU and GPU phases interleave, but then each needs a smaller or more compact training set to fit in RAM. |
| A variant needing more than 24 GB of GPU memory (e.g. higher-order or subgraph GNNs) | A100 (`a2-highgpu-1g`: 40 GB, but only 12 vCPU and 85 GB RAM, so the solver phase is about 2–3× slower), or reduce batch size on L4 | only if a variant actually needs it |

Disk needs:
- 20K CRYPTO(22) CNFs are about 8 GB; test sets about 0.2 GB.
- A venv with CUDA torch is about 6 GB.
- Checkpoints are 20 MB each.

150 GB covers it with room for a second dataset.

Setup on Linux is now scripted in `lambda/setup.sh` (follow-up, 4b). It follows the upstream path with
pinned versions: torch 2.5.0+cu124 with PyG wheels from data.pyg.org, `make rs` for Glucose, and March with
`make CC=gcc` plus `-fgnu89-inline`. The data is either copied up as a tarball made on the Mac or generated
on the instance.

## Code and config gotchas confirmed at 47408f5

These came from the coordinator's code read; each was checked here.

| gotcha | confirmed? | evidence / what to do |
|---|---|---|
| `train_rlaf.py:115` asserts `cnf_per_iter % loader.batch_size == 0` | yes | With the default batch size 20, N=25 or N=50 fail immediately. Use multiples of the batch size (or change `loader.batch_size`). The smoke run used N=20, batch 20. |
| The GRPO KL weight is `training.kl_penalty`, not `training.beta` | yes | `train_grpo(..., kl_penalty=cfg.training.kl_penalty)`. `training.beta` only reaches `train_dpo`, so overriding it does nothing for GRPO even though the paper calls the KL weight β. |
| Guided evaluation takes `checkpoint=`; README says `model_name=` | yes | The README form fails with `Could not override 'model_name'. Key 'model_name' is not in struct`. Use `'checkpoint="runs/<model>/best.pt"'` (quote it if the path contains `=`). |
| Supervised core training takes `dataset.target=core`; README says `target=core` | yes | The README form fails with `Key 'target' is not in struct`. `dataset.target=core` composes correctly (checked with `--cfg job`, no training run). |
| Guided Glucose prints every weight to stdout (leftover `printf` in `core/Dimacs.h:71`) | yes, but it costs nothing measurable | See the table below. |

Leftover `printf` measured through `solve_cnf` with a patched copy built in the scratchpad. 20 CRYPTO(22)
CNFs × 5 reps, binaries interleaved per call; `logs/printf_overhead_train22.log`.

| configuration | binary | wall per call (ms) | Glucose CPU (ms) | mean decisions |
|---|---|---|---|---|
| w=1, default polarity (same search as plain) | plain Glucose | 188.2 | 178.2 | 14,067 |
| w=1, default polarity | guided, with printf | 189.7 | 179.3 | 14,111 |
| w=1, default polarity | guided, printf removed | 189.4 | 179.3 | 14,111 |
| random sample from untrained policy | guided, with printf | 44.8 | 36.1 | 3,031 |
| random sample from untrained policy | guided, printf removed | 44.7 | 36.3 | 3,031 |

- Removing the printf changes per-call time by at most 0.3 ms, which is within noise.
- Guided Glucose at an identical search is within 1% of plain Glucose.
- Note that w=1 gives exactly plain Glucose's decisions on all 10 test instances, but differs by 0.3% on
  average over these 20 training instances. That is floating-point tie-breaking again.

**RLAF issue #1** (open, no replies) reports that "the solving time for both the solver alone and the
GNN+solver combination is nearly twice as long as reported". Because plain Glucose is slow there too, the
printf cannot be the cause.
- Here, plain Glucose is about 1.5× *faster* than the paper on CRYPTO(20): 0.70 s vs 1.16 s.
- Running calls in parallel inflates per-call CPU time: Glucose CPU per call rose 1.3× from 4 to 16
  workers in the benchmark.
- So CPU model and parallel load are the likely explanations. When comparing with the paper, time
  evaluations with `solver.num_workers=1` on the same machine.

## macOS problems and fixes

| # | problem | fix |
|---|---|---|
| 1 | `pip install -e .` fails: setup.py pins `triton==3.1.0`, which has no macOS wheel | install the dependencies directly (step 2); triton is never imported |
| 2 | `make rs` (static Glucose) fails: `ld: unknown options: --static` | `make r`, then copy `glucose_release` → `glucose_static` (`scripts/build_solvers_macos.sh`) |
| 3 | March's Makefile hard-codes `CC=gcc-10`; with clang the link fails (undefined `_add_hyper_binary`, `_fill_ternary_implication_arrays`, from C99 inline semantics) | `make CC=clang CFLAGS="-O3 -fno-strict-aliasing -w -DNDEBUG -fcommon -fgnu89-inline"` (same script) |
| 4 | `evaluate_guided_solver.py` crashes: `RuntimeError: Tried to instantiate dummy base class Event` (`torch.cuda.Event` on a CPU build) | fall back to `time.perf_counter()` without CUDA; also `torch.load(..., map_location="cpu")` so GPU checkpoints load on the Mac. RLAF branch `macos-smoke`, commit `cd0fcde`. |
| 5 | Grain-of-Salt: needs Boost + GMP; CMake 4 rejects `cmake_minimum_required(2.6)`; espresso is K&R C (clang errors on implicit int and an identifier-list declaration); libstdc++-only headers (`bits/stl_pair.h`, `ext/hash_set`, `malloc.h`) | conda-forge Boost 1.84 + GMP in a workspace prefix; `-DCMAKE_POLICY_VERSION_MINIMUM=3.5`; `-std=gnu89`; 6 one-line source patches (grainofsalt branch `macos-build`, commit `91128b0`; `scripts/build_grainofsalt_macos.sh`) |
| 6 | Grain-of-Salt prepends the working directory to `--cnfDir`, so absolute paths break | `gen_crypto.sh` passes a relative path |
| 7 | No CUDA, and torch_sparse/torch_scatter have no MPS kernels, so the GNN runs on CPU at 10 s per step | fine for smoke tests; train on a GPU VM |
| 8 | wandb asks for a login | `WANDB_MODE=offline` (sync later) or `WANDB_MODE=disabled` |
| 9 | The bundled `solvers/cadical/{cadical,drat-trim}` are Linux x86-64 binaries (used only for supervised core labels) | not needed for RLAF. Build them from source to run the supervised baseline on a Mac or an ARM VM; they work on an x86 Linux VM. |

None of these needs a Linux VM, and there was no extended fight with the platform: about 45 minutes in total.

## Risks and gotchas for the full run

- **RAM (fixed on `variants`).** At `macos-smoke`, `DimacsCNFDataset` keeps the pysat clause lists and the
  PyG graphs for every instance, 2.6 MB per CRYPTO CNF, which is 52 GB for 20K. On `variants`,
  `keep_clauses=False` keeps only the graphs: 0.89 MB per CNF, about 18 GB for 20K.
- **No real resume.**
  - `from_checkpoint` loads weights only: optimizer state, LR warm-up and the iteration counter restart.
  - `best.pt` is only written on validation iterations (every 5).
  - Set `ckpt_interval`, and prefer on-demand over spot for multi-day runs unless resume gets implemented.
- **Parent-process bottleneck** at ≥ 32 workers (pickling, see above). Fixed on `variants`: workers get
  file paths.
- **Evaluation overstates GNN overhead.** `evaluate_guided_solver.py` charges the whole batch's GNN time to
  every instance (batch size 200). The paper's numbers have the same convention, so comparisons with it
  are consistent.
- **Debug printing.** Guided Glucose prints every variable weight to stdout (a `printf` in
  `core/Dimacs.h`), about 530 lines per call. Measured as harmless: under 0.3 ms per call (see "Code and
  config gotchas" above).
- **README commands that fail as written:** guided evaluation needs `checkpoint=` and supervised training
  needs `dataset.target=` (see above). N must be a multiple of the batch size.
- **Supervised fallback (for the Nov 24 go/no-go).** `src/solving/core.py` points at
  `../solvers/cadical/cadical`, which is wrong relative to the repo root where the scripts run. Worse,
  `get_core_vars` silently returns all-zero labels when no proof is produced. Before training:
  - fix the path;
  - build CaDiCaL and drat-trim, unless on x86 Linux;
  - assert that labels are non-empty.

  CRYPTO instances are all UNSAT, so core labels are the right target (backbones are empty).

## Not done / open

- No GPU measurements (none available). The GPU step time above is an estimate from FLOPs. The Lambda
  timing run (`configs/config_timing_lambda.yaml`, follow-up 4c) measures it in the first hour on the
  instance.
- The evaluation is 2 iterations, 1 seed and 10 test instances: it shows the pipeline works, not how well
  RLAF performs.
- CaDiCaL and drat-trim were not built (only needed for the supervised baseline).
- Our Grain-of-Salt instances were not compared file-by-file with the paper's (their download is blocked).
  Sizes and plain-Glucose decision counts match their Table 1/2 closely.
