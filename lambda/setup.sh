#!/bin/bash
# Set up a fresh Lambda Cloud GPU instance (Ubuntu 22.04 + Lambda Stack, e.g. 1x A10 / 30 vCPUs / 226 GiB) for RLAF:
#   1. system build packages          4. CryptoMiniSat 5.18.0 release binary (only for eval_harness.py)
#   2. Python 3.12 venv (uv) with      5. CRYPTO data: unpack a tarball made on the Mac, or generate it here
#      torch 2.5.0 + PyG CUDA wheels   6. check that torch sees the GPU (+ torch_sparse on the GPU)
#   3. Glucose / guided Glucose        7. one short GRPO iteration as an end-to-end check
#
# Usage, from the copied repo:
#   DATA_TAR=~/crypto_paper.tar.zst bash lambda/setup.sh     # data packed on the Mac (see SETUP_NOTES.md)
#   GENERATE_DATA=1 bash lambda/setup.sh                      # or build Grain-of-Salt and generate (~15 min)
# Options (environment): CU=cu124|cu121|cu118 (torch CUDA build, default cu124); STEPS="1 2 3 4 5 6 7" to run only
# some steps; NUM_TRAIN (default 20000) training instances to generate/expect.
# Re-running is safe: finished steps are skipped or repeated idempotently.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO"
CU="${CU:-cu124}"
STEPS="${STEPS:-1 2 3 4 5 6 7}"
NUM_TRAIN="${NUM_TRAIN:-20000}"
log() { printf '\n=== %s\n' "$*"; }
step() { [[ " $STEPS " == *" $1 "* ]]; }

if step 1; then
log "1/7 system packages"
sudo DEBIAN_FRONTEND=noninteractive apt-get update -qq
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq build-essential zlib1g-dev zstd curl git file > /dev/null
nproc; free -g | head -2
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || echo "nvidia-smi failed"
fi

if step 2; then
log "2/7 Python venv with torch 2.5.0+$CU and PyG"
if ! command -v uv > /dev/null; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi
[ -d .venv ] || uv venv --python 3.12 .venv
# shellcheck disable=SC1091
source .venv/bin/activate
uv pip install -q "torch==2.5.0" --index-url "https://download.pytorch.org/whl/$CU"
uv pip install -q "torch-scatter==2.1.2" "torch-sparse==0.6.18" -f "https://data.pyg.org/whl/torch-2.5.0+$CU.html"
# same versions as the Mac setup (requirements-macos.lock.txt); triton comes with the Linux torch wheel
uv pip install -q "torch-geometric==2.4.0" "numpy==1.26.4" "scipy==1.14.1" "pandas==2.2.2" "joblib==1.4.2" \
  "hydra-core==1.3.8" "omegaconf==2.3.1" "wandb==0.31.1" "tqdm" "python-sat==1.9.dev24" "torchmetrics==1.9.0" \
  "psutil==7.2.2" "seaborn==0.13.2"
fi
# shellcheck disable=SC1091
[ -f .venv/bin/activate ] && source .venv/bin/activate

if step 3; then
log "3/7 solvers"
for d in glucose glucose_weighted; do
  (cd "solvers/$d/simp" && make clean > /dev/null && make rs > /dev/null 2>&1)
  file "solvers/$d/simp/glucose_static" | grep -q "ELF 64-bit" || { echo "build failed: solvers/$d"; exit 1; }
done
for d in march march_weighted; do  # only for solver.solver=march; the Makefile hard-codes gcc-10
  (cd "solvers/$d" && make clean > /dev/null 2>&1; make CC=gcc \
    CFLAGS="-O3 -fno-strict-aliasing -w -DNDEBUG -fcommon -fgnu89-inline" > /dev/null 2>&1) \
    || echo "march build failed in $d (optional)"
done
echo "glucose: $(ls solvers/glucose/simp/glucose_static solvers/glucose_weighted/simp/glucose_static | tr '\n' ' ')"
fi

if step 4; then
log "4/7 CryptoMiniSat 5.18.0 (eval_harness.py baselines only)"
CMS_TGZ=cryptominisat5-v5.18.0-linux-amd64.tar.gz
if [ ! -x solvers/cryptominisat/cryptominisat5 ]; then
  mkdir -p solvers/cryptominisat
  curl -fsSL -o "/tmp/$CMS_TGZ" "https://github.com/msoos/cryptominisat/releases/download/release/v5.18.0/$CMS_TGZ"
  echo "928409e6edf4e0eaa991b52c5aaeb0c410e1d7d78c781c671b329cb8544838ba  /tmp/$CMS_TGZ" | sha256sum -c -
  tar -xzf "/tmp/$CMS_TGZ" -C solvers/cryptominisat cryptominisat5
fi
solvers/cryptominisat/cryptominisat5 --version | grep "version"
fi

if step 5; then
log "5/7 CRYPTO data (data/paper)"
if [ -n "${DATA_TAR:-}" ] && [ ! -d data/paper/train22 ]; then
  mkdir -p data
  tar -C data -xf "$DATA_TAR"   # .tar.zst / .tar.gz both work with GNU tar
elif [ -n "${GENERATE_DATA:-}" ] && [ ! -d data/paper/train22 ]; then
  # Grain-of-Salt (GPL-3.0) with the RLAF paper's commands (src/datasets/generate_crypto.sh), same seeds
  sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq cmake libboost-program-options-dev libboost-filesystem-dev libboost-system-dev \
    libgmp-dev > /dev/null
  GOS="$HOME/grainofsalt"
  [ -d "$GOS" ] || git clone -q https://github.com/msoos/grainofsalt.git "$GOS"
  git -C "$GOS" checkout -q 3d3d5331b6ccd1c5facd6fdba7b5dde78dd3859b
  # portability: <bits/stl_pair.h> is libstdc++-internal; the unused <ext/hash_set> is deprecated and was the
  # only include that brought glibc's `uint` typedef into xor_computer.h (sys/types.h provides it directly)
  sed -i 's|#include <bits/stl_pair.h>|#include <utility>|' "$GOS"/generator/{extendedmonomial.h,monomial.h,equationstosat.h}
  sed -i 's|#include <ext/hash_set>|#include <sys/types.h>|' "$GOS"/generator/xor_computer.h
  cmake -S "$GOS" -B "$GOS/build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
    -DCMAKE_C_FLAGS="-std=gnu89 -w" > /dev/null
  make -C "$GOS/build" -j"$(nproc)" > /dev/null
  gen() {  # n num seed dir; run from the build dir (it reads hitag2/ there), --cnfDir must be relative
    local out="$REPO/data/paper/$4"
    mkdir -p "$out/expected"
    (cd "$GOS/build" && ./grainofsalt --num "$2" --outputs 56 --base-shift 8 --crypto hitag2 --probBits "$1" \
      --karnaugh 8 --seed "$3" --cnfDir "$(realpath --relative-to="$GOS/build" "$out")" > /dev/null)
    find "$out" -maxdepth 1 -name '*.output' -exec mv -t "$out/expected" {} +
  }
  gen 22 200 1 val22; gen 20 100 2 test20; gen 15 100 2 test15; gen 10 100 2 test10
  gen 22 "$NUM_TRAIN" 0 train22
fi
for d in train22:"$NUM_TRAIN" val22:200 test20:100 test15:100 test10:100; do
  n=$(find "data/paper/${d%%:*}" -maxdepth 1 -name '*.cnf' 2>/dev/null | wc -l)
  echo "data/paper/${d%%:*}: $n CNFs (expected ${d##*:})"
  [ "$n" = "${d##*:}" ] || { echo "missing data: set DATA_TAR=... or GENERATE_DATA=1"; exit 1; }
done
fi

if step 6; then
log "6/7 GPU visible to torch"
python - <<'EOF'
import torch
from torch_sparse import SparseTensor
assert torch.cuda.is_available(), "torch does not see a GPU (driver too old for this CUDA build? try CU=cu121)"
p = torch.cuda.get_device_properties(0)
print(f"torch {torch.__version__} (CUDA {torch.version.cuda}) on {p.name}, {p.total_memory / 2**30:.1f} GiB")
adj = SparseTensor.from_edge_index(torch.tensor([[0, 1, 2], [1, 2, 3]], device="cuda"), sparse_sizes=(3, 5))
y = adj.matmul(torch.ones(5, 4, device="cuda"), reduce="mean")
assert y.is_cuda and y.shape == (3, 4)
print("torch_sparse aggregation on the GPU: ok")
EOF
fi

if step 7; then
  log "7/7 end-to-end check: 1 GRPO iteration (N=20, M=40) on the validation set"
  mkdir -p runs
  WANDB_MODE=offline python train_rlaf.py model_name=lambda_setup_check \
    'dataset.train_path=data/paper/val22/*.cnf' 'dataset.val_path=data/paper/test20/*.cnf' \
    training.iterations=1 training.cnf_per_iter=20 solver.num_workers="$(( $(nproc) - 2 ))" val_interval=1 \
    > runs/lambda_setup_check.log 2>&1 || { tail -40 runs/lambda_setup_check.log; exit 1; }
  grep -E "Using device|Solved|Optimized|timing:" runs/lambda_setup_check.log
fi

log "done. Timing runs (20 iterations at paper scale each; see configs/config_timing_lambda.yaml):"
echo "  source .venv/bin/activate && mkdir -p runs"
echo "  WANDB_MODE=offline python -u train_rlaf.py --config-name config_timing_lambda 2>&1 | tee runs/timing_mean.log"
echo "  WANDB_MODE=offline python -u train_rlaf.py --config-name config_timing_lambda model.aggr=gin \\"
echo "    model_name=timing_crypto22_gin 2>&1 | tee runs/timing_gin.log"
