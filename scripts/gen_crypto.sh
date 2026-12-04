#!/bin/bash
# Generate HiTag2 CRYPTO(n) CNFs with Grain-of-Salt, using the RLAF paper's flags
# (src/datasets/generate_crypto.sh): --outputs 56 --base-shift 8 --karnaugh 8.
# Usage: scripts/gen_crypto.sh <probBits n> <num> <seed> <out_dir (relative to RLAF/)>
# Must run grainofsalt from its build dir (it reads build/hitag2/ cipher descriptions).
set -euo pipefail
N=$1; NUM=$2; SEED=$3; OUT=$4
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"  # workspace root (parent of RLAF/)
GOS="$ROOT/third_party/grainofsalt/build"
mkdir -p "$ROOT/RLAF/$OUT"
cd "$GOS"
# --cnfDir is interpreted relative to the cwd, so pass a relative path.
./grainofsalt --num "$NUM" --outputs 56 --base-shift 8 --crypto hitag2 \
  --probBits "$N" --karnaugh 8 --seed "$SEED" --cnfDir "../../../RLAF/$OUT" > /dev/null
# drop the .output side files (expected SAT/UNSAT) next to each CNF into a subfolder
# (find -exec instead of a shell glob: 20K paths exceed macOS ARG_MAX)
mkdir -p "$ROOT/RLAF/$OUT/expected"
find "$ROOT/RLAF/$OUT" -maxdepth 1 -name '*.output' -exec sh -c 'mv "$@" "$0"' "$ROOT/RLAF/$OUT/expected" {} +
echo "$(find "$ROOT/RLAF/$OUT" -maxdepth 1 -name '*.cnf' | wc -l | tr -d ' ') CNFs in RLAF/$OUT"
