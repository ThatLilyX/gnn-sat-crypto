#!/bin/bash
# Build msoos/grainofsalt (HiTag2 CRYPTO(n) generator) on macOS with Apple clang.
# Needs Boost (system, filesystem, program_options) + GMP; they come from conda-forge into a
# workspace-local prefix (no Homebrew, no sudo). Source patches live on the local branch `macos-build`.
# Usage: scripts/build_grainofsalt_macos.sh [build_dir]   (default: third_party/grainofsalt/build,
#        which is also where grainofsalt must be run from, since it reads build/hitag2/)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"  # workspace root (parent of RLAF/)
GOS="$ROOT/third_party/grainofsalt"
P="$ROOT/third_party/conda-gos"
B="${1:-$GOS/build}"
[ -d "$GOS" ] || git clone https://github.com/msoos/grainofsalt.git "$GOS"
[ -d "$P" ] || conda create -y -q -p "$P" -c conda-forge --override-channels "libboost-devel=1.84" gmp
git -C "$GOS" checkout -q macos-build
cmake -S "$GOS" -B "$B" \
  -DCMAKE_PREFIX_PATH="$P" -DBOOST_ROOT="$P" -DBoost_NO_SYSTEM_PATHS=ON \
  -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
  -DCMAKE_CXX_FLAGS="-I$P/include -std=c++14" \
  -DCMAKE_EXE_LINKER_FLAGS="-L$P/lib -Wl,-rpath,$P/lib" \
  -DCMAKE_C_FLAGS="-std=gnu89 -w -Wno-error=implicit-int -Wno-error=implicit-function-declaration -Wno-error=int-conversion -Wno-error=incompatible-pointer-types -Wno-error=incompatible-function-pointer-types -Wno-error=return-type" \
  > /dev/null
make -C "$B" -j8 2>&1 | grep -E "error|Built target grainofsalt" || true
ls -la "$B/grainofsalt"
