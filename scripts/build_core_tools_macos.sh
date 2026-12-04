#!/bin/bash
# Build CaDiCaL and drat-trim for macOS (the shipped solvers/cadical binaries are x86-64 Linux) and copy
# them to solvers/cadical/darwin/, where src/solving/core.py looks on macOS. Sources go to ../third_party.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"; TP="$REPO/../third_party"; mkdir -p "$TP" "$REPO/solvers/cadical/darwin"
[ -d "$TP/cadical" ] || git clone --depth 1 https://github.com/arminbiere/cadical.git "$TP/cadical"
[ -d "$TP/drat-trim" ] || git clone --depth 1 https://github.com/marijnheule/drat-trim.git "$TP/drat-trim"
(cd "$TP/cadical" && ./configure && make -j"$(sysctl -n hw.ncpu)")
(cd "$TP/drat-trim" && make)
cp "$TP/cadical/build/cadical" "$TP/drat-trim/drat-trim" "$REPO/solvers/cadical/darwin/"
echo "built solvers/cadical/darwin/{cadical,drat-trim}"
