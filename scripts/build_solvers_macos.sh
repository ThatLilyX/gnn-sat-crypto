#!/bin/bash
# macOS replacement for RLAF/build_solvers.sh.
# Upstream builds Glucose with `make rs`, which links with --static; Apple's ld rejects it
# ("ld: unknown options: --static"). Build the release target (same -O3 -DNDEBUG objects, dynamically
# linked against libSystem/libz/libc++) and copy it to the path src/solving/solver.py expects.
# March's Makefile hard-codes CC=gcc-10, so override it with clang; clang also needs -fgnu89-inline,
# otherwise the link fails with undefined _add_hyper_binary / _fill_ternary_implication_arrays
# (C99 `inline` semantics emit no external definition).
# On a Linux VM, the upstream build_solvers.sh works as-is (needs gcc-10 for march, or pass CC=gcc).
set -euo pipefail
cd "$(dirname "$0")/../solvers"
for d in glucose glucose_weighted; do
  (cd "$d/simp" && make clean > /dev/null && make r > /dev/null 2>&1 && cp glucose_release glucose_static)
  echo "built RLAF/solvers/$d/simp/glucose_static"
done
for d in march march_weighted; do
  (cd "$d" && make clean > /dev/null 2>&1; \
   make CC=clang CFLAGS="-O3 -fno-strict-aliasing -w -DNDEBUG -fcommon -fgnu89-inline" > /dev/null 2>&1) \
    && echo "built RLAF/solvers/$d/march_nh" || echo "march build failed in $d (only needed for solver.solver=march)"
done
