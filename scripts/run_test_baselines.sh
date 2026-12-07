#!/bin/bash
# Generate the extra HiTag2 test sets and run the solver-only baselines on every test set.
# Started 2026-12-05 after Lily asked for more test datasets. Run from RLAF/; logs to logs/test_baselines.log.
# Order: cheap first, so partial results arrive early. Glucose plain is deterministic, but the harness
# runs it per seed, so the hard sets use 3 seeds instead of 5.
set -uo pipefail
source ../.venv/bin/activate
CFG="plain rnd_init random_w cms_gj_on"
CMS=solvers/cryptominisat/cryptominisat5
for n in 18 12; do
  [ -d data/paper/test$n ] || bash scripts/gen_crypto.sh $n 100 2 data/paper/test$n
done
run() { # set seeds timeout
  echo "=== test$1 seeds $2 ($(date)) ==="
  python eval_harness.py --test "data/paper/test$1/*.cnf" --out results/test$1 --seeds $2 \
    --configs $CFG --workers 12 --timeout $3 --cms $CMS
  echo "=== test$1 done ($(date)) ==="
}
run 18 "1 2 3 4 5" 300
run 15 "1 2 3 4 5" 300
run 12 "1 2 3" 900
run 10 "1 2 3" 900
echo "ALL DONE $(date)"
