#!/bin/bash
# Solver evaluation of the 15 supervised core models (Dec 6, Mac), after coretask/predict.py has written
# preds_<split>.npz for val22 and every test set. Run from RLAF/; logs to logs/core_eval.log.
#  1. Choose alpha (w = 1 + alpha * p_core) on the 200 CRYPTO(22) validation instances, one alpha for all models.
#     The test20 results so far used alpha = 0.1, picked with the true labels on the test set itself.
#  2. Score every model with that alpha on CRYPTO(20), then the harder CRYPTO(18), (15), (12), (10).
# Guided Glucose is deterministic across seeds, so model configurations use one seed; ratios are computed
# against plain on the same (instance, seed) pairs. Configurations whose CSV exists are skipped.
set -euo pipefail
source ../.venv/bin/activate
RUNS=(runs/core/*_s[0-9])
W=12
cfg=(plain random_w)
for r in "${RUNS[@]}"; do for a in 0.003 0.01 0.03 0.1 0.3 1 3 10 30; do cfg+=("core=$r:$a"); done; done
echo "=== alpha on val22 ($(date)) ==="
python eval_harness.py --test "data/paper/val22/*.cnf" --out results/alpha_val22 --seeds 1 --workers $W --configs "${cfg[@]}"
A=$(python scripts/choose_alpha.py results/alpha_val22)
echo "=== chosen alpha $A ($(date)) ==="
cat results/alpha_val22/alpha_choice.md
core=(); for r in "${RUNS[@]}"; do core+=("core=$r:$A"); done
python eval_harness.py --test "data/paper/test20/*.cnf" --out results/harness_test20 --seeds 1 --workers $W --configs "${core[@]}"
for n in 18 15 12 10; do
  echo "=== test$n ($(date)) ==="
  t=300; [ $n -le 12 ] && t=900
  python eval_harness.py --test "data/paper/test$n/*.cnf" --out results/test$n --seeds 1 --workers $W --timeout $t --configs "${core[@]}"
done
echo "ALL DONE $(date)"
