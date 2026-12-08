#!/bin/bash
# Solver evaluation of the ANF (algebraic-graph) core model, the sixth architecture, to compare with the
# other five on the same footing (Dec 7). Run from RLAF/ after the three anf seeds have trained.
#  1. Build anf predictions (preds_<split>.npz) for every test set; test20 already exists from training.
#  2. Score guided Glucose at alpha = 30 (the value chosen on validation for the five models, reused here so
#     the comparison is fair) against plain, on CRYPTO(20), (18), (15), (12), (10).
# Guided Glucose is deterministic across seeds; ratios are vs plain on the same (instance, seed) pairs.
# Resumable: coretask/predict.py and eval_harness.py skip outputs that already exist.
set -euo pipefail
source ../venv/bin/activate
RUNS=(runs/core/anf_s0 runs/core/anf_s1 runs/core/anf_s2)
W=10  # leave CPU for the ft15 RL run still using 7 Glucose workers
for n in 20 18 15 12 10; do
  python -m coretask.predict --anf --split test$n --pattern "data/paper/test$n/*.cnf" --runs "${RUNS[@]}" --workers $W
done
core=(); for r in "${RUNS[@]}"; do core+=("core=$r:30"); done
python eval_harness.py --test "data/paper/test20/*.cnf" --out results/anf_test20 --seeds 1 --workers $W --configs plain "${core[@]}"
for n in 18 15 12 10; do
  echo "=== anf eval test$n ($(date)) ==="
  t=300; [ $n -le 12 ] && t=900
  python eval_harness.py --test "data/paper/test$n/*.cnf" --out results/anf_test$n --seeds 1 --workers $W --timeout $t --configs plain "${core[@]}"
done
date '+%F %T' > results/anf_eval_DONE
echo "ANF EVAL ALL DONE $(date)"
