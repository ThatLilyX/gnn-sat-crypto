#!/bin/bash
# Solver evaluation of the three RL policies -- the base mean run, the GIN run, and the CRYPTO(15) fine-tune
# of the mean policy -- across every test set, so they compare on the same footing as each other and as the
# supervised models (Dec 8). An RL policy sets Glucose's weights directly (the "policy=" config), so there is
# no alpha to choose. Run from RLAF/. Resumable: eval_harness skips configurations whose CSV already exists.
set -euo pipefail
source ../venv/bin/activate
POL=(policy=runs/rl_mean_s0/best.pt policy=runs/rl_gin_s0/best.pt policy=runs/rl_mean_ft15/best.pt)
W=8  # share CPU with the anf eval still running
python eval_harness.py --test "data/paper/test20/*.cnf" --out results/rlcmp_test20 --seeds 1 --workers $W --configs plain "${POL[@]}"
for n in 18 15 12 10; do
  echo "=== rl eval test$n ($(date)) ==="
  t=300; [ $n -le 12 ] && t=900
  python eval_harness.py --test "data/paper/test$n/*.cnf" --out results/rlcmp_test$n --seeds 1 --workers $W --timeout $t --configs plain "${POL[@]}"
done
date '+%F %T' > results/rl_eval_DONE
echo "RL EVAL ALL DONE $(date)"
