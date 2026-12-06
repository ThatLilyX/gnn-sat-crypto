#!/usr/bin/env bash
# Short GRPO run for the mean model, then a solver evaluation of its best checkpoint on CRYPTO(20),
# in the same harness and format as the baselines (results/rl_test20/). Safe to rerun after a spot
# preemption: training resumes from runs/rl_mean_s0/last.pt, finished harness configurations are skipped.
# Writes runs/rl_mean_s0/DONE at the end.
#
#   bash scripts/run_rl.sh
cd "$(dirname "$0")/.."
RUN=runs/rl_mean_s0
mkdir -p "$RUN"
[ -f "$RUN/DONE" ] && { echo "rl: already done"; exit 0; }
echo "=== $(date '+%F %T') rl_mean_s0 training"
WANDB_MODE=offline python -u train_rlaf.py --config-name config_rl_short 2>&1 | tee -a "$RUN/train.log"
[ -f "$RUN/timing_summary.json" ] || { echo "rl: training did not finish"; exit 1; }
echo "=== $(date '+%F %T') rl_mean_s0 evaluation on CRYPTO(20)"
python eval_harness.py --test "data/paper/test20/*.cnf" --out results/rl_test20 --seeds 1 2 3 4 5 --workers 7 \
  --configs plain random_w "policy=$RUN/best.pt" "policy=$RUN/iter=0.pt" 2>&1 | tee -a "$RUN/eval.log"
date '+%F %T' > "$RUN/DONE"
echo "=== $(date '+%F %T') rl done"
