#!/usr/bin/env bash
# Train one GRPO config and mark it DONE. Safe to rerun after a spot preemption: training resumes from
# <run>/last.pt, and a run with DONE is skipped. Scoring on the test sets happens separately (eval_harness.py).
# Several of these can share the L4 at once, each in its own tmux session (scripts/start_rl_queue.sh).
#
#   bash scripts/run_rl_train.sh <config name> <run dir>     e.g. config_rl_gin runs/rl_gin_s0
cd "$(dirname "$0")/.."
CFG=$1; RUN=$2
mkdir -p "$RUN"
[ -f "$RUN/DONE" ] && { echo "$RUN: already done"; exit 0; }
echo "=== $(date '+%F %T') $RUN training ($CFG)"
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True WANDB_MODE=offline \
  python -u train_rlaf.py --config-name "$CFG" 2>&1 | tee -a "$RUN/train.log"
[ -f "$RUN/timing_summary.json" ] || { echo "$RUN: training did not finish"; exit 1; }
date '+%F %T' > "$RUN/DONE"
echo "=== $(date '+%F %T') $RUN done"
