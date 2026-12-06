#!/usr/bin/env bash
# Train every model on UNSAT-core prediction, 3 seeds each (15 runs), one after another.
# Seed 0 of every model first, so an early stop still leaves one run per model.
# Safe to rerun after a spot preemption: finished runs are skipped, an interrupted run resumes
# from its last epoch (see coretask/train.py). Extra arguments go to every run, e.g. --epochs 20.
#
#   bash scripts/run_all_core.sh            # all 15 runs
#   MODELS="mean gin" SEEDS="0" bash scripts/run_all_core.sh
cd "$(dirname "$0")/.."
MODELS=${MODELS:-"mean gin gps xor rni"}
SEEDS=${SEEDS:-"0 1 2"}
mkdir -p runs/core/logs
for seed in $SEEDS; do
  for model in $MODELS; do
    echo "=== $(date '+%F %T') ${model} seed ${seed}"
    python -m coretask.train --model "$model" --seed "$seed" "$@" 2>&1 | tee -a "runs/core/logs/${model}_s${seed}.log"
  done
done
echo "=== $(date '+%F %T') all done"
