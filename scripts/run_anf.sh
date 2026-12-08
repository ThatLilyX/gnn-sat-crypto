#!/usr/bin/env bash
# Train the ANF (algebraic-graph) model on UNSAT-core prediction, 3 seeds, same settings as the other five
# supervised architectures (coretask/train.py defaults: 20 epochs, 128 channels, 6 layers). Supervised only.
# Resumable: coretask/train.py resumes each seed from last.pt and skips a seed whose metrics.json exists.
# Writes runs/core/anf_s{0,1,2}/ (best.pt, metrics.json with test20 AUROC/AP, preds_test20.npz) then DONE.
# The solver evaluation (decisions/plain at alpha 30 on every test set) is a separate step, as for the others.
cd "$(dirname "$0")/.."
ulimit -n 8192 2>/dev/null || true  # headroom for the graph-cache Pool beside the RL runs (default 1024 is tight)
SENT=runs/core/anf_DONE
[ -f "$SENT" ] && { echo "anf: already done"; exit 0; }
for s in 0 1 2; do
  echo "=== $(date '+%F %T') anf seed $s"
  python -m coretask.train --model anf --seed "$s" 2>&1 | tee -a runs/core/anf_train.log
  [ -f "runs/core/anf_s$s/metrics.json" ] || { echo "anf seed $s did not finish"; exit 1; }
done
date '+%F %T' > "$SENT"
echo "=== $(date '+%F %T') anf done"
