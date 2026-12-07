#!/usr/bin/env bash
# Start every RL run that is not DONE, each in its own tmux session sharing the one L4 (g2-standard-24:
# 24 vCPUs, 7 Glucose workers per run). Called by the VM's startup script at every boot; safe to rerun.
cd "$(dirname "$0")/.."
H=$(cd .. && pwd)
start() {  # <tmux session> <config> <run dir>
  [ -f "$3/DONE" ] && return
  tmux has-session -t "$1" 2>/dev/null && return
  tmux new -d -s "$1" "cd $PWD && . $H/venv/bin/activate && bash scripts/run_rl_train.sh $2 $3 2>&1 | tee -a $H/$1.log; exec bash"
}
start ft15 config_rl_ft15 runs/rl_mean_ft15
start gin  config_rl_gin  runs/rl_gin_s0
[ -f configs/config_rl_xor.yaml ] && start xor config_rl_xor runs/rl_xor_s0
tmux ls
