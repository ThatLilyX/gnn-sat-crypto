#!/bin/bash
# Paper-scale CRYPTO data with the RLAF paper's commands (RLAF/src/datasets/generate_crypto.sh):
#   train 20,000 x CRYPTO(22) seed 0; val 200 x CRYPTO(22) seed 1; test 100 x CRYPTO(20/15/10) seed 2.
# Output: RLAF/data/paper/{train22,val22,test20,test15,test10}. Takes about 11 min on an M4 Max (one core).
set -euo pipefail
cd "$(dirname "$0")"
t0=$(date +%s)
./gen_crypto.sh 22 200 1 data/paper/val22
for n in 20 15 10; do ./gen_crypto.sh "$n" 100 2 "data/paper/test$n"; done
./gen_crypto.sh 22 20000 0 data/paper/train22
echo "total $(( $(date +%s) - t0 )) s"
