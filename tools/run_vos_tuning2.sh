#!/usr/bin/env bash
cd "$(dirname "$0")/.."
source ~/miniconda3/etc/profile.d/conda.sh && conda activate insid3-ref
export OMP_NUM_THREADS=4
B="--split train --videos 15"
run() { taskset -c 0-3,6-11,14-27 python tools/vos_insid3.py $B "$@" > "output/vos/log_$(echo "$@" | tr ' /' '__').txt" 2>&1; }
run --method gate --loc 120 --out output/vos/trn_gate_loc120.json &
run --method gate --loc 160 --out output/vos/trn_gate_loc160.json &
run --method orig --loc 80 --out output/vos/trn_orig_loc80.json &
wait
echo "$(date) tuning2 done"
