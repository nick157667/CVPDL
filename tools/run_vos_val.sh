#!/usr/bin/env bash
cd "$(dirname "$0")/.."
source ~/miniconda3/etc/profile.d/conda.sh && conda activate insid3-ref
export OMP_NUM_THREADS=4
B="--split val --crf"
run() { taskset -c 0-3,6-11,14-27 python tools/vos_insid3.py $B "$@" > "output/vos/log_val_$(echo "$@" | tr ' /' '__' | cut -c1-60).txt" 2>&1; }
run --method gate --loc 80 --out output/vos/val_gate_loc80.json --save-masks output/vos/masks_gate_loc80 &
run --method orig --out output/vos/val_orig.json --save-masks output/vos/masks_orig &
run --method orig --loc 80 --out output/vos/val_orig_loc80.json &
wait
echo "$(date) val done"
