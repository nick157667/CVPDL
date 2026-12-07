#!/usr/bin/env bash
cd "$(dirname "$0")/.."
source ~/miniconda3/etc/profile.d/conda.sh && conda activate insid3-ref
export OMP_NUM_THREADS=4 CUBLAS_WORKSPACE_CONFIG=:4096:8
B="--split val --crf"
run() { n=$1; shift; taskset -c 0-3,6-11,14-27 python tools/vos_insid3.py $B "$@" > output/vos/det/log_$n.txt 2>&1; }
run orig_a --method orig --out output/vos/det/val_orig_a.json --save-masks output/vos/det/masks_orig &
run orig_b --method orig --out output/vos/det/val_orig_b.json &
run gate_loc80 --method gate --loc 80 --out output/vos/det/val_gate_loc80.json --save-masks output/vos/det/masks_gate_loc80 &
run orig_loc80 --method orig --loc 80 --out output/vos/det/val_orig_loc80.json &
run gate --method gate --out output/vos/det/val_gate.json &
wait
echo "$(date) det val done"
