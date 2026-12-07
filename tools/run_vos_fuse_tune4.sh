#!/usr/bin/env bash
# Stage 4 (DAVIS train, first 15 videos): context length x weight x top-k around the
# stage-3 edge (w 0.25, top-k 20, ctx 25), for Self-Support+gate and original masks.
cd "$(dirname "$0")/.."
source ~/miniconda3/etc/profile.d/conda.sh && conda activate insid3-ref
export OMP_NUM_THREADS=4
O=output/vos/v2; B="--split train --videos 15 --radius 16 --temp 0.1 --loc 0"
run() { n=$1; c=$2; shift 2; taskset -c $c python tools/vos_fuse.py $B "$@" --out $O/tune_$n.json > $O/log_tune_$n.txt 2>&1; }
run s4_gate  0-3  --raw $O/raw_gate_train --w 0.15 0.2 0.25 --ctx 25 40 --topk 20 40 &
run s4_orig  6-9  --raw $O/raw_orig_train --w 0.15 0.2 0.25 --ctx 25 40 --topk 20 40 &
wait
echo "$(date) tune4 done"
