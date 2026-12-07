#!/usr/bin/env bash
# Stage 2 (DAVIS train, first 15 videos): fusion weight x location prior at the best
# propagation setting of stage 1 (topk 10, radius 16, temp 0.1), + context length.
cd "$(dirname "$0")/.."
source ~/miniconda3/etc/profile.d/conda.sh && conda activate insid3-ref
export OMP_NUM_THREADS=4
O=output/vos/v2; B="--split train --videos 15 --topk 10 --radius 16 --temp 0.1"
run() { n=$1; c=$2; shift 2; taskset -c $c python tools/vos_fuse.py $B "$@" --out $O/tune_$n.json > $O/log_tune_$n.txt 2>&1; }
run fuse      0-3   --raw $O/raw_gate_train --w 0.2 0.3 0.4 0.45 1 --loc 0 80 &
run fuse_orig 6-9   --raw $O/raw_orig_train --w 0.2 0.3 0.4 0.45 1 --loc 0 80 &
run prop_ctx 14-17  --raw $O/raw_gate_train --w 0 --ctx 3 15 --loc 0 &
wait
echo "$(date) tune2 done"
