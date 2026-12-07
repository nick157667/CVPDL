#!/usr/bin/env bash
# DINOv3-protocol resolution (short side 960, aspect ratio kept) on DAVIS train (first 15).
# Grid follows the ranges of DINOv3 App. D.5 / Tab. 27 (context, top-k, radius, temperature).
cd "$(dirname "$0")/.."
source ~/miniconda3/etc/profile.d/conda.sh && conda activate insid3-ref
export OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
O=output/vos/v2; R=$O/raw_gate_train; B="--split train --videos 15 --short-side 960 --loc 0"
run() { n=$1; c=$2; shift 2; taskset -c $c python tools/vos_fuse.py $B "$@" --out $O/tune_$n.json > $O/log_tune_$n.txt 2>&1; }
run p960_a 0-3  --raw $R --w 0 --ctx 7 15 --topk 5 10 20 --radius 12 24 --temp 0.1 &
run p960_b 6-9  --raw $R --w 0 --ctx 7 15 --topk 5 10 20 --radius 12 24 --temp 0.2 &
run f960   14-17 --raw $R --w 0.1 0.2 0.3 1 --ctx 15 --topk 10 --radius 24 --temp 0.1 &
wait
echo "$(date) tune960 done"
