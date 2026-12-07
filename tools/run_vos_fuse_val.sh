#!/usr/bin/env bash
# DAVIS 2017 val with the configuration chosen on train (w 0.2, top-k 40, 25 context frames,
# radius 16, temp 0.1, no location prior). Official J&F for every variant.
cd "$(dirname "$0")/.."
source ~/miniconda3/etc/profile.d/conda.sh && conda activate insid3-ref
export OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
O=output/vos/v2; P="--split val --topk 40 --ctx 25 --radius 16 --temp 0.1 --loc 0"
run() { n=$1; c=$2; shift 2; taskset -c $c python tools/vos_fuse.py "$@" --out $O/val_$n.json > $O/log_val_$n.txt 2>&1; }
# old protocol (independent per-object masks, overlaps allowed), scored with official metric
run indep_orig 14-17 --split val --raw output/vos/det/masks_orig --mode indep --loc 0 80 &
run indep_gate 18-21 --split val --raw $O/raw_gate_val --mode indep --loc 0 80 &
# final method (saves label maps for the gifs) + ablations
run final  0-3 $P --raw $O/raw_gate_val --w 0.2 --save $O/labels_final_val &
run ablate 6-9 $P --raw $O/raw_gate_val --w 0 1 &
wait
run final_orig 0-3 $P --raw output/vos/det/masks_orig --w 0.2 1 &
wait
echo "$(date) val done"
