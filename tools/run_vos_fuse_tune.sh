#!/usr/bin/env bash
# Hyper-parameter search for tools/vos_fuse.py on DAVIS train (first 15 videos only).
cd "$(dirname "$0")/.."
source ~/miniconda3/etc/profile.d/conda.sh && conda activate insid3-ref
export OMP_NUM_THREADS=3
O=output/vos/v2; R=$O/raw_gate_train; B="--split train --videos 15"
run() { n=$1; c=$2; shift 2; taskset -c $c python tools/vos_fuse.py $B "$@" --out $O/tune_$n.json > $O/log_tune_$n.txt 2>&1; }
# baselines: old independent protocol (orig / gate) and INSID3-only with exclusive labels
run indep_orig 0-3   --raw $O/raw_orig_train --mode indep --loc 0 80 &
run indep_gate 6-8   --raw $R --mode indep --loc 0 80 &
# propagation only (w=0): top-k / radius / temperature
run prop      9-11   --raw $R --w 0 --topk 5 10 20 --radius 8 16 --temp 0.05 0.1 --loc 0 &
run prop_deb 14-16   --raw $R --w 0 --topk 5 10 20 --radius 8 16 --temp 0.05 0.1 --loc 0 --debias &
# fusion: INSID3 weight x location prior (propagation at a middle setting)
run fuse     17-19   --raw $R --w 0.2 0.3 0.4 0.45 1 --topk 10 --radius 12 --temp 0.1 --loc 0 80 &
run fuse_orig 20-22  --raw $O/raw_orig_train --w 0.2 0.3 0.4 0.45 1 --topk 10 --radius 12 --temp 0.1 --loc 0 80 &
wait
echo "$(date) tune1 done"
