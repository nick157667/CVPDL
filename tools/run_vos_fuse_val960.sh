#!/usr/bin/env bash
# DAVIS 2017 val at the DINOv3 protocol resolution (short side 960, aspect kept), settings
# chosen on train: top-k 20, 15 context frames, radius 24 patches, temp 0.1.
#   prop  = standard DINOv3 label propagation (baseline, w = 0)
#   fuse  = + INSID3 (Self-Support + gate) masks, w = 0.2 (ours)
cd "$(dirname "$0")/.."
source ~/miniconda3/etc/profile.d/conda.sh && conda activate insid3-ref
export OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
O=output/vos/v2; P="--split val --short-side 960 --topk 20 --ctx 15 --radius 24 --temp 0.1 --loc 0 --raw $O/raw_gate_val"
taskset -c 0-3  python tools/vos_fuse.py $P --w 0   --save $O/labels_prop960_val --out $O/val960_prop.json > $O/log_val960_prop.txt 2>&1 &
taskset -c 6-9  python tools/vos_fuse.py $P --w 0.2 --save $O/labels_fuse960_val --out $O/val960_fuse.json > $O/log_val960_fuse.txt 2>&1 &
wait
grep -h -E "^J&F|Error" $O/log_val960_prop.txt $O/log_val960_fuse.txt
