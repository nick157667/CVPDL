#!/usr/bin/env bash
# Round 21 confirmation on the MiniVSPW val fold not used before (val2; NOTE: the official val_3 list is
# byte-identical to val_2, so val3 repeats val2):
# pass 1 (per-frame SS + gate + tau select), then trusted-frame propagation with/without the area penalty.
cd "$(dirname "$0")/.."
source ~/miniconda3/etc/profile.d/conda.sh && conda activate insid3-ref
export OMP_NUM_THREADS=3 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
T='{"self_support":0.5,"ss_max_ref_drop":0.1,"tau_select":[0.5,0.55,0.6,0.65,0.7,0.75,0.8]}'
for f in 2 3; do
  [ -f output/fsvos/val${f}_tsel/summary.json ] || taskset -c 0-3,6-11 python tools/fsvos_minivspw.py --split val --fold $f --cfg "$T" --out output/fsvos/val${f}_tsel > output/fsvos/val${f}_tsel.log 2>&1
  echo "val$f pass1: $(tail -1 output/fsvos/val${f}_tsel.log)"
done
for f in 2 3; do for g in 0 0.5 1; do
  taskset -c 0-3,6-11 python tools/fsvos_propfuse.py --split val --fold $f --pass2 'output/fsvos/{split}{fold}_tsel' --w 1.0 --area-gamma $g 2>&1 | grep "J&F"
done; done
