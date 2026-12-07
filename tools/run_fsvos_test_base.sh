#!/usr/bin/env bash
# MiniVSPW test folds, per-frame INSID3 final method (SS + gate + tau-select); saves masks + stability.
cd "$(dirname "$0")/.."
source ~/miniconda3/etc/profile.d/conda.sh && conda activate insid3-ref
export OMP_NUM_THREADS=3 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
T='{"self_support":0.5,"ss_max_ref_drop":0.1,"tau_select":[0.5,0.55,0.6,0.65,0.7,0.75,0.8]}'
run() { for f in "$@"; do taskset -c 0-3,6-11 python tools/fsvos_minivspw.py --split test --fold $f --cfg "$T" --out output/fsvos/test${f}_tsel > output/fsvos/test${f}_tsel.log 2>&1; echo "test$f: $(tail -1 output/fsvos/test${f}_tsel.log)"; done; }
run 2 &
run 0 1 3 &
wait
