#!/usr/bin/env bash
# MiniVSPW test folds, original INSID3 per frame (paper settings, no changes) -- baseline for the per-video comparison.
cd "$(dirname "$0")/.."
source ~/miniconda3/etc/profile.d/conda.sh && conda activate insid3-ref
export OMP_NUM_THREADS=3 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
run() { for f in "$@"; do taskset -c 0-3,6-11 python tools/fsvos_minivspw.py --split test --fold $f --cfg '{}' --out output/fsvos/test${f}_orig > output/fsvos/test${f}_orig.log 2>&1; echo "test$f: $(tail -1 output/fsvos/test${f}_orig.log)"; done; }
run 2 &
run 0 1 3 &
wait
