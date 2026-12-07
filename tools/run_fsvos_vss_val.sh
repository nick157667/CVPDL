#!/usr/bin/env bash
# Round 6 (Video Self-Support) on MiniVSPW VAL folds: pass 1 for val0, then ablations.
cd "$(dirname "$0")/.."
source ~/miniconda3/etc/profile.d/conda.sh && conda activate insid3-ref
export OMP_NUM_THREADS=3 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONHASHSEED=0
T='{"self_support":0.5,"ss_max_ref_drop":0.1,"tau_select":[0.5,0.55,0.6,0.65,0.7,0.75,0.8]}'
r() { f=$1; n=$2; shift 2; taskset -c 0-3,6-11 python tools/fsvos_minivspw.py --split val --fold $f --cfg "$T" --out output/fsvos/val${f}_$n "$@" > output/fsvos/val${f}_$n.log 2>&1; echo "val$f $n: $(tail -1 output/fsvos/val${f}_$n.log)"; }
( r 0 tsel; r 0 vss3 --vss-from output/fsvos/val0_tsel --vss-k 3; r 0 vss3rand --vss-from output/fsvos/val0_tsel --vss-k 3 --vss-select random ) &
( r 1 vss3rand --vss-from output/fsvos/val1_tsel --vss-k 3 --vss-select random; r 1 vss5 --vss-from output/fsvos/val1_tsel --vss-k 5; r 1 vss1 --vss-from output/fsvos/val1_tsel --vss-k 1 ) &
wait
