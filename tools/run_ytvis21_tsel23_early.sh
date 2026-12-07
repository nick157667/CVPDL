#!/usr/bin/env bash
# Start the per-frame (tsel) pass of YouTube-VIS folds 2 and 3 early, on free CPU cores, while
# run_ytvis21_fsvos.sh is still on folds 0/1. fsvos_minivspw.py resumes from results.json (the support
# draw happens before the skip, so the episodes are identical); when run_ytvis21_fsvos.sh reaches these
# folds it skips every finished video.
cd "$(dirname "$0")/.."
source ~/miniconda3/etc/profile.d/conda.sh && conda activate insid3-ref
export OMP_NUM_THREADS=3 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
R=data_ref/YTVIS21_480p/data; L=data_ref/YTVIS21_480p/lists; O=output/fsvos_ytvis21
T='{"self_support":0.5,"ss_max_ref_drop":0.1,"tau_select":[0.5,0.55,0.6,0.65,0.7,0.75,0.8]}'
taskset -c 14-19 python tools/fsvos_minivspw.py --split test --fold 2 --root $R --lists $L --max-videos 100 \
    --cfg "$T" --out $O/test2_tsel > $O/test2_tsel_early.log 2>&1 &
taskset -c 20-27 python tools/fsvos_minivspw.py --split test --fold 3 --root $R --lists $L --max-videos 100 \
    --cfg "$T" --out $O/test3_tsel > $O/test3_tsel_early.log 2>&1 &
wait
echo "early tsel: f2 $(tail -n 1 $O/test2_tsel_early.log) | f3 $(tail -n 1 $O/test3_tsel_early.log)"
