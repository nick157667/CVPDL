#!/bin/bash
# [Ours] MiniVSPW TEST pass 1 for the agreement follow-up: tsel (+back-score) and cycle-semantic, 4 folds, 3 at a time
cd "$(dirname "$0")/.."
PY=${PY:-python}
export OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
F=output/fsvos; L=output/vid_cs/logs
TSEL='{"self_support":0.5,"ss_max_ref_drop":0.1,"tau_select":[0.5,0.55,0.6,0.65,0.7,0.75,0.8],"tau_stab_q":0.95}'
CS='{"cycle_semantic":true}'
for job in "2 cs" "2 tsel" "1 cs" "0 cs" "3 cs" "1 tsel" "0 tsel" "3 tsel"; do
  set -- $job; f=$1; k=$2; cfg=$TSEL; [ $k = cs ] && cfg=$CS
  while [ $(jobs -rp | wc -l) -ge 3 ]; do wait -n; done
  ( $PY tools/fsvos_minivspw.py --split test --fold $f --back-score --cfg "$cfg" --out $F/test${f}_$k > $L/mvspw_test${f}_$k.log 2>&1 || echo FAIL test$f$k >> $L/failed.txt ) &
done
wait; echo done > $L/test_pass1.done
