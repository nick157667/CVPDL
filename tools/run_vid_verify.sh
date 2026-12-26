#!/bin/bash
# [Ours, diagnostic] support set vs method (MiniVSPW val, folds 0-2); see tools/vid_verify_eval.py
#   1. tau_select with two other support seeds (43, 44)
#   2. tau_select with 1 / 3 / 10 supports
#   3. tau_select with 4 external supports + 1 frame of the query video (oracle)
# Experiment 1 is queued first. Results: output/vid_cs/VERIFY.md
cd "$(dirname "$0")/.."
PY=${PY:-python}
export OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
F=output/fsvos; L=output/vid_cs/logs; D=output/vid_cs/dump
TSEL='{"self_support":0.5,"ss_max_ref_drop":0.1,"tau_select":[0.5,0.55,0.6,0.65,0.7,0.75,0.8],"tau_stab_q":0.95}'
echo "- $(date '+%m/%d %H:%M') verify started" > $L/verify_progress.txt

run_pass1() {   # name fold extra...
  local name=$1 f=$2; shift 2
  $PY tools/fsvos_minivspw.py --split val --fold $f --back-score --cfg "$TSEL" --out $F/val${f}_$name "$@" \
      > $L/verify_${name}_val$f.log 2>&1 || echo "FAIL pass1 $name val$f" >> $L/failed.txt
}
run_prop() {    # name fold  (pass-1 dir = val{f}_<name>)
  $PY tools/fsvos_propfuse.py --split val --fold $2 --w 1 --score stab_back \
      --pass1 "$F/{split}{fold}_$1" --pass2 "$F/{split}{fold}_$1" --dump $D/$3_val$2.json --tag $3 \
      > $L/verify_prop_$3_val$2.log 2>&1 || echo "FAIL prop $3 val$2" >> $L/failed.txt
}
launch() {      # throttle to 3 GPU jobs
  while [ $(jobs -rp | wc -l) -ge 3 ]; do wait -n; done
  "$@" &
}

# ---- 1. support resampling ----
for s in 43 44; do for f in 0 1 2; do launch run_pass1 tsel_s$s $f --seed $s; done; done
wait
for s in 43 44; do for f in 0 1 2; do run_prop tsel_s$s $f s$s; done; done
$PY tools/vid_verify_eval.py > /dev/null 2>&1
echo "- $(date '+%m/%d %H:%M') experiment 1 done (VERIFY.md written)" >> $L/verify_progress.txt

# ---- 3. oracle, then 2. shots ----
for f in 0 1 2; do launch run_pass1 tsel_oracle $f --oracle-self; done
for k in 1 3 10; do for f in 0 1 2; do launch run_pass1 tsel_shot$k $f --shots $k; done; done
wait
for f in 0 1 2; do run_prop tsel_oracle $f oracle; done
for k in 1 3 10; do for f in 0 1 2; do run_prop tsel_shot$k $f shot$k; done; done
$PY tools/vid_verify_eval.py > /dev/null 2>&1
echo "- $(date '+%m/%d %H:%M') ALL DONE" >> $L/verify_progress.txt
