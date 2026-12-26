#!/bin/bash
# [Ours] Experiment 1 (cycle-semantic as FSVOS pass 1) end to end, unattended.
#   0. wait for the val pass-1 runs of tools/run_vid_cs_val.sh (val{0,1,2}_tsel, val{0,1,2}_cs)
#   1. val propagation: base (stab x back, = video-back-score) vs cs_full vs cs_labels -> GO / NO-GO
#   2. GO   : MiniVSPW test (4 folds) for base and the chosen candidate, once
#   3. always: YouTube-VIS 2021 (back-score generalisation; + chosen candidate if GO)
# Everything is written to output/vid_cs/SUMMARY.md; logs in output/vid_cs/logs/.
cd "$(dirname "$0")/.."
PY=${PY:-python}
export OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
O=output/vid_cs; L=$O/logs; S=$O/SUMMARY.md; F=output/fsvos
mkdir -p $L
TSEL='{"self_support":0.5,"ss_max_ref_drop":0.1,"tau_select":[0.5,0.55,0.6,0.65,0.7,0.75,0.8],"tau_stab_q":0.95}'
CS='{"cycle_semantic":true}'
log() { echo "- $(date '+%m/%d %H:%M') $*" | tee -a $S; }

# pass 1 jobs, 3 at a time; each line: split fold kind(tsel|cs) outdir [extra args]
pass1() {
  while read -r split fold kind out extra; do
    while [ $(jobs -rp | wc -l) -ge 3 ]; do wait -n; done
    cfg=$TSEL; [ "$kind" = cs ] && cfg=$CS
    ( $PY tools/fsvos_minivspw.py --split $split --fold $fold --back-score --cfg "$cfg" --out $out $extra \
        > $L/$(basename $out).log 2>&1 || echo FAIL $out >> $L/failed.txt ) &
  done
  wait
}
# propagation: name pass1 pass2 labels_from(or -) split fold dumpdir [extra]
prop() {
  local name=$1 p1=$2 p2=$3 lf=$4 split=$5 fold=$6 dd=$7; shift 7
  local x=""; [ "$lf" != - ] && x="--labels-from $lf"
  $PY tools/fsvos_propfuse.py --split $split --fold $fold --w 1 --score stab_back --pass1 "$p1" --pass2 "$p2" $x \
      --dump $dd/${name}_${split}${fold}.json --tag $name "$@" > $L/prop_${name}_${split}${fold}.log 2>&1 \
      || echo FAIL prop $name $split$fold >> $L/failed.txt
}

echo "# Experiment 1: cycle-semantic as FSVOS pass 1 (started $(date '+%m/%d %H:%M'))" > $S
log "waiting for val pass 1"
until [ $(ls $F/logs/val*.done 2>/dev/null | wc -l) -ge 3 ]; do sleep 60; done
log "val pass 1 done"

# ---------- 1. val ----------
D=$O/dump; mkdir -p $D
for f in 0 1 2; do
  prop base     "$F/{split}{fold}_tsel" "$F/{split}{fold}_tsel" -                      val $f $D
  prop cs_full  "$F/{split}{fold}_cs"   "$F/{split}{fold}_cs"   -                      val $f $D
  prop cs_labels "$F/{split}{fold}_tsel" "$F/{split}{fold}_tsel" "$F/{split}{fold}_cs" val $f $D
done
echo -e "\n## MiniVSPW val (folds 0-2), propagation from 5 trusted frames\n" >> $S
CHOICE=$($PY tools/vid_cs_eval.py decide $S 0,1,2 base=$D/base_val{f}.json cs_full=$D/cs_full_val{f}.json cs_labels=$D/cs_labels_val{f}.json 2>$L/decide.log)
log "val decision: $CHOICE"

# ---------- 2. MiniVSPW test (only if GO) ----------
if [ "$CHOICE" != NOGO ] && [ -n "$CHOICE" ]; then
  log "MiniVSPW test pass 1 (tsel + cs, 4 folds)"
  printf '%s\n' "test 2 tsel $F/test2_tsel" "test 2 cs $F/test2_cs" "test 0 tsel $F/test0_tsel" "test 1 tsel $F/test1_tsel" \
                "test 3 tsel $F/test3_tsel" "test 0 cs $F/test0_cs" "test 1 cs $F/test1_cs" "test 3 cs $F/test3_cs" | pass1
  for f in 0 1 2 3; do
    prop base "$F/{split}{fold}_tsel" "$F/{split}{fold}_tsel" - test $f $D
    if [ "$CHOICE" = cs_full ]; then prop cs_full "$F/{split}{fold}_cs" "$F/{split}{fold}_cs" - test $f $D
    else prop cs_labels "$F/{split}{fold}_tsel" "$F/{split}{fold}_tsel" "$F/{split}{fold}_cs" test $f $D; fi
  done
  echo -e "\n## MiniVSPW TEST (4 folds, run once; candidate fixed on val)\n" >> $S
  $PY tools/vid_cs_eval.py table $S test 0,1,2,3 base=$D/base_test{f}.json $CHOICE=$D/${CHOICE}_test{f}.json 2>>$L/table.log
  log "MiniVSPW test done"
fi

# ---------- 3. YouTube-VIS 2021 (25 query videos per class max) ----------
R=data_ref/YTVIS21_480p/data; LS=data_ref/YTVIS21_480p/lists; Y=output/fsvos_ytvis21
YA="--root $R --lists $LS --max-videos 25"
log "YouTube-VIS pass 1"
{ for f in 0 1 2 3; do echo "test $f tsel $Y/test${f}_tsel $YA"; done
  if [ "$CHOICE" != NOGO ] && [ -n "$CHOICE" ]; then for f in 0 1 2 3; do echo "test $f cs $Y/test${f}_cs $YA"; done; fi; } | pass1
YD=$O/dump_ytvis; mkdir -p $YD
for f in 0 1 2 3; do
  # the stab x back selection score on a second dataset: stability only (main final) vs stability x back-projection
  $PY tools/fsvos_propfuse.py --split test --fold $f --root $R --w 1 --score stab --pass1 "$Y/{split}{fold}_tsel" --pass2 "$Y/{split}{fold}_tsel" \
      --dump $YD/stab_test$f.json > $L/ytvis_prop_stab_$f.log 2>&1 || echo FAIL ytvis stab $f >> $L/failed.txt
  prop stab_back "$Y/{split}{fold}_tsel" "$Y/{split}{fold}_tsel" - test $f $YD --root $R
  if [ "$CHOICE" = cs_full ]; then prop cs_full "$Y/{split}{fold}_cs" "$Y/{split}{fold}_cs" - test $f $YD --root $R
  elif [ "$CHOICE" = cs_labels ]; then prop cs_labels "$Y/{split}{fold}_tsel" "$Y/{split}{fold}_tsel" "$Y/{split}{fold}_cs" test $f $YD --root $R; fi
done
echo -e "\n## YouTube-VIS 2021 (self-built folds, <= 25 query videos per class; all settings from MiniVSPW)\n" >> $S
EX=""; [ "$CHOICE" != NOGO ] && [ -n "$CHOICE" ] && EX="$CHOICE=$YD/${CHOICE}_test{f}.json"
$PY tools/vid_cs_eval.py table $S test 0,1,2,3 stab=$YD/stab_test{f}.json stab_back=$YD/stab_back_test{f}.json $EX 2>>$L/table.log
[ -s $L/failed.txt ] && { echo -e "\n**Failures:**\n" >> $S; sed 's/^/- /' $L/failed.txt >> $S; }
log "ALL DONE"
