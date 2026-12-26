#!/bin/bash
# [Ours] two cheap follow-ups on val (pass-1 outputs already exist): agreement-weighted selection, mixed labels
cd "$(dirname "$0")/.."
PY=${PY:-python}
F=output/fsvos; L=output/vid_cs/logs; D=output/vid_cs/dump
for f in 0 1 2; do
  B="--split val --fold $f --w 1 --score stab_back --pass1 $F/{split}{fold}_tsel --pass2 $F/{split}{fold}_tsel"
  $PY tools/fsvos_propfuse.py $B --agree-from "$F/{split}{fold}_cs" --dump $D/agree_val$f.json --tag agree > $L/agree_val$f.log 2>&1
  $PY tools/fsvos_propfuse.py $B --labels-mix "$F/{split}{fold}_cs" --dump $D/mix_val$f.json --tag mix > $L/mix_val$f.log 2>&1
  $PY tools/fsvos_propfuse.py $B --agree-from "$F/{split}{fold}_cs" --labels-mix "$F/{split}{fold}_cs" --dump $D/agreemix_val$f.json --tag agreemix > $L/agreemix_val$f.log 2>&1
done
$PY tools/vid_cs_eval.py table output/vid_cs/FOLLOWUP.md val 0,1,2 base=$D/base_val{f}.json agree=$D/agree_val{f}.json mix=$D/mix_val{f}.json agreemix=$D/agreemix_val{f}.json 2>/dev/null
