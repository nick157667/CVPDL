#!/bin/bash
# [Ours] after run_vid_test_pass1.sh: MiniVSPW TEST, base (stab x back) vs agree, run once
cd "$(dirname "$0")/.."
PY=${PY:-python}
F=output/fsvos; L=output/vid_cs/logs; D=output/vid_cs/dump
until [ -f $L/test_pass1.done ]; do sleep 60; done
for f in 0 1 2 3; do
  B="--split test --fold $f --w 1 --score stab_back --pass1 $F/{split}{fold}_tsel --pass2 $F/{split}{fold}_tsel"
  $PY tools/fsvos_propfuse.py $B --dump $D/base_test$f.json --tag base > $L/prop_base_test$f.log 2>&1
  $PY tools/fsvos_propfuse.py $B --agree-from "$F/{split}{fold}_cs" --dump $D/agree_test$f.json --tag agree > $L/agree_test$f.log 2>&1
done
echo -e "## MiniVSPW TEST (4 folds, run once)\n" >> output/vid_cs/FOLLOWUP.md
$PY tools/vid_cs_eval.py table output/vid_cs/FOLLOWUP.md test 0,1,2,3 base=$D/base_test{f}.json agree=$D/agree_test{f}.json 2>/dev/null
echo "- $(date "+%m/%d %H:%M") TEST DONE" >> output/vid_cs/FOLLOWUP.md
