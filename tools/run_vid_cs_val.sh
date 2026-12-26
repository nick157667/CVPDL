#!/bin/bash
# [Ours] experiment 1: cycle-semantic as FSVOS pass 1 (val folds), vs the stab x back baseline.
cd "$(dirname "$0")/.."
PY=${PY:-python}
f=$1
TSEL='{"self_support":0.5,"ss_max_ref_drop":0.1,"tau_select":[0.5,0.55,0.6,0.65,0.7,0.75,0.8],"tau_stab_q":0.95}'
$PY tools/fsvos_minivspw.py --split val --fold $f --back-score --cfg "$TSEL" --out output/fsvos/val${f}_tsel > output/fsvos/logs/val${f}_tsel.log 2>&1
$PY tools/fsvos_minivspw.py --split val --fold $f --back-score --cfg '{"cycle_semantic":true}' --out output/fsvos/val${f}_cs > output/fsvos/logs/val${f}_cs.log 2>&1
echo done > output/fsvos/logs/val${f}.done
