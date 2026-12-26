#!/bin/bash
# [Ours] follow-up: propagate from the base trusted frames, then FUSE with the cycle-semantic per-frame masks
# (final = w * propagation + (1 - w) * cs mask); w = 1 is the base method.
cd "$(dirname "$0")/.."
PY=${PY:-python}
F=output/fsvos; L=output/vid_cs/logs
for f in 0 1 2; do
  $PY tools/fsvos_propfuse.py --split val --fold $f --score stab_back --pass1 "$F/{split}{fold}_tsel" --pass2 "$F/{split}{fold}_cs" \
      --w 0.5 0.6 0.7 0.8 0.9 1 --tag fuse_cs > $L/fuse_cs_val$f.log 2>&1
done
