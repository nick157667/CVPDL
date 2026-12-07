#!/bin/bash
# Round 25: check that the in-model split test (split_sep / split_dsim) reproduces the offline
# selection on COCO trn f0 (expected 64.6 -> 64.9).
cd "$(dirname "$0")/.."
source ~/miniconda3/etc/profile.d/conda.sh && conda activate insid3-ref
B='"self_support":0.5,"ss_max_ref_drop":0.1,"tau_select":[0.5,0.55,0.6,0.65,0.7,0.75,0.8],"intra_prop_w":0.7'
CD_JOBS=coco:0 OMP_NUM_THREADS=3 taskset -c 14-19 python tools/config_diag.py output/creative/r25_check.json 250 \
  "{\"split07\": {$B, \"split_sep\": 0.7, \"split_dsim\": 0.15}}" 2>&1 | grep -v -i warn
