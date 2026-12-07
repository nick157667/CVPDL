#!/bin/bash
# Round 25 confirmation on one more training group never used before (LVIS trn f1; only the
# COCO train2014 images of f0/f1 and the LVIS images of f0/f1 are on disk).
# The rule (sep < 0.70 and dsim > 0.15) was fixed on COCO trn f0 before this run.
cd "$(dirname "$0")/.."
source ~/miniconda3/etc/profile.d/conda.sh && conda activate insid3-ref
B='"self_support":0.5,"ss_max_ref_drop":0.1,"tau_select":[0.5,0.55,0.6,0.65,0.7,0.75,0.8],"intra_prop_w":0.7'
CD_JOBS=lvis:1 OMP_NUM_THREADS=3 taskset -c 14-19 python tools/config_diag.py output/creative/r25_split_more.json 250 \
  "{\"split\": {$B, \"attr_split\": 1}}" 2>&1 | grep -v -i warn
