#!/bin/bash
# Round 25: split test (statistics: X-means / G-means) inside the final prediction. The prediction is
# unchanged; for every episode the 2-means split and its statistics (sep, dsim, ratio) are stored as
# split_split, so the rule is chosen offline on COCO trn f0 and read off on the held-out groups.
cd "$(dirname "$0")/.."
source ~/miniconda3/etc/profile.d/conda.sh && conda activate insid3-ref
B='"self_support":0.5,"ss_max_ref_drop":0.1,"tau_select":[0.5,0.55,0.6,0.65,0.7,0.75,0.8],"intra_prop_w":0.7'
OMP_NUM_THREADS=3 taskset -c 14-19 python tools/config_diag.py output/creative/r25_split.json 250 \
  "{\"split\": {$B, \"attr_split\": 1}}" 2>&1 | grep -v -i warn
