#!/bin/bash
# Rounds 20 (SAHI-style target zoom-in) and 22 (per-image feature mean normalisation, speech CMN),
# on the training episodes (COCO trn f0 for selection; COCO trn f1 + LVIS trn f0 held out).
# Same base as round 19: SS + gate + tau selection + intra-image propagation (the final image method).
cd "$(dirname "$0")/.."
source ~/miniconda3/etc/profile.d/conda.sh && conda activate insid3-ref
B='"self_support":0.5,"ss_max_ref_drop":0.1,"tau_select":[0.5,0.55,0.6,0.65,0.7,0.75,0.8],"intra_prop_w":0.7'
OMP_NUM_THREADS=4 taskset -c 20-27 python tools/config_diag.py output/creative/r20_r22.json 250 "{
  \"base\": {$B},
  \"zoom02_replace\": {$B, \"attr_zoom_area\": 0.02, \"attr_zoom_merge\": \"replace\"},
  \"zoom02_union\": {$B, \"attr_zoom_area\": 0.02, \"attr_zoom_merge\": \"union\"},
  \"zoom05_union\": {$B, \"attr_zoom_area\": 0.05, \"attr_zoom_merge\": \"union\"},
  \"cmn05\": {$B, \"cmn_alpha\": 0.5},
  \"cmn1\": {$B, \"cmn_alpha\": 1.0}}" 2>&1 | grep -v -i warn
