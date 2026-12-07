#!/bin/bash
# Round 24: N-best rescoring (speech recognition / MT) of the hypotheses grown from the top-3 seed
# clusters, by object-level DINOv3 CLS similarity of the masked crops. Training episodes only.
# Every hypothesis' score, intersection and union are stored (cand_nbest3) so the switching margin
# can be chosen offline on COCO trn f0 and read off on the held-out groups.
cd "$(dirname "$0")/.."
source ~/miniconda3/etc/profile.d/conda.sh && conda activate insid3-ref
B='"self_support":0.5,"ss_max_ref_drop":0.1,"tau_select":[0.5,0.55,0.6,0.65,0.7,0.75,0.8],"intra_prop_w":0.7'
OMP_NUM_THREADS=3 taskset -c 20-27 python tools/config_diag.py output/creative/r24_nbest.json 250 \
  "{\"base\": {$B}, \"nbest3\": {$B, \"attr_rescore_n\": 3}}" 2>&1 | grep -v -i warn
