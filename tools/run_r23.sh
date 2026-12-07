#!/bin/bash
# Round 23: the tau-selection rule picks the coarsest stable tau, and 70% of the training episodes pick
# the coarsest tau of the grid (0.8) -> is the choice truncated by the grid? Extend the grid to 0.85 / 0.9.
cd "$(dirname "$0")/.."
source ~/miniconda3/etc/profile.d/conda.sh && conda activate insid3-ref
C='"self_support":0.5,"ss_max_ref_drop":0.1,"intra_prop_w":0.7'
OMP_NUM_THREADS=4 taskset -c 20-27 python tools/config_diag.py output/creative/r23_taugrid.json 250 "{
  \"base\": {$C, \"tau_select\": [0.5,0.55,0.6,0.65,0.7,0.75,0.8]},
  \"to085\": {$C, \"tau_select\": [0.5,0.55,0.6,0.65,0.7,0.75,0.8,0.85]},
  \"to090\": {$C, \"tau_select\": [0.5,0.55,0.6,0.65,0.7,0.75,0.8,0.85,0.9]}}" 2>&1 | grep -v -i warn
