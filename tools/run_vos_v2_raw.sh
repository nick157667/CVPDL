#!/usr/bin/env bash
# Raw per-object INSID3 masks (frame-0 reference, no location prior) for the
# temporal-fusion experiments (tools/vos_fuse.py works offline on these).
cd "$(dirname "$0")/.."
source ~/miniconda3/etc/profile.d/conda.sh && conda activate insid3-ref
export OMP_NUM_THREADS=4 CUBLAS_WORKSPACE_CONFIG=:4096:8
O=output/vos/v2
run() { n=$1; shift; taskset -c 0-3,6-11,14-27 python tools/vos_insid3.py --crf "$@" > $O/log_$n.txt 2>&1; }
run gate_train --split train --videos 15 --method gate --out $O/train15_gate.json --save-masks $O/raw_gate_train &
run orig_train --split train --videos 15 --method orig --out $O/train15_orig.json --save-masks $O/raw_orig_train &
run gate_val   --split val --method gate --out $O/val_gate.json --save-masks $O/raw_gate_val &
wait
echo "$(date) raw done"
