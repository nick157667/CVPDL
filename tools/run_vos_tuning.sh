#!/usr/bin/env bash
# Wait for the extra-benchmark runs + baseline DAVIS evals to finish, then run the
# VOS ablation grid on the DAVIS *train* split (first 15 videos), 5 configs at a time.
cd "$(dirname "$0")/.."
while pgrep -f "run_queue_env.sh output/q_ex[t]" >/dev/null || pgrep -f "eval_davi[s].py" >/dev/null; do sleep 60; done
echo "$(date) start VOS tuning"
source ~/miniconda3/etc/profile.d/conda.sh && conda activate insid3-ref
export OMP_NUM_THREADS=4
B="--split train --videos 15"
run() { taskset -c 0-3,6-11,14-27 python tools/vos_insid3.py $B "$@" > /dev/null 2>&1; }
run --method orig --out output/vos/trn_orig.json &
run --method gate --out output/vos/trn_gate.json &
run --method gate --memory --out output/vos/trn_gate_mem.json &
run --method gate --loc 40 --out output/vos/trn_gate_loc40.json &
run --method orig --memory --loc 40 --out output/vos/trn_orig_mem_loc40.json &
wait
run --method gate --loc 20 --out output/vos/trn_gate_loc20.json &
run --method gate --loc 80 --out output/vos/trn_gate_loc80.json &
run --method gate --memory --loc 20 --out output/vos/trn_gate_mem_loc20.json &
run --method gate --memory --loc 40 --out output/vos/trn_gate_mem_loc40.json &
run --method gate --memory --loc 80 --out output/vos/trn_gate_mem_loc80.json &
wait
echo "$(date) VOS tuning done"
