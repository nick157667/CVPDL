#!/usr/bin/env bash
# Round 25 test: final method + split test (sep < 0.70, dsim > 0.15; chosen on COCO trn f0), full test
# sets of the 8 benchmarks (authors' env, official data, CRF). Three queues start at once on CPUs 14-27;
# the two LVIS queues wait for the YouTube-VIS run (PID $1) to free the GPU and CPUs 0-3,6-11.
# Afterwards every job without result.json is re-run with two queues in parallel (see problem 4).
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for q in coco paco pascal; do
  ENV=insid3-ref taskset -c 14-27 tools/run_queue_env.sh output/q_sp_$q.txt > output/q_sp_$q.out 2>&1 &
done
for q in lvisA lvisB; do
  ENV=insid3-ref taskset -c 0-3,6-11 tools/run_queue_env.sh output/q_sp_$q.txt "$1" > output/q_sp_$q.out 2>&1 &
done
wait
echo "$(date) first pass done"
grep -h FAILED output/q_sp_*.out
cat output/q_sp_*.txt | while read -r name rest; do
  ls output/exp/${name}_*/result.json >/dev/null 2>&1 || echo "$name $rest"
done > output/q_sp_rerun.txt
split -n l/2 output/q_sp_rerun.txt output/q_sp_rerun_
for f in output/q_sp_rerun_a?; do
  ENV=insid3-ref taskset -c 0-3,6-11,14-27 tools/run_queue_env.sh "$f" > "$f.out" 2>&1 &
done
wait
echo "$(date) split test done"
