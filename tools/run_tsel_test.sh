#!/usr/bin/env bash
# Round 2 of the creative loop: final method + stability-selected granularity, full test sets
# of the 8 benchmarks (authors' env, official data, CRF) — same queues as the final method.
cd "$(dirname "$0")/.."
for q in coco lvisA lvisB paco pascal; do
  ENV=insid3-ref taskset -c 0-3,6-11,14-27 tools/run_queue_env.sh output/q_ts_$q.txt > output/q_ts_$q.out 2>&1 &
done
wait
echo "$(date) tsel test done"
