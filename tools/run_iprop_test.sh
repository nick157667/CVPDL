#!/usr/bin/env bash
# Round 16: final method (SS + gate + tau-select) + intra-image label propagation (w=0.7),
# full test sets of the 8 benchmarks (authors' env, official data, CRF).
cd "$(dirname "$0")/.."
for q in coco lvisA lvisB paco pascal; do
  ENV=insid3-ref taskset -c 0-3,6-11,14-27 tools/run_queue_env.sh output/q_ip_$q.txt > output/q_ip_$q.out 2>&1 &
done
wait
echo "$(date) iprop test done"
