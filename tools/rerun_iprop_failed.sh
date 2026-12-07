#!/usr/bin/env bash
# After the round-16 queues finish: rerun only the jobs without result.json, 2 at a time (CRF OOM guard).
cd "$(dirname "$0")/.."
# (wait loop removed: pgrep matched its own launcher)
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for q in coco lvisA lvisB paco pascal; do
  while read -r name rest; do
    [ -z "$name" ] && continue
    ls output/exp/${name}_*/result.json >/dev/null 2>&1 && continue
    rm -rf output/exp/${name}_*
    echo "$name"
  done < output/q_ip_$q.txt
done > output/q_ip_retry.list
grep -F -f output/q_ip_retry.list output/q_ip_*.txt -h > output/q_ip_retry.txt
echo "retrying: $(wc -l < output/q_ip_retry.txt) jobs"
split -n l/2 output/q_ip_retry.txt output/q_ip_retry_part_
for p in output/q_ip_retry_part_*; do ENV=insid3-ref taskset -c 0-3,6-11,14-27 tools/run_queue_env.sh $p & done
wait
echo "$(date) retry done"
