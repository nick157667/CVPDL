#!/usr/bin/env bash
# Wait until (a) it is past the given HH:MM today and (b) the GPU has had no compute
# processes for 3 consecutive minutes, then launch the extra-benchmark queues + DAVIS.
cd "$(dirname "$0")/.."
NOT_BEFORE=${1:-03:50}
idle=0
while true; do
  now=$(date +%H:%M)
  if [[ "$now" > "$NOT_BEFORE" || "$now" == "$NOT_BEFORE" ]] && [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; then
    idle=$((idle+1))
  else
    idle=0
  fi
  [ $idle -ge 3 ] && break
  sleep 60
done
echo "$(date) GPU idle -> launching"
T="taskset -c 0-3,6-11,14-27"
for q in output/q_ext_pascal_orig.txt output/q_ext_pascal_ss.txt output/q_ext_pascal_gate.txt \
         output/q_ext_other_orig.txt output/q_ext_other_ss.txt output/q_ext_other_gate.txt; do
  ENV=insid3-ref setsid nohup $T tools/run_queue_env.sh $q > ${q%.txt}.out 2>&1 &
done
source ~/miniconda3/etc/profile.d/conda.sh && conda activate insid3-ref
for v in orig ss gate; do
  $T python tools/eval_davis.py $v output/davis_$v.json --crf > output/davis_$v.log 2>&1
done
echo "$(date) DAVIS done"
