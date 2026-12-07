#!/usr/bin/env bash
# Run each line of a queue file as `python inference_segmentation.py <line>`.
# Lines: "<exp-name> <args...>". Results land in output/exp/<exp-name>_*/result.json

cd "$(dirname "$0")/.."
source ~/miniconda3/etc/profile.d/conda.sh && conda activate insid3
while read -r name rest; do
  [ -z "$name" ] && continue
  case "$name" in \#*) continue;; esac
  if ls output/exp/${name}_*/result.json >/dev/null 2>&1; then echo "skip $name"; continue; fi
  python inference_segmentation.py --output-dir output/exp --exp-name "$name" $rest > "output/exp/${name}.log" 2>&1
  echo "$name: $(grep -E '^mIoU =' output/exp/${name}.log || echo FAILED)"
done < "$1"
