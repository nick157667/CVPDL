#!/usr/bin/env bash
# Like run_queue.sh, but caps CPU threads per job and can first wait for a PID.
# Usage: tools/run_queue2.sh <queue file> [pid to wait for]
cd "$(dirname "$0")/.."
source ~/miniconda3/etc/profile.d/conda.sh && conda activate "${ENV:-insid3}"
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3
if [ -n "$2" ]; then while kill -0 "$2" 2>/dev/null; do sleep 10; done; fi
while read -r name rest; do
  [ -z "$name" ] && continue
  case "$name" in \#*) continue;; esac
  if ls output/exp/${name}_*/result.json >/dev/null 2>&1; then continue; fi
  python inference_segmentation.py --output-dir output/exp --exp-name "$name" $rest > "output/exp/${name}.log" 2>&1
  echo "$name: $(grep -E '^mIoU =' output/exp/${name}.log || echo FAILED)"
done < "$1"
