#!/usr/bin/env bash
# Few-shot VOS on YouTube-VIS 2021 (self-built folds, tools/prepare_ytvis21_fsvos.py): original INSID3 per frame,
# our per-frame method (SS + gate + tau-select), then our final method (propagation from the 5 most stable frames).
# No setting is tuned here: everything is the MiniVSPW configuration. --max-videos 100 caps queries per class
# (only person, car, monkey, dog, giant panda, lizard, parrot, skateboard have more); the metric is a per-class mean.
cd "$(dirname "$0")/.."
source ~/miniconda3/etc/profile.d/conda.sh && conda activate insid3-ref
export OMP_NUM_THREADS=3 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
R=data_ref/YTVIS21_480p/data; L=data_ref/YTVIS21_480p/lists; O=output/fsvos_ytvis21
T='{"self_support":0.5,"ss_max_ref_drop":0.1,"tau_select":[0.5,0.55,0.6,0.65,0.7,0.75,0.8]}'
mkdir -p $O
run() {
  for f in "$@"; do
    taskset -c 0-3,6-11 python tools/fsvos_minivspw.py --split test --fold $f --root $R --lists $L --max-videos 100 \
        --cfg '{}' --out $O/test${f}_orig > $O/test${f}_orig.log 2>&1
    taskset -c 0-3,6-11 python tools/fsvos_minivspw.py --split test --fold $f --root $R --lists $L --max-videos 100 \
        --cfg "$T" --out $O/test${f}_tsel > $O/test${f}_tsel.log 2>&1
    taskset -c 0-3,6-11 python tools/fsvos_propfuse.py --split test --fold $f --root $R \
        --pass1 "$O/{split}{fold}_tsel" --pass2 "$O/{split}{fold}_tsel" --w 1.0 > $O/test${f}_prop.log 2>&1
    echo "fold $f: orig $(tail -n 1 $O/test${f}_orig.log) | tsel $(tail -n 1 $O/test${f}_tsel.log) | prop $(tail -n 1 $O/test${f}_prop.log)"
  done
}
run 0 2 &
run 1 3 &
wait
