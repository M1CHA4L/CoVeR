#!/usr/bin/env bash
# Run from the CoVeR root with gym_hil's Python. No task calibration data is needed.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 MUJOCO_GL=egl HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
out=results/demo_anchor_ablation_5seeds
mkdir -p "$out"
seeds=()
for seed in 251 257 263 269 271; do
    seeds+=("$seed")
    for task in usb_insertion place_in_bin push_cube; do
        mkdir -p "$out/$task"
        echo "$(date -Is) starting $task $seed"
        python -u - --task "$task" --seeds "${seeds[@]}" --episodes 100 \
          --arms error_risk_gated --cutoff-source demo_anchors --cal-dir /dev/null/no-calibration \
          --prefix 12 --prefix-k 6 --online-budget 8 --risk-threshold 0.35 \
          --relabel-mode directional --probe-starts 24 --device cuda \
          --out "$out/$task" --resume --no-readme <<'PY' >> "$out/$task/train.log" 2>&1
import os
import runpy
import sys

blocked = tuple(os.path.realpath(p) + os.sep for p in (
    'results/calibration', 'results/visual_relabel_ablation_5seeds',
    'results/controlled_visual_audit', 'results/multitask_visual_audit',
))

def deny_calibration_reads(event, args):
    if event == 'open' and isinstance(args[0], (str, bytes)):
        path = os.fsdecode(args[0])
        if ('calibration' in path or 'results' in path) and os.path.realpath(path).startswith(blocked):
            raise PermissionError(f'External calibration or reference file disallowed: {path}')

sys.addaudithook(deny_calibration_reads)
try:
    open('results/calibration/usb_insertion.json', 'rb')
except PermissionError:
    print('Verified calibration file access denied. Running', sys.argv[1:])
else:
    raise RuntimeError('Calibration guard self-check failed')
runpy.run_module('experiments.visual_audit.run_bidirectional_online', run_name='__main__')
PY
        echo "$(date -Is) completed $task $seed"
    done
done
