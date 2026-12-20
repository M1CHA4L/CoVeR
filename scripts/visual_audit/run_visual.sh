#!/usr/bin/env bash
# Invoke from the CoVeR checkout with the gym_hil environment.
set -euo pipefail
export MUJOCO_GL=egl HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
root=results/reward_source_ablation
mkdir -p "$root"
for task in usb_insertion place_in_bin push_cube; do
    for condition in fixed online; do
        case "$condition" in
            fixed) arms=(raw_vlm gated_future_only); budget=0 ;;
            online) arms=(gated_future_only); budget=8 ;;
        esac
        out="$root/$condition/$task"
        mkdir -p "$out"
        echo "$(date -Is) started $task $condition"
        python -u -m experiments.visual_audit.run_bidirectional_online --task "$task" \
            --seeds 251 --arms "${arms[@]}" --prefix 12 --prefix-k 6 --episodes 100 \
            --online-budget "$budget" --cal-dir /dev/null/absent --cutoff-source demo_anchors \
            --out "$out" --device cuda --resume --no-readme >>"$out/train.log" 2>&1
        echo "$(date -Is) finished $task $condition"
    done
done
