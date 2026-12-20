#!/usr/bin/env bash
# Run each seed in its own process to release GPU memory between runs.
set -euo pipefail

if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    echo "Usage: $0 [output-directory]"
    echo "Run the six-arm SARA benchmark on four tasks with five seeds each."
    echo "Relative output paths start at the checkout root. Use COVER_PYTHON to select Python."
    exit 0
fi
if (( $# > 1 )) || [[ ${1:-} == -* ]]; then
    echo "Usage: $0 [output-directory]" >&2
    exit 2
fi

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
out=${1:-results/sara_history_sac_decoupled}
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export MUJOCO_GL=${MUJOCO_GL:-egl} HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

for task in place_in_bin pick_cube usb_insertion push_cube; do
    for seed in 251 257 263 269 271; do
        "${COVER_PYTHON:-python}" -u -m experiments.visual_audit.run_sara_history_sac_ablation \
            --task "$task" --seeds "$seed" --device cuda --episodes 100 \
            --prefix 12 --prefix-k 6 --online-budget 8 --out "$out" --resume
    done
done
