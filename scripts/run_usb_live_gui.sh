#!/usr/bin/env bash
set -euo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/sim_env.sh"

export DISPLAY="${DISPLAY:-:0}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export MUJOCO_GL=egl

exec "$SIM_PYTHON" -u \
    "${ROOT}/experiments/usb_sim/run_full_pipeline_demo.py" \
    --gui --interactive "$@"
