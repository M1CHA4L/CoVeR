#!/usr/bin/env bash
set -euo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/sim_env.sh"

gui=true
for arg in "$@"; do
    if [[ "$arg" == --headless ]]; then
        gui=false
        break
    fi
done
if [[ "$gui" == true && -z "${DISPLAY:-}" && -S /tmp/.X11-unix/X0 ]]; then
    export DISPLAY=:0
fi

export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"

exec "$SIM_PYTHON" -u "${ROOT}/experiments/usb_sim/run_hilserl_cover_sim.py" "$@"
