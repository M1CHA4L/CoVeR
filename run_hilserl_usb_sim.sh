#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_PYTHON="${HOME}/miniconda3/envs/gym_hil/bin/python"
if [[ -n "${COVER_PYTHON:-}" ]]; then
    SIM_PYTHON="$COVER_PYTHON"
elif [[ -x "$DEFAULT_PYTHON" ]]; then
    SIM_PYTHON="$DEFAULT_PYTHON"
else
    SIM_PYTHON=python3
fi
if ! command -v -- "$SIM_PYTHON" >/dev/null 2>&1; then
    printf 'USB simulator Python not found: %s. Set COVER_PYTHON to the gym_hil interpreter.\n' "$SIM_PYTHON" >&2
    exit 127
fi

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

export PYTHONPATH="${ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"

exec "$SIM_PYTHON" -u "${ROOT}/experiments/usb_insertion/run_hilserl_cover_sim.py" "$@"
