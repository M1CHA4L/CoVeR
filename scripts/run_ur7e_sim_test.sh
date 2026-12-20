#!/usr/bin/env bash
set -euo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/sim_env.sh"

export DISPLAY="${DISPLAY:-:0}"
unset MUJOCO_GL

exec "$SIM_PYTHON" -u \
    "${ROOT}/experiments/usb_sim/mujoco_spacemouse_teleop.py" --robot ur7e "$@"
