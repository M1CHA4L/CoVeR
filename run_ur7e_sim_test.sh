#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export DISPLAY="${DISPLAY:-:0}"
unset MUJOCO_GL

export PYTHONPATH="${ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
exec "${COVER_PYTHON:-${HOME}/miniconda3/envs/gym_hil/bin/python}" -u \
    "${ROOT}/experiments/usb_insertion/mujoco_spacemouse_teleop.py" --robot ur7e "$@"
