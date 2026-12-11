#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export DISPLAY="${DISPLAY:-:0}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export MUJOCO_GL=egl

export PYTHONPATH="${ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
exec "${COVER_PYTHON:-${HOME}/miniconda3/envs/gym_hil/bin/python}" -u \
    "${ROOT}/experiments/usb_insertion/run_full_pipeline_demo.py" \
    --gui --interactive "$@"
