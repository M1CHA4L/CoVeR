#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
COVER_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

export PYTHONPATH="${COVER_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"

PYTHON_BIN="${COVER_PYTHON:-${HOME}/miniconda3/envs/gym_hil/bin/python}"
LOG_DIR="${COVER_LOG_DIR:-${COVER_ROOT}/results/real_ur7e_logs}"
mkdir -p "${LOG_DIR}"

exec "${PYTHON_BIN}" -m cover.real_robot.cover_server \
    --host "${COVER_HOST:-127.0.0.1}" \
    --port "${COVER_PORT:-5055}" \
    --log-dir "${LOG_DIR}" \
    --device "${COVER_DEVICE:-cuda:0}" \
    --no-auto-confirm-early-reset \
    "$@"
