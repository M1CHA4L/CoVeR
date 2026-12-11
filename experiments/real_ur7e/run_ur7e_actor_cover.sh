#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
COVER_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
export HIL_SERL_ROOT="${HIL_SERL_ROOT:-${HOME}/hil-serl-main}"
CHECKPOINT_PATH="$(realpath -m -- "${CHECKPOINT_PATH:-${COVER_ROOT}/results/real_ur7e_checkpoints/cube_lift_cover}")"

export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-.1}"
export PYTHONPATH="${COVER_ROOT}/src:${HIL_SERL_ROOT}/serl_robot_infra:${HIL_SERL_ROOT}/serl_launcher:${HIL_SERL_ROOT}/examples${PYTHONPATH:+:${PYTHONPATH}}"

DEFAULT_SM_CAL="${HIL_SERL_ROOT}/config/spacemouse_calibration.json"
if [[ -z "${SPACEMOUSE_CALIBRATION_PATH:-}" && -f "${DEFAULT_SM_CAL}" ]]; then
  export SPACEMOUSE_CALIBRATION_PATH="${DEFAULT_SM_CAL}"
  echo "[CoVeR Actor] Using SpaceMouse calibration: ${SPACEMOUSE_CALIBRATION_PATH}"
fi

PYTHON_BIN="${HILSERL_PYTHON:-${HOME}/miniconda3/envs/hilserl/bin/python}"
if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "HIL-SERL python not found at ${PYTHON_BIN}; set HILSERL_PYTHON=/path/to/python" >&2
  exit 1
fi
mkdir -p "${CHECKPOINT_PATH}"

CLI_ARGS=()
if [[ -n "${BASELINE_CLASSIFIER_PATH:-}" ]]; then
    CLI_ARGS+=(--baseline_classifier_path="$BASELINE_CLASSIFIER_PATH")
fi
if [[ -n "${COVER_TIMEOUT_S:-}" ]]; then
    CLI_ARGS+=(--cover_timeout_s="$COVER_TIMEOUT_S")
fi

exec "${PYTHON_BIN}" -u "${SCRIPT_DIR}/train_rlpd_cover.py" \
    --exp_name=cube_lift \
    --checkpoint_path="${CHECKPOINT_PATH}" \
    --actor \
    "${CLI_ARGS[@]}" \
    "$@"
