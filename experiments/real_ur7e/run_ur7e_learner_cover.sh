#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
COVER_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
export HIL_SERL_ROOT="${HIL_SERL_ROOT:-${HOME}/hil-serl-main}"
CHECKPOINT_PATH="$(realpath -m -- "${CHECKPOINT_PATH:-${COVER_ROOT}/results/real_ur7e_checkpoints/cube_lift_cover}")"

if [[ -z "${DEMO_PATH:-}" ]]; then
  DEMO_PATH="$(ls -t "${HIL_SERL_ROOT}/examples/demo_data"/cube_lift_*_demos_*.pkl 2>/dev/null | head -1 || true)"
fi
if [[ -z "${DEMO_PATH}" ]]; then
  echo "No DEMO_PATH provided and no cube_lift demo pickle found under ${HIL_SERL_ROOT}/examples/demo_data" >&2
  exit 1
fi
DEMO_PATH="$(realpath -e -- "${DEMO_PATH}")"

export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-.3}"
export PYTHONPATH="${COVER_ROOT}/src:${HIL_SERL_ROOT}/serl_robot_infra:${HIL_SERL_ROOT}/serl_launcher:${HIL_SERL_ROOT}/examples${PYTHONPATH:+:${PYTHONPATH}}"

PYTHON_BIN="${HILSERL_PYTHON:-${HOME}/miniconda3/envs/hilserl/bin/python}"
if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "HIL-SERL python not found at ${PYTHON_BIN}; set HILSERL_PYTHON=/path/to/python" >&2
  exit 1
fi
mkdir -p "${CHECKPOINT_PATH}"

exec "${PYTHON_BIN}" -u "${SCRIPT_DIR}/train_rlpd_cover.py" \
    --exp_name=cube_lift \
    --checkpoint_path="${CHECKPOINT_PATH}" \
    --demo_path="${DEMO_PATH}" \
    --learner \
    "$@"
