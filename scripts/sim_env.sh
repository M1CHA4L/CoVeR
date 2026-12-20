#!/usr/bin/env bash
# Sourced by simulated-robot launchers.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEFAULT_PYTHON="${HOME}/miniconda3/envs/gym_hil/bin/python"
if [[ -n "${COVER_PYTHON:-}" ]]; then
    SIM_PYTHON="$COVER_PYTHON"
elif [[ -x "$DEFAULT_PYTHON" ]]; then
    SIM_PYTHON="$DEFAULT_PYTHON"
else
    SIM_PYTHON=python3
fi
if ! command -v -- "$SIM_PYTHON" >/dev/null 2>&1; then
    printf 'Simulator Python not found: %s. Set COVER_PYTHON to the gym_hil interpreter.\n' "$SIM_PYTHON" >&2
    exit 127
fi

export PYTHONPATH="${ROOT}/src:${ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
