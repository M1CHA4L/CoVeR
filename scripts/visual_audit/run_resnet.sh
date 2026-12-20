#!/usr/bin/env bash
# Invoke from the CoVeR checkout with gym_hil active.
# Set JAX_PYTHON to a Python executable with the HIL-SERL JAX dependencies.
set -euo pipefail
: "${JAX_PYTHON:?Set JAX_PYTHON to the JAX environment Python executable}"
serl=${HIL_SERL_ROOT:-"$HOME/hil-serl-main"}
params=${SERL_PARAMS:-"$serl/examples/experiments/resnet10_params.pkl"}
launcher="$serl/serl_launcher"
test -f "$params" && test -d "$launcher" || { echo "Missing local HIL-SERL weights or code"; exit 1; }
root=results/reward_source_ablation
export MUJOCO_GL=egl HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
module=experiments.visual_audit.reward_source_controls
if compgen -G "$root/separate/*/*_seed251.json" > /dev/null || compgen -G "$root/demo/*/*_seed251.json" > /dev/null; then
    echo "Use a fresh output directory to avoid mixing trained classifiers with earlier SAC runs"
    exit 1
fi
python -u -m "$module" --prepare
home=$(mktemp -d)
mkdir -p "$home/.serl"
ln -s "$(realpath "$params")" "$home/.serl/resnet10_params.pkl"
env PYTHONPATH="$launcher" JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES="" XLA_PYTHON_CLIENT_PREALLOCATE=false HOME="$home" \
    "$JAX_PYTHON" -u experiments/visual_audit/hilserl_reward_worker.py train \
    "$root"/data/{usb_insertion,place_in_bin,push_cube}_{separate,demo}.npz
python -u -m "$module" --jax-python "$JAX_PYTHON" --serl-launcher "$launcher" --serl-params "$params"
