"""Standalone MuJoCo tabletop environments for CoVeR experiments."""

from gymnasium.envs.registration import register

from cover.envs.panda_usb_insertion import PandaUSBInsertionEnv
from cover.envs.tabletop_envs import (
    CAL_SEEDS,
    EVAL_SEEDS,
    TASK_SPECS,
    TRAIN_SEEDS,
    PandaPickCubeTaskEnv,
    PandaPlaceInBinTaskEnv,
    PandaPushCubeTaskEnv,
    PandaStackCubeTaskEnv,
    expert_action,
    make_task_env,
    obs_vec_from_step,
    two_view_frame,
)

register(
    id="cover/PandaUSBInsertion-v0",
    entry_point="cover.envs.panda_usb_insertion:PandaUSBInsertionEnv",
    max_episode_steps=120,
)

__all__ = [
    "CAL_SEEDS",
    "EVAL_SEEDS",
    "PandaPickCubeTaskEnv",
    "PandaPlaceInBinTaskEnv",
    "PandaPushCubeTaskEnv",
    "PandaStackCubeTaskEnv",
    "PandaUSBInsertionEnv",
    "TASK_SPECS",
    "TRAIN_SEEDS",
    "expert_action",
    "make_task_env",
    "obs_vec_from_step",
    "two_view_frame",
]
