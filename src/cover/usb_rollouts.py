"""Shared camera, fixtures and time discretization for the two USB policy studies."""

import numpy as np

CAL_SEEDS = (301, 302, 303)
TRAIN_SEEDS = tuple(range(401, 407))
EVAL_SEEDS = tuple(range(501, 510))

# Always score the same phase boundaries and final dwell, irrespective of success.
ALIGN_TICKS = 14
INSERT_TICKS = 20
CLEARANCE_MM = -4.0


def camera_clip_frame(env):
    views = env.render_views()
    return np.concatenate([views["front"], views["side"]], axis=1)


def drive_phase(env, offset_mm, depth_mm, ticks, frames=None):
    if ticks <= 0:
        raise ValueError("A control phase needs at least one tick")
    for tick in range(ticks):
        obs, _, _, _, _ = env.drive_to(offset_mm, depth_mm)
        if frames is not None and (tick + 1) % 3 == 0:
            frames.append(camera_clip_frame(env))
    if frames is not None and ticks % 3:
        frames.append(camera_clip_frame(env))
    return obs


def scripted_rollout(env, seed, lateral_mm, depth_mm, *, render=True):
    env.reset(seed=seed)
    frames = [camera_clip_frame(env)] if render else None
    offset = (lateral_mm, 0.0)
    drive_phase(env, offset, CLEARANCE_MM, ALIGN_TICKS, frames)
    drive_phase(env, offset, depth_mm, INSERT_TICKS, frames)
    return env.metrics(), np.stack(frames) if render else None
