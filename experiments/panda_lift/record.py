import csv
from pathlib import Path

import gym_hil  # noqa: F401
import gymnasium as gym
import imageio.v3 as iio
import mujoco
import numpy as np

from gym_hil.mujoco_gym_env import GymRenderingSpec


ROOT = Path(__file__).parent
CLIP_DIR = ROOT / "clips"
POSITIONS = ((0.50, 0.00), (0.46, -0.06), (0.48, 0.06))
CASES = {"held": True, "empty_gripper": False, "partial_lift": False, "dropped": False}


def record_case(env, position, case):
    env.reset(seed=0)
    env.data.jnt("block").qpos[:2] = position
    mujoco.mj_forward(env.model, env.data)
    block_start = env.data.sensor("block_pos").data.copy()
    grasp_pos = block_start + np.array([0, 0, 0.005])
    if case == "empty_gripper":
        grasp_pos[0] += 0.055
    raised_pos = grasp_pos + np.array([0, 0, 0.18])
    if case == "partial_lift":
        raised_pos = grasp_pos + np.array([0, 0, 0.06])

    stages = [
        (grasp_pos + [0, 0, 0.12], 0, 12),
        (grasp_pos, 0, 12),
        (grasp_pos, 1, 8),
        (raised_pos, 0, 16),
    ]
    if case == "dropped":
        stages.append((raised_pos, -1, 12))

    frames, lift_heights, successes = [], [], []
    for target, gripper_command, ticks in stages:
        for tick in range(ticks):
            xyz = np.clip(target - env.data.mocap_pos[0], -0.02, 0.02)
            env.apply_action(np.r_[xyz, [0, 0, 0], gripper_command if tick == 0 else 0])
            front, wrist = env.render()
            frames.append(np.concatenate((front, wrist), axis=1))
            lift_heights.append(float(env.data.sensor("block_pos").data[2] - block_start[2]))
            successes.append(env._is_success())

    clip_frames = np.stack(frames[-29::2])
    assert successes[-1] == CASES[case], (position, case, lift_heights[-1], successes[-1])
    if case == "dropped":
        assert any(successes)
    return clip_frames, lift_heights[-1], max(lift_heights), successes[-1], any(successes)


def main():
    CLIP_DIR.mkdir(exist_ok=True)
    rows = []
    with gym.make(
        "gym_hil/PandaPickCubeBase-v0", render_spec=GymRenderingSpec(height=192, width=192)
    ) as wrapper:
        for position_id, position in enumerate(POSITIONS):
            for case in CASES:
                frames, height, peak, success, ever_success = record_case(wrapper.unwrapped, position, case)
                clip = CLIP_DIR / f"{position_id}_{case}.mp4"
                iio.imwrite(clip, frames, fps=5)
                rows.append(
                    dict(
                        clip=clip.relative_to(ROOT).as_posix(),
                        case=case,
                        position_id=position_id,
                        oracle_success=int(success),
                        oracle_ever_success=int(ever_success),
                        final_lift_cm=round(height * 100, 3),
                        peak_lift_cm=round(peak * 100, 3),
                    )
                )

    with (ROOT / "clips.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, lineterminator="\n", fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} two-view clips and verified their final-state oracle labels.")


if __name__ == "__main__":
    main()
