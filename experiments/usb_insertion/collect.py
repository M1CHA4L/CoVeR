"""Execute and score each physical USB rollout in a controlled finite action study."""

import argparse
import csv
import json
import sys
from itertools import product
from pathlib import Path

import gymnasium as gym
import numpy as np

import cover.envs  # noqa: F401 -- register CoVeR Gym environments
from cover.usb_rollouts import CAL_SEEDS, EVAL_SEEDS, TRAIN_SEEDS, scripted_rollout
from gym_hil.mujoco_gym_env import GymRenderingSpec

ACTIONS = tuple(product((-3.0, -0.6, 0.0, 0.6, 3.0), (-1.0, 4.5, 7.0, 11.5)))
ANCHOR = ACTIONS.index((0.0, 11.5))


def save_examples(examples, path):
    from PIL import Image, ImageDraw

    canvas = Image.new("RGB", (384 * 2, 223 * 2), "#faf9f6")
    draw = ImageDraw.Draw(canvas)
    for i, (label, frame) in enumerate(examples):
        x = (i % 2) * 384
        y = (i // 2) * 223
        canvas.paste(Image.fromarray(frame).resize((384, 192)), (x, y))
        draw.text((x + 8, y + 199), label, fill="#142122")
    canvas.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--cover-source", type=Path, help="Published CoVeR experiments/panda_lift directory")
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    parser.add_argument("--feature-backbone", choices=("resnet10", "qwen_vl"), default="resnet10")
    parser.add_argument("--disable-msaa", action="store_true")
    parser.add_argument("--geometry-only", action="store_true", help="Check scripted outcomes without scoring videos")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    seeds = CAL_SEEDS + TRAIN_SEEDS + EVAL_SEEDS
    splits = ["cal"] * len(CAL_SEEDS) + ["train"] * len(TRAIN_SEEDS) + ["eval"] * len(EVAL_SEEDS)
    scores, features, outcomes, depths, examples = [], [], [], [], []
    scorer = embed = None
    use_qwen_feature = False
    if not args.geometry_only:
        import torch
        from cover.usb_perception import INSTRUCTION, USBScorer

        if not args.model_path:
            parser.error("--model-path is required when scoring")

        torch.set_num_threads(4)
        scorer = USBScorer(args.model_path, args.device)
        if args.feature_backbone == "qwen_vl":
            use_qwen_feature = True
        else:
            from cover.visual_features import FrozenVideoFeatures

            embed = FrozenVideoFeatures()

    name = "geometry.csv" if args.geometry_only else "trajectories.csv"
    with (
        gym.make("cover/PandaUSBInsertion-v0", render_spec=GymRenderingSpec(height=192, width=192)) as wrapper,
        (args.output / name).open("x", newline="") as stream,
    ):
        env = wrapper.unwrapped
        if args.disable_msaa:
            env.model.vis.quality.offsamples = 0
            if env._viewer is not None:
                env._viewer.close()
                env._viewer = None
        fields = ("split", "socket_seed", "socket_x_m", "socket_y_m", "action", "offset_cmd_mm", "depth_cmd_mm",
                  "offset_x_mm", "offset_y_mm", "depth_mm", "outcome", "contact", "vlm_score")
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        socket_positions = set()
        for split, seed in zip(splits, seeds, strict=True):
            position_scores, position_features, position_outcomes, position_depths = [], [], [], []
            for action, (x, depth) in enumerate(ACTIONS):
                metrics, clip = scripted_rollout(env, seed, x, depth, render=scorer is not None)
                actual_x, actual_y = metrics["offset_mm"]
                socket_x, socket_y = metrics["socket_xy"]
                outcome = metrics["outcome"]
                if split == "cal" and action == ANCHOR and outcome != "full":
                    raise RuntimeError(f"Scripted positive anchor at seed {seed} reached {metrics}")
                feat = None
                if scorer is not None and use_qwen_feature:
                    score, feat = scorer.score_and_feature(clip)
                elif scorer is not None:
                    score = scorer(clip)
                    feat = embed(clip) if embed is not None else None
                else:
                    score = None
                if feat is not None:
                    position_scores.append(score)
                    position_features.append(feat)
                    if seed == CAL_SEEDS[0] and (x, depth) in ((0, -1), (0, 4.5), (0, 11.5), (3, 11.5)):
                        label = f"{outcome}   tip depth {metrics['depth_mm']:.1f} mm   lateral command {x:g} mm"
                        examples.append((label, clip[-1].copy()))
                position_outcomes.append(outcome)
                position_depths.append(metrics["depth_mm"])
                writer.writerow(dict(
                    split=split, socket_seed=seed, socket_x_m=socket_x, socket_y_m=socket_y,
                    action=action, offset_cmd_mm=x, depth_cmd_mm=depth, offset_x_mm=actual_x,
                    offset_y_mm=actual_y, depth_mm=metrics["depth_mm"], outcome=outcome,
                    contact=metrics["plug_port_contact"], vlm_score=score,
                ))
            stream.flush()
            socket_xy = (round(float(socket_x), 6), round(float(socket_y), 6))
            if socket_xy in socket_positions:
                raise RuntimeError(f"Repeated fixture position in split {split}: {socket_xy}")
            socket_positions.add(socket_xy)
            scores.append(position_scores)
            features.append(position_features)
            outcomes.append(position_outcomes)
            depths.append(position_depths)
            print(split, seed, {k: position_outcomes.count(k) for k in ("full", "shallow", "other")}, flush=True)

    if scorer is not None:
        np.savez_compressed(
            args.output / "dataset.npz", scores=np.asarray(scores, dtype=np.float64),
            features=np.asarray(features, dtype=np.float32), outcomes=np.asarray(outcomes),
            depth_mm=np.asarray(depths), action_parameters=np.asarray(ACTIONS), splits=np.asarray(splits),
            socket_seeds=np.asarray(seeds), anchor_actions=np.array([ANCHOR if split == "cal" else -1 for split in splits]),
        )
        save_examples(examples, args.output / "usb_examples.png")
        (args.output / "perception.json").write_text(json.dumps(dict(
            instruction=INSTRUCTION, scorer="TOPReward / Qwen3-VL-2B-Instruct", dtype="bfloat16",
            calibration="3 separate aligned full rollouts; strict threshold below minimum positive score",
        ), indent=2) + "\n")


if __name__ == "__main__":
    main()
