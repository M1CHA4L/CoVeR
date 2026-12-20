"""Collect frozen SmolVLA trajectories and paired visual probes on LIBERO."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

SUITES = ("libero_goal", "libero_object", "libero_spatial")


def image_pair(obs):
    """Same view order and 180-degree rotation as LeRobot's LiberoProcessorStep."""
    return np.concatenate([obs["pixels"][k][::-1, ::-1] for k in ("image", "image2")], axis=1)


def prefix_clip(frames, step):
    if not 0 <= step < len(frames):
        raise ValueError("Step outside observed prefix")
    return np.stack([frames[i] for i in np.linspace(0, step, 6, dtype=int)])


def policy_batch(obs, text):
    from lerobot.envs.utils import preprocess_observation
    from lerobot.processor.env_processor import LiberoProcessorStep

    state = obs["robot_state"]
    batched = {k: {name: values[None] for name, values in state[k].items() if name in keys}
               for k, keys in [("eef", ("pos", "quat")), ("gripper", ("qpos",))]}
    images = {k: obs["pixels"][k] for k in ("image", "image2")}
    x = preprocess_observation(dict(pixels=images, robot_state=batched))
    return {**LiberoProcessorStep().observation(x), "task": [text]}


def load_frozen(checkpoint, processor, device):
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.policies.factory import make_pre_post_processors

    checkpoint, processor = str(checkpoint.resolve()), str(processor.resolve())
    config = SmolVLAConfig.from_pretrained(checkpoint)
    config.device = device
    config.load_vlm_weights = False  # Full local policy checkpoint already includes the backbone.
    config.vlm_model_name = processor
    policy = SmolVLAPolicy.from_pretrained(checkpoint, config=config, strict=True)
    policy.eval().requires_grad_(False)
    pre, post = make_pre_post_processors(config, checkpoint, preprocessor_overrides={
        "tokenizer_processor": {"tokenizer_name": processor}, "device_processor": {"device": device}})
    return policy, pre, post


def probes(frames, labels):
    if len(frames) != len(labels) or len(frames) < 2:
        raise ValueError("Expected a label for every frame and at least one action")
    t = len(frames) - 1
    earlier, near = max(0, t - 40), max(0, t - 5)
    meta = dict(steps=t, success=int(labels[t]), earlier_step=earlier, earlier_truth=int(labels[earlier]),
                near_step=near, near_truth=int(labels[near]))
    clips = {k: prefix_clip(frames, step) for k, step in (("end", t), ("earlier", earlier), ("near", near))}
    return clips, meta


@torch.inference_mode()
def episode(bundle, env, seed, max_steps):
    policy, pre, post = bundle
    torch.manual_seed(seed)
    obs, _ = env.reset(seed=seed)
    policy.reset()
    pre.reset()
    post.reset()
    frames = [image_pair(obs)]
    labels = [False]
    for _ in range(max_steps):
        batch = pre(policy_batch(obs, env.task_description))
        action = post(policy.select_action(batch)).squeeze(0).cpu().numpy()
        if action.shape != (7,) or not np.isfinite(action).all():
            raise ValueError("Invalid action from SmolVLA")
        obs, _, terminated, truncated, info = env.step(action)
        frames.append(image_pair(obs))
        labels.append(bool(info["is_success"]))
        if terminated or truncated:
            break
    clips, meta = probes(frames, labels)
    meta.update(instruction=env.task_description, seed=seed)
    return meta, clips


def main():
    from lerobot.envs.libero import LiberoEnv, TASK_SUITE_MAX_STEPS, _get_suite

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--processor", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--suites", nargs="+", choices=SUITES, default=SUITES)
    parser.add_argument("--task-id", type=int, default=0)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--episodes", type=int, default=12)
    args = parser.parse_args()
    if not (0 <= args.start < args.start + args.episodes <= 50):
        parser.error("Use distinct LIBERO starts in the range 0..49")
    bundle = load_frozen(args.checkpoint, args.processor, args.device)
    args.cache.mkdir(parents=True, exist_ok=True)
    for suite in args.suites:
        env = LiberoEnv(_get_suite(suite), args.task_id, suite, episode_index=args.start,
                        obs_type="pixels_agent_pos", hard_reset=True)
        try:
            for i in range(args.start, args.start + args.episodes):
                seed = 1729 + i
                meta, clips = episode(bundle, env, seed, TASK_SUITE_MAX_STEPS[suite])
                meta.update(suite=suite, task_id=args.task_id, init_id=i)
                key = args.cache / f"{suite}_{args.task_id}_{i:02d}"
                np.savez(key.with_suffix(".npz"), **clips)
                key.with_suffix(".json").write_text(json.dumps(meta) + "\n")
                print(suite, args.task_id, i, meta["success"], meta["steps"], flush=True)
        finally:
            env.close()
    if args.device.startswith("cuda"):
        print("peak_allocated_MiB", round(torch.cuda.max_memory_allocated()/2**20))


if __name__ == "__main__":
    main()
