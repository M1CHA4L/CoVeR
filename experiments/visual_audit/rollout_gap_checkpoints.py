"""Paired, deterministic, unassisted evaluation of dual-camera SAC checkpoints."""
from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from cover import pixel_sac as px
from cover.envs import TASK_SPECS, make_task_env
from cover.paths import MODEL_PATH
from cover.usb_perception import USBScorer
from experiments.visual_audit import validate_hil_visual as v
from experiments.visual_audit.collect_gap_checkpoints import ARMS

STEPS = (50, 60, 70, 80, 90, 100)
STARTS = tuple(range(8601, 8625))


def assert_paired(a, b):
    for key in ("starts", "initial"):
        if not np.array_equal(a[key], b[key]):
            raise ValueError(f"Unpaired {key} across checkpoints")


def save_npz(path, **data):
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **data)
    tmp.replace(path)


@torch.no_grad()
def rollout(env, agent, device, path, target):
    agent.policy.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    clips, initial, labels, held = [], [], [], []
    for start in STARTS:
        frames, _, info = px.rollout_pixel_episode(v.TASK, env, start, agent, device, deterministic=True)
        clip = px.clip_from_pixel_obs(frames, TASK_SPECS[v.TASK]["horizon"])
        initial.append(sha256(clip[0].tobytes()).hexdigest())
        clips.append(clip)
        labels.append(int(info["terminal_success"]))
        held.append(int(info["held3"]))
    save_npz(target, starts=STARTS, initial=initial, clips=clips, truth=labels, held=held,
             policy_hash=sha256(path.read_bytes()).hexdigest())


def score(scorer, path, target):
    with np.load(path, allow_pickle=False) as rows:
        results = [scorer.score_and_feature(clip, instruction=TASK_SPECS[v.TASK]["instruction"],
                                            feature_mode="visual", two_view=True)
                   for clip in rows["clips"]]
        scores, features = zip(*results, strict=True)
        save_npz(target, scores=scores, features=features,
                 **{k: rows[k] for k in rows.files if k != "clips"})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=["rollout", "score"], required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[251, 257])
    p.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    p.add_argument("--steps", type=int, nargs="+", choices=STEPS, default=STEPS)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    device = torch.device(args.device)
    keys = [f"{s}_{a}_{t}" for s in args.seeds for a in args.arms for t in args.steps]
    if args.stage == "rollout":
        agent = px.new_pixel_sac_learner(v.TASK, args.seeds[0], device)
        with make_task_env(v.TASK) as env:
            for key in keys:
                rollout(env, agent, device, args.cache / f"{key}.pt", args.cache / f"{key}_clips.npz")
                print("collected", key, flush=True)
    else:
        scorer = USBScorer(MODEL_PATH, device)
        for key in keys:
            path = args.cache / f"{key}_clips.npz"
            with np.load(path, allow_pickle=False) as rows:
                if str(rows["policy_hash"]) != sha256((args.cache / f"{key}.pt").read_bytes()).hexdigest():
                    raise ValueError(f"Stale policy for {key}")
            score(scorer, path, args.cache / f"{key}_scored.npz")
            print("scored", key, flush=True)


if __name__ == "__main__":
    main()
