"""Native 3D MuJoCo interactive viewer demo: Poisoned RL -> CoVeR 2.0 Recovery -> 9-Socket 1x Showcase.

Must be run with MUJOCO_GL=glfw and DISPLAY=:0 so mujoco.viewer.launch_passive
coexists cleanly with mujoco.Renderer offscreen camera views.
"""

import argparse
from copy import deepcopy
import json
import os
import random
import sys
import time
from pathlib import Path

import gymnasium as gym
import mujoco
import mujoco.viewer
import numpy as np
import torch

from gym_hil import GymRenderingSpec
from lerobot.rl.buffer import ReplayBuffer

USB_DIR = Path(__file__).resolve().parent
if str(USB_DIR) not in sys.path:
    sys.path.insert(0, str(USB_DIR))

import cover.envs  # noqa: F401
from cover.lighting_utils import apply_lighting, capture_base_lighting  # noqa: E402
from cover.online_head_verify import DualSpeedCoVeR  # noqa: E402
from cover.paths import MODEL_PATH as DEFAULT_MODEL, RESULTS_DIR, USB_DATASET_PATH as DEFAULT_DATASET  # noqa: E402
from cover.policy_study import calibrate, load_dataset  # noqa: E402
from cover.risk_verify import OnlineFalsePositiveRisk  # noqa: E402
from cover.usb_perception import USBScorer  # noqa: E402
from cover.usb_rollouts import ALIGN_TICKS, CLEARANCE_MM, EVAL_SEEDS, INSERT_TICKS, camera_clip_frame  # noqa: E402
from cover.visual_features import DINOv2VideoFeatures  # noqa: E402
from live_sac import (  # noqa: E402
    DECISIONS,
    DEPTH_MAX_MM,
    DEPTH_MIN_MM,
    LATERAL_MM,
    audit_episode,
    new_learner,
    rollout,
    state,
    training_schedule,
)


@torch.no_grad()
def live_3d_rollout(env, reset_seed: int, policy, viewer, *, mode: str, tick_sleep: float, render_ticks: bool = True):
    obs, _ = env.reset(seed=reset_seed)
    frames = [camera_clip_frame(env)]
    transitions = []
    lateral = 0.0
    observation = state(obs, 0, lateral)
    if viewer.is_running():
        viewer.sync()

    for phase in range(DECISIONS):
        if mode == "warmup":
            action = torch.rand(1, 1) * 2 - 1
        elif mode == "deterministic":
            _, _, mean = policy.actor(observation)
            action = mean.tanh()
        else:
            action = policy.select_action(observation)
        if phase == 0:
            lateral = action.item()
            depth = CLEARANCE_MM
            ticks = ALIGN_TICKS
        else:
            depth = DEPTH_MIN_MM + 0.5 * (action.item() + 1) * (DEPTH_MAX_MM - DEPTH_MIN_MM)
            ticks = INSERT_TICKS
        offset = (lateral * LATERAL_MM, 0.0)
        for tick in range(ticks):
            obs, _, _, _, _ = env.drive_to(offset, depth)
            if (tick + 1) % 3 == 0:
                frames.append(camera_clip_frame(env))
            if render_ticks and viewer.is_running():
                viewer.sync()
                if tick_sleep > 0:
                    time.sleep(tick_sleep)
        if ticks % 3:
            frames.append(camera_clip_frame(env))
        next_observation = state(obs, phase + 1, lateral)
        transitions.append((observation, action, next_observation))
        observation = next_observation

    if not render_ticks and viewer.is_running():
        viewer.sync()
    metrics = env.metrics()
    out = {"outcome": metrics["outcome"], "full": int(metrics["is_success"]), "depth_mm": float(metrics["depth_mm"])}
    return transitions, out, np.stack(frames)


def eval_fast(eval_env, policy) -> int:
    was = policy.training
    policy.eval()
    solved = 0
    try:
        with torch.random.fork_rng(devices=[]):
            for s in EVAL_SEEDS:
                _, row, _ = rollout(eval_env, s, policy, mode="deterministic", capture=False)
                solved += int(row["full"])
    finally:
        policy.train(was)
    return solved


def replay_fp_count(replay: ReplayBuffer, past_truth: list[int]) -> int:
    pos = replay.rewards[DECISIONS - 1 : replay.size : DECISIONS].numpy()
    return int(pos @ (1 - np.asarray(past_truth)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=29)
    parser.add_argument("--poison-episodes", type=int, default=30)
    parser.add_argument("--total-episodes", type=int, default=80)
    parser.add_argument("--lighting-shift-episode", type=int, default=50)
    parser.add_argument("--lighting-shift", choices=("none", "dim_cool", "bright_warm", "side_shadow", "specular_glare", "jitter"), default="side_shadow")
    parser.add_argument("--keep-open", action="store_true", help="Keep MuJoCo 3D window open until you close it.")
    parser.add_argument("--output", type=Path, default=RESULTS_DIR / "usb_insertion" / "mujoco_3d_demo_metrics.json")
    args = parser.parse_args()

    if os.environ.get("MUJOCO_GL", "") == "egl":
        raise RuntimeError("Set MUJOCO_GL=glfw (not egl) when launching native mujoco.viewer!")

    torch.set_num_threads(2)
    calibration = calibrate(load_dataset(DEFAULT_DATASET))
    scorer = USBScorer(DEFAULT_MODEL, torch.device("cuda"))
    embed = DINOv2VideoFeatures(device="cuda", pool_mode="spatial")

    schedule = training_schedule(args.seed, args.total_episodes)
    policy, learner = new_learner(args.seed)
    replay = ReplayBuffer(capacity=args.total_episodes * DECISIONS, device="cpu", use_drq=False)
    batches = replay.get_iterator(batch_size=64, async_prefetch=False, queue_size=1)
    past_truth = []
    terminal_log = []

    verifier = DualSpeedCoVeR(
        calibration.radius,
        0.10,
        gray_width=0.50,
        gray_probability=1.0,
        pos_margin=0.30,
        neg_margin=0.30,
        lcb_beta=1.5,
        novelty_threshold=0.12,
        hard_weight=2.0,
        seed=args.seed,
    )
    for anchor in calibration.features:
        verifier.add_label(anchor, 1)
    risk = OnlineFalsePositiveRisk(calibration.threshold, target=0.05, step=0.1, audit_floor=0.10, fn_step=0.10)
    audit_rng = random.Random(args.seed + 20_000)

    spec = GymRenderingSpec(width=192, height=192)
    kwargs = {"render_spec": spec, "image_obs": False}
    eval_log = []
    poisoned_policy = None
    poison_eval = None
    peak_rfp = 0
    revoked_total = 0

    with (
        gym.make("cover/PandaUSBInsertion-v0", **kwargs) as env_w,
        gym.make("cover/PandaUSBInsertion-v0", **kwargs) as eval_w,
    ):
        env, eval_env = env_w.unwrapped, eval_w.unwrapped
        for e in (env, eval_env):
            e.model.vis.quality.offsamples = 0
            if e._viewer is not None:
                e._viewer.close()
                e._viewer = None

        base_light = capture_base_lighting(env.model)
        eval_base_light = capture_base_lighting(eval_env.model)
        apply_lighting(env.model, base_light, "normal")
        apply_lighting(eval_env.model, eval_base_light, "normal")
        env.reset(seed=EVAL_SEEDS[0])
        mouth_pos = env.data.site_xpos[env._mouth].copy()

        with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            viewer.cam.lookat[:] = mouth_pos + np.array([0.0, 0.0, 0.015])
            viewer.cam.distance = 0.30
            viewer.cam.azimuth = 132.0
            viewer.cam.elevation = -22.0
            viewer.sync()

            print("\n=== PHASE 1 (Ep 1..30): RAW VLM Misjudgments Poisoning RL ===", flush=True)
            for ep in range(1, args.poison_episodes + 1):
                if not viewer.is_running():
                    break
                mode = "warmup" if ep <= 12 else "stochastic"
                trans, out, video = live_3d_rollout(
                    env, schedule[ep - 1], policy, viewer, mode=mode, tick_sleep=0.008, render_ticks=(ep <= 4 or ep in (15, 25, 30))
                )
                with torch.random.fork_rng(devices=[]):
                    score = float(scorer(video))
                    feat = embed(video)
                raw_rew = int(score > calibration.threshold)
                truth = int(out["full"])
                term_idx = replay.position + DECISIONS - 1
                for t, (obs, act, next_obs) in enumerate(trans):
                    done = t == DECISIONS - 1
                    replay.add(obs, act, float(raw_rew if done else 0), next_obs, done, False)
                terminal_log.append((term_idx, feat, raw_rew > 0))
                verifier.remember(term_idx, feat, raw_rew > 0, None)
                past_truth.append(truth)
                if ep > 12:
                    for _ in range(8):
                        learner.update(batches)
                rfp = replay_fp_count(replay, past_truth)
                peak_rfp = max(peak_rfp, rfp)
                if ep in (1, 12, 20, 30) or (raw_rew and not truth):
                    print(
                        f"  [POISON ep={ep:2d}] outcome={out['outcome']:7s} depth={out['depth_mm']:5.1f}mm | "
                        f"raw_rew={raw_rew} truth={truth} | replay_fp={rfp}",
                        flush=True,
                    )

            poisoned_policy = deepcopy(policy)
            poison_eval = eval_fast(eval_env, policy)
            eval_log.append({"episode": args.poison_episodes, "full": poison_eval, "replay_fp": peak_rfp})
            print(f"\n>>> Poisoned Ep {args.poison_episodes} Held-out Eval: {poison_eval}/9 (Replay FP={peak_rfp}) <<<\n", flush=True)

            print("=== PHASE 2 (Ep 31..80): CoVeR 2.0 Retroactive Relabeling & RL Recovery (side_shadow @ Ep 50) ===", flush=True)
            for ep in range(args.poison_episodes + 1, args.total_episodes + 1):
                if not viewer.is_running():
                    break
                cur_light = args.lighting_shift if ep > args.lighting_shift_episode else "normal"
                apply_lighting(env.model, base_light, cur_light)
                apply_lighting(eval_env.model, eval_base_light, cur_light)
                trans, out, video = live_3d_rollout(
                    env,
                    schedule[ep - 1],
                    policy,
                    viewer,
                    mode="stochastic",
                    tick_sleep=0.010,
                    render_ticks=(ep in (31, 32, 35, 40, 50, 51, 60, 80)),
                )
                with torch.random.fork_rng(devices=[]):
                    score = float(scorer(video))
                    feat = embed(video)
                truth = int(out["full"])
                with torch.no_grad():
                    q_term = float(learner._critic_forward(trans[-1][0], trans[-1][1], use_target=True).mean().item())
                issued, threshold, audit = audit_episode(
                    verifier, risk, replay, feat, score, ep, truth, past_truth, audit_rng, 10, critic_high=(q_term >= 0.40)
                )
                rev = int(audit.get("revoked", 0))
                revoked_total += rev
                term_idx = replay.position + DECISIONS - 1
                for t, (obs, act, next_obs) in enumerate(trans):
                    done = t == DECISIONS - 1
                    replay.add(obs, act, float(issued if done else 0), next_obs, done, False)
                verifier.remember(term_idx, feat, score > threshold, audit["current_label"])
                past_truth.append(truth)
                for _ in range(8):
                    learner.update(batches)

                rfp = replay_fp_count(replay, past_truth)
                if rev > 0 or audit.get("current_label") is not None or ep in (40, 50, 51, 60, 80):
                    print(
                        f"  [RECOVER ep={ep:2d} {cur_light:11s}] outcome={out['outcome']:7s} depth={out['depth_mm']:5.1f}mm | "
                        f"q={audit['query_kind'] or '-':14s} rev={rev:2d} replay_fp={rfp:2d}",
                        flush=True,
                    )
                if ep in (40, 50, 60, 80):
                    ev = eval_fast(eval_env, policy)
                    eval_log.append({"episode": ep, "full": ev, "replay_fp": rfp})
                    print(f"  >>> Held-out Eval @ Ep {ep}: {ev}/9 (Replay FP={rfp}) <<<", flush=True)

            print("\n=== PHASE 3 (1x Real-Time 3D Showcase on Unseen Sockets in Native MuJoCo) ===", flush=True)
            apply_lighting(env.model, base_light, args.lighting_shift)
            if viewer.is_running() and poisoned_policy is not None:
                poisoned_policy.eval()
                print("--- Showing Poisoned Ep 30 Policy on first 3 unseen sockets (FAIL) ---", flush=True)
                for i, s in enumerate(EVAL_SEEDS[:3], 1):
                    if not viewer.is_running():
                        break
                    _, out, _ = live_3d_rollout(env, s, poisoned_policy, viewer, mode="deterministic", tick_sleep=0.032, render_ticks=True)
                    print(f"  [Poisoned 3D Socket {i}/3 seed={s}] outcome={out['outcome']:7s} depth={out['depth_mm']:5.1f}mm", flush=True)
                    time.sleep(0.55)

            if viewer.is_running():
                policy.eval()
                print("--- Showing Recovered CoVeR 2.0 Ep 80 Policy on ALL 9 unseen sockets (side_shadow lighting) ---", flush=True)
                solved_3d = 0
                for i, s in enumerate(EVAL_SEEDS, 1):
                    if not viewer.is_running():
                        break
                    _, out, _ = live_3d_rollout(env, s, policy, viewer, mode="deterministic", tick_sleep=0.032, render_ticks=True)
                    solved_3d += int(out["full"])
                    print(f"  [CoVeR2   3D Socket {i}/9 seed={s}] outcome={out['outcome']:7s} depth={out['depth_mm']:5.1f}mm (score={solved_3d}/{i})", flush=True)
                    time.sleep(0.70)
                print(f"\n>>> Final 3D Held-out Showcase Score: {solved_3d}/9 <<<", flush=True)

            if args.keep_open:
                print("Viewer kept open (--keep-open). Close the MuJoCo window to exit.", flush=True)
                while viewer.is_running():
                    viewer.sync()
                    time.sleep(0.03)
            else:
                end_t = time.perf_counter() + 4.0
                while viewer.is_running() and time.perf_counter() < end_t:
                    viewer.sync()
                    time.sleep(0.03)

    summary = {
        "seed": args.seed,
        "poison_episodes": args.poison_episodes,
        "total_episodes": args.total_episodes,
        "lighting_shift": args.lighting_shift,
        "lighting_shift_episode": args.lighting_shift_episode,
        "peak_replay_fp": peak_rfp,
        "revoked_total": revoked_total,
        "final_replay_fp": replay_fp_count(replay, past_truth),
        "hard_negatives": verifier.hard_negatives,
        "hard_positives": verifier.hard_positives,
        "eval_log": eval_log,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
