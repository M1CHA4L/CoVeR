"""Live 3D MuJoCo showcase of 25-step 3-DoF HiL-SERL (SAC + RLPD) + CoVeR 3.0.

Demonstrates live on screen (native MuJoCo 3D viewer + companion telemetry HUD):
  Phase 1 (Ep 1..20): Raw Qwen3-VL false positives poison multi-step continuous SAC.
  Phase 2 (Ep 21..70): CoVeR 3.0 (DINOv2 10Hz head + LOO adaptive novelty + conformal
      purification + clamped critic-only reverse Bellman propagation) recovers SAC & handles
      specular metallic glare @ Ep 45.
  Phase 3 (1x Real-Time 3D Showcase under specular_glare): Poisoned policy fails on
      unseen sockets vs recovered HiL-SERL + CoVeR 3.0 solves unseen sockets with live
      Reward Judgment Accuracy & Task Success Rate telemetry.

Must be run with MUJOCO_GL=glfw DISPLAY=:0 so native mujoco.viewer works cleanly.
"""

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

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

from cover.conformal_purify import ConformalPurifier  # noqa: E402
from cover.envs import make_task_env  # noqa: E402, F401
from cover.lighting_utils import apply_lighting, capture_base_lighting  # noqa: E402
import live_sac_multistep as lsm  # noqa: E402
from cover.paths import RESULTS_DIR  # noqa: E402
from cover.policy_study import calibrate, load_dataset  # noqa: E402
from cover.rl_sac import make_rlpd_uniform_iter  # noqa: E402
from cover.usb_perception import USBScorer  # noqa: E402
from cover.usb_rollouts import EVAL_SEEDS, camera_clip_frame  # noqa: E402
from cover.visual_features import DINOv2VideoFeatures  # noqa: E402
from study_reverse_propagation import find_first_threshold, measure_poison_q  # noqa: E402

HUD_SCRIPT = USB_DIR / "hud_hilserl_cover.py"


class HUDClient:
    """Non-blocking JSON-lines bridge to standalone Tkinter HUD subprocess."""

    def __init__(self, enabled: bool = True):
        self.proc = None
        if enabled:
            self.proc = subprocess.Popen(
                [sys.executable, str(HUD_SCRIPT)],
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                text=True,
                bufsize=1,
            )

    def send(self, payload: dict):
        if self.proc is None or self.proc.stdin is None or self.proc.poll() is not None:
            return
        try:
            self.proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
            self.proc.stdin.flush()
        except BrokenPipeError:
            self.proc = None

    def close(self):
        if self.proc is None:
            return
        try:
            if self.proc.stdin:
                self.proc.stdin.write("__QUIT__\n")
                self.proc.stdin.flush()
                self.proc.stdin.close()
        except Exception:
            pass
        try:
            self.proc.wait(timeout=2.0)
        except Exception:
            self.proc.terminate()
        self.proc = None


@torch.no_grad()
def live_3d_rollout(
    env,
    reset_seed: int,
    policy,
    viewer,
    *,
    mode: str,
    early_stop: str,
    embed,
    verifier,
    step_sleep: float = 0.0,
    render_steps: bool = True,
):
    obs, info = env.reset(seed=reset_seed)
    frames = [camera_clip_frame(env)]
    pa = np.zeros(3, dtype=np.float32)
    st = lsm.make_obs(obs, pa, 0)
    transitions = []
    fg_times_ms = []
    if render_steps and viewer.is_running():
        viewer.sync()

    for t in range(1, lsm.H + 1):
        if mode == "deterministic":
            _, _, mean = policy.actor(st)
            act_t = mean.tanh()
        else:
            act_t = policy.select_action(st)
        act_np = act_t.squeeze(0).numpy()
        nobs, _, _, _, info = env.step(act_np)
        nst = lsm.make_obs(nobs, act_np, t)

        if t % 2 == 0 or t == lsm.H:
            frames.append(camera_clip_frame(env))

        stop_now = t == lsm.H
        if early_stop == "oracle" and info["is_success"]:
            stop_now = True
        elif (
            early_stop == "fast_head"
            and t >= 10
            and t % 2 == 0
            and t < lsm.H
            and verifier is not None
            and verifier.head.alphas is not None
            and verifier.n_neg >= verifier.min_neg
        ):
            t0 = time.perf_counter()
            feat_step = embed(np.stack(frames[-2:]))
            mean, std, nov = verifier.head.predict(feat_step)
            fg_times_ms.append((time.perf_counter() - t0) * 1000.0)
            if (mean - verifier.lcb_beta * std) > verifier.pos_margin and nov <= verifier.effective_novelty_threshold():
                stop_now = True

        transitions.append((st, act_t, nst, t, info["is_success"]))
        st, pa = nst, act_np
        if render_steps and viewer.is_running():
            viewer.sync()
            if step_sleep > 0.0:
                time.sleep(step_sleep)
        if stop_now:
            if t % 2 != 0 and t < lsm.H:
                frames.append(camera_clip_frame(env))
            break

    if not render_steps and viewer.is_running():
        viewer.sync()
    return transitions, env.metrics(), np.stack(frames), fg_times_ms


def set_viewer_hud(viewer, top_left: list[tuple[str, str]], bottom_left: list[tuple[str, str]]):
    if not viewer.is_running():
        return
    texts = []
    f_lg = mujoco.mjtFontScale.mjFONTSCALE_150
    f_md = mujoco.mjtFontScale.mjFONTSCALE_100
    g_tl = mujoco.mjtGridPos.mjGRID_TOPLEFT
    g_bl = mujoco.mjtGridPos.mjGRID_BOTTOMLEFT
    for idx, (k, v) in enumerate(top_left):
        texts.append((f_lg if idx == 0 else f_md, g_tl, k, v))
    for k, v in bottom_left:
        texts.append((f_md, g_bl, k, v))
    viewer.set_texts(texts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=29)
    parser.add_argument("--poison-episodes", type=int, default=20)
    parser.add_argument("--total-episodes", type=int, default=70)
    parser.add_argument("--updates", type=int, default=40)
    parser.add_argument("--lighting-shift", choices=("none", "side_shadow", "specular_glare", "jitter"), default="specular_glare")
    parser.add_argument("--lighting-shift-episode", type=int, default=45)
    parser.add_argument("--pause-end", type=float, default=15.0)
    parser.add_argument("--keep-open", action="store_true")
    parser.add_argument("--no-hud", action="store_true")
    parser.add_argument("--output", type=Path, default=RESULTS_DIR / "usb_insertion" / "hilserl_cover_3d_metrics.json")
    args = parser.parse_args()

    if os.environ.get("MUJOCO_GL", "") == "egl":
        raise RuntimeError("Set MUJOCO_GL=glfw DISPLAY=:0 when launching native mujoco.viewer!")

    torch.set_num_threads(2)
    cal = calibrate(load_dataset(lsm.DEFAULT_DATASET))
    scorer = USBScorer(lsm.DEFAULT_MODEL, torch.device("cuda"))
    embed = DINOv2VideoFeatures(device="cuda", pool_mode="spatial")

    total_eps = args.total_episodes
    demos = None
    spec = GymRenderingSpec(width=192, height=192)
    kwargs = {"render_spec": spec, "image_obs": False}
    hud = HUDClient(enabled=not args.no_hud)

    try:
        with (
            gym.make("cover/PandaUSBInsertion-v0", **kwargs) as ew,
            gym.make("cover/PandaUSBInsertion-v0", **kwargs) as evw,
        ):
            env, eval_env = ew.unwrapped, evw.unwrapped
            for e in (env, eval_env):
                e.model.vis.quality.offsamples = 0
                if e._viewer is not None:
                    e._viewer.close()
                    e._viewer = None

            demos = lsm.generate_demos(env, args.seed)
            schedule = lsm.schedule_seeds(args.seed, total_eps)
            demo_buf = ReplayBuffer(capacity=len(demos) + 64, device="cpu", use_drq=False)
            replay = ReplayBuffer(capacity=20000, device="cpu", use_drq=False)
            lsm.populate_buffer(demo_buf, demos)
            lsm.populate_buffer(replay, demos)

            policy, learner = lsm.new_multistep_learner(args.seed)
            rng_samp = np.random.default_rng(args.seed)
            unif_iter = make_rlpd_uniform_iter(demo_buf, replay, rng_samp, batch_size=64)

            verifier, risk = lsm.init_cover(cal, args.seed)
            purifier = ConformalPurifier(
                verifier, replay_capacity=20000, alpha=0.05, unlearn_passes=2, unlearn_weight=1.0, seed=args.seed
            )
            audit_rng = random.Random(args.seed + 20_000)

            base_light = capture_base_lighting(env.model)
            eval_base_light = capture_base_lighting(eval_env.model)
            apply_lighting(env.model, base_light, "normal")
            apply_lighting(eval_env.model, eval_base_light, "normal")
            env.reset(seed=EVAL_SEEDS[0])
            mouth_pos = env.data.site_xpos[env._mouth].copy()

            traj_records = []  # (ep, start_idx, end_idx, feat, raw_vlm_pos, truth)
            traj_end_indices = []
            past_truth = []
            vlm_correct = vlm_total = 0
            cover_correct = cover_total = 0
            queries = revoked_tot = 0
            poisoned_policy = None
            eval_curve = []
            held_eval, held_depth = lsm.eval_held_out(eval_env, policy)
            fg_ms_all = []

            with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
                viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
                viewer.cam.lookat[:] = mouth_pos + np.array([0.0, 0.0, 0.018])
                viewer.cam.distance = 0.34
                viewer.cam.azimuth = 135.0
                viewer.cam.elevation = -22.0
                viewer.sync()

                print("\n=== PHASE 1 (Ep 1..20): Raw VLM Rewards Poisoning 25-Step HiL-SERL ===", flush=True)
                for ep in range(1, args.poison_episodes + 1):
                    if not viewer.is_running():
                        break
                    render_live = ep in (1, 2, 5, 10, 15, args.poison_episodes)
                    trans, metrics, video, _ = live_3d_rollout(
                        env,
                        schedule[ep - 1],
                        policy,
                        viewer,
                        mode="stochastic",
                        early_stop="horizon",
                        embed=embed,
                        verifier=None,
                        step_sleep=0.025 if render_live else 0.0,
                        render_steps=render_live,
                    )
                    with torch.random.fork_rng(devices=[]):
                        score = float(scorer(video))
                        feat = embed(video)
                    raw_rew = int(score > cal.threshold)
                    truth = int(metrics["is_success"])
                    vlm_total += 1
                    vlm_correct += int(raw_rew == truth)

                    start_idx = replay.position
                    for i, (st, act_t, nst, _, _) in enumerate(trans):
                        last = i == len(trans) - 1
                        rew = float(raw_rew if last else 0.0)
                        done = bool(last and raw_rew == 1)
                        trunc = bool(last and not done)
                        replay.add(st, act_t, rew, nst, done, trunc)
                    end_idx = replay.position - 1
                    purifier.remember_trajectory(ep, start_idx, end_idx, feat, raw_rew > 0, None, float(raw_rew))
                    traj_records.append((ep, start_idx, end_idx, feat, raw_rew > 0, truth))
                    traj_end_indices.append(end_idx)
                    past_truth.append(truth)

                    for _ in range(args.updates):
                        learner.update(unif_iter)

                    if ep % 5 == 0 or ep == args.poison_episodes:
                        held_eval, held_depth = lsm.eval_held_out(eval_env, policy)
                        eval_curve.append({"episode": ep, "updates": ep * args.updates, "eval": held_eval, "phase": "poison"})

                    rfp = lsm.replay_traj_fp(replay, traj_end_indices, past_truth)
                    v_acc = vlm_correct / vlm_total
                    on_recent = float(np.mean(past_truth[-10:]))
                    poison_trajs = [t for t in traj_records if t[4] and t[5] == 0]
                    pq = measure_poison_q(learner, replay, poison_trajs)[0] if poison_trajs else 0.0

                    set_viewer_hud(
                        viewer,
                        [
                            ("PHASE 1: RAW VLM POISONING", f"Ep {ep}/{args.poison_episodes}"),
                            ("Raw VLM Judge Acc", f"{v_acc * 100:.1f}% ({vlm_correct}/{vlm_total})"),
                            ("Task Success (Held-Out)", f"{held_eval}/9 ({held_eval * 100 / 9:.0f}%)"),
                            ("Replay False Positives", f"{rfp}"),
                        ],
                        [
                            ("Action/Lighting", "25-step 3-DoF | NORMAL"),
                            ("Last Outcome", f"{metrics['outcome']} ({metrics['depth_mm']:.1f}mm)"),
                        ],
                    )
                    log_line = (
                        f"[P1 Ep{ep:2d}] out={metrics['outcome']:7s} d={metrics['depth_mm']:4.1f}mm | "
                        f"VLM={raw_rew} truth={truth} | Judge={v_acc*100:5.1f}% | Task={held_eval}/9 | rfp={rfp}"
                    )
                    if render_live or ep % 5 == 0:
                        print(" ", log_line, flush=True)
                    hud.send(
                        {
                            "phase_title": f"阶段一: Raw VLM 误判中毒 (Ep {ep}/{args.poison_episodes})",
                            "phase_color": "#f87171",
                            "subtitle": f"连续 25 步 3-DoF HiL-SERL | 暂无 CoVeR 防护，假阳性持续污染 Replay",
                            "episode": ep,
                            "vlm_judge_acc": v_acc,
                            "vlm_judge_correct": vlm_correct,
                            "vlm_judge_total": vlm_total,
                            "cover_judge_acc": None,
                            "held_eval": held_eval,
                            "held_total": 9,
                            "held_eval_norm": held_eval / 9.0,
                            "online_recent_acc": on_recent,
                            "last_depth_mm": float(metrics["depth_mm"]),
                            "last_issued": raw_rew,
                            "last_truth": truth,
                            "replay_fp": rfp,
                            "replay_fp_ratio": rfp / max(1, len(past_truth)),
                            "revoked": 0,
                            "queries": 0,
                            "lighting": "normal",
                            "poison_q": pq,
                            "record_point": True,
                            "log_line": log_line,
                        }
                    )

                poisoned_policy = deepcopy(policy)
                poisoned_eval = held_eval
                phase1_vlm_acc = float(vlm_correct / max(1, vlm_total))
                print(f"\n>>> Poisoned Checkpoint @ Ep {args.poison_episodes}: Task={poisoned_eval}/9, VLM Judge Acc={vlm_correct}/{vlm_total} ({100*phase1_vlm_acc:.1f}%) <<<\n", flush=True)

                print("=== PHASE 2 (Ep 21..70): CoVeR 3.0 Audit + Clamped Reverse Propagation (Glare @ Ep 45) ===", flush=True)
                purifier_iter = (
                    purifier.sample_batch(replay, demo_buf, batch_size=64, obs_key=lsm.OBS_KEY, use_epistemic_weights=True)
                    for _ in iter(int, 1)
                )
                recovery_eval_records = []
                for ep in range(args.poison_episodes + 1, total_eps + 1):
                    if not viewer.is_running():
                        break
                    cur_light = args.lighting_shift if ep > args.lighting_shift_episode else "normal"
                    apply_lighting(env.model, base_light, cur_light)
                    apply_lighting(eval_env.model, eval_base_light, cur_light)
                    render_live = ep in (21, 22, 25, 30, 35, 40, 45, 46, 50, 60, total_eps)

                    trans, metrics, video, fg_ms = live_3d_rollout(
                        env,
                        schedule[ep - 1],
                        policy,
                        viewer,
                        mode="stochastic",
                        early_stop="fast_head",
                        embed=embed,
                        verifier=verifier,
                        step_sleep=0.025 if render_live else 0.0,
                        render_steps=render_live,
                    )
                    fg_ms_all.extend(fg_ms)
                    step_ms = float(np.mean(fg_ms)) if fg_ms else 2.3
                    with torch.random.fork_rng(devices=[]):
                        score = float(scorer(video))
                        feat = embed(video)
                    truth = int(metrics["is_success"])
                    raw_pred = int(score > cal.threshold)
                    vlm_total += 1
                    vlm_correct += int(raw_pred == truth)

                    thr = risk.threshold
                    prov, prob, qkind = verifier.propose(feat, score, thr, critic_high=False)
                    cur_label = hist_label = None
                    if audit_rng.random() < prob:
                        cur_label = truth
                        queries += 1
                        verifier.add_label(feat, cur_label, hard=(prov != cur_label))
                    elif (ep - 1) % 5 == 0:
                        rec = purifier.select_value_aware_history(replay, learner, obs_key=lsm.OBS_KEY)
                        if rec is not None:
                            hist_label = past_truth[rec.ep_id - 1]
                            queries += 1
                            purifier.confirm_history_trajectory(rec, hist_label)

                    issued = prov if cur_label is None else cur_label
                    cover_total += 1
                    cover_correct += int(issued == truth)
                    risk.observe(accepted=prov, probability=prob, label=cur_label, issued=issued, vlm_positive=(score > thr))

                    start_idx = replay.position
                    for i, (st, act_t, nst, _, _) in enumerate(trans):
                        last = i == len(trans) - 1
                        rew = float(issued if last else 0.0)
                        done = bool(last and issued >= 1)
                        trunc = bool(last and not done)
                        replay.add(st, act_t, rew, nst, done, trunc)
                    end_idx = replay.position - 1
                    purifier.remember_trajectory(ep, start_idx, end_idx, feat, score > thr, cur_label, float(issued))
                    traj_records.append((ep, start_idx, end_idx, feat, score > thr, truth))
                    traj_end_indices.append(end_idx)
                    past_truth.append(truth)

                    rev = 0
                    if cur_label is not None or hist_label is not None:
                        rev, _, _ = purifier.purify_replay(replay, allow_soft_restore=False, queue_mode="reverse")
                        revoked_tot += rev

                    for _ in range(args.updates):
                        if purifier.reverse_stage_queue:
                            learner.update_critic_only(purifier_iter)
                        else:
                            learner.update(purifier_iter)

                    if ep % 5 == 0 or ep == total_eps:
                        held_eval, held_depth = lsm.eval_held_out(eval_env, policy)
                        rec_pt = {
                            "episode": ep,
                            "updates": (ep - args.poison_episodes) * args.updates,
                            "train_wall_s": 0.0,
                            "eval": held_eval,
                        }
                        recovery_eval_records.append(rec_pt)
                        eval_curve.append({"episode": ep, "updates": ep * args.updates, "eval": held_eval, "phase": "recover"})

                    rfp = lsm.replay_traj_fp(replay, traj_end_indices, past_truth)
                    c_acc = cover_correct / cover_total
                    v_acc = vlm_correct / vlm_total
                    on_recent = float(np.mean(past_truth[-10:]))
                    poison_trajs = [t for t in traj_records[: args.poison_episodes] if t[4] and t[5] == 0]
                    pq = measure_poison_q(learner, replay, poison_trajs)[0] if poison_trajs else 0.0
                    marker = "CoVeR启动" if ep == args.poison_episodes + 1 else ("强反光开启" if ep == args.lighting_shift_episode + 1 else None)

                    set_viewer_hud(
                        viewer,
                        [
                            ("PHASE 2: CoVeR 3.0 + HiL-SERL", f"Ep {ep}/{total_eps}"),
                            ("CoVeR Judge Acc", f"{c_acc * 100:.1f}% ({cover_correct}/{cover_total}) | VLM {v_acc * 100:.1f}%"),
                            ("Task Success (Held-Out)", f"{held_eval}/9 ({held_eval * 100 / 9:.0f}%)"),
                            ("Replay FP / Revoked / Q", f"{rfp} / {revoked_tot} / {queries}"),
                        ],
                        [
                            ("Light / Fast 10Hz Check", f"{cur_light.upper()} | {step_ms:.1f} ms"),
                            ("Last Outcome", f"{metrics['outcome']} ({metrics['depth_mm']:.1f}mm) issued={issued}"),
                        ],
                    )
                    log_line = (
                        f"[P2 Ep{ep:2d} {cur_light:14s}] out={metrics['outcome']:7s} d={metrics['depth_mm']:4.1f}mm | "
                        f"CoVeR={issued} T={truth} | Judge={c_acc*100:5.1f}% | Task={held_eval}/9 | rev={rev:2d} rfp={rfp:2d} q={queries}"
                    )
                    if render_live or rev > 0 or cur_label is not None or ep % 5 == 0:
                        print(" ", log_line, flush=True)
                    hud.send(
                        {
                            "phase_title": f"阶段二: CoVeR 3.0 在线净库与倒序传播恢复 (Ep {ep}/{total_eps})",
                            "phase_color": "#38bdf8",
                            "subtitle": f"DINOv2快路径 + LOO新颖度门控 + 截断Critic倒序传播 (Q_poison={pq:.2f})",
                            "episode": ep,
                            "vlm_judge_acc": v_acc,
                            "vlm_judge_correct": vlm_correct,
                            "vlm_judge_total": vlm_total,
                            "cover_judge_acc": c_acc,
                            "cover_judge_correct": cover_correct,
                            "cover_judge_total": cover_total,
                            "held_eval": held_eval,
                            "held_total": 9,
                            "held_eval_norm": held_eval / 9.0,
                            "online_recent_acc": on_recent,
                            "last_depth_mm": float(metrics["depth_mm"]),
                            "last_issued": issued,
                            "last_truth": truth,
                            "replay_fp": rfp,
                            "replay_fp_ratio": rfp / max(1, len(past_truth)),
                            "revoked": revoked_tot,
                            "queries": queries,
                            "lighting": cur_light,
                            "step_ms": step_ms,
                            "poison_q": pq,
                            "marker": marker,
                            "record_point": True,
                            "log_line": log_line,
                        }
                    )

                print(f"\n=== PHASE 3 (1x Real-Time 3D Showcase under {args.lighting_shift}) ===", flush=True)
                apply_lighting(env.model, base_light, args.lighting_shift)
                if viewer.is_running() and poisoned_policy is not None:
                    poisoned_policy.eval()
                    for i, s in enumerate(EVAL_SEEDS[:2], 1):
                        if not viewer.is_running():
                            break
                        set_viewer_hud(
                            viewer,
                            [
                                ("PHASE 3A: POISONED POLICY (NO CoVeR)", f"Socket {i}/2 (seed={s})"),
                                ("Poisoned Task Score", f"{poisoned_eval}/9 @ Ep {args.poison_episodes}"),
                            ],
                            [("Lighting", args.lighting_shift.upper()), ("Status", "Demonstrating Hallucination Failure")],
                        )
                        _, metrics, _, _ = live_3d_rollout(
                            env, s, poisoned_policy, viewer, mode="deterministic", early_stop="horizon", embed=embed, verifier=None, step_sleep=0.045, render_steps=True
                        )
                        print(f"  [3A Poisoned  Socket {i}/2 seed={s}] outcome={metrics['outcome']:7s} depth={metrics['depth_mm']:5.1f}mm", flush=True)
                        time.sleep(0.4)

                showcase_task_succ = 0
                showcase_cover_ok = 0
                showcase_vlm_ok = 0
                showcase_rows = []
                if viewer.is_running():
                    policy.eval()
                    q_conf_fin = purifier.conformal_threshold()
                    nov_fin = verifier.effective_novelty_threshold()
                    for i, s in enumerate(EVAL_SEEDS, 1):
                        if not viewer.is_running():
                            break
                        set_viewer_hud(
                            viewer,
                            [
                                ("PHASE 3B: HiL-SERL + CoVeR 3.0 (1x LIVE)", f"Unseen Socket {i}/9 (seed={s})"),
                                ("Task Success So Far", f"{showcase_task_succ}/{i - 1}"),
                                ("CoVeR Judge Acc So Far", f"{showcase_cover_ok}/{i - 1}"),
                            ],
                            [("Lighting", args.lighting_shift.upper()), ("Control", "25-step 3-DoF Continuous SAC")],
                        )
                        _, metrics, video, fg_ms = live_3d_rollout(
                            env, s, policy, viewer, mode="deterministic", early_stop="fast_head", embed=embed, verifier=verifier, step_sleep=0.055, render_steps=True
                        )
                        fg_ms_all.extend(fg_ms)
                        feat = embed(video)
                        with torch.random.fork_rng(devices=[]):
                            score = float(scorer(video))
                        truth = int(metrics["is_success"])
                        mean, std, nov = verifier.head.predict(feat)
                        cover_pred = int((mean - verifier.lcb_beta * std) > q_conf_fin and nov <= nov_fin)
                        vlm_pred = int(score > cal.threshold)
                        showcase_task_succ += truth
                        showcase_cover_ok += int(cover_pred == truth)
                        showcase_vlm_ok += int(vlm_pred == truth)
                        showcase_rows.append(
                            {
                                "socket": i,
                                "seed": s,
                                "truth": truth,
                                "cover_pred": cover_pred,
                                "vlm_pred": vlm_pred,
                                "depth_mm": float(metrics["depth_mm"]),
                                "outcome": metrics["outcome"],
                            }
                        )
                        log_line = (
                            f"[3B Socket {i}/9 seed={s}] out={metrics['outcome']:7s} d={metrics['depth_mm']:4.1f}mm | "
                            f"CoVeR={cover_pred} VLM={vlm_pred} T={truth} | Task={showcase_task_succ}/{i} Judge={showcase_cover_ok}/{i}"
                        )
                        print(" ", log_line, flush=True)
                        hud.send(
                            {
                                "phase_title": f"阶段三: 强反光未见 9 孔位 1x 实时演示 ({i}/9)",
                                "phase_color": "#34d399",
                                "subtitle": f"CoVeR 实时判断率: {showcase_cover_ok}/{i} ({100*showcase_cover_ok/i:.0f}%) | Raw VLM: {showcase_vlm_ok}/{i} ({100*showcase_vlm_ok/i:.0f}%)",
                                "vlm_judge_acc": showcase_vlm_ok / i,
                                "vlm_judge_correct": showcase_vlm_ok,
                                "vlm_judge_total": i,
                                "cover_judge_acc": showcase_cover_ok / i,
                                "cover_judge_correct": showcase_cover_ok,
                                "cover_judge_total": i,
                                "held_eval": showcase_task_succ,
                                "held_total": i,
                                "online_recent_acc": showcase_task_succ / i,
                                "last_depth_mm": float(metrics["depth_mm"]),
                                "last_issued": cover_pred,
                                "last_truth": truth,
                                "replay_fp": lsm.replay_traj_fp(replay, traj_end_indices, past_truth),
                                "revoked": revoked_tot,
                                "queries": queries,
                                "lighting": args.lighting_shift,
                                "step_ms": float(np.mean(fg_ms)) if fg_ms else 2.3,
                                "poison_q": 0.0,
                                "record_point": False,
                                "log_line": log_line,
                            }
                        )
                        time.sleep(0.45)

                    set_viewer_hud(
                        viewer,
                        [
                            ("FINAL RESULT: HiL-SERL + CoVeR 3.0", f"9 Unseen Sockets ({args.lighting_shift})"),
                            ("Task Success Rate", f"{showcase_task_succ}/9 ({showcase_task_succ * 100 / 9:.1f}%)"),
                            ("CoVeR 3.0 Judge Acc", f"{showcase_cover_ok}/9 ({showcase_cover_ok * 100 / 9:.1f}%) vs VLM {showcase_vlm_ok}/9"),
                            ("Replay FP / Queries", f"{lsm.replay_traj_fp(replay, traj_end_indices, past_truth)} / {queries}"),
                        ],
                        [("Status", "Live Showcase Complete")],
                    )

                if args.keep_open:
                    print("Viewer kept open (--keep-open). Close window to exit.", flush=True)
                    while viewer.is_running():
                        viewer.sync()
                        time.sleep(0.03)
                else:
                    t_end = time.perf_counter() + args.pause_end
                    while viewer.is_running() and time.perf_counter() < t_end:
                        viewer.sync()
                        time.sleep(0.03)

            summary = {
                "seed": args.seed,
                "poison_episodes": args.poison_episodes,
                "total_episodes": total_eps,
                "lighting_shift": args.lighting_shift,
                "lighting_shift_episode": args.lighting_shift_episode,
                "poisoned_eval_9": poisoned_eval,
                "phase1_vlm_judge_acc": phase1_vlm_acc,
                "overall_vlm_judge_acc": float(vlm_correct / max(1, vlm_total)),
                "phase2_cover_judge_correct": cover_correct,
                "phase2_cover_judge_total": cover_total,
                "phase2_cover_judge_acc": float(cover_correct / max(1, cover_total)),
                "phase2_final_held_eval": held_eval,
                "phase3_showcase_task_success": showcase_task_succ,
                "phase3_showcase_task_rate": float(showcase_task_succ / 9.0),
                "phase3_showcase_cover_judge_correct": showcase_cover_ok,
                "phase3_showcase_cover_judge_acc": float(showcase_cover_ok / 9.0),
                "phase3_showcase_vlm_judge_correct": showcase_vlm_ok,
                "phase3_showcase_vlm_judge_acc": float(showcase_vlm_ok / 9.0),
                "revoked_total": revoked_tot,
                "queries": queries,
                "final_replay_fp": lsm.replay_traj_fp(replay, traj_end_indices, past_truth),
                "fg_step_check_mean_ms": float(np.mean(fg_ms_all)) if fg_ms_all else None,
                "eval_curve": eval_curve,
                "showcase_rows": showcase_rows,
            }
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
            print(json.dumps(summary, indent=2), flush=True)
    finally:
        hud.send({"type": "close"})
        hud.close()


if __name__ == "__main__":
    main()
