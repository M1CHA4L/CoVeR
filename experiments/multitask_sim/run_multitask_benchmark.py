"""5-Scenario x 10-Seed Closed-Loop HiL-SERL + CoVeR 3.0 Benchmark (Strictly Fixed Standard Lighting).

Scenarios:
  1. usb_insertion (25-step 3-DoF)
  2. pick_cube     (30-step 4-DoF)
  3. push_cube     (30-step 3-DoF)
  4. place_in_bin  (25-step 4-DoF, pre-grasped physical hold + release)
  5. stack_cube    (25-step 4-DoF, pre-grasped physical hold + release)

Compares 3 arms per seed (oracle / raw_vlm / cover_v3) with zero lighting shifts.
Measures Task Success Rate (final held-out 9 unseen seeds), Reward Judgment Accuracy
over online rollouts, Online Issued FP, Final Replay FP, Human Queries, and 10Hz check ms.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch

from lerobot.lerobot_types import TransitionKey
from lerobot.rl.buffer import ReplayBuffer

from cover.conformal_purify import ConformalPurifier
from cover.envs import (
    CAL_SEEDS,
    EVAL_SEEDS,
    TASK_SPECS,
    TRAIN_SEEDS,
    expert_action,
    make_task_env,
    obs_vec_from_step,
    two_view_frame,
)
from cover.online_head_verify import DualSpeedCoVeR
from cover.paths import MODEL_PATH as DEFAULT_MODEL, MULTITASK_SIM_CACHE
from cover.risk_verify import OnlineFalsePositiveRisk
from cover.rl_sac import OBS_KEY, make_rlpd_uniform_iter, new_sac_learner as new_learner
from cover.usb_perception import USBScorer, VIDEO_KEY
from cover.visual_features import DINOv2VideoFeatures

DEFAULT_SEEDS = [19, 23, 29, 31, 37, 41, 43, 47, 53, 59]
ALL_ARMS = ("oracle", "raw_vlm", "cover_v3", "cover_v3_preserve")


def resolve_early_stop(arm: str, early_stop_mode: str, has_verifier: bool) -> str:
    """Resolve per-episode termination rule for unified or legacy early-stopping."""
    if early_stop_mode == "legacy":
        return "oracle" if arm == "oracle" else ("fast_head" if has_verifier else "horizon")
    if early_stop_mode in ("horizon", "oracle"):
        return early_stop_mode
    if early_stop_mode == "fast_head":
        return "fast_head" if has_verifier else "horizon"
    raise ValueError(f"Unsupported early_stop_mode: {early_stop_mode}")


def score_task_video(scorer: USBScorer, video: np.ndarray, instruction: str) -> float:
    """Score a video clip with Qwen3-VL-2B using the exact scenario instruction."""
    frames = torch.from_numpy(video).permute(0, 3, 1, 2).unsqueeze(0)
    obs = scorer.encoder({
        TransitionKey.OBSERVATION: {VIDEO_KEY: frames},
        TransitionKey.COMPLEMENTARY_DATA: {"task": instruction},
    })[TransitionKey.OBSERVATION]
    with torch.inference_mode():
        return float(scorer.model.compute_reward(obs).item())


def make_schedule(seed: int, episodes: int) -> list[int]:
    rng = random.Random(seed)
    out = []
    while len(out) < episodes:
        block = list(TRAIN_SEEDS)
        rng.shuffle(block)
        out.extend(block)
    return out[:episodes]


def generate_task_demos(task: str, env_w, seed: int):
    """Generate 25 expert demos and identify 5 positive calibration demos."""
    spec = TASK_SPECS[task]
    h = spec["horizon"]
    rng = np.random.default_rng(seed)
    demo_seeds = [*CAL_SEEDS, *TRAIN_SEEDS, *TRAIN_SEEDS, *TRAIN_SEEDS, 111, 112, 113, 114]
    demos = []
    pos_clips = []
    for s in demo_seeds:
        obs, info = env_w.reset(seed=s)
        pa = np.zeros(spec["action_dim"], dtype=np.float32)
        st = {OBS_KEY: torch.as_tensor(obs_vec_from_step(task, obs, info, pa, 0, h)).reshape(1, -1)}
        frames = [two_view_frame(task, env_w)] if len(pos_clips) < 5 else None
        ep_tr = []
        for t in range(1, h + 1):
            a = expert_action(task, info, t, rng)
            nobs, _, _, _, info = env_w.step(a)
            nst = {OBS_KEY: torch.as_tensor(obs_vec_from_step(task, nobs, info, a, t, h)).reshape(1, -1)}
            succ = bool(info["is_success"])
            if frames is not None and (t % 6 == 0 or t == h or succ):
                frames.append(two_view_frame(task, env_w))
            ep_tr.append((st, torch.as_tensor(a).reshape(1, -1), nst, t, succ))
            st, pa = nst, a
            if succ:
                break
        final_succ = bool(info["is_success"])
        if final_succ and frames is not None and len(pos_clips) < 5:
            pos_clips.append(np.stack(frames))
        for i, (s_t, a_t, ns_t, _, _) in enumerate(ep_tr):
            last = i == len(ep_tr) - 1
            demos.append((s_t, a_t, float(final_succ and last), ns_t, bool(last and final_succ), bool(last and not final_succ)))
    return demos, pos_clips


@torch.no_grad()
def rollout_episode(
    task: str,
    env_w,
    reset_seed: int,
    policy,
    *,
    mode: str,
    early_stop: str,
    embed=None,
    verifier: DualSpeedCoVeR | None = None,
    capture: bool = True,
):
    spec = TASK_SPECS[task]
    h = spec["horizon"]
    obs, info = env_w.reset(seed=reset_seed)
    frames = [two_view_frame(task, env_w)] if capture else None
    pa = np.zeros(spec["action_dim"], dtype=np.float32)
    st = {OBS_KEY: torch.as_tensor(obs_vec_from_step(task, obs, info, pa, 0, h)).reshape(1, -1)}
    trans = []
    fg_ms = []
    ever_success = False

    for t in range(1, h + 1):
        if mode == "deterministic":
            _, _, mean = policy.actor(st)
            act_t = mean.tanh()
        else:
            act_t = policy.select_action(st)
        act_np = act_t.squeeze(0).numpy()
        nobs, _, _, _, info = env_w.step(act_np)
        nst = {OBS_KEY: torch.as_tensor(obs_vec_from_step(task, nobs, info, act_np, t, h)).reshape(1, -1)}
        ever_success = ever_success or bool(info["is_success"])

        need_frame = capture and (t % 6 == 0 or t == h)
        if need_frame:
            frames.append(two_view_frame(task, env_w))

        stop_now = t == h
        if early_stop == "oracle" and info["is_success"]:
            stop_now = True
        elif (
            early_stop == "fast_head"
            and t >= 12
            and t % 6 == 0
            and t < h
            and verifier is not None
            and verifier.head.alphas is not None
            and verifier.n_neg >= verifier.min_neg
        ):
            t0 = time.perf_counter()
            feat_step = embed(np.stack(frames[-2:]))
            mean, std, nov = verifier.head.predict(feat_step)
            fg_ms.append((time.perf_counter() - t0) * 1000.0)
            if (mean - verifier.lcb_beta * std) > verifier.pos_margin and nov <= verifier.effective_novelty_threshold():
                stop_now = True

        trans.append((st, act_t, nst, t, bool(info["is_success"])))
        st, pa = nst, act_np
        if stop_now:
            if capture and t % 6 != 0 and t < h:
                frames.append(two_view_frame(task, env_w))
            break

    out_info = dict(info)
    out_info["ever_success"] = bool(ever_success)
    out_info["terminal_success"] = bool(info["is_success"])
    out_info["success_lost_before_end"] = bool(ever_success and not info["is_success"])
    out_info["ep_len"] = int(len(trans))
    out_info["early_stopped"] = bool(len(trans) < h)
    return trans, out_info, (np.stack(frames) if capture else None), fg_ms


def eval_held_out_task(task: str, eval_w, policy) -> int:
    was = policy.training
    policy.eval()
    solved = 0
    try:
        with torch.random.fork_rng(devices=[]):
            for s in EVAL_SEEDS:
                _, info, _, _ = rollout_episode(
                    task, eval_w, s, policy, mode="deterministic", early_stop="oracle", capture=False
                )
                solved += int(info["is_success"])
    finally:
        policy.train(was)
    return solved


def run_single_arm(
    task: str,
    seed: int,
    arm: str,
    ew,
    evw,
    demos: list[tuple],
    anchor_scores: list[float] | None,
    anchor_feats: np.ndarray | None,
    scorer: USBScorer | None,
    embed: DINOv2VideoFeatures | None,
    *,
    max_queries: int = 20,
    early_stop_mode: str = "legacy",
) -> dict:
    spec = TASK_SPECS[task]
    n_eps = spec["episodes"]
    n_upd = spec["updates"]
    sched = make_schedule(seed, n_eps)

    demo_buf = ReplayBuffer(capacity=len(demos) + 64, device="cpu", use_drq=False)
    replay = ReplayBuffer(capacity=20000, device="cpu", use_drq=False)
    for tr in demos:
        demo_buf.add(*tr)
        replay.add(*tr)

    policy, learner = new_learner(
        spec["state_dim"],
        spec["action_dim"],
        seed,
        discount=spec["discount"],
        temperature_init=spec["temp_init"],
        target_entropy=spec["target_entropy"],
    )
    verifier = risk = purifier = None
    preserve_tp = arm == "cover_v3_preserve"
    if arm in ("cover_v3", "cover_v3_preserve"):
        dmat = np.maximum(0.0, 1.0 - anchor_feats @ anchor_feats.T)
        np.fill_diagonal(dmat, np.inf)
        radius = float(np.median(dmat.min(axis=1)) / 2.0)
        verifier = DualSpeedCoVeR(
            radius,
            0.10,
            gray_width=0.50,
            gray_probability=1.0,
            pos_margin=0.30,
            neg_margin=0.30,
            lcb_beta=1.5,
            novelty_threshold=0.12,
            hard_weight=2.0,
            seed=seed,
        )
        for a_vec in anchor_feats:
            verifier.add_label(a_vec, 1)
        thr_init = float(np.nextafter(min(anchor_scores), -np.inf))
        risk = OnlineFalsePositiveRisk(thr_init, target=0.05, step=0.1, audit_floor=0.10, fn_step=0.10)
        purifier = ConformalPurifier(
            verifier, replay_capacity=20000, alpha=0.05, unlearn_passes=2, unlearn_weight=1.0, seed=seed
        )
        batches = (
            purifier.sample_batch(replay, demo_buf, batch_size=64, obs_key=OBS_KEY, use_epistemic_weights=True)
            for _ in iter(int, 1)
        )
    else:
        batches = make_rlpd_uniform_iter(demo_buf, replay, np.random.default_rng(seed), batch_size=64)

    audit_rng = random.Random(seed + 10_000)
    raw_thr = float(np.nextafter(min(anchor_scores), -np.inf)) if anchor_scores else 0.0
    traj_end_indices, past_truth = [], []
    end_idx_to_truth: dict[int, int] = {}
    judge_correct = issued_fp = issued_tp = queries = revoked_tot = restored_tot = 0
    revoked_fp = revoked_tp = 0
    train_ever_success = success_lost_before_end = early_stop_count = 0
    ep_lengths: list[int] = []
    q_hist: list[float] = []
    fg_ms_all = []
    eval_curve = {}

    for ep in range(1, n_eps + 1):
        early = resolve_early_stop(arm, early_stop_mode, verifier is not None)
        trans, info, video, fg_ms = rollout_episode(
            task, ew, sched[ep - 1], policy, mode="stochastic", early_stop=early, embed=embed, verifier=verifier, capture=(arm != "oracle")
        )
        fg_ms_all.extend(fg_ms)
        truth = int(info["is_success"])
        train_ever_success += int(info["ever_success"])
        success_lost_before_end += int(info["success_lost_before_end"])
        early_stop_count += int(info["early_stopped"])
        ep_lengths.append(int(info["ep_len"]))

        if arm == "oracle":
            issued = truth
        else:
            with torch.random.fork_rng(devices=[]):
                score = score_task_video(scorer, video, spec["instruction"])
                feat = embed(video)
            if arm == "raw_vlm":
                issued = int(score > raw_thr)
            else:
                thr = risk.threshold
                if preserve_tp:
                    with torch.no_grad():
                        q_term = float(
                            learner._critic_forward(trans[-1][0], trans[-1][1], use_target=True).min(dim=0).values.item()
                        )
                    critic_high = (len(q_hist) >= 10) and (q_term > max(0.35, float(np.quantile(q_hist, 0.80))))
                    q_hist.append(q_term)
                else:
                    critic_high = False

                prov, prob, _ = verifier.propose(feat, score, thr, critic_high=critic_high)
                if preserve_tp and verifier.n_neg >= verifier.min_neg and prov == 0 and (score <= thr) and (not critic_high):
                    prob = 0.0

                cur_label = hist_label = None
                live_cap = max(1, max_queries - (3 if ep <= 32 else 0))

                if queries < live_cap and audit_rng.random() < prob:
                    cur_label = truth
                    queries += 1
                    verifier.add_label(feat, cur_label, hard=(prov != cur_label))
                elif (ep - 1) % 8 == 0 and queries < max_queries:
                    rec = purifier.select_value_aware_history(replay, learner, obs_key=OBS_KEY)
                    if rec is not None:
                        hist_label = past_truth[rec.ep_id - 1]
                        queries += 1
                        purifier.confirm_history_trajectory(rec, hist_label)

                if cur_label is not None:
                    issued = cur_label
                elif queries >= max_queries and verifier.head.alphas is not None and verifier.n_neg >= 3:
                    mean, std, nov = verifier.head.predict(feat)
                    q_conf = purifier.conformal_threshold()
                    nov_thr = verifier.effective_novelty_threshold()
                    strict_pos = (mean - verifier.lcb_beta * std) > q_conf and nov <= nov_thr
                    if preserve_tp:
                        consensus_pos = (
                            (verifier.n_neg >= 5)
                            and (score > thr)
                            and (mean > max(q_conf, 0.15))
                            and ((mean - 0.5 * std) > 0.0)
                            and (nov <= 1.35 * nov_thr)
                        )
                        issued = int(strict_pos or consensus_pos)
                    else:
                        issued = int(strict_pos)
                else:
                    issued = prov
                risk.observe(accepted=prov, probability=prob, label=cur_label, issued=issued, vlm_positive=(score > thr))
                if cur_label is not None or hist_label is not None:
                    rev, res, _ = purifier.purify_replay(
                        replay,
                        allow_soft_restore=False,
                        queue_mode="reverse",
                        preserve_positive_consensus=preserve_tp,
                    )
                    revoked_tot += rev
                    restored_tot += res
                    for r_end in purifier.last_revoked_end_indices:
                        if end_idx_to_truth[r_end] == 0:
                            revoked_fp += 1
                        else:
                            revoked_tp += 1

        start_idx = replay.position
        for i, (st, act_t, nst, _, _) in enumerate(trans):
            last = i == len(trans) - 1
            rew = float(issued if last else 0.0)
            done = bool(last and issued >= 1)
            trunc = bool(last and not done)
            replay.add(st, act_t, rew, nst, done, trunc)
        end_idx = replay.position - 1

        if purifier is not None:
            purifier.remember_trajectory(ep, start_idx, end_idx, feat, score > risk.threshold, cur_label, float(issued))

        traj_end_indices.append(end_idx)
        past_truth.append(truth)
        end_idx_to_truth[end_idx] = truth
        judge_correct += int(issued == truth)
        issued_tp += int(issued == 1 and truth == 1)
        issued_fp += int(issued == 1 and truth == 0)

        for _ in range(n_upd):
            if purifier is not None and purifier.reverse_stage_queue:
                learner.update_critic_only(batches)
            else:
                learner.update(batches)

        if ep in (20, 40, n_eps):
            ev = eval_held_out_task(task, evw, policy)
            eval_curve[str(ep)] = ev

    train_full = int(sum(past_truth))
    neg_tot = max(1, len(past_truth) - train_full)
    rewards = np.array([float(replay.rewards[idx].item()) for idx in traj_end_indices])
    pos_vec = np.asarray(past_truth, dtype=np.float64)
    neg_vec = 1.0 - pos_vec
    final_rfp = int((rewards >= 0.5) @ neg_vec)
    final_rtp = int((rewards >= 0.5) @ pos_vec)
    issued_fn = int(train_full - issued_tp)
    final_rfn = int(train_full - final_rtp)
    final_ev = eval_curve[str(n_eps)]
    return {
        "task": task,
        "seed": seed,
        "arm": arm,
        "early_stop_mode": early_stop_mode,
        "episodes": n_eps,
        "updates_per_ep": n_upd,
        "final_eval": int(final_ev),
        "final_eval_rate": float(final_ev / 9.0),
        "eval_curve": eval_curve,
        "train_full": train_full,
        "train_ever_success": int(train_ever_success),
        "success_lost_before_end": int(success_lost_before_end),
        "mean_ep_len": float(np.mean(ep_lengths)) if ep_lengths else 0.0,
        "early_stop_count": int(early_stop_count),
        "judge_acc": float(judge_correct / n_eps),
        "issued_fp": int(issued_fp),
        "issued_tp": int(issued_tp),
        "issued_fn": issued_fn,
        "tp_recall": float(issued_tp / train_full) if train_full > 0 else None,
        "issued_fp_rate": float(issued_fp / neg_tot),
        "final_replay_fp": int(final_rfp),
        "final_replay_tp": int(final_rtp),
        "final_replay_fn": final_rfn,
        "final_replay_tp_recall": float(final_rtp / train_full) if train_full > 0 else None,
        "revoked_total": int(revoked_tot),
        "revoked_fp": int(revoked_fp),
        "revoked_tp": int(revoked_tp),
        "restored_total": int(restored_tot),
        "queries": int(queries),
        "fg_step_check_mean_ms": float(np.mean(fg_ms_all)) if fg_ms_all else None,
    }


def _oracle_worker(job: tuple[str, int, int, str]):
    task, seed, render_size, early_stop_mode = job
    torch.set_num_threads(1)
    with make_task_env(task, render_size=render_size) as ew, make_task_env(task, render_size=render_size) as evw:
        demos, _ = generate_task_demos(task, ew, seed)
        return run_single_arm(
            task, seed, "oracle", ew, evw, demos, None, None, None, None, max_queries=0, early_stop_mode=early_stop_mode
        )


def aggregate_summary(all_records: dict, arms: tuple[str, ...] | None = None) -> dict:
    if arms is None:
        present = {arm for seed_map in all_records.values() for arm_map in seed_map.values() for arm in arm_map}
        arms = tuple([a for a in ALL_ARMS if a in present] + sorted(a for a in present if a not in ALL_ARMS))
    per_task = {}
    overall = {}
    metrics = (
        "final_eval_rate",
        "judge_acc",
        "issued_fp",
        "issued_fn",
        "tp_recall",
        "final_replay_fp",
        "final_replay_tp",
        "final_replay_tp_recall",
        "revoked_total",
        "revoked_fp",
        "revoked_tp",
        "queries",
        "train_full",
        "train_ever_success",
        "success_lost_before_end",
        "mean_ep_len",
        "early_stop_count",
    )
    for arm in arms:
        overall_vals = {m: [] for m in metrics}
        lat_all = []
        for task, seed_map in all_records.items():
            per_task.setdefault(task, {})
            rows = [seed_map[str(s)][arm] for s in sorted(int(k) for k in seed_map) if arm in seed_map[str(s)]]
            if not rows:
                continue
            d = {}
            for m in metrics:
                vals = [float(r[m]) for r in rows if r.get(m) is not None]
                d[f"{m}_mean"] = float(np.mean(vals)) if vals else None
                d[f"{m}_std"] = float(np.std(vals)) if vals else None
                overall_vals[m].extend(vals)
            lats = [r["fg_step_check_mean_ms"] for r in rows if r.get("fg_step_check_mean_ms") is not None]
            d["fg_step_check_mean_ms"] = float(np.mean(lats)) if lats else None
            lat_all.extend(lats)
            per_task[task][arm] = d

        ov = {f"{m}_mean": (float(np.mean(v)) if v else None) for m, v in overall_vals.items()}
        ov.update({f"{m}_std": (float(np.std(v)) if v else None) for m, v in overall_vals.items()})
        ov["fg_step_check_mean_ms"] = float(np.mean(lat_all)) if lat_all else None
        overall[arm] = ov
    return {"per_task": per_task, "overall_across_tasks": overall}


def _fmt_pct(v: float | None) -> str:
    return "  -  " if v is None else f"{v * 100:5.1f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, default=MULTITASK_SIM_CACHE, nargs="?")
    parser.add_argument("--tasks", nargs="+", default=list(TASK_SPECS.keys()))
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--arms", nargs="+", default=["oracle", "raw_vlm", "cover_v3"])
    parser.add_argument(
        "--early-stop-mode",
        choices=("legacy", "horizon", "oracle", "fast_head"),
        default="legacy",
        help="Rollout termination rule ('legacy' preserves per-arm behavior; others unify across all arms).",
    )
    parser.add_argument("--oracle-workers", type=int, default=3)
    parser.add_argument("--max-queries", type=int, default=20)
    parser.add_argument("--render-size", type=int, default=128)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    all_records: dict[str, dict] = {}
    for task in args.tasks:
        p = args.output / f"{task}_results.json"
        if args.resume and p.is_file():
            all_records[task] = json.loads(p.read_text())
        else:
            all_records[task] = {}

    # 1. Run CPU oracle jobs in parallel across worker processes if requested
    if "oracle" in args.arms:
        oracle_jobs = [
            (task, seed, args.render_size, args.early_stop_mode)
            for task in args.tasks
            for seed in args.seeds
            if "oracle" not in all_records[task].get(str(seed), {})
        ]
        if oracle_jobs:
            print(f"Running {len(oracle_jobs)} CPU oracle runs across {args.oracle_workers} workers...", flush=True)
            t0 = time.perf_counter()
            with ProcessPoolExecutor(max_workers=args.oracle_workers) as pool:
                futs = {pool.submit(_oracle_worker, j): j for j in oracle_jobs}
                for fut in as_completed(futs):
                    res = fut.result()
                    t, s = res["task"], str(res["seed"])
                    all_records[t].setdefault(s, {})["oracle"] = res
                    (args.output / f"{t}_results.json").write_text(json.dumps(all_records[t], indent=2) + "\n")
                    print(
                        f"  [oracle  {t:13s} seed={s}] task={res['final_eval']}/9 ({res['final_eval_rate']*100:5.1f}%) "
                        f"train={res['train_full']} (ever={res['train_ever_success']}) len={res['mean_ep_len']:.1f}",
                        flush=True,
                    )
            print(f"All oracle runs done in {time.perf_counter() - t0:.1f}s\n", flush=True)

    # 2. Run GPU arms sequentially sharing one loaded Qwen3-VL-2B + DINOv2-Small
    gpu_arms = [a for a in args.arms if a != "oracle"]
    gpu_needed = any(
        arm not in all_records[t].get(str(s), {})
        for t in args.tasks
        for s in args.seeds
        for arm in gpu_arms
    )
    if gpu_needed:
        torch.set_num_threads(2)
        scorer = USBScorer(DEFAULT_MODEL, torch.device("cuda"))
        embed = DINOv2VideoFeatures(device="cuda", pool_mode="spatial")
        try:
            for task in args.tasks:
                instr = TASK_SPECS[task]["instruction"]
                with make_task_env(task, render_size=args.render_size) as ew, make_task_env(
                    task, render_size=args.render_size
                ) as evw:
                    for seed in args.seeds:
                        s_key = str(seed)
                        need_arms = [a for a in gpu_arms if a not in all_records[task].get(s_key, {})]
                        if not need_arms:
                            continue
                        demos, pos_clips = generate_task_demos(task, ew, seed)
                        anchor_scores = [score_task_video(scorer, clip, instr) for clip in pos_clips]
                        anchor_feats = np.stack([embed(clip) for clip in pos_clips])
                        for arm in need_arms:
                            t_arm0 = time.perf_counter()
                            res = run_single_arm(
                                task,
                                seed,
                                arm,
                                ew,
                                evw,
                                demos,
                                anchor_scores,
                                anchor_feats,
                                scorer,
                                embed,
                                max_queries=args.max_queries,
                                early_stop_mode=args.early_stop_mode,
                            )
                            dt = time.perf_counter() - t_arm0
                            all_records[task].setdefault(s_key, {})[arm] = res
                            (args.output / f"{task}_results.json").write_text(json.dumps(all_records[task], indent=2) + "\n")
                            lat_s = f"{res['fg_step_check_mean_ms']:.2f}ms" if res["fg_step_check_mean_ms"] else "-"
                            print(
                                f"  [{arm:17s} {task:13s} seed={seed}] ({dt:4.1f}s) | "
                                f"task={res['final_eval']}/9 ({res['final_eval_rate']*100:5.1f}%) | "
                                f"judge={res['judge_acc']*100:5.1f}% recall={_fmt_pct(res['tp_recall'])}% "
                                f"rRecall={_fmt_pct(res['final_replay_tp_recall'])}% | "
                                f"issFP={res['issued_fp']:2d} rfp={res['final_replay_fp']:2d} FN={res['issued_fn']:2d} "
                                f"rev(fp/tp)={res['revoked_fp']}/{res['revoked_tp']} q={res['queries']:2d} lat={lat_s}",
                                flush=True,
                            )
        finally:
            del scorer, embed
            torch.cuda.empty_cache()

    agg = aggregate_summary(all_records, arms=tuple(args.arms))
    summary = {"tasks": args.tasks, "seeds": args.seeds, "arms": args.arms, "early_stop_mode": args.early_stop_mode, **agg}
    out_path = args.output / "summary.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(f"\n=== MuJoCo Closed-Loop Summary (early_stop_mode={args.early_stop_mode}) ===", flush=True)
    for task in args.tasks:
        for arm in args.arms:
            d = agg["per_task"].get(task, {}).get(arm)
            if not d:
                continue
            print(
                f"{task:14s} | {arm:17s} | task={d['final_eval_rate_mean']*100:5.1f}%+-{d['final_eval_rate_std']*100:4.1f}% | "
                f"judge={d['judge_acc_mean']*100:5.1f}% | recall={_fmt_pct(d['tp_recall_mean'])}% "
                f"rRecall={_fmt_pct(d['final_replay_tp_recall_mean'])}% | "
                f"issFP={d['issued_fp_mean']:4.1f} rfp={d['final_replay_fp_mean']:4.1f} FN={d['issued_fn_mean']:4.1f} "
                f"revFP/TP={d['revoked_fp_mean']:3.1f}/{d['revoked_tp_mean']:3.1f} q={d['queries_mean']:4.1f} "
                f"len={d['mean_ep_len_mean']:4.1f}",
                flush=True,
            )
    print("\n--- Overall Across Evaluated Scenarios ---", flush=True)
    for arm, d in agg["overall_across_tasks"].items():
        if d.get("final_eval_rate_mean") is None:
            continue
        print(
            f"OVERALL        | {arm:17s} | task={d['final_eval_rate_mean']*100:5.1f}%+-{d['final_eval_rate_std']*100:4.1f}% | "
            f"judge={d['judge_acc_mean']*100:5.1f}% | recall={_fmt_pct(d['tp_recall_mean'])}% "
            f"rRecall={_fmt_pct(d['final_replay_tp_recall_mean'])}% | "
            f"issFP={d['issued_fp_mean']:4.1f} rfp={d['final_replay_fp_mean']:4.1f} FN={d['issued_fn_mean']:4.1f} "
            f"q={d['queries_mean']:4.1f} lat={d['fg_step_check_mean_ms'] or 0.0:.2f}ms",
            flush=True,
        )
    print(f"Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
