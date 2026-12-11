"""Controlled 2x2 factorial recovery study on 25-step 3-DoF PandaUSBInsertion-v0.

Compares paired recovery arms forked from the exact same poisoned checkpoint and
identical relabeled replay using one fixed batch of historical Y/N feedback:
  Baselines:
    - future_only               : fix future rewards only, keep poisoned replay untouched.
    - relabel_uniform           : relabel historical replay + uniform 50/50 sampling.
  2x2 Factorial (Order x Fresh-Target) on identical relabeled replay & matched C/A budgets:
    - relabel_priority_nofresh  : shuffled priority queue, fresh_target=False.
    - relabel_priority_fresh    : shuffled priority queue, fresh_target=True.
    - relabel_reverse_nofresh   : depth-layered reverse order, fresh_target=False.
    - relabel_reverse_fresh     : depth-layered reverse order, fresh_target=True.
"""

import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
import sys
import time

import gymnasium as gym
import numpy as np
import torch

from gym_hil import GymRenderingSpec
from lerobot.rl.buffer import ReplayBuffer

USB_DIR = Path(__file__).resolve().parent
if str(USB_DIR) not in sys.path:
    sys.path.insert(0, str(USB_DIR))

import cover.envs  # noqa: F401
from cover.conformal_purify import ConformalPurifier  # noqa: E402
import live_sac_multistep as lsm  # noqa: E402
from cover.policy_study import calibrate, load_dataset  # noqa: E402
from cover.usb_perception import USBScorer  # noqa: E402
from cover.visual_features import DINOv2VideoFeatures  # noqa: E402


Q_LOG_UPDATES = (0, 40, 80, 120, 200, 400, 800, 1200, 1600, 2200)
FACTORIAL_ARM_SPECS = {
    "relabel_priority_nofresh": ("priority", False),
    "relabel_priority_fresh": ("priority", True),
    "relabel_reverse_nofresh": ("reverse", False),
    "relabel_reverse_fresh": ("reverse", True),
    # Legacy aliases
    "relabel_priority": ("priority", False),
    "relabel_reverse_prop": ("reverse", True),
}
DEFAULT_ARMS = [
    "future_only",
    "relabel_uniform",
    "relabel_priority_nofresh",
    "relabel_priority_fresh",
    "relabel_reverse_nofresh",
    "relabel_reverse_fresh",
]


def measure_poison_q(learner, replay, revoked_trajs: list[tuple]) -> tuple[float, float, float]:
    """Mean min-Q across revoked trajectories at end (k=0), middle (k~12), and start."""
    if not revoked_trajs:
        return 0.0, 0.0, 0.0
    end_idx = [t[2] for t in revoked_trajs]
    mid_idx = [max(t[1], t[2] - 12) for t in revoked_trajs]
    beg_idx = [t[1] for t in revoked_trajs]
    vals = []
    with torch.no_grad():
        for idxs in (end_idx, mid_idx, beg_idx):
            s_t = {lsm.OBS_KEY: replay.states[lsm.OBS_KEY][idxs]}
            a_t = replay.actions[idxs]
            q = learner._critic_forward(s_t, a_t, use_target=False).min(dim=0).values.mean().item()
            vals.append(float(q))
    return vals[0], vals[1], vals[2]


def find_first_threshold(eval_records: list[dict], target: int, streak: int = 1) -> dict | None:
    """Return update count & wall-clock seconds where eval >= target holds for `streak` consecutive evals."""
    run = 0
    for idx, rec in enumerate(eval_records):
        if rec["eval"] >= target:
            run += 1
            if run >= streak:
                hit = eval_records[idx - streak + 1]
                return {"updates": int(hit["updates"]), "wall_s": float(hit["train_wall_s"]), "episode": int(hit["episode"])}
        else:
            run = 0
    return None


def compute_retention_metrics(eval_records: list[dict], first_hit: dict | None, target: int = 8) -> dict:
    """Measure post-recovery stability from `first_hit` through the end of recovery."""
    if first_hit is None:
        return {
            "post_mean_eval": None,
            "post_min_eval": None,
            "post_hold_rate": None,
            "post_drop_below7_count": None,
        }
    after = [int(r["eval"]) for r in eval_records if int(r["updates"]) >= int(first_hit["updates"])]
    if not after:
        return {
            "post_mean_eval": None,
            "post_min_eval": None,
            "post_hold_rate": None,
            "post_drop_below7_count": None,
        }
    return {
        "post_mean_eval": float(np.mean(after)),
        "post_min_eval": int(min(after)),
        "post_hold_rate": float(np.mean([1.0 if ev >= target else 0.0 for ev in after])),
        "post_drop_below7_count": int(sum(1 for ev in after if ev < 7)),
    }


def make_rlpd_uniform_iter(demo_buf: ReplayBuffer, replay: ReplayBuffer, rng: np.random.Generator, batch_size: int = 64):
    """Uniform 50/50 RLPD iterator yielding unit weights and fresh_target_mask=0."""
    half = batch_size // 2
    while True:
        d_idx = rng.integers(0, demo_buf.size, size=half)
        o_idx = rng.integers(0, replay.size, size=half)
        yield {
            "state": {lsm.OBS_KEY: torch.cat([demo_buf.states[lsm.OBS_KEY][d_idx], replay.states[lsm.OBS_KEY][o_idx]], dim=0)},
            "action": torch.cat([demo_buf.actions[d_idx], replay.actions[o_idx]], dim=0),
            "reward": torch.cat([demo_buf.rewards[d_idx], replay.rewards[o_idx]], dim=0),
            "next_state": {
                lsm.OBS_KEY: torch.cat(
                    [demo_buf.next_states[lsm.OBS_KEY][d_idx], replay.next_states[lsm.OBS_KEY][o_idx]], dim=0
                )
            },
            "done": torch.cat([demo_buf.dones[d_idx].float(), replay.dones[o_idx].float()], dim=0),
            "truncated": torch.cat([demo_buf.truncateds[d_idx].float(), replay.truncateds[o_idx].float()], dim=0),
            "td_weight": torch.ones(batch_size, dtype=torch.float32),
            "fresh_target_mask": torch.zeros(batch_size, dtype=torch.float32),
        }


def make_purifier_iter(purifier: ConformalPurifier, replay: ReplayBuffer, demo_buf: ReplayBuffer, batch_size: int = 64):
    while True:
        yield purifier.sample_batch(
            replay, demo_buf, batch_size=batch_size, obs_key=lsm.OBS_KEY, use_epistemic_weights=False
        )


def run_seed(args, env, eval_env, scorer, embed, calibration, seed: int) -> dict:
    total_episodes = args.poison_episodes + args.recovery_episodes
    demos = lsm.generate_demos(env, seed)
    schedule = lsm.schedule_seeds(seed, total_episodes)

    demo_base = ReplayBuffer(capacity=len(demos) + 64, device="cpu", use_drq=False)
    replay_base = ReplayBuffer(capacity=20000, device="cpu", use_drq=False)
    lsm.populate_buffer(demo_base, demos)
    lsm.populate_buffer(replay_base, demos)

    pol_base, lrn_base = lsm.new_multistep_learner(seed)
    base_iter = make_rlpd_uniform_iter(demo_base, replay_base, np.random.default_rng(seed))

    poison_transitions = []
    poison_trajs = []  # (ep, start_idx, end_idx, feat, raw_rew, truth)
    past_truth_base = []
    poison_fp = 0

    for ep in range(1, args.poison_episodes + 1):
        fixture = schedule[ep - 1]
        trans, metrics, video, _ = lsm.continuous_rollout(
            env, fixture, pol_base, mode="stochastic", early_stop="horizon", capture=True
        )
        with torch.random.fork_rng(devices=[]):
            score = float(scorer(video))
            feat = embed(video)
        raw_rew = int(score > calibration.threshold)
        truth = int(metrics["is_success"])
        poison_fp += int(raw_rew and not truth)

        start_idx = replay_base.position
        for i, (st, act_t, nst, _, _) in enumerate(trans):
            last = i == len(trans) - 1
            rew = float(raw_rew if last else 0.0)
            done = bool(last and raw_rew == 1)
            trunc = bool(last and not done)
            tr = (st, act_t, rew, nst, done, trunc)
            replay_base.add(*tr)
            poison_transitions.append(tr)
        end_idx = replay_base.position - 1

        poison_trajs.append((ep, start_idx, end_idx, feat, raw_rew, truth))
        past_truth_base.append(truth)
        for _ in range(args.updates):
            lrn_base.update(base_iter)

    pre_eval, pre_depth = lsm.eval_held_out(eval_env, pol_base)

    # Pre-select fixed K historical feedback trajectories (label-free farthest-first on raw positives)
    fixed_ver, _ = lsm.init_cover(calibration, seed)
    for _, _, e_i, feat, raw_r, _ in poison_trajs:
        fixed_ver.remember(e_i, feat, raw_r > 0, None)

    pool = [t for t in poison_trajs if t[4] == 1]
    raw_pos_count = len(pool)
    selected_records = []
    confirmed_map: dict[int, int] = {}
    for _ in range(min(args.fixed_k, len(pool))):
        best = max(pool, key=lambda item: fixed_ver.head.predict(item[3])[2])
        pool.remove(best)
        confirmed_map[best[2]] = best[5]
        fixed_ver.terminals[best[2]].confirmed_label = best[5]
        fixed_ver.add_label(best[3], best[5], hard=(best[4] != best[5]))
        selected_records.append({"ep": best[0], "end_idx": best[2], "raw_rew": best[4], "truth": best[5]})

    # Compute identical post-confirmation conformal purification over historical trajectories
    probe_pur = ConformalPurifier(
        fixed_ver, replay_capacity=20000, alpha=0.05, unlearn_passes=args.unlearn_passes, unlearn_weight=args.unlearn_weight, seed=seed
    )
    for ep_p, s_i, e_i, feat_p, raw_r, _ in poison_trajs:
        probe_pur.remember_trajectory(ep_p, s_i, e_i, feat_p, raw_r > 0, confirmed_map.get(e_i), float(raw_r))
    q_conf = probe_pur.conformal_threshold()
    nov_thr = fixed_ver.effective_novelty_threshold()
    revoked_trajs = []
    restored_trajs = []
    for t in poison_trajs:
        _, _, e_i, feat, raw_r, _ = t
        if e_i in confirmed_map:
            new_r = confirmed_map[e_i]
        else:
            mean, std, nov = fixed_ver.head.predict(feat)
            pess = mean - fixed_ver.lcb_beta * std
            new_r = 0 if (nov > nov_thr or pess <= q_conf) else raw_r
        if raw_r >= 1 and new_r == 0:
            revoked_trajs.append(t)
        elif raw_r == 0 and new_r >= 1:
            restored_trajs.append(t)

    probe_rev_recs = [probe_pur.trajectories[t[2]] for t in revoked_trajs]
    probe_pur.enqueue_revoked_trajectories(probe_rev_recs, mode="reverse", max_per_batch=args.max_per_batch)
    expected_queue_batches = sum(math.ceil(len(chunk) / 32) for chunk, _ in probe_pur.reverse_stage_queue)

    pre_q = measure_poison_q(lrn_base, replay_base, revoked_trajs)
    print(
        f"[Seed {seed} Forked @ ep={args.poison_episodes}] pre_eval={pre_eval}/9 (d={pre_depth:.1f}mm) | "
        f"poison_fp={poison_fp} | fixed_k={len(selected_records)} | revoked={len(revoked_trajs)}/{raw_pos_count} | "
        f"q_batches={expected_queue_batches} | q_conf={q_conf:.3f} nov_thr={nov_thr:.3f} | "
        f"pre_Q(end/mid/beg)=({pre_q[0]:.2f}/{pre_q[1]:.2f}/{pre_q[2]:.2f})",
        flush=True,
    )

    arms = list(args.arms)
    if args.include_priority_fresh and "relabel_priority_fresh" not in arms:
        arms.append("relabel_priority_fresh")

    snap_torch = torch.random.get_rng_state()
    snap_np = np.random.get_state()
    arm_results = {}

    for arm in arms:
        torch.random.set_rng_state(snap_torch)
        np.random.set_state(snap_np)

        arm_lrn = deepcopy(lrn_base)
        arm_pol = arm_lrn.policy
        demo_buf = ReplayBuffer(capacity=len(demos) + 64, device="cpu", use_drq=False)
        replay = ReplayBuffer(capacity=20000, device="cpu", use_drq=False)
        lsm.populate_buffer(demo_buf, demos)
        lsm.populate_buffer(replay, demos)
        lsm.populate_buffer(replay, poison_transitions)

        ver_arm = deepcopy(fixed_ver)
        pur_arm = None
        is_factorial_arm = arm in FACTORIAL_ARM_SPECS
        if arm == "future_only":
            batches = make_rlpd_uniform_iter(demo_buf, replay, np.random.default_rng(seed + 100))
            queued_steps = 0
            queued_batches = 0
        else:
            pur_arm = ConformalPurifier(
                ver_arm,
                replay_capacity=20000,
                alpha=0.05,
                unlearn_passes=args.unlearn_passes,
                unlearn_weight=args.unlearn_weight,
                seed=seed + 100,
            )
            for ep_p, s_i, e_i, feat_p, raw_r, _ in poison_trajs:
                conf = confirmed_map.get(e_i)
                pur_arm.remember_trajectory(ep_p, s_i, e_i, feat_p, raw_r > 0, conf, float(raw_r))
            if arm == "relabel_uniform":
                q_mode, fresh_opt = "uniform", None
            elif is_factorial_arm:
                q_mode, fresh_opt = FACTORIAL_ARM_SPECS[arm]
            else:
                raise ValueError(arm)
            rev_c, _, queued_steps = pur_arm.purify_replay(
                replay, allow_soft_restore=False, queue_mode=q_mode, max_per_batch=args.max_per_batch, fresh_target=fresh_opt
            )
            assert rev_c == len(revoked_trajs), f"Mismatch in revoked count: {rev_c} != {len(revoked_trajs)}"
            queued_batches = sum(math.ceil(len(chunk) / 32) for chunk, _ in pur_arm.reverse_stage_queue)
            if is_factorial_arm:
                assert queued_batches == expected_queue_batches, f"Queue batch mismatch: {queued_batches} != {expected_queue_batches}"
            batches = make_purifier_iter(pur_arm, replay, demo_buf, batch_size=64)

        traj_end_indices = [t[2] for t in poison_trajs]
        past_truth = list(past_truth_base)
        eval_records = []
        q_trajectory = [{"updates": 0, "train_wall_s": 0.0, "q_end": pre_q[0], "q_mid": pre_q[1], "q_beg": pre_q[2]}]
        u_q_collapse = 0 if (pre_q[0] < 0.15 and pre_q[1] < 0.25) else None

        train_wall_s = 0.0
        upd = 0
        critic_updates = 0
        actor_updates = 0
        new_issued_fp = new_issued_fn = new_train_full = 0

        for ep in range(args.poison_episodes + 1, total_episodes + 1):
            fixture = schedule[ep - 1]
            t_ep0 = time.perf_counter()
            trans, metrics, video, _ = lsm.continuous_rollout(
                env,
                fixture,
                arm_pol,
                mode="stochastic",
                early_stop="fast_head" if args.future_reward == "fixed_verifier" else "oracle",
                embed=embed,
                verifier=ver_arm,
                capture=(args.future_reward == "fixed_verifier"),
            )
            truth = int(metrics["is_success"])
            if args.future_reward == "clean":
                issued = truth
            else:
                feat = embed(video)
                mean, std, nov = ver_arm.head.predict(feat)
                pess = mean - ver_arm.lcb_beta * std
                issued = int(pess > q_conf and nov <= nov_thr)

            for i, (st, act_t, nst, _, _) in enumerate(trans):
                last = i == len(trans) - 1
                rew = float(issued if last else 0.0)
                done = bool(last and issued >= 1)
                trunc = bool(last and not done)
                replay.add(st, act_t, rew, nst, done, trunc)
            traj_end_indices.append(replay.position - 1)
            past_truth.append(truth)
            new_train_full += truth
            new_issued_fp += int(issued == 1 and truth == 0)
            new_issued_fn += int(issued == 0 and truth == 1)

            for _ in range(args.updates):
                if args.queue_update_mode == "matched_critic_only" and upd < expected_queue_batches:
                    arm_lrn.update_critic_only(batches)
                    critic_updates += 1
                else:
                    arm_lrn.update(batches)
                    critic_updates += 1
                    actor_updates += 1
                upd += 1
                if is_factorial_arm and upd == expected_queue_batches and pur_arm is not None:
                    assert len(pur_arm.reverse_stage_queue) == 0, f"Queue not drained at u={upd}: {len(pur_arm.reverse_stage_queue)}"
                if upd in Q_LOG_UPDATES:
                    train_wall_s += time.perf_counter() - t_ep0
                    qe, qm, qb = measure_poison_q(arm_lrn, replay, revoked_trajs)
                    q_trajectory.append({"updates": upd, "train_wall_s": train_wall_s, "q_end": qe, "q_mid": qm, "q_beg": qb})
                    if u_q_collapse is None and qe < 0.15 and qm < 0.25:
                        u_q_collapse = upd
                    t_ep0 = time.perf_counter()

            train_wall_s += time.perf_counter() - t_ep0

            # Periodic Q collapse check at episode boundary
            qe, qm, qb = measure_poison_q(arm_lrn, replay, revoked_trajs)
            if u_q_collapse is None and qe < 0.15 and qm < 0.25:
                u_q_collapse = upd

            # Held-out evaluation (excluded from train_wall_s)
            ev, mean_d = lsm.eval_held_out(eval_env, arm_pol)
            eval_records.append(
                {"episode": ep, "updates": upd, "train_wall_s": train_wall_s, "eval": ev, "mean_depth_mm": mean_d}
            )

        first_8 = find_first_threshold(eval_records, 8, streak=1)
        stable_8 = find_first_threshold(eval_records, 8, streak=3)
        stable_7 = find_first_threshold(eval_records, 7, streak=3)
        post_f8 = compute_retention_metrics(eval_records, first_8, target=8)
        post_s8 = compute_retention_metrics(eval_records, stable_8, target=8)
        auc = float(np.mean([r["eval"] / 9.0 for r in eval_records]))
        last10 = float(np.mean([r["eval"] for r in eval_records[-10:]]))
        final_rfp = lsm.replay_traj_fp(replay, traj_end_indices, past_truth)

        arm_results[arm] = {
            "pre_eval": pre_eval,
            "revoked_trajs": len(revoked_trajs),
            "revoked_traj_end_indices": [int(t[2]) for t in revoked_trajs],
            "queued_steps": queued_steps,
            "queued_batches": queued_batches,
            "updates_total": upd,
            "critic_updates_total": critic_updates,
            "actor_updates_total": actor_updates,
            "total_train_wall_s": train_wall_s,
            "updates_to_q_collapse": u_q_collapse,
            "first_8of9": first_8,
            "stable_8of9": stable_8,
            "stable_7of9": stable_7,
            "post_first8_mean_eval": post_f8["post_mean_eval"],
            "post_first8_min_eval": post_f8["post_min_eval"],
            "post_first8_hold_rate": post_f8["post_hold_rate"],
            "post_first8_drop_below7_count": post_f8["post_drop_below7_count"],
            "post_stable8_mean_eval": post_s8["post_mean_eval"],
            "post_stable8_min_eval": post_s8["post_min_eval"],
            "post_stable8_hold_rate": post_s8["post_hold_rate"],
            "post_stable8_drop_below7_count": post_s8["post_drop_below7_count"],
            "recovery_auc": auc,
            "last10_mean_eval": last10,
            "final_eval": eval_records[-1]["eval"],
            "final_replay_fp": final_rfp,
            "new_train_full": new_train_full,
            "new_issued_fp": new_issued_fp,
            "new_issued_fn": new_issued_fn,
            "q_trajectory": q_trajectory,
            "eval_records": eval_records,
        }
        s8_str = f"u{stable_8['updates']}({stable_8['wall_s']:.1f}s)" if stable_8 else "unsolved"
        f8_str = f"u{first_8['updates']}({first_8['wall_s']:.1f}s)" if first_8 else "unsolved"
        qc_str = f"u{u_q_collapse}" if u_q_collapse is not None else "none"
        hold_str = f"{post_f8['post_hold_rate']*100:4.0f}%" if post_f8["post_hold_rate"] is not None else "  - "
        pmean_str = f"{post_f8['post_mean_eval']:.2f}" if post_f8["post_mean_eval"] is not None else "  - "
        print(
            f"  [{arm:24s}] C/A={critic_updates}/{actor_updates} q_coll={qc_str:5s} | "
            f"first8={f8_str:14s} | stable8(3x)={s8_str:14s} | post8={pmean_str}(hold={hold_str}) | "
            f"auc={auc:.3f} last10={last10:.2f}/9 final={eval_records[-1]['eval']}/9 | rfp={final_rfp:2d}",
            flush=True,
        )

    c_counts = {r["critic_updates_total"] for r in arm_results.values()}
    a_counts = {r["actor_updates_total"] for r in arm_results.values()}
    assert len(c_counts) == 1 and len(a_counts) == 1, f"Matched budget violated: C={c_counts}, A={a_counts}"

    return {
        "seed": seed,
        "pre_eval": pre_eval,
        "poison_fp": poison_fp,
        "fixed_feedback": selected_records,
        "revoked_count": len(revoked_trajs),
        "expected_queue_batches": expected_queue_batches,
        "q_conf": q_conf,
        "nov_thr": nov_thr,
        "arms": arm_results,
    }


def summarize_arms(seed_runs: list[dict], max_updates: int) -> dict:
    arms = list(seed_runs[0]["arms"].keys())
    summary = {}
    for arm in arms:
        rows = [r["arms"][arm] for r in seed_runs]
        solved_f8 = [x["first_8of9"]["updates"] for x in rows if x["first_8of9"] is not None]
        solved_s8 = [x["stable_8of9"]["updates"] for x in rows if x["stable_8of9"] is not None]
        solved_s8_t = [x["stable_8of9"]["wall_s"] for x in rows if x["stable_8of9"] is not None]
        censored_s8 = [x["stable_8of9"]["updates"] if x["stable_8of9"] is not None else max_updates for x in rows]
        censored_f8 = [x["first_8of9"]["updates"] if x["first_8of9"] is not None else max_updates for x in rows]
        q_coll = [x["updates_to_q_collapse"] for x in rows if x["updates_to_q_collapse"] is not None]

        # Extract mean Q trajectories across seeds
        q_by_u = {}
        for idx, pt in enumerate(rows[0]["q_trajectory"]):
            u = pt["updates"]
            q_by_u[str(u)] = {
                "q_end": float(np.mean([x["q_trajectory"][idx]["q_end"] for x in rows])),
                "q_mid": float(np.mean([x["q_trajectory"][idx]["q_mid"] for x in rows])),
                "q_beg": float(np.mean([x["q_trajectory"][idx]["q_beg"] for x in rows])),
            }

        post_f8_mean = [x["post_first8_mean_eval"] for x in rows if x.get("post_first8_mean_eval") is not None]
        post_f8_min = [x["post_first8_min_eval"] for x in rows if x.get("post_first8_min_eval") is not None]
        post_f8_hold = [x["post_first8_hold_rate"] for x in rows if x.get("post_first8_hold_rate") is not None]
        post_f8_drop7 = [x["post_first8_drop_below7_count"] for x in rows if x.get("post_first8_drop_below7_count") is not None]
        post_s8_mean = [x["post_stable8_mean_eval"] for x in rows if x.get("post_stable8_mean_eval") is not None]
        post_s8_hold = [x["post_stable8_hold_rate"] for x in rows if x.get("post_stable8_hold_rate") is not None]

        summary[arm] = {
            "n_seeds": len(rows),
            "critic_updates_total": int(rows[0]["critic_updates_total"]),
            "actor_updates_total": int(rows[0]["actor_updates_total"]),
            "solved_first_8of9": len(solved_f8),
            "solved_stable_8of9": len(solved_s8),
            "updates_to_q_collapse_mean": float(np.mean(q_coll)) if q_coll else None,
            "updates_to_first_8of9_mean_solved": float(np.mean(solved_f8)) if solved_f8 else None,
            "updates_to_first_8of9_median_censored": float(np.median(censored_f8)),
            "updates_to_stable_8of9_mean_solved": float(np.mean(solved_s8)) if solved_s8 else None,
            "updates_to_stable_8of9_median_censored": float(np.median(censored_s8)),
            "wall_s_to_stable_8of9_mean_solved": float(np.mean(solved_s8_t)) if solved_s8_t else None,
            "post_first8_mean_eval_mean": float(np.mean(post_f8_mean)) if post_f8_mean else None,
            "post_first8_min_eval_mean": float(np.mean(post_f8_min)) if post_f8_min else None,
            "post_first8_hold_rate_mean": float(np.mean(post_f8_hold)) if post_f8_hold else None,
            "post_first8_drop_below7_mean": float(np.mean(post_f8_drop7)) if post_f8_drop7 else None,
            "post_stable8_mean_eval_mean": float(np.mean(post_s8_mean)) if post_s8_mean else None,
            "post_stable8_hold_rate_mean": float(np.mean(post_s8_hold)) if post_s8_hold else None,
            "recovery_auc_mean": float(np.mean([x["recovery_auc"] for x in rows])),
            "last10_eval_mean": float(np.mean([x["last10_mean_eval"] for x in rows])),
            "final_eval_mean": float(np.mean([x["final_eval"] for x in rows])),
            "final_replay_fp_mean": float(np.mean([x["final_replay_fp"] for x in rows])),
            "new_issued_fp_mean": float(np.mean([x["new_issued_fp"] for x in rows])),
            "total_train_wall_s_mean": float(np.mean([x["total_train_wall_s"] for x in rows])),
            "mean_q_trajectory": q_by_u,
        }
    return summary


def compute_factorial_effects(summary: dict) -> dict | None:
    """Compute 2x2 marginal effects (Reverse - Priority, Fresh - NoFresh) when all 4 arms exist."""
    needed = (
        "relabel_priority_nofresh",
        "relabel_priority_fresh",
        "relabel_reverse_nofresh",
        "relabel_reverse_fresh",
    )
    if not all(a in summary for a in needed):
        return None
    metrics = (
        "updates_to_q_collapse_mean",
        "updates_to_first_8of9_median_censored",
        "updates_to_stable_8of9_mean_solved",
        "updates_to_stable_8of9_median_censored",
        "post_first8_mean_eval_mean",
        "post_first8_hold_rate_mean",
        "post_first8_min_eval_mean",
        "recovery_auc_mean",
        "last10_eval_mean",
        "final_eval_mean",
    )
    order_eff, fresh_eff = {}, {}
    for m in metrics:
        pn = summary["relabel_priority_nofresh"].get(m)
        pf = summary["relabel_priority_fresh"].get(m)
        rn = summary["relabel_reverse_nofresh"].get(m)
        rf = summary["relabel_reverse_fresh"].get(m)
        if all(v is not None for v in (pn, pf, rn, rf)):
            order_eff[m] = float(0.5 * ((rn - pn) + (rf - pf)))
            fresh_eff[m] = float(0.5 * ((pf - pn) + (rf - rn)))
    return {"order_effect_reverse_minus_priority": order_eff, "fresh_effect_fresh_minus_nofresh": fresh_eff}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, default=[29, 31, 37, 41, 43])
    parser.add_argument("--poison-episodes", type=int, default=25)
    parser.add_argument("--recovery-episodes", type=int, default=55)
    parser.add_argument("--updates", type=int, default=40)
    parser.add_argument("--fixed-k", type=int, default=8)
    parser.add_argument("--unlearn-passes", type=int, default=2)
    parser.add_argument("--unlearn-weight", type=float, default=1.0)
    parser.add_argument("--max-per-batch", type=int, default=32)
    parser.add_argument("--future-reward", choices=("fixed_verifier", "clean"), default="fixed_verifier")
    parser.add_argument("--queue-update-mode", choices=("matched_critic_only", "joint"), default="matched_critic_only")
    parser.add_argument("--arms", nargs="+", default=list(DEFAULT_ARMS))
    parser.add_argument("--include-priority-fresh", action="store_true")
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    cal = calibrate(load_dataset(lsm.DEFAULT_DATASET))
    scorer = USBScorer(lsm.DEFAULT_MODEL, torch.device("cuda"))
    embed = DINOv2VideoFeatures(device="cuda", pool_mode="spatial")

    spec = GymRenderingSpec(width=192, height=192)
    kwargs = {"render_spec": spec, "image_obs": False}
    seed_runs = []
    with gym.make("cover/PandaUSBInsertion-v0", **kwargs) as ew, gym.make("cover/PandaUSBInsertion-v0", **kwargs) as evw:
        env, eval_env = ew.unwrapped, evw.unwrapped
        for e in (env, eval_env):
            e.model.vis.quality.offsamples = 0
            if e._viewer is not None:
                e._viewer.close()
                e._viewer = None
        for seed in args.seeds:
            seed_runs.append(run_seed(args, env, eval_env, scorer, embed, calibration=cal, seed=seed))

    max_updates = args.recovery_episodes * args.updates
    agg = summarize_arms(seed_runs, max_updates=max_updates)
    factorial_effects = compute_factorial_effects(agg)
    out = {
        "config": {
            "seeds": args.seeds,
            "arms": args.arms,
            "queue_update_mode": args.queue_update_mode,
            "poison_episodes": args.poison_episodes,
            "recovery_episodes": args.recovery_episodes,
            "updates_per_episode": args.updates,
            "max_recovery_updates": max_updates,
            "fixed_k": args.fixed_k,
            "unlearn_passes": args.unlearn_passes,
            "unlearn_weight": args.unlearn_weight,
            "max_per_batch": args.max_per_batch,
            "future_reward": args.future_reward,
        },
        "aggregate": agg,
        "factorial_effects": factorial_effects,
        "runs": {str(r["seed"]): r for r in seed_runs},
    }
    out_path = args.output / "summary.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    print(f"\n=== Controlled 2x2 Reverse-Propagation Summary (mode={args.queue_update_mode}) ===", flush=True)
    for arm, v in agg.items():
        qc = f"{v['updates_to_q_collapse_mean']:.0f}" if v["updates_to_q_collapse_mean"] is not None else "none"
        s8u = f"{v['updates_to_stable_8of9_mean_solved']:.0f}" if v["updates_to_stable_8of9_mean_solved"] is not None else "none"
        s8t = f"{v['wall_s_to_stable_8of9_mean_solved']:.1f}s" if v["wall_s_to_stable_8of9_mean_solved"] is not None else "none"
        pf8m = f"{v['post_first8_mean_eval_mean']:.2f}" if v["post_first8_mean_eval_mean"] is not None else " -  "
        pf8h = f"{v['post_first8_hold_rate_mean']*100:4.0f}%" if v["post_first8_hold_rate_mean"] is not None else "  - "
        pf8min = f"{v['post_first8_min_eval_mean']:.1f}" if v["post_first8_min_eval_mean"] is not None else " - "
        print(
            f"{arm:24s} | C/A={v['critic_updates_total']}/{v['actor_updates_total']} | "
            f"solved_s8={v['solved_stable_8of9']}/{v['n_seeds']} | q_coll={qc:4s} | "
            f"med_f8={v['updates_to_first_8of9_median_censored']:4.0f} mean_s8={s8u:4s}({s8t:5s}) | "
            f"post8={pf8m}(hold={pf8h},min={pf8min}) | auc={v['recovery_auc_mean']:.3f} "
            f"last10={v['last10_eval_mean']:.2f} final={v['final_eval_mean']:.2f} rfp={v['final_replay_fp_mean']:.1f}",
            flush=True,
        )
    if factorial_effects is not None:
        oe = factorial_effects["order_effect_reverse_minus_priority"]
        fe = factorial_effects["fresh_effect_fresh_minus_nofresh"]
        print("\n--- 2x2 Marginal Factor Effects ---", flush=True)
        for label, eff in (("Order (Reverse - Priority)", oe), ("Target (Fresh - NoFresh)  ", fe)):
            print(
                f"{label} | d_med_f8={eff.get('updates_to_first_8of9_median_censored', 0.0):+6.1f} | "
                f"d_med_s8={eff.get('updates_to_stable_8of9_median_censored', 0.0):+6.1f} | "
                f"d_post8={eff.get('post_first8_mean_eval_mean', 0.0):+5.2f} | "
                f"d_hold={eff.get('post_first8_hold_rate_mean', 0.0)*100:+5.1f}% | "
                f"d_last10={eff.get('last10_eval_mean', 0.0):+5.2f} | "
                f"d_final={eff.get('final_eval_mean', 0.0):+5.2f}",
                flush=True,
            )
    print(f"Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
