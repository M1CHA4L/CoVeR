"""Closed-loop MuJoCo validation of popup-free operator-log feedback on usb_insertion and place_in_bin."""

import argparse
from collections import defaultdict
from copy import deepcopy
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

EXP_DIR = Path(__file__).resolve().parents[1]
MULTITASK_DIR = EXP_DIR / "multitask_sim"
if str(MULTITASK_DIR) not in sys.path:
    sys.path.insert(0, str(MULTITASK_DIR))

from lerobot.rl.buffer import ReplayBuffer  # noqa: E402

from cover.conformal_purify import ConformalPurifier  # noqa: E402
from cover.envs import TASK_SPECS, make_task_env  # noqa: E402
from cover.online_head_verify import DualSpeedCoVeR  # noqa: E402
from cover.passive_log import (  # noqa: E402
    FPDetectionTracker,
    OperatorLogEvent,
    generate_operator_log_stream,
)
from cover.paths import MODEL_PATH as DEFAULT_MODEL, RESULTS_DIR  # noqa: E402
from cover.risk_verify import OnlineFalsePositiveRisk  # noqa: E402
from cover.rl_sac import OBS_KEY, make_rlpd_uniform_iter, new_sac_learner as new_learner  # noqa: E402
from cover.usb_perception import USBScorer  # noqa: E402
from cover.visual_features import DINOv2VideoFeatures  # noqa: E402
from run_multitask_benchmark import (  # noqa: E402
    eval_held_out_task,
    generate_task_demos,
    make_schedule,
    rollout_episode,
    score_task_video,
)

DEFAULT_TASKS = ["usb_insertion", "place_in_bin"]
DEFAULT_SEEDS = [19, 23, 29, 31, 37]
ARMS = ("raw_vlm", "log_direct_only", "cover_v3_passive", "cover_v3_preserve_passive")


def run_task_seed(
    task: str,
    seed: int,
    ew,
    evw,
    scorer: USBScorer,
    embed: DINOv2VideoFeatures,
    *,
    poison_episodes: int = 20,
    recovery_episodes: int = 45,
    log_neg_rate: float = 0.30,
    log_pos_rate: float = 0.15,
    delay_min: int = 1,
    delay_max: int = 4,
) -> dict[str, dict]:
    """Run poisoned Phase 1 once, then fork all 4 arms on the exact same replay & operator-log schedule."""
    spec = TASK_SPECS[task]
    n_upd = spec["updates"]
    total_episodes = poison_episodes + recovery_episodes
    sched = make_schedule(seed, total_episodes)
    demos, pos_clips = generate_task_demos(task, ew, seed)
    anchor_scores = [score_task_video(scorer, clip, spec["instruction"]) for clip in pos_clips]
    anchor_feats = np.stack([embed(clip) for clip in pos_clips])
    raw_thr = float(np.nextafter(min(anchor_scores), -np.inf))

    demo_base = ReplayBuffer(capacity=len(demos) + 64, device="cpu", use_drq=False)
    replay_base = ReplayBuffer(capacity=20000, device="cpu", use_drq=False)
    for tr in demos:
        demo_base.add(*tr)
        replay_base.add(*tr)

    policy_base, learner_base = new_learner(
        spec["state_dim"],
        spec["action_dim"],
        seed,
        discount=spec["discount"],
        temperature_init=spec["temp_init"],
        target_entropy=spec["target_entropy"],
    )
    base_batches = make_rlpd_uniform_iter(demo_base, replay_base, np.random.default_rng(seed), batch_size=64)

    # Phase 1: Shared poisoned raw_vlm rollout under unified horizon early-stop
    poison_transitions: list[tuple] = []
    poison_meta: list[dict] = []
    past_truth_base: list[int] = []
    for ep in range(1, poison_episodes + 1):
        trans, info, video, _ = rollout_episode(
            task, ew, sched[ep - 1], policy_base, mode="stochastic", early_stop="horizon", capture=True
        )
        with torch.random.fork_rng(devices=[]):
            score = score_task_video(scorer, video, spec["instruction"])
            feat = embed(video)
        truth = int(info["is_success"])
        issued = int(score > raw_thr)

        start_idx = replay_base.position
        for i, (st, act_t, nst, _, _) in enumerate(trans):
            last = i == len(trans) - 1
            rew = float(issued if last else 0.0)
            done = bool(last and issued >= 1)
            trunc = bool(last and not done)
            tr = (st, act_t, rew, nst, done, trunc)
            replay_base.add(*tr)
            poison_transitions.append(tr)
        end_idx = replay_base.position - 1

        poison_meta.append({
            "ep_id": ep,
            "start_idx": start_idx,
            "end_idx": end_idx,
            "feat": feat,
            "score": float(score),
            "issued": float(issued),
            "truth": truth,
        })
        past_truth_base.append(truth)
        for _ in range(n_upd):
            learner_base.update(base_batches)

    # Shared historical operator-log events (delivered across recovery episodes 1..10, zero active popups)
    raw_hist_events = generate_operator_log_stream(
        past_truth_base,
        mode="intervention_biased",
        rate=log_neg_rate,
        pos_rate=log_pos_rate,
        delay_min=delay_min,
        delay_max=delay_max,
        seed=seed * 73 + 11,
    )
    hist_events = [
        OperatorLogEvent(
            arrive_step=poison_episodes + 1 + ((ev.arrive_step - 1) % 10),
            target_ep_id=ev.target_ep_id,
            label=ev.label,
            source=ev.source,
        )
        for ev in raw_hist_events
    ]

    # Shared deterministic trigger & delay table for new recovery episodes (zero active popups)
    rec_rng = np.random.default_rng(seed * 97 + 3)
    rec_triggers = {
        ep: (
            float(rec_rng.random()),
            int(rec_rng.integers(delay_min, delay_max + 1)) if delay_max > delay_min else int(delay_min),
        )
        for ep in range(poison_episodes + 1, total_episodes + 1)
    }

    dmat = np.maximum(0.0, 1.0 - anchor_feats @ anchor_feats.T)
    np.fill_diagonal(dmat, np.inf)
    radius = float(np.median(dmat.min(axis=1)) / 2.0)

    snap_torch = torch.random.get_rng_state()
    snap_np = np.random.get_state()
    arm_results: dict[str, dict] = {}

    for arm in ARMS:
        torch.random.set_rng_state(snap_torch)
        np.random.set_state(snap_np)
        t0 = time.perf_counter()

        learner = deepcopy(learner_base)
        policy = learner.policy
        demo_buf = ReplayBuffer(capacity=len(demos) + 64, device="cpu", use_drq=False)
        replay = ReplayBuffer(capacity=20000, device="cpu", use_drq=False)
        for tr in demos:
            demo_buf.add(*tr)
            replay.add(*tr)
        for tr in poison_transitions:
            replay.add(*tr)

        verifier = risk = purifier = None
        preserve_tp = arm == "cover_v3_preserve_passive"
        if arm in ("cover_v3_passive", "cover_v3_preserve_passive"):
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
            risk = OnlineFalsePositiveRisk(raw_thr, target=0.05, step=0.1, audit_floor=0.10, fn_step=0.10)
            purifier = ConformalPurifier(
                verifier, replay_capacity=20000, alpha=0.05, unlearn_passes=2, unlearn_weight=1.0, seed=seed
            )
            for pm in poison_meta:
                purifier.remember_trajectory(
                    pm["ep_id"],
                    pm["start_idx"],
                    pm["end_idx"],
                    pm["feat"],
                    pm["score"] > raw_thr,
                    None,
                    pm["issued"],
                )
            batches = (
                purifier.sample_batch(replay, demo_buf, batch_size=64, obs_key=OBS_KEY, use_epistemic_weights=True)
                for _ in iter(int, 1)
            )
        else:
            batches = make_rlpd_uniform_iter(demo_buf, replay, np.random.default_rng(seed + 100), batch_size=64)

        tracker = FPDetectionTracker()
        traj_end_indices: list[int] = []
        past_truth: list[int] = []
        for pm in poison_meta:
            traj_end_indices.append(pm["end_idx"])
            past_truth.append(pm["truth"])
            tracker.record_issue(pm["ep_id"], pm["ep_id"], pm["truth"], pm["issued"])

        events_by_step: dict[int, list[OperatorLogEvent]] = defaultdict(list)
        for ev in hist_events:
            events_by_step[ev.arrive_step].append(ev)

        eval_curve = {}
        revoked_tot = restored_tot = 0
        for ep in range(poison_episodes + 1, total_episodes + 1):
            trans, info, video, _ = rollout_episode(
                task, ew, sched[ep - 1], policy, mode="stochastic", early_stop="horizon", capture=True
            )
            truth = int(info["is_success"])
            with torch.random.fork_rng(devices=[]):
                score = score_task_video(scorer, video, spec["instruction"])
                feat = embed(video)

            if verifier is None:
                issued = int(score > raw_thr)
            elif verifier.head.alphas is not None and verifier.n_neg >= 3:
                mean, std, nov = verifier.head.predict(feat)
                q_conf = purifier.conformal_threshold()
                nov_thr = verifier.effective_novelty_threshold()
                strict_pos = (mean - verifier.lcb_beta * std) > q_conf and nov <= nov_thr
                if preserve_tp:
                    consensus_pos = (
                        (verifier.n_neg >= 5)
                        and (score > risk.threshold)
                        and (mean > max(q_conf, 0.15))
                        and ((mean - 0.5 * std) > 0.0)
                        and (nov <= 1.35 * nov_thr)
                    )
                    issued = int(strict_pos or consensus_pos)
                else:
                    issued = int(strict_pos)
            else:
                issued, _, _ = verifier.propose(feat, score, risk.threshold)

            start_idx = replay.position
            for i, (st, act_t, nst, _, _) in enumerate(trans):
                last = i == len(trans) - 1
                rew = float(issued if last else 0.0)
                done = bool(last and issued >= 1)
                trunc = bool(last and not done)
                replay.add(st, act_t, rew, nst, done, trunc)
            end_idx = replay.position - 1

            traj_end_indices.append(end_idx)
            past_truth.append(truth)
            if purifier is not None:
                purifier.remember_trajectory(ep, start_idx, end_idx, feat, score > risk.threshold, None, float(issued))
            tracker.record_issue(ep, ep, truth, float(issued))

            # Schedule passive operator log for this new recovery episode (zero popups)
            u_draw, d_draw = rec_triggers[ep]
            p_trig = log_neg_rate if truth == 0 else log_pos_rate
            if u_draw < p_trig:
                events_by_step[ep + d_draw].append(
                    OperatorLogEvent(
                        arrive_step=ep + d_draw,
                        target_ep_id=ep,
                        label=truth,
                        source="intervention" if truth == 0 else "qc_sample",
                    )
                )

            arrivals = events_by_step.get(ep, [])
            if arrivals and arm != "raw_vlm":
                before_rewards = {
                    e_id: float(replay.rewards[idx].item()) for e_id, idx in enumerate(traj_end_indices, start=1)
                }
                direct_eps = {ev.target_ep_id for ev in arrivals}
                for ev in arrivals:
                    tracker.record_log_arrival(ep, ev.target_ep_id, ev.label)
                    t_end_idx = traj_end_indices[ev.target_ep_id - 1]
                    if arm == "log_direct_only":
                        replay.rewards[t_end_idx] = float(ev.label)
                    else:
                        rec = purifier.trajectories[t_end_idx]
                        purifier.confirm_history_trajectory(rec, ev.label)

                if purifier is not None:
                    rev, res, _ = purifier.purify_replay(
                        replay,
                        allow_soft_restore=False,
                        queue_mode="reverse",
                        preserve_positive_consensus=preserve_tp,
                    )
                    revoked_tot += rev
                    restored_tot += res

                rev_eps = [
                    e_id
                    for e_id, old_v in before_rewards.items()
                    if old_v >= 0.5 and float(replay.rewards[traj_end_indices[e_id - 1]].item()) < 0.5
                ]
                res_eps = [
                    e_id
                    for e_id, old_v in before_rewards.items()
                    if old_v < 0.5 and float(replay.rewards[traj_end_indices[e_id - 1]].item()) >= 0.5
                ]
                if rev_eps:
                    tracker.record_revocations(ep, rev_eps, direct_ep_ids=direct_eps)
                if res_eps:
                    tracker.record_restorations(ep, res_eps)

            for _ in range(n_upd):
                if purifier is not None and purifier.reverse_stage_queue:
                    learner.update_critic_only(batches)
                else:
                    learner.update(batches)

            if ep in (poison_episodes + 15, poison_episodes + 30, total_episodes):
                ev = eval_held_out_task(task, evw, policy)
                eval_curve[str(ep)] = ev

        final_map = {e_id: float(replay.rewards[idx].item()) for e_id, idx in enumerate(traj_end_indices, start=1)}
        hist_summary = tracker.summary(final_map, ep_ids=range(1, poison_episodes + 1))
        full_summary = tracker.summary(final_map)
        final_ev = eval_curve[str(total_episodes)]
        dt = time.perf_counter() - t0

        arm_results[arm] = {
            "task": task,
            "seed": seed,
            "arm": arm,
            "active_queries": 0,
            "poison_episodes": poison_episodes,
            "recovery_episodes": recovery_episodes,
            "final_eval": int(final_ev),
            "final_eval_rate": float(final_ev / 9.0),
            "eval_curve": eval_curve,
            "revoked_total": int(revoked_tot),
            "restored_total": int(restored_tot),
            "hist_direct_log_events": len(hist_events),
            "hist_issued_fp": hist_summary["total_issued_fp"],
            "hist_direct_log_fp_hits": sum(
                1 for ev in hist_events if ev.label == 0 and tracker.records[ev.target_ep_id].issued_positive
            ),
            "hist_detected_fp_total": hist_summary["detected_fp_total"],
            "hist_detected_fp_direct": hist_summary["detected_fp_direct"],
            "hist_detected_fp_generalized": hist_summary["detected_fp_generalized"],
            "hist_fp_detection_rate": hist_summary["fp_detection_rate"],
            "hist_fp_lag_mean": hist_summary["fp_detection_lag_mean"],
            "hist_fp_lag_median": hist_summary["fp_detection_lag_median"],
            "hist_final_replay_fp": hist_summary["final_replay_fp"],
            "hist_tp_retention_rate": hist_summary["tp_retention_rate"],
            **{f"full_{k}": v for k, v in full_summary.items()},
            "wall_s": dt,
        }
        hr_s = _fmt(hist_summary["fp_detection_rate"], 100.0, "4.1f")
        hl_s = _fmt(hist_summary["fp_detection_lag_mean"], 1.0, ".1f")
        fr_s = _fmt(full_summary["fp_detection_rate"], 100.0, "4.1f")
        print(
            f"  [{arm:25s} {task:13s} seed={seed}] ({dt:4.1f}s) | task={final_ev}/9 ({final_ev/9*100:5.1f}%) | "
            f"histDet={hist_summary['detected_fp_total']}/{hist_summary['total_issued_fp']} "
            f"({hr_s}% lag={hl_s}ep) | fullDet={full_summary['detected_fp_total']}/{full_summary['total_issued_fp']} "
            f"({fr_s}%) rfp={full_summary['final_replay_fp']:2d}",
            flush=True,
        )

    return arm_results


def aggregate_sim_passive(tasks: list[str], seeds: list[int], all_records: dict) -> dict:
    metrics = (
        "final_eval_rate",
        "hist_issued_fp",
        "hist_direct_log_fp_hits",
        "hist_detected_fp_total",
        "hist_detected_fp_direct",
        "hist_detected_fp_generalized",
        "hist_fp_detection_rate",
        "hist_fp_lag_mean",
        "hist_fp_lag_median",
        "hist_final_replay_fp",
        "hist_tp_retention_rate",
        "full_total_issued_fp",
        "full_direct_log_events",
        "full_detected_fp_total",
        "full_fp_detection_rate",
        "full_fp_detection_lag_mean",
        "full_final_replay_fp",
        "full_tp_recall",
        "full_tp_retention_rate",
    )
    seed_set = {str(s) for s in seeds}
    per_task = {}
    overall = {}
    for arm in ARMS:
        ov_vals = {m: [] for m in metrics}
        for task in tasks:
            per_task.setdefault(task, {})
            seed_map = all_records.get(task, {})
            rows = [seed_map[s][arm] for s in sorted(seed_map, key=int) if s in seed_set and arm in seed_map[s]]
            if not rows:
                continue
            d = {"runs": len(rows)}
            for m in metrics:
                vals = [float(r[m]) for r in rows if r.get(m) is not None]
                d[f"{m}_mean"] = float(np.mean(vals)) if vals else None
                d[f"{m}_std"] = float(np.std(vals)) if vals else None
                ov_vals[m].extend(vals)
            per_task[task][arm] = d

        ov = {"runs": len(ov_vals["final_eval_rate"])}
        for m in metrics:
            vals = ov_vals[m]
            ov[f"{m}_mean"] = float(np.mean(vals)) if vals else None
            ov[f"{m}_std"] = float(np.std(vals)) if vals else None
        overall[arm] = ov
    return {"per_task": per_task, "overall_across_tasks": overall}


def _fmt(v: float | None, scale: float = 1.0, fmt: str = ".1f") -> str:
    return "-" if v is None else format(v * scale, fmt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, default=RESULTS_DIR / "passive_feedback", nargs="?")
    parser.add_argument("--tasks", nargs="+", default=DEFAULT_TASKS)
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--poison-episodes", type=int, default=20)
    parser.add_argument("--recovery-episodes", type=int, default=45)
    parser.add_argument("--render-size", type=int, default=128)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    all_records: dict[str, dict] = {}
    for task in args.tasks:
        p = args.output / f"{task}_sim_passive.json"
        if args.resume and p.is_file():
            all_records[task] = json.loads(p.read_text())
        else:
            all_records[task] = {}

    gpu_needed = any(
        any(arm not in all_records[t].get(str(s), {}) for arm in ARMS)
        for t in args.tasks
        for s in args.seeds
    )
    if gpu_needed:
        torch.set_num_threads(2)
        scorer = USBScorer(DEFAULT_MODEL, torch.device("cuda"))
        embed = DINOv2VideoFeatures(device="cuda", pool_mode="spatial")
        try:
            for task in args.tasks:
                with make_task_env(task, render_size=args.render_size) as ew, make_task_env(
                    task, render_size=args.render_size
                ) as evw:
                    for seed in args.seeds:
                        s_key = str(seed)
                        if all(arm in all_records[task].get(s_key, {}) for arm in ARMS):
                            continue
                        print(f"[Passive Logs] Running {task} seed={seed}...", flush=True)
                        res = run_task_seed(
                            task,
                            seed,
                            ew,
                            evw,
                            scorer,
                            embed,
                            poison_episodes=args.poison_episodes,
                            recovery_episodes=args.recovery_episodes,
                        )
                        all_records[task][s_key] = res
                        (args.output / f"{task}_sim_passive.json").write_text(json.dumps(all_records[task], indent=2) + "\n")
        finally:
            del scorer, embed
            torch.cuda.empty_cache()

    agg = aggregate_sim_passive(args.tasks, args.seeds, all_records)
    summary = {
        "tasks": args.tasks,
        "seeds": args.seeds,
        "arms": list(ARMS),
        "poison_episodes": args.poison_episodes,
        "recovery_episodes": args.recovery_episodes,
        **agg,
    }
    out_path = args.output / "sim_passive_summary.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print("\n=== Closed-Loop MuJoCo Popup-Free Operator-Log Summary ===", flush=True)
    for task in args.tasks:
        for arm in ARMS:
            d = agg["per_task"].get(task, {}).get(arm)
            if not d:
                continue
            print(
                f"{task:13s} | {arm:25s} | task={_fmt(d['final_eval_rate_mean'], 100.0)}% | "
                f"histDet={_fmt(d['hist_fp_detection_rate_mean'], 100.0)}% (lag={_fmt(d['hist_fp_lag_mean_mean'])}ep) | "
                f"fullDet={_fmt(d['full_fp_detection_rate_mean'], 100.0)}% (lag={_fmt(d['full_fp_detection_lag_mean_mean'])}ep) | "
                f"rfp={_fmt(d['full_final_replay_fp_mean'])} tpRet={_fmt(d['full_tp_retention_rate_mean'], 100.0)}%",
                flush=True,
            )
    print("\n--- Overall Across Evaluated Tasks ---", flush=True)
    for arm, d in agg["overall_across_tasks"].items():
        if not d.get("runs"):
            continue
        print(
            f"OVERALL (n={d['runs']:2d}) | {arm:25s} | task={_fmt(d['final_eval_rate_mean'], 100.0)}% | "
            f"histDet={_fmt(d['hist_fp_detection_rate_mean'], 100.0)}% (lag={_fmt(d['hist_fp_lag_mean_mean'])}ep) | "
            f"fullDet={_fmt(d['full_fp_detection_rate_mean'], 100.0)}% (lag={_fmt(d['full_fp_detection_lag_mean_mean'])}ep) | "
            f"rfp={_fmt(d['full_final_replay_fp_mean'])} tpRet={_fmt(d['full_tp_retention_rate_mean'], 100.0)}%",
            flush=True,
        )
    print(f"Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
