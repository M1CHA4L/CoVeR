"""Strictly controlled closed-loop MuJoCo ablation: visual novelty vs. OOD-PPL ranking.

Holds reward judgment, episode termination, feedback count (fixed K), and Critic/Actor
update budgets strictly identical across all 5 rankers:
  - random
  - raw_vlm_ppl
  - visual_novelty
  - ood_ppl
  - ood_ppl_fused
"""

import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
EXP_DIR = SCRIPT_DIR.parent
MULTITASK_DIR = EXP_DIR / "multitask_sim"
RM_DIR = EXP_DIR / "rm_progression"
for d in (MULTITASK_DIR, RM_DIR):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))

from eval_rm_progression_sim import build_balanced_probe_set, eval_probe_set  # noqa: E402
from lerobot.rl.buffer import ReplayBuffer  # noqa: E402
from run_multitask_benchmark import (  # noqa: E402
    eval_held_out_task,
    generate_task_demos,
    make_schedule,
    rollout_episode,
    score_task_video,
)

from cover.conformal_purify import ConformalPurifier  # noqa: E402
from cover.envs import TASK_SPECS, make_task_env  # noqa: E402
from cover.online_head_verify import DualSpeedCoVeR  # noqa: E402
from cover.ood_ppl import extract_vlm_logits  # noqa: E402
from cover.paths import MODEL_PATH as DEFAULT_MODEL, RESULTS_DIR  # noqa: E402
from cover.query_rankers import RANKERS, select_next_candidate  # noqa: E402
from cover.rl_sac import OBS_KEY, make_rlpd_uniform_iter, new_sac_learner as new_learner  # noqa: E402
from cover.usb_perception import USBScorer  # noqa: E402
from cover.visual_features import DINOv2VideoFeatures  # noqa: E402

DEFAULT_TASKS = ["usb_insertion", "place_in_bin"]
DEFAULT_SEEDS = [19, 23, 29, 31, 37]


def snapshot_purify_stats(
    verifier: DualSpeedCoVeR,
    purifier: ConformalPurifier,
    poison_meta: list[dict],
    confirmed_map: dict[int, int],
) -> dict:
    """Compute read-only historical FP elimination & TP retention under fixed conformal purification."""
    q_conf = purifier.conformal_threshold()
    nov_thr = verifier.effective_novelty_threshold()
    head_ready = verifier.head.alphas is not None

    pos_items = [pm for pm in poison_meta if pm["raw_rew"] == 1]
    hist_fp_tot = sum(1 for pm in pos_items if pm["truth"] == 0)
    hist_tp_tot = sum(1 for pm in pos_items if pm["truth"] == 1)

    rem_fp = rem_tp = 0
    for pm in pos_items:
        e_i = pm["end_idx"]
        if e_i in confirmed_map:
            new_r = confirmed_map[e_i]
        elif not head_ready:
            new_r = int(pm["raw_rew"])
        else:
            mean, std, nov = verifier.head.predict(pm["feat"])
            pess = mean - verifier.lcb_beta * std
            new_r = 0 if (nov > nov_thr or pess <= q_conf) else int(pm["raw_rew"])
        if new_r >= 1:
            if pm["truth"] == 0:
                rem_fp += 1
            else:
                rem_tp += 1

    fp_elim = hist_fp_tot - rem_fp
    tp_rev = hist_tp_tot - rem_tp
    return {
        "hist_fp_total": int(hist_fp_tot),
        "hist_tp_total": int(hist_tp_tot),
        "hist_fp_eliminated": int(fp_elim),
        "hist_fp_elim_rate": float(fp_elim / hist_fp_tot) if hist_fp_tot > 0 else None,
        "hist_tp_retained": int(rem_tp),
        "hist_tp_revoked": int(tp_rev),
        "hist_tp_retention_rate": float(rem_tp / hist_tp_tot) if hist_tp_tot > 0 else None,
        "q_conf": float(q_conf),
        "nov_thr": float(nov_thr),
    }


def _find_threshold(eval_curve: list[dict], target: int, streak: int) -> dict | None:
    run = 0
    for idx, rec in enumerate(eval_curve):
        if rec["eval"] >= target:
            run += 1
            if run >= streak:
                hit = eval_curve[idx - streak + 1]
                return {"episode": int(hit["episode"]), "rec_episode": int(hit["rec_episode"])}
        else:
            run = 0
    return None


def run_task_seed(
    task: str,
    seed: int,
    ew,
    evw,
    scorer: USBScorer,
    embed: DINOv2VideoFeatures,
    *,
    poison_episodes: int = 25,
    recovery_episodes: int = 45,
    fixed_k: int = 6,
    early_stop_mode: str = "oracle",
    ood_lambda: float = 4.0,
) -> dict[str, dict]:
    """Run shared Phase 1 poisoning once, then fork all 5 rankers on identical state/pool/budget."""
    spec = TASK_SPECS[task]
    n_upd = spec["updates"]
    total_episodes = poison_episodes + recovery_episodes
    sched = make_schedule(seed, total_episodes)

    demos, pos_clips = generate_task_demos(task, ew, seed)
    anchor_scores = [score_task_video(scorer, clip, spec["instruction"]) for clip in pos_clips]
    anchor_feats = np.stack([embed(clip) for clip in pos_clips])
    raw_thr = float(np.nextafter(min(anchor_scores), -np.inf))
    probe = build_balanced_probe_set(task, ew, scorer, embed, seed)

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

    # Phase 1: Shared poisoned rollout phase under unified early-stop
    poison_transitions: list[tuple] = []
    poison_meta: list[dict] = []
    past_truth_base: list[int] = []
    poison_fp = poison_tp = 0

    for ep in range(1, poison_episodes + 1):
        trans, info, video, _ = rollout_episode(
            task, ew, sched[ep - 1], policy_base, mode="stochastic", early_stop=early_stop_mode, capture=True
        )
        with torch.random.fork_rng(devices=[]):
            vlm_res = extract_vlm_logits(scorer, video, spec["instruction"])
            feat = embed(video)
        score = float(vlm_res["score"])
        z_diff = float(vlm_res["z_diff"])
        truth = int(info["is_success"])
        raw_rew = int(score > raw_thr)
        poison_fp += int(raw_rew == 1 and truth == 0)
        poison_tp += int(raw_rew == 1 and truth == 1)

        start_idx = replay_base.position
        for i, (st, act_t, nst, _, _) in enumerate(trans):
            last = i == len(trans) - 1
            rew = float(raw_rew if last else 0.0)
            done = bool(last and raw_rew >= 1)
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
            "score": score,
            "z_diff": z_diff,
            "raw_rew": raw_rew,
            "truth": truth,
        })
        past_truth_base.append(truth)
        for _ in range(n_upd):
            learner_base.update(base_batches)

    pre_eval = eval_held_out_task(task, evw, policy_base)

    base_pool = [pm for pm in poison_meta if pm["raw_rew"] == 1]
    if len(base_pool) < fixed_k:
        extra = [pm for pm in poison_meta if pm["raw_rew"] == 0]
        base_pool.extend(extra[: fixed_k - len(base_pool)])
    eff_k = min(fixed_k, len(base_pool))

    dmat = np.maximum(0.0, 1.0 - anchor_feats @ anchor_feats.T)
    np.fill_diagonal(dmat, np.inf)
    radius = float(np.median(dmat.min(axis=1)) / 2.0)

    print(
        f"[{task} seed={seed} Fork @ ep={poison_episodes}] pre_eval={pre_eval}/9 | "
        f"poison_pos={poison_fp + poison_tp} (FP={poison_fp}, TP={poison_tp}) | pool={len(base_pool)} eff_k={eff_k}",
        flush=True,
    )

    snap_torch = torch.random.get_rng_state()
    snap_np = np.random.get_state()
    arm_results: dict[str, dict] = {}

    for ranker in RANKERS:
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

        purifier = ConformalPurifier(
            verifier, replay_capacity=20000, alpha=0.05, unlearn_passes=2, unlearn_weight=1.0, seed=seed + 100
        )
        for pm in poison_meta:
            purifier.remember_trajectory(
                pm["ep_id"], pm["start_idx"], pm["end_idx"], pm["feat"], pm["raw_rew"] > 0, None, float(pm["raw_rew"])
            )

        remaining = [
            {
                "id": pm["ep_id"],
                "end_idx": pm["end_idx"],
                "feat": pm["feat"],
                "score": pm["score"],
                "z_diff": pm["z_diff"],
                "truth": pm["truth"],
                "raw_rew": pm["raw_rew"],
            }
            for pm in base_pool
        ]
        confirmed_map: dict[int, int] = {}
        rank_rng = np.random.default_rng(seed * 313 + 17)
        direct_fp_cum = direct_tp_cum = 0

        # k = 0 snapshot
        snap0 = snapshot_purify_stats(verifier, purifier, poison_meta, confirmed_map)
        probe0 = eval_probe_set("cover_v3", verifier, purifier, raw_thr, raw_thr, probe)
        confirm_curve = [{
            "k": 0,
            "selected_ep": None,
            "selected_truth": None,
            "direct_fp_hits_cum": 0,
            "direct_tp_hits_cum": 0,
            "direct_fp_hit_rate": None,
            "fp_eliminated_per_confirm": None,
            **snap0,
            **probe0,
        }]

        # Sequential Fixed-K Confirmations
        for k in range(1, eff_k + 1):
            chosen = select_next_candidate(
                ranker, verifier, remaining, threshold=raw_thr, ood_lambda=ood_lambda, rng=rank_rng
            )
            remaining.remove(chosen)
            e_i = chosen["end_idx"]
            truth = int(chosen["truth"])
            raw_r = int(chosen["raw_rew"])
            direct_fp_cum += int(truth == 0)
            direct_tp_cum += int(truth == 1)
            confirmed_map[e_i] = truth

            rec = purifier.trajectories[e_i]
            rec.confirmed_label = truth
            verifier.terminals[e_i].confirmed_label = truth
            verifier.add_label(rec.terminal_feature, truth, hard=(raw_r != truth))

            snap_k = snapshot_purify_stats(verifier, purifier, poison_meta, confirmed_map)
            probe_k = eval_probe_set("cover_v3", verifier, purifier, raw_thr, raw_thr, probe)
            confirm_curve.append({
                "k": k,
                "selected_ep": int(chosen["id"]),
                "selected_truth": truth,
                "direct_fp_hits_cum": direct_fp_cum,
                "direct_tp_hits_cum": direct_tp_cum,
                "direct_fp_hit_rate": float(direct_fp_cum / k),
                "fp_eliminated_per_confirm": float(snap_k["hist_fp_eliminated"] / k),
                **snap_k,
                **probe_k,
            })

        # Apply identical historical replay purification before Phase 2 recovery
        purifier.purify_replay(replay, allow_soft_restore=False, queue_mode="priority", fresh_target=True)
        batches = (
            purifier.sample_batch(replay, demo_buf, batch_size=64, obs_key=OBS_KEY, use_epistemic_weights=True)
            for _ in iter(int, 1)
        )

        # Phase 2: Closed-loop recovery with fixed judgment, fixed termination, fixed C/A budget, zero new queries
        q_conf = purifier.conformal_threshold()
        nov_thr = verifier.effective_novelty_threshold()
        traj_end_indices = [pm["end_idx"] for pm in poison_meta]
        past_truth = list(past_truth_base)
        new_train_full = new_issued_tp = new_issued_fp = 0
        critic_updates = actor_updates = 0
        eval_curve: list[dict] = [{"episode": poison_episodes, "rec_episode": 0, "eval": int(pre_eval), "eval_rate": float(pre_eval / 9.0)}]

        for rec_ep in range(1, recovery_episodes + 1):
            ep = poison_episodes + rec_ep
            trans, info, video, _ = rollout_episode(
                task, ew, sched[ep - 1], policy, mode="stochastic", early_stop=early_stop_mode, capture=True
            )
            truth = int(info["is_success"])
            with torch.random.fork_rng(devices=[]):
                score = score_task_video(scorer, video, spec["instruction"])
                feat = embed(video)

            if verifier.head.alphas is not None and verifier.n_neg >= 3:
                mean, std, nov = verifier.head.predict(feat)
                issued = int((mean - verifier.lcb_beta * std) > q_conf and nov <= nov_thr)
            else:
                issued = int(verifier.propose(feat, score, raw_thr)[0])

            for i, (st, act_t, nst, _, _) in enumerate(trans):
                last = i == len(trans) - 1
                rew = float(issued if last else 0.0)
                done = bool(last and issued >= 1)
                trunc = bool(last and not done)
                replay.add(st, act_t, rew, nst, done, trunc)

            traj_end_indices.append(replay.position - 1)
            past_truth.append(truth)
            new_train_full += truth
            new_issued_tp += int(issued == 1 and truth == 1)
            new_issued_fp += int(issued == 1 and truth == 0)

            for _ in range(n_upd):
                learner.update(batches)
                critic_updates += 1
                actor_updates += 1

            if rec_ep % 3 == 0 or rec_ep == recovery_episodes:
                ev = eval_held_out_task(task, evw, policy)
                eval_curve.append({"episode": ep, "rec_episode": rec_ep, "eval": int(ev), "eval_rate": float(ev / 9.0)})

        rewards = np.array([float(replay.rewards[idx].item()) for idx in traj_end_indices])
        neg_vec = 1.0 - np.asarray(past_truth, dtype=np.float64)
        final_rfp = int((rewards >= 0.5) @ neg_vec)

        rec_only = eval_curve[1:]
        first_7 = _find_threshold(rec_only, 7, streak=1)
        stable_7 = _find_threshold(rec_only, 7, streak=2)
        first_8 = _find_threshold(rec_only, 8, streak=1)
        stable_8 = _find_threshold(rec_only, 8, streak=2)
        if first_8 is not None:
            after_f8 = [r["eval"] for r in rec_only if r["rec_episode"] >= first_8["rec_episode"]]
            post_f8_hold = float(np.mean([1.0 if x >= 8 else 0.0 for x in after_f8]))
        else:
            post_f8_hold = None

        auc = float(np.mean([r["eval_rate"] for r in rec_only]))
        last3_mean = float(np.mean([r["eval_rate"] for r in rec_only[-3:]]))
        best_rate = float(max(r["eval_rate"] for r in rec_only))
        final_ev = rec_only[-1]["eval"]
        final_k = confirm_curve[-1]
        dt = time.perf_counter() - t0

        arm_results[ranker] = {
            "task": task,
            "seed": seed,
            "ranker": ranker,
            "eff_k": eff_k,
            "queries_total": eff_k,
            "critic_updates_total": critic_updates,
            "actor_updates_total": actor_updates,
            "pre_eval": int(pre_eval),
            "pre_eval_rate": float(pre_eval / 9.0),
            "final_eval": int(final_ev),
            "final_eval_rate": float(final_ev / 9.0),
            "best_eval_rate": best_rate,
            "last3_eval_rate": last3_mean,
            "recovery_auc": auc,
            "solved_first_7of9": first_7 is not None,
            "solved_stable_7of9": stable_7 is not None,
            "solved_first_8of9": first_8 is not None,
            "solved_stable_8of9": stable_8 is not None,
            "post_first8_hold_rate": post_f8_hold,
            "new_train_full": new_train_full,
            "new_issued_tp": new_issued_tp,
            "new_issued_fp": new_issued_fp,
            "new_tp_recall": float(new_issued_tp / new_train_full) if new_train_full > 0 else None,
            "final_replay_fp": final_rfp,
            "direct_fp_hits": final_k["direct_fp_hits_cum"],
            "direct_fp_hit_rate": final_k["direct_fp_hit_rate"],
            "hist_fp_eliminated": final_k["hist_fp_eliminated"],
            "fp_eliminated_per_confirm": final_k["fp_eliminated_per_confirm"],
            "hist_fp_elim_rate": final_k["hist_fp_elim_rate"],
            "hist_tp_retention_rate": final_k["hist_tp_retention_rate"],
            "probe_acc_final": final_k["probe_acc"],
            "probe_tp_recall_final": final_k["probe_tp_recall"],
            "probe_fp_rate_final": final_k["probe_fp_rate"],
            "confirm_curve": confirm_curve,
            "eval_curve": eval_curve,
            "wall_s": dt,
        }
        elim_s = f"{final_k['hist_fp_elim_rate']*100:5.1f}%" if final_k["hist_fp_elim_rate"] is not None else "  -  "
        tpret_s = f"{final_k['hist_tp_retention_rate']*100:5.1f}%" if final_k["hist_tp_retention_rate"] is not None else "  -  "
        print(
            f"  [{ranker:14s}] ({dt:4.1f}s) | dirFP={final_k['direct_fp_hits_cum']}/{eff_k} "
            f"elimFP={final_k['hist_fp_eliminated']}/{final_k['hist_fp_total']} ({elim_s}, {final_k['fp_eliminated_per_confirm']:.2f}/conf) "
            f"tpRet={tpret_s} | probeAcc={final_k['probe_acc']*100:4.1f}% | "
            f"eval: {pre_eval}/9->{final_ev}/9 (last3={last3_mean*100:4.1f}% auc={auc:.3f}) rfp={final_rfp:2d}",
            flush=True,
        )

    assert len({r["eff_k"] for r in arm_results.values()}) == 1
    assert len({r["queries_total"] for r in arm_results.values()}) == 1
    assert len({r["critic_updates_total"] for r in arm_results.values()}) == 1
    assert len({r["actor_updates_total"] for r in arm_results.values()}) == 1
    return arm_results


def aggregate_sim_ranking(tasks: list[str], seeds: list[int], all_records: dict, fixed_k: int) -> dict:
    seed_set = {str(s) for s in seeds}
    per_task = {}
    scalar_metrics = (
        "pre_eval_rate",
        "final_eval_rate",
        "best_eval_rate",
        "last3_eval_rate",
        "recovery_auc",
        "solved_first_7of9",
        "solved_stable_7of9",
        "solved_first_8of9",
        "solved_stable_8of9",
        "post_first8_hold_rate",
        "direct_fp_hits",
        "direct_fp_hit_rate",
        "hist_fp_eliminated",
        "fp_eliminated_per_confirm",
        "hist_fp_elim_rate",
        "hist_tp_retention_rate",
        "probe_acc_final",
        "probe_tp_recall_final",
        "probe_fp_rate_final",
        "new_tp_recall",
        "new_issued_fp",
        "final_replay_fp",
    )
    confirm_metrics = (
        "direct_fp_hits_cum",
        "direct_fp_hit_rate",
        "hist_fp_eliminated",
        "fp_eliminated_per_confirm",
        "hist_fp_elim_rate",
        "hist_tp_retention_rate",
        "probe_acc",
        "probe_f1",
        "probe_fp_rate",
        "probe_tp_recall",
        "probe_auroc",
    )

    for task in tasks:
        per_task[task] = {}
        seed_map = all_records.get(task, {})
        for ranker in RANKERS:
            rows = [seed_map[s][ranker] for s in sorted(seed_map, key=int) if s in seed_set and ranker in seed_map[s]]
            if not rows:
                continue
            d = {"runs": len(rows)}
            for m in scalar_metrics:
                vals = [float(r[m]) for r in rows if r.get(m) is not None]
                d[f"{m}_mean"] = float(np.mean(vals)) if vals else None
                d[f"{m}_std"] = float(np.std(vals)) if vals else None

            c_curve = []
            for k in range(fixed_k + 1):
                pts = [r["confirm_curve"][k] for r in rows if k < len(r["confirm_curve"])]
                if not pts:
                    continue
                ck = {"k": k}
                for m in confirm_metrics:
                    vals = [float(p[m]) for p in pts if p.get(m) is not None]
                    ck[f"{m}_mean"] = float(np.mean(vals)) if vals else None
                    ck[f"{m}_std"] = float(np.std(vals)) if vals else None
                c_curve.append(ck)
            d["confirm_curve"] = c_curve

            n_ev = len(rows[0]["eval_curve"])
            e_curve = []
            for idx in range(n_ev):
                ep = rows[0]["eval_curve"][idx]["episode"]
                rec_ep = rows[0]["eval_curve"][idx]["rec_episode"]
                vals = [float(r["eval_curve"][idx]["eval_rate"]) for r in rows]
                e_curve.append({
                    "episode": ep,
                    "rec_episode": rec_ep,
                    "eval_rate_mean": float(np.mean(vals)),
                    "eval_rate_std": float(np.std(vals)),
                })
            d["eval_curve"] = e_curve
            per_task[task][ranker] = d
    return per_task


def _fmt(v: float | None, scale: float = 1.0, fmt: str = ".1f") -> str:
    return "-" if v is None else format(v * scale, fmt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, default=RESULTS_DIR / "ranking_ablation", nargs="?")
    parser.add_argument("--tasks", nargs="+", default=DEFAULT_TASKS)
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--poison-episodes", type=int, default=25)
    parser.add_argument("--recovery-episodes", type=int, default=45)
    parser.add_argument("--fixed-k", type=int, default=6)
    parser.add_argument("--early-stop-mode", choices=("oracle", "horizon"), default="oracle")
    parser.add_argument("--ood-lambda", type=float, default=4.0)
    parser.add_argument("--render-size", type=int, default=128)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    all_records: dict[str, dict] = {}
    for task in args.tasks:
        p = args.output / f"{task}_sim_ranking.json"
        if args.resume and p.is_file():
            all_records[task] = json.loads(p.read_text())
        else:
            all_records[task] = {}

    gpu_needed = any(
        any(ranker not in all_records[t].get(str(s), {}) for ranker in RANKERS)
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
                        if all(ranker in all_records[task].get(s_key, {}) for ranker in RANKERS):
                            continue
                        res = run_task_seed(
                            task,
                            seed,
                            ew,
                            evw,
                            scorer,
                            embed,
                            poison_episodes=args.poison_episodes,
                            recovery_episodes=args.recovery_episodes,
                            fixed_k=args.fixed_k,
                            early_stop_mode=args.early_stop_mode,
                            ood_lambda=args.ood_lambda,
                        )
                        all_records[task][s_key] = res
                        (args.output / f"{task}_sim_ranking.json").write_text(json.dumps(all_records[task], indent=2) + "\n")
        finally:
            del scorer, embed
            torch.cuda.empty_cache()

    per_task = aggregate_sim_ranking(args.tasks, args.seeds, all_records, args.fixed_k)
    summary = {
        "tasks": args.tasks,
        "seeds": args.seeds,
        "rankers": list(RANKERS),
        "poison_episodes": args.poison_episodes,
        "recovery_episodes": args.recovery_episodes,
        "fixed_k": args.fixed_k,
        "early_stop_mode": args.early_stop_mode,
        "ood_lambda": args.ood_lambda,
        "per_task": per_task,
    }
    out_path = args.output / "sim_ranking_summary.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print("\n=== Controlled Closed-Loop Ranking Ablation Summary (Fixed Judgment, Termination & K) ===", flush=True)
    for task in args.tasks:
        print(f"\n[{task}]", flush=True)
        for ranker in RANKERS:
            d = per_task[task].get(ranker)
            if not d:
                continue
            print(
                f"  {ranker:14s} | dirFP={_fmt(d['direct_fp_hits_mean'],1,'.1f')} ({_fmt(d['direct_fp_hit_rate_mean'],100)}%) | "
                f"elimFP={_fmt(d['hist_fp_eliminated_mean'])} ({_fmt(d['fp_eliminated_per_confirm_mean'],1,'.2f')}/conf, "
                f"{_fmt(d['hist_fp_elim_rate_mean'],100)}%) | tpRet={_fmt(d['hist_tp_retention_rate_mean'],100)}% | "
                f"probeAcc={_fmt(d['probe_acc_final_mean'],100)}% probeTPR={_fmt(d['probe_tp_recall_final_mean'],100)}% | "
                f"eval: {_fmt(d['pre_eval_rate_mean'],100)}%->{_fmt(d['final_eval_rate_mean'],100)}% "
                f"(last3={_fmt(d['last3_eval_rate_mean'],100)}% auc={_fmt(d['recovery_auc_mean'],1,'.3f')} "
                f"s7={_fmt(d['solved_stable_7of9_mean'],100)}%) rfp={_fmt(d['final_replay_fp_mean'])}",
                flush=True,
            )
    print(f"\nSaved {out_path}", flush=True)


if __name__ == "__main__":
    main()
