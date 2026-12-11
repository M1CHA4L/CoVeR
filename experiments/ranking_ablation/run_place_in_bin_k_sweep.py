"""Closed-loop K=0/1/2/6 confirmation sweep on place_in_bin: Random vs. Visual Novelty.

Starts from the exact same Phase-1 poisoned checkpoint per seed and holds reward judgment
(head.alphas is not None -> conformal LCB + novelty; else raw_vlm), termination (oracle),
and Phase-2 update budget strictly identical across all K in {0, 1, 2, 6}.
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
PPL_DIR = EXP_DIR / "ppl_ablation"
for d in (SCRIPT_DIR, MULTITASK_DIR, RM_DIR, PPL_DIR):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))

from eval_offline_ppl_all13 import compute_auroc  # noqa: E402
from eval_rm_progression_sim import build_balanced_probe_set  # noqa: E402
from lerobot.rl.buffer import ReplayBuffer  # noqa: E402
from run_multitask_benchmark import (  # noqa: E402
    eval_held_out_task,
    generate_task_demos,
    make_schedule,
    rollout_episode,
    score_task_video,
)
from run_ranking_ablation_sim import _find_threshold, snapshot_purify_stats  # noqa: E402

from cover.conformal_purify import ConformalPurifier  # noqa: E402
from cover.envs import TASK_SPECS, make_task_env  # noqa: E402
from cover.online_head_verify import DualSpeedCoVeR  # noqa: E402
from cover.paths import MODEL_PATH as DEFAULT_MODEL, RESULTS_DIR  # noqa: E402
from cover.query_rankers import select_next_candidate  # noqa: E402
from cover.rl_sac import OBS_KEY, make_rlpd_uniform_iter, new_sac_learner as new_learner  # noqa: E402
from cover.usb_perception import USBScorer  # noqa: E402
from cover.visual_features import DINOv2VideoFeatures  # noqa: E402

DEFAULT_SEEDS = [19, 23, 29, 31, 37, 41, 43, 47, 53, 59]
DEFAULT_KS = [0, 1, 2, 6]


def arm_order_for_ks(ks: list[int]) -> list[str]:
    arms = []
    for k in sorted(ks):
        if k == 0:
            arms.append("k0_none")
        else:
            arms.append(f"k{k}_random")
            arms.append(f"k{k}_visual_novelty")
    return arms


def eval_probe_unified(
    verifier: DualSpeedCoVeR,
    purifier: ConformalPurifier,
    raw_thr: float,
    probe: dict,
) -> dict:
    """Evaluate fixed 40-clip probe set with the exact unified Phase-2 reward rule (no n_neg>=3 gate)."""
    feats = probe["feats"]
    scores = probe["scores"]
    truth = probe["truth"].astype(bool)
    n = len(truth)
    preds = np.zeros(n, dtype=bool)
    cont_scores = np.empty(n, dtype=np.float64)

    head_ready = verifier.head.alphas is not None
    if head_ready:
        q_conf = purifier.conformal_threshold()
        nov_thr = verifier.effective_novelty_threshold()
        for i in range(n):
            mean, std, nov = verifier.head.predict(feats[i])
            preds[i] = bool((mean - verifier.lcb_beta * std) > q_conf and nov <= nov_thr)
            cont_scores[i] = mean
    else:
        preds[:] = scores > raw_thr
        cont_scores[:] = scores

    tp = int(np.count_nonzero(preds & truth))
    fp = int(np.count_nonzero(preds & ~truth))
    fn = int(np.count_nonzero(~preds & truth))
    n_pos = int(truth.sum())
    n_neg = int((~truth).sum())
    acc = float((preds == truth).mean())
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-9, prec + rec) if tp > 0 else 0.0
    return {
        "probe_acc": acc,
        "probe_f1": float(f1),
        "probe_fp_rate": float(fp / n_neg) if n_neg > 0 else None,
        "probe_tp_recall": float(tp / n_pos) if n_pos > 0 else None,
        "probe_auroc": compute_auroc(cont_scores, truth),
    }


def run_seed(
    task: str,
    seed: int,
    ew,
    evw,
    scorer: USBScorer,
    embed: DINOv2VideoFeatures,
    *,
    ks: list[int],
    poison_episodes: int = 25,
    recovery_episodes: int = 45,
    early_stop_mode: str = "oracle",
) -> dict[str, dict]:
    """Run shared Phase-1 poisoning once, then fork K=0/1/2/6 arms (random vs. visual_novelty)."""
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

    # Phase 1: Shared poisoned rollout phase under unified oracle early-stop
    poison_transitions: list[tuple] = []
    poison_meta: list[dict] = []
    past_truth_base: list[int] = []
    poison_fp = poison_tp = 0

    for ep in range(1, poison_episodes + 1):
        trans, info, video, _ = rollout_episode(
            task, ew, sched[ep - 1], policy_base, mode="stochastic", early_stop=early_stop_mode, capture=True
        )
        with torch.random.fork_rng(devices=[]):
            score = score_task_video(scorer, video, spec["instruction"])
            feat = embed(video)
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
            "score": float(score),
            "z_diff": 0.0,
            "raw_rew": raw_rew,
            "truth": truth,
        })
        past_truth_base.append(truth)
        for _ in range(n_upd):
            learner_base.update(base_batches)

    pre_eval = eval_held_out_task(task, evw, policy_base)

    base_pool = [pm for pm in poison_meta if pm["raw_rew"] == 1]
    n_pos_pool = len(base_pool)
    max_k = max(ks)
    if len(base_pool) < max_k:
        extra = [pm for pm in poison_meta if pm["raw_rew"] == 0]
        base_pool.extend(extra[: max_k - len(base_pool)])
    assert len(base_pool) >= max_k, f"Not enough trajectories for K={max_k}"

    dmat = np.maximum(0.0, 1.0 - anchor_feats @ anchor_feats.T)
    np.fill_diagonal(dmat, np.inf)
    radius = float(np.median(dmat.min(axis=1)) / 2.0)

    print(
        f"[{task} seed={seed} Fork @ ep={poison_episodes}] pre_eval={pre_eval}/9 | "
        f"poison_pos={poison_fp + poison_tp} (FP={poison_fp}, TP={poison_tp}) | raw_pos_pool={n_pos_pool}",
        flush=True,
    )

    arm_specs: list[tuple[str, int, str]] = []
    for k in sorted(ks):
        if k == 0:
            arm_specs.append(("k0_none", 0, "none"))
        else:
            arm_specs.append((f"k{k}_random", k, "random"))
            arm_specs.append((f"k{k}_visual_novelty", k, "visual_novelty"))

    snap_torch = torch.random.get_rng_state()
    snap_np = np.random.get_state()
    arm_results: dict[str, dict] = {}
    prefix_history: dict[str, list[int]] = {}

    for arm_name, k_val, ranker in arm_specs:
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
        selected_eps: list[int] = []

        for _ in range(k_val):
            chosen = select_next_candidate(
                ranker, verifier, remaining, threshold=raw_thr, ood_lambda=4.0, rng=rank_rng
            )
            remaining.remove(chosen)
            selected_eps.append(int(chosen["id"]))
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

        if ranker != "none":
            prev = prefix_history.get(ranker)
            if prev is not None:
                assert selected_eps[: len(prev)] == prev, f"Nested prefix mismatch for {ranker}: {selected_eps} vs {prev}"
            prefix_history[ranker] = list(selected_eps)

        snap_k = snapshot_purify_stats(verifier, purifier, poison_meta, confirmed_map)
        probe_k = eval_probe_unified(verifier, purifier, raw_thr, probe)

        if k_val > 0:
            purifier.purify_replay(replay, allow_soft_restore=False, queue_mode="priority", fresh_target=True)
            batches = (
                purifier.sample_batch(replay, demo_buf, batch_size=64, obs_key=OBS_KEY, use_epistemic_weights=True)
                for _ in iter(int, 1)
            )
        else:
            batches = make_rlpd_uniform_iter(demo_buf, replay, np.random.default_rng(seed + 100), batch_size=64)

        # Phase 2: Closed-loop recovery with strictly unified reward judgment, termination, and budget
        head_activated = verifier.head.alphas is not None
        q_conf = purifier.conformal_threshold() if head_activated else None
        nov_thr = verifier.effective_novelty_threshold()

        traj_end_indices = [pm["end_idx"] for pm in poison_meta]
        past_truth = list(past_truth_base)
        new_train_full = new_issued_tp = new_issued_fp = 0
        critic_updates = actor_updates = 0
        eval_curve: list[dict] = [
            {"episode": poison_episodes, "rec_episode": 0, "eval": int(pre_eval), "eval_rate": float(pre_eval / 9.0)}
        ]

        for rec_ep in range(1, recovery_episodes + 1):
            ep = poison_episodes + rec_ep
            trans, info, video, _ = rollout_episode(
                task, ew, sched[ep - 1], policy, mode="stochastic", early_stop=early_stop_mode, capture=True
            )
            truth = int(info["is_success"])
            with torch.random.fork_rng(devices=[]):
                score = score_task_video(scorer, video, spec["instruction"])
                feat = embed(video)

            if head_activated:
                mean, std, nov = verifier.head.predict(feat)
                issued = int((mean - verifier.lcb_beta * std) > q_conf and nov <= nov_thr)
            else:
                issued = int(score > raw_thr)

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
        truth_vec = np.asarray(past_truth, dtype=np.float64)
        neg_vec = 1.0 - truth_vec
        final_rfp = int((rewards >= 0.5) @ neg_vec)
        final_rtp = int((rewards >= 0.5) @ truth_vec)
        tot_true_pos = int(truth_vec.sum())

        rec_only = eval_curve[1:]
        first_7 = _find_threshold(rec_only, 7, streak=1)
        stable_7 = _find_threshold(rec_only, 7, streak=2)
        stable_8 = _find_threshold(rec_only, 8, streak=2)
        if first_7 is not None:
            after_f7 = [r["eval"] for r in rec_only if r["rec_episode"] >= first_7["rec_episode"]]
            post_f7_mean = float(np.mean(after_f7) / 9.0)
            post_f7_hold = float(np.mean([1.0 if x >= 7 else 0.0 for x in after_f7]))
        else:
            post_f7_mean = None
            post_f7_hold = None

        auc = float(np.mean([r["eval_rate"] for r in rec_only]))
        last3_mean = float(np.mean([r["eval_rate"] for r in rec_only[-3:]]))
        best_rate = float(max(r["eval_rate"] for r in rec_only))
        final_ev = rec_only[-1]["eval"]
        new_neg = recovery_episodes - new_train_full
        dt = time.perf_counter() - t0

        arm_results[arm_name] = {
            "task": task,
            "seed": seed,
            "arm": arm_name,
            "k": k_val,
            "ranker": ranker,
            "selected_eps": selected_eps,
            "raw_pos_pool_size": n_pos_pool,
            "head_activated": int(head_activated),
            "critic_updates_total": critic_updates,
            "actor_updates_total": actor_updates,
            "direct_fp_hits": int(direct_fp_cum),
            "direct_tp_hits": int(direct_tp_cum),
            "direct_fp_hit_rate": float(direct_fp_cum / k_val) if k_val > 0 else None,
            "hist_fp_total": snap_k["hist_fp_total"],
            "hist_fp_eliminated": snap_k["hist_fp_eliminated"],
            "fp_eliminated_per_confirm": float(snap_k["hist_fp_eliminated"] / k_val) if k_val > 0 else None,
            "hist_fp_elim_rate": snap_k["hist_fp_elim_rate"],
            "hist_tp_retained": snap_k["hist_tp_retained"],
            "hist_tp_revoked": snap_k["hist_tp_revoked"],
            "hist_tp_retention_rate": snap_k["hist_tp_retention_rate"],
            **probe_k,
            "new_train_full": new_train_full,
            "new_issued_tp": new_issued_tp,
            "new_issued_fp": new_issued_fp,
            "new_issued_fp_rate": float(new_issued_fp / new_neg) if new_neg > 0 else None,
            "new_tp_recall": float(new_issued_tp / new_train_full) if new_train_full > 0 else None,
            "final_replay_fp": final_rfp,
            "final_replay_tp": final_rtp,
            "final_replay_tp_recall": float(final_rtp / tot_true_pos) if tot_true_pos > 0 else None,
            "pre_eval": int(pre_eval),
            "pre_eval_rate": float(pre_eval / 9.0),
            "final_eval": int(final_ev),
            "final_eval_rate": float(final_ev / 9.0),
            "last3_eval_rate": last3_mean,
            "best_eval_rate": best_rate,
            "recovery_auc": auc,
            "solved_first_7of9": first_7 is not None,
            "solved_stable_7of9": stable_7 is not None,
            "solved_stable_8of9": stable_8 is not None,
            "post_first7_mean_eval_rate": post_f7_mean,
            "post_first7_hold_rate": post_f7_hold,
            "eval_curve": eval_curve,
            "wall_s": dt,
        }
        elim_s = f"{snap_k['hist_fp_elim_rate']*100:5.1f}%" if snap_k["hist_fp_elim_rate"] is not None else "  -  "
        tpret_s = f"{snap_k['hist_tp_retention_rate']*100:5.1f}%" if snap_k["hist_tp_retention_rate"] is not None else "  -  "
        print(
            f"  [{arm_name:18s}] ({dt:4.1f}s) act={int(head_activated)} dirFP={direct_fp_cum}/{k_val} "
            f"elim={snap_k['hist_fp_eliminated']}/{snap_k['hist_fp_total']}({elim_s}) tpRet={tpret_s} | "
            f"newFP={new_issued_fp:2d} rfp={final_rfp:2d} | eval:{pre_eval}/9->{final_ev}/9 "
            f"(last3={last3_mean*100:4.1f}% auc={auc:.3f} s7={int(stable_7 is not None)})",
            flush=True,
        )

    expected_upd = recovery_episodes * n_upd
    assert all(r["critic_updates_total"] == expected_upd and r["actor_updates_total"] == expected_upd for r in arm_results.values())
    return arm_results


def aggregate_runs(runs_by_seed: dict[str, dict], seeds: list[int], ks: list[int]) -> dict:
    seed_set = {str(s) for s in seeds}
    arms = arm_order_for_ks(ks)
    metrics = (
        "head_activated",
        "direct_fp_hits",
        "direct_fp_hit_rate",
        "hist_fp_eliminated",
        "fp_eliminated_per_confirm",
        "hist_fp_elim_rate",
        "hist_tp_retained",
        "hist_tp_revoked",
        "hist_tp_retention_rate",
        "probe_acc",
        "probe_f1",
        "probe_fp_rate",
        "probe_tp_recall",
        "probe_auroc",
        "new_train_full",
        "new_issued_fp",
        "new_issued_fp_rate",
        "new_tp_recall",
        "final_replay_fp",
        "final_replay_tp_recall",
        "pre_eval_rate",
        "final_eval_rate",
        "last3_eval_rate",
        "best_eval_rate",
        "recovery_auc",
        "solved_first_7of9",
        "solved_stable_7of9",
        "solved_stable_8of9",
        "post_first7_mean_eval_rate",
        "post_first7_hold_rate",
    )

    out = {}
    for arm in arms:
        rows = [runs_by_seed[s][arm] for s in sorted(runs_by_seed, key=int) if s in seed_set and arm in runs_by_seed[s]]
        if not rows:
            continue
        d = {"runs": len(rows), "k": int(rows[0]["k"]), "ranker": rows[0]["ranker"]}
        for m in metrics:
            vals = [float(r[m]) for r in rows if r.get(m) is not None]
            d[f"{m}_mean"] = float(np.mean(vals)) if vals else None
            d[f"{m}_std"] = float(np.std(vals)) if vals else None

        n_ev = len(rows[0]["eval_curve"])
        e_curve = []
        for idx in range(n_ev):
            vals = [float(r["eval_curve"][idx]["eval_rate"]) for r in rows]
            e_curve.append({
                "episode": rows[0]["eval_curve"][idx]["episode"],
                "rec_episode": rows[0]["eval_curve"][idx]["rec_episode"],
                "eval_rate_mean": float(np.mean(vals)),
                "eval_rate_std": float(np.std(vals)),
            })
        d["eval_curve"] = e_curve
        out[arm] = d
    return out


def _fmt(v: float | None, scale: float = 1.0, fmt: str = ".1f") -> str:
    return "-" if v is None else format(v * scale, fmt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, default=RESULTS_DIR / "place_in_bin_k_sweep", nargs="?")
    parser.add_argument("--task", default="place_in_bin")
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--ks", nargs="+", type=int, default=DEFAULT_KS)
    parser.add_argument("--poison-episodes", type=int, default=25)
    parser.add_argument("--recovery-episodes", type=int, default=45)
    parser.add_argument("--early-stop-mode", choices=("oracle", "horizon"), default="oracle")
    parser.add_argument("--render-size", type=int, default=128)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    runs_path = args.output / f"{args.task}_k_sweep_runs.json"
    runs_by_seed: dict[str, dict] = json.loads(runs_path.read_text()) if (args.resume and runs_path.is_file()) else {}

    expected_arms = arm_order_for_ks(args.ks)
    gpu_needed = any(any(a not in runs_by_seed.get(str(s), {}) for a in expected_arms) for s in args.seeds)
    if gpu_needed:
        torch.set_num_threads(2)
        scorer = USBScorer(DEFAULT_MODEL, torch.device("cuda"))
        embed = DINOv2VideoFeatures(device="cuda", pool_mode="spatial")
        try:
            with make_task_env(args.task, render_size=args.render_size) as ew, make_task_env(
                args.task, render_size=args.render_size
            ) as evw:
                for seed in args.seeds:
                    s_key = str(seed)
                    if all(a in runs_by_seed.get(s_key, {}) for a in expected_arms):
                        continue
                    res = run_seed(
                        args.task,
                        seed,
                        ew,
                        evw,
                        scorer,
                        embed,
                        ks=args.ks,
                        poison_episodes=args.poison_episodes,
                        recovery_episodes=args.recovery_episodes,
                        early_stop_mode=args.early_stop_mode,
                    )
                    runs_by_seed[s_key] = res
                    runs_path.write_text(json.dumps(runs_by_seed, indent=2) + "\n")
        finally:
            del scorer, embed
            torch.cuda.empty_cache()

    agg = aggregate_runs(runs_by_seed, args.seeds, args.ks)
    summary = {
        "task": args.task,
        "seeds": args.seeds,
        "ks": sorted(args.ks),
        "arms": expected_arms,
        "poison_episodes": args.poison_episodes,
        "recovery_episodes": args.recovery_episodes,
        "early_stop_mode": args.early_stop_mode,
        "aggregate": agg,
    }
    out_path = args.output / "summary.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(f"\n=== {args.task} K=0/1/2/6 Closed-Loop Sweep ({len(args.seeds)} Seeds) ===", flush=True)
    for arm in expected_arms:
        d = agg.get(arm)
        if not d:
            continue
        print(
            f"  {arm:18s} | act={_fmt(d['head_activated_mean'],100,'.0f')}% | "
            f"dirFP={_fmt(d['direct_fp_hits_mean'])} ({_fmt(d['direct_fp_hit_rate_mean'],100)}%) | "
            f"elimFP={_fmt(d['hist_fp_eliminated_mean'])} ({_fmt(d['hist_fp_elim_rate_mean'],100)}%) | "
            f"tpRet={_fmt(d['hist_tp_retention_rate_mean'],100)}% newTPR={_fmt(d['new_tp_recall_mean'],100)}% | "
            f"newFP={_fmt(d['new_issued_fp_mean'])} rfp={_fmt(d['final_replay_fp_mean'])} | "
            f"eval:{_fmt(d['pre_eval_rate_mean'],100)}%->{_fmt(d['final_eval_rate_mean'],100)}% "
            f"last3={_fmt(d['last3_eval_rate_mean'],100)}% auc={_fmt(d['recovery_auc_mean'],1,'.3f')} "
            f"s7={_fmt(d['solved_stable_7of9_mean'],100,'.0f')}% post7={_fmt(d['post_first7_mean_eval_rate_mean'],100)}%",
            flush=True,
        )
    print(f"Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
