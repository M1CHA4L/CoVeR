"""Closed-loop 2+4 two-stage flip-likely selection + visual novelty ranking ablation on place_in_bin.

Fixed 2+4 budget and timing across all 4 paired arms (checkpoints at rec_ep=9, 18, 27, 36):
  - b2_4_pos_first: baseline Phase-2 active-positive-first (issued==1 priority)
  - b2_4_fn_first:  stage-1 suspected-FN filter (lcb > max(q_conf, pos_margin), nov <= 2*nov_thr) -> novelty
  - b2_4_flip_alt:  balanced 2-FN (rec_ep=9,27) + 2-FP (rec_ep=18,36) flip-likely filter -> novelty
  - b2_4_flip_critic: balanced 2-FN + 2-FP with Critic-Q (>0.50) refinement inside suspected-FN -> novelty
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

from eval_rm_progression_sim import build_balanced_probe_set  # noqa: E402
from lerobot.rl.buffer import ReplayBuffer  # noqa: E402
from run_multitask_benchmark import (  # noqa: E402
    eval_held_out_task,
    generate_task_demos,
    make_schedule,
    rollout_episode,
    score_task_video,
)
from run_phase2_budget_split import (  # noqa: E402
    DEFAULT_P2_CHECKPOINTS,
    DEFAULT_SEEDS,
    _extra4_metrics,
    _head_predict_binary,
    _window_stats,
    summarize_phase2_split,
)
from run_place_in_bin_k_sweep import _fmt, eval_probe_unified  # noqa: E402
from run_ranking_ablation_sim import _find_threshold, snapshot_purify_stats  # noqa: E402

from cover.conformal_purify import ConformalPurifier  # noqa: E402
from cover.envs import TASK_SPECS, make_task_env  # noqa: E402
from cover.online_head_verify import DualSpeedCoVeR  # noqa: E402
from cover.paths import MODEL_PATH as DEFAULT_MODEL, RESULTS_DIR  # noqa: E402
from cover.query_rankers import select_next_candidate  # noqa: E402
from cover.rl_sac import OBS_KEY, make_rlpd_uniform_iter, new_sac_learner as new_learner  # noqa: E402
from cover.usb_perception import USBScorer  # noqa: E402
from cover.visual_features import DINOv2VideoFeatures  # noqa: E402

ARM_SPECS: tuple[tuple[str, int, str], ...] = (
    ("b2_4_pos_first", 2, "pos_first"),
    ("b2_4_fn_first", 2, "fn_first"),
    ("b2_4_flip_alt", 2, "flip_alt"),
    ("b2_4_flip_critic", 2, "flip_critic"),
)
DEFAULT_ARMS = [spec[0] for spec in ARM_SPECS]


def select_phase2_flip_candidate(
    mode: str,
    verifier: DualSpeedCoVeR,
    p2_candidates: list[dict],
    *,
    q_conf: float,
    nov_thr: float,
    threshold: float,
    step_idx: int,
    pos_margin: float = 0.30,
    nov_band_mult: float = 2.0,
    critic_q_thr: float = 0.50,
) -> tuple[dict, str]:
    """Two-stage Phase-2 selection: flip-likely Stage-1 filter followed by visual_novelty ranking."""
    unconfirmed = [c for c in p2_candidates if not c.get("confirmed", False)]
    if not unconfirmed:
        raise ValueError("No unconfirmed Phase-2 candidates available")

    susp_fp_strict: list[dict] = []
    susp_fp_all: list[dict] = []
    susp_fn_q: list[dict] = []
    susp_fn: list[dict] = []
    susp_fn_broad: list[dict] = []
    raw_pos: list[dict] = []

    fn_lcb_thr = max(float(q_conf), float(pos_margin))
    band_hi = float(nov_band_mult) * float(nov_thr)
    broad_hi = 2.5 * float(nov_thr)
    head_ready = verifier.head.alphas is not None

    for c in unconfirmed:
        mean, std, nov = verifier.head.predict(c["feat"])
        lcb = mean - verifier.lcb_beta * std
        head_pos = int(lcb > q_conf and nov <= nov_thr) if head_ready else int(float(c["score"]) > threshold)
        cur_pos = bool(head_pos == 1 or int(c.get("cur_replay_pos", c.get("issued", 0))) == 1)
        raw_r = int(c.get("raw_rew", 0))
        q_term = float(c.get("q_term", 0.0))

        if raw_r == 1:
            raw_pos.append(c)

        if cur_pos:
            susp_fp_all.append(c)
            if lcb <= pos_margin or raw_r == 0 or nov > 0.7 * nov_thr:
                susp_fp_strict.append(c)
        else:
            if lcb > fn_lcb_thr and nov <= band_hi:
                susp_fn.append(c)
                if q_term > critic_q_thr:
                    susp_fn_q.append(c)
            if (lcb > q_conf and nov <= broad_hi) or (mean > 0.0 and nov <= broad_hi):
                susp_fn_broad.append(c)

    if mode == "pos_first":
        tiers = [
            ("issued_pos", [c for c in unconfirmed if int(c.get("issued", 0)) == 1]),
            ("raw_pos", raw_pos),
            ("all", unconfirmed),
        ]
    elif mode == "fn_first":
        tiers = [
            ("susp_fn", susp_fn),
            ("susp_fn_broad", susp_fn_broad),
            ("susp_fp_strict", susp_fp_strict),
            ("susp_fp_all", susp_fp_all),
            ("raw_pos", raw_pos),
            ("all", unconfirmed),
        ]
    elif mode == "flip_alt":
        if step_idx % 2 == 0:
            tiers = [
                ("susp_fn", susp_fn),
                ("susp_fn_broad", susp_fn_broad),
                ("susp_fp_strict", susp_fp_strict),
                ("susp_fp_all", susp_fp_all),
                ("raw_pos", raw_pos),
                ("all", unconfirmed),
            ]
        else:
            tiers = [
                ("susp_fp_strict", susp_fp_strict),
                ("susp_fp_all", susp_fp_all),
                ("susp_fn", susp_fn),
                ("susp_fn_broad", susp_fn_broad),
                ("raw_pos", raw_pos),
                ("all", unconfirmed),
            ]
    elif mode == "flip_critic":
        if step_idx % 2 == 0:
            tiers = [
                ("susp_fn_q", susp_fn_q),
                ("susp_fn", susp_fn),
                ("susp_fn_broad", susp_fn_broad),
                ("susp_fp_strict", susp_fp_strict),
                ("susp_fp_all", susp_fp_all),
                ("raw_pos", raw_pos),
                ("all", unconfirmed),
            ]
        else:
            tiers = [
                ("susp_fp_strict", susp_fp_strict),
                ("susp_fp_all", susp_fp_all),
                ("susp_fn_q", susp_fn_q),
                ("susp_fn", susp_fn),
                ("susp_fn_broad", susp_fn_broad),
                ("raw_pos", raw_pos),
                ("all", unconfirmed),
            ]
    else:
        raise ValueError(f"Unsupported Phase-2 selection mode: {mode}")

    for tier_name, pool in tiers:
        if pool:
            chosen = select_next_candidate("visual_novelty", verifier, pool, threshold=threshold)
            return chosen, tier_name
    raise RuntimeError("Unreachable: unconfirmed pool was non-empty")


def run_seed(
    task: str,
    seed: int,
    ew,
    evw,
    scorer: USBScorer,
    embed: DINOv2VideoFeatures,
    *,
    poison_episodes: int = 25,
    recovery_episodes: int = 45,
    p2_checkpoints: tuple[int, ...] = DEFAULT_P2_CHECKPOINTS,
    early_stop_mode: str = "oracle",
) -> dict[str, dict]:
    """Run shared Phase-1 checkpoint once, then compare 4 fixed 2+4 Phase-2 selection arms."""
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
    if len(base_pool) < 2:
        extra = [pm for pm in poison_meta if pm["raw_rew"] == 0]
        base_pool.extend(extra[: 2 - len(base_pool)])
    assert len(base_pool) >= 2

    dmat = np.maximum(0.0, 1.0 - anchor_feats @ anchor_feats.T)
    np.fill_diagonal(dmat, np.inf)
    radius = float(np.median(dmat.min(axis=1)) / 2.0)

    print(
        f"[{task} seed={seed} Fork @ ep={poison_episodes}] pre_eval={pre_eval}/9 | "
        f"poison_pos={poison_fp + poison_tp} (FP={poison_fp}, TP={poison_tp}) | raw_pos_pool={n_pos_pool}",
        flush=True,
    )

    snap_torch = torch.random.get_rng_state()
    snap_np = np.random.get_state()
    arm_results: dict[str, dict] = {}
    first2_ref: list[int] | None = None

    for arm_name, n_p1, p2_mode in ARM_SPECS:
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
        selected_p1_eps: list[int] = []

        for _ in range(n_p1):
            chosen = select_next_candidate("visual_novelty", verifier, remaining, threshold=raw_thr)
            remaining.remove(chosen)
            selected_p1_eps.append(int(chosen["id"]))
            e_i = int(chosen["end_idx"])
            truth = int(chosen["truth"])
            raw_r = int(chosen["raw_rew"])
            confirmed_map[e_i] = truth
            rec = purifier.trajectories[e_i]
            rec.confirmed_label = truth
            verifier.terminals[e_i].confirmed_label = truth
            verifier.add_label(rec.terminal_feature, truth, hard=(raw_r != truth))

        assert len(selected_p1_eps) == 2
        if first2_ref is None:
            first2_ref = list(selected_p1_eps)
        else:
            assert selected_p1_eps == first2_ref, (
                f"First-2 Phase-1 confirmations diverged for {arm_name}: {selected_p1_eps} vs {first2_ref}"
            )

        init_snap = snapshot_purify_stats(verifier, purifier, poison_meta, confirmed_map)
        init_probe = eval_probe_unified(verifier, purifier, raw_thr, probe)

        purifier.purify_replay(replay, allow_soft_restore=False, queue_mode="priority", fresh_target=True)
        batches = (
            purifier.sample_batch(replay, demo_buf, batch_size=64, obs_key=OBS_KEY, use_epistemic_weights=True)
            for _ in iter(int, 1)
        )

        head_activated = verifier.head.alphas is not None
        q_conf = purifier.conformal_threshold() if head_activated else 0.15
        nov_thr = verifier.effective_novelty_threshold()

        traj_end_indices = [pm["end_idx"] for pm in poison_meta]
        past_truth = list(past_truth_base)
        p2_candidates: list[dict] = []
        p2_records: list[dict] = []
        p2_truth_by_end: dict[int, int] = {}
        selected_p2_eps: list[int] = []
        extra4_confirm_log: list[dict] = []
        p2_revoked_fp = p2_revoked_tp = p2_restored_tp = 0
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

            issued, _ = _head_predict_binary(verifier, feat, q_conf, nov_thr, float(score), raw_thr)
            with torch.no_grad():
                q_term = float(
                    learner._critic_forward(trans[-1][0], trans[-1][1], use_target=True).min(dim=0).values.item()
                )

            start_idx = replay.position
            for i, (st, act_t, nst, _, _) in enumerate(trans):
                last = i == len(trans) - 1
                rew = float(issued if last else 0.0)
                done = bool(last and issued >= 1)
                trunc = bool(last and not done)
                replay.add(st, act_t, rew, nst, done, trunc)
            end_idx = replay.position - 1

            purifier.remember_trajectory(ep, start_idx, end_idx, feat, score > raw_thr, None, float(issued))

            traj_end_indices.append(end_idx)
            past_truth.append(truth)
            p2_truth_by_end[end_idx] = truth
            p2_records.append({"rec_ep": rec_ep, "truth": truth, "issued": issued})
            p2_candidates.append({
                "id": ep,
                "rec_ep": rec_ep,
                "end_idx": end_idx,
                "feat": feat,
                "score": float(score),
                "z_diff": 0.0,
                "truth": truth,
                "raw_rew": int(score > raw_thr),
                "issued": issued,
                "cur_replay_pos": issued,
                "q_term": q_term,
                "confirmed": False,
            })
            new_train_full += truth
            new_issued_tp += int(issued == 1 and truth == 1)
            new_issued_fp += int(issued == 1 and truth == 0)

            if rec_ep in p2_checkpoints:
                for cand in p2_candidates:
                    cand["cur_replay_pos"] = int(float(replay.rewards[cand["end_idx"]].item()) >= 0.5)

                chosen, tier_name = select_phase2_flip_candidate(
                    p2_mode,
                    verifier,
                    p2_candidates,
                    q_conf=float(q_conf),
                    nov_thr=float(nov_thr),
                    threshold=raw_thr,
                    step_idx=len(selected_p2_eps),
                )
                chosen["confirmed"] = True
                selected_p2_eps.append(int(chosen["id"]))
                assert int(chosen["id"]) > poison_episodes

                head_pred_b, nov_b = _head_predict_binary(
                    verifier, chosen["feat"], q_conf, nov_thr, float(chosen["score"]), raw_thr
                )
                extra4_confirm_log.append({
                    "phase": 2,
                    "ep": int(chosen["id"]),
                    "rec_ep": int(chosen["rec_ep"]),
                    "checkpoint_rec_ep": rec_ep,
                    "selection_tier": tier_name,
                    "truth": int(chosen["truth"]),
                    "issued_before": int(chosen["issued"]),
                    "head_pred_before": head_pred_b,
                    "novelty_before": nov_b,
                    "q_term": float(chosen["q_term"]),
                    "q_conf_before": float(q_conf),
                    "nov_thr_before": float(nov_thr),
                })

                e_i = int(chosen["end_idx"])
                c_truth = int(chosen["truth"])
                old_r_before = float(replay.rewards[e_i].item())
                rec = purifier.trajectories[e_i]
                rec.confirmed_label = c_truth
                verifier.terminals[e_i].confirmed_label = c_truth
                verifier.add_label(rec.terminal_feature, c_truth, hard=(int(chosen["issued"]) != c_truth))

                purifier.purify_replay(replay, allow_soft_restore=False, queue_mode="priority", fresh_target=True)
                new_r_after = float(replay.rewards[e_i].item())
                if c_truth == 1 and old_r_before < 0.5 and new_r_after >= 0.5:
                    p2_restored_tp += 1
                for r_end in purifier.last_revoked_end_indices:
                    if r_end in p2_truth_by_end:
                        if p2_truth_by_end[r_end] == 0:
                            p2_revoked_fp += 1
                        else:
                            p2_revoked_tp += 1

                head_activated = verifier.head.alphas is not None
                q_conf = purifier.conformal_threshold() if head_activated else 0.15
                nov_thr = verifier.effective_novelty_threshold()

            for _ in range(n_upd):
                learner.update(batches)
                critic_updates += 1
                actor_updates += 1

            if rec_ep % 3 == 0 or rec_ep == recovery_episodes:
                ev = eval_held_out_task(task, evw, policy)
                eval_curve.append({"episode": ep, "rec_episode": rec_ep, "eval": int(ev), "eval_rate": float(ev / 9.0)})

        total_confirms = len(selected_p1_eps) + len(selected_p2_eps)
        assert total_confirms == 6, f"{arm_name} confirms={total_confirms} != 6"

        final_probe = eval_probe_unified(verifier, purifier, raw_thr, probe)

        rewards = np.array([float(replay.rewards[idx].item()) for idx in traj_end_indices])
        truth_vec = np.asarray(past_truth, dtype=np.float64)
        neg_vec = 1.0 - truth_vec
        final_rfp = int((rewards >= 0.5) @ neg_vec)
        final_rtp = int((rewards >= 0.5) @ truth_vec)
        tot_true_pos = int(truth_vec.sum())

        late9_fp, late9_fp_rate, late9_tpr = _window_stats(p2_records, 9)
        late36_fp, late36_fp_rate, late36_tpr = _window_stats(p2_records, 36)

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
        last5_mean = float(np.mean([r["eval_rate"] for r in rec_only[-5:]]))
        best_rate = float(max(r["eval_rate"] for r in rec_only))
        final_ev = rec_only[-1]["eval"]
        new_neg = recovery_episodes - new_train_full
        dt = time.perf_counter() - t0

        e4_stats = _extra4_metrics(extra4_confirm_log)
        arm_results[arm_name] = {
            "task": task,
            "seed": seed,
            "arm": arm_name,
            "n_p1": n_p1,
            "n_p2": len(selected_p2_eps),
            "p2_mode": p2_mode,
            "total_confirmations": total_confirms,
            "first2_eps": list(selected_p1_eps),
            "selected_p1_eps": selected_p1_eps,
            "selected_p2_eps": selected_p2_eps,
            "head_activated": int(head_activated),
            "critic_updates_total": critic_updates,
            "actor_updates_total": actor_updates,
            "hist_fp_total": init_snap["hist_fp_total"],
            "hist_fp_eliminated": init_snap["hist_fp_eliminated"],
            "hist_fp_elim_rate": init_snap["hist_fp_elim_rate"],
            "hist_tp_retention_rate": init_snap["hist_tp_retention_rate"],
            **{f"init_{k}": v for k, v in init_probe.items()},
            **{f"final_{k}": v for k, v in final_probe.items()},
            **e4_stats,
            "extra4_confirm_log": extra4_confirm_log,
            "new_train_full": new_train_full,
            "new_issued_tp": new_issued_tp,
            "new_issued_fp": new_issued_fp,
            "new_issued_fp_rate": float(new_issued_fp / new_neg) if new_neg > 0 else None,
            "new_tp_recall": float(new_issued_tp / new_train_full) if new_train_full > 0 else None,
            "late9_issued_fp": late9_fp,
            "late9_issued_fp_rate": late9_fp_rate,
            "late9_tp_recall": late9_tpr,
            "late36_issued_fp": late36_fp,
            "late36_issued_fp_rate": late36_fp_rate,
            "late36_tp_recall": late36_tpr,
            "p2_revoked_fp": p2_revoked_fp,
            "p2_revoked_tp": p2_revoked_tp,
            "p2_restored_tp": p2_restored_tp,
            "final_replay_fp": final_rfp,
            "final_replay_tp": final_rtp,
            "final_replay_tp_recall": float(final_rtp / tot_true_pos) if tot_true_pos > 0 else None,
            "pre_eval": int(pre_eval),
            "pre_eval_rate": float(pre_eval / 9.0),
            "final_eval": int(final_ev),
            "final_eval_rate": float(final_ev / 9.0),
            "last3_eval_rate": last3_mean,
            "last5_eval_rate": last5_mean,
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

        print(
            f"  [{arm_name:15s}] ({dt:4.1f}s) e4(FP={e4_stats['extra4_fp_hits']}/4,"
            f"hErr={e4_stats['extra4_head_error_hits']}[hFP={e4_stats['extra4_head_fp_caught']},hFN={e4_stats['extra4_head_fn_caught']}],"
            f"resTP={p2_restored_tp}) | newFP={new_issued_fp:2d} rfp={final_rfp:2d} "
            f"newTPR={_fmt(arm_results[arm_name]['new_tp_recall'],100)}% rTPR={_fmt(arm_results[arm_name]['final_replay_tp_recall'],100)}% | "
            f"eval:{pre_eval}/9->{final_ev}/9 last3={last3_mean*100:4.1f}% last5={last5_mean*100:4.1f}% "
            f"s7={int(stable_7 is not None)} s8={int(stable_8 is not None)}",
            flush=True,
        )

    expected_upd = recovery_episodes * n_upd
    assert all(r["critic_updates_total"] == expected_upd and r["actor_updates_total"] == expected_upd for r in arm_results.values())
    return arm_results


def summarize_phase2_flip(runs_by_seed: dict[str, dict], seeds: list[int], arms: list[str] | None = None) -> dict:
    """Aggregate paired seed records, reusing `summarize_phase2_split` and adding `p2_restored_tp`."""
    arm_list = list(arms) if arms is not None else list(DEFAULT_ARMS)
    out = summarize_phase2_split(runs_by_seed, seeds, arms=arm_list)
    seed_set = {str(s) for s in seeds}
    for arm in arm_list:
        if arm not in out:
            continue
        rows = [runs_by_seed[s][arm] for s in sorted(runs_by_seed, key=int) if s in seed_set and arm in runs_by_seed[s]]
        vals = [float(r["p2_restored_tp"]) for r in rows if r.get("p2_restored_tp") is not None]
        out[arm]["p2_restored_tp_mean"] = float(np.mean(vals)) if vals else None
        out[arm]["p2_restored_tp_std"] = float(np.std(vals)) if vals else None
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, default=RESULTS_DIR / "place_in_bin_flip_select", nargs="?")
    parser.add_argument("--task", default="place_in_bin")
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--poison-episodes", type=int, default=25)
    parser.add_argument("--recovery-episodes", type=int, default=45)
    parser.add_argument("--p2-checkpoints", nargs="+", type=int, default=list(DEFAULT_P2_CHECKPOINTS))
    parser.add_argument("--early-stop-mode", choices=("oracle", "horizon"), default="oracle")
    parser.add_argument("--render-size", type=int, default=128)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    runs_path = args.output / "phase2_flip_runs.json"
    runs_by_seed: dict[str, dict] = json.loads(runs_path.read_text()) if (args.resume and runs_path.is_file()) else {}

    gpu_needed = any(any(a not in runs_by_seed.get(str(s), {}) for a in DEFAULT_ARMS) for s in args.seeds)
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
                    if all(a in runs_by_seed.get(s_key, {}) for a in DEFAULT_ARMS):
                        continue
                    res = run_seed(
                        args.task,
                        seed,
                        ew,
                        evw,
                        scorer,
                        embed,
                        poison_episodes=args.poison_episodes,
                        recovery_episodes=args.recovery_episodes,
                        p2_checkpoints=tuple(args.p2_checkpoints),
                        early_stop_mode=args.early_stop_mode,
                    )
                    runs_by_seed[s_key] = res
                    runs_path.write_text(json.dumps(runs_by_seed, indent=2) + "\n")
        finally:
            del scorer, embed
            torch.cuda.empty_cache()

    agg = summarize_phase2_flip(runs_by_seed, args.seeds)
    summary = {
        "task": args.task,
        "seeds": args.seeds,
        "arms": DEFAULT_ARMS,
        "poison_episodes": args.poison_episodes,
        "recovery_episodes": args.recovery_episodes,
        "p2_checkpoints": list(args.p2_checkpoints),
        "early_stop_mode": args.early_stop_mode,
        "aggregate": agg,
    }
    out_path = args.output / "summary.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(f"\n=== {args.task} 2+4 Two-Stage Flip-Likely Selection Summary ({len(args.seeds)} Seeds) ===", flush=True)
    for arm in DEFAULT_ARMS:
        d = agg.get(arm)
        if not d:
            continue
        print(
            f"  {arm:16s} | e4(FP={_fmt(d['extra4_fp_hits_mean'])},hErr={_fmt(d['extra4_head_error_hits_mean'])}"
            f"[FP={_fmt(d['extra4_head_fp_caught_mean'])},FN={_fmt(d['extra4_head_fn_caught_mean'])},resTP={_fmt(d['p2_restored_tp_mean'])},nov={_fmt(d['extra4_mean_novelty_mean'],1,'.3f')}]) | "
            f"newFP={_fmt(d['new_issued_fp_mean'])} rfp={_fmt(d['final_replay_fp_mean'])} "
            f"newTPR={_fmt(d['new_tp_recall_mean'],100)}% l36TPR={_fmt(d['late36_tp_recall_mean'],100)}% rTPR={_fmt(d['final_replay_tp_recall_mean'],100)}% | "
            f"last3={_fmt(d['last3_eval_rate_mean'],100)}% last5={_fmt(d['last5_eval_rate_mean'],100)}% "
            f"s7={_fmt(d['solved_stable_7of9_mean'],100,'.0f')}% s8={_fmt(d['solved_stable_8of9_mean'],100,'.0f')}% "
            f"post7={_fmt(d['post_first7_mean_eval_rate_mean'],100)}% pAcc={_fmt(d['final_probe_acc_mean'],100)}%",
            flush=True,
        )
    print(f"Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
