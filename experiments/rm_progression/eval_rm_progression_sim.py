"""Closed-loop MuJoCo evaluation of reward-model accuracy progression over training time."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
EXP_DIR = SCRIPT_DIR.parent
MULTITASK_DIR = EXP_DIR / "multitask_sim"
PPL_DIR = EXP_DIR / "ppl_ablation"
for d in (MULTITASK_DIR, PPL_DIR):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))

from eval_offline_ppl_all13 import compute_auroc  # noqa: E402
from lerobot.rl.buffer import ReplayBuffer  # noqa: E402
from run_multitask_benchmark import (  # noqa: E402
    eval_held_out_task,
    generate_task_demos,
    make_schedule,
    rollout_episode,
    score_task_video,
)

from cover.conformal_purify import ConformalPurifier  # noqa: E402
from cover.envs import EVAL_SEEDS, TASK_SPECS, expert_action, make_task_env, two_view_frame  # noqa: E402
from cover.online_head_verify import DualSpeedCoVeR  # noqa: E402
from cover.ood_ppl import OODPerplexityGate, extract_vlm_logits  # noqa: E402
from cover.paths import MODEL_PATH as DEFAULT_MODEL, RESULTS_DIR  # noqa: E402
from cover.risk_verify import OnlineFalsePositiveRisk  # noqa: E402
from cover.rl_sac import OBS_KEY, make_rlpd_uniform_iter, new_sac_learner as new_learner  # noqa: E402
from cover.usb_perception import USBScorer  # noqa: E402
from cover.visual_features import DINOv2VideoFeatures  # noqa: E402

DEFAULT_TASKS = ["usb_insertion", "pick_cube", "place_in_bin"]
DEFAULT_SEEDS = [19, 23, 29, 31, 37]
ARMS = ("raw_vlm", "cover_v3", "cover_v3_preserve", "ood_ppl_fused_dyn")


def _rollout_probe_clip(task: str, ew, reset_seed: int, rng: np.random.Generator, *, kind: str, stop_step: int | None):
    """Roll out one deterministic/perturbed clip for the fixed balanced probe set."""
    spec = TASK_SPECS[task]
    h = spec["horizon"]
    _, info = ew.reset(seed=reset_seed)
    frames = [two_view_frame(task, ew)]
    for t in range(1, h + 1):
        if kind == "expert":
            act = expert_action(task, info, t, rng)
        elif kind == "noisy_expert":
            base = expert_action(task, info, t, rng)
            act = np.clip(base + rng.normal(0.0, 0.70, size=spec["action_dim"]), -1.0, 1.0).astype(np.float32)
        else:
            act = rng.uniform(-1.0, 1.0, size=spec["action_dim"]).astype(np.float32)
        _, _, _, _, info = ew.step(act)
        if t % 6 == 0 or t == h or bool(info["is_success"]) or (stop_step is not None and t >= stop_step):
            frames.append(two_view_frame(task, ew))
        if kind == "expert" and info["is_success"]:
            break
        if stop_step is not None and t >= stop_step:
            break
    return np.stack(frames), bool(info["is_success"])


def build_balanced_probe_set(
    task: str,
    ew,
    scorer: USBScorer,
    embed: DINOv2VideoFeatures,
    seed: int,
    *,
    n_pos: int = 20,
    n_neg: int = 20,
) -> dict:
    """Build a fixed zero-drift 40-clip balanced probe set (20 true successes + 20 failures/near-misses)."""
    spec = TASK_SPECS[task]
    h = spec["horizon"]
    rng = np.random.default_rng(seed + 55_555)
    cand_seeds = [*EVAL_SEEDS, *range(201, 420)]
    pos_clips, neg_clips = [], []

    for i, s in enumerate(cand_seeds):
        if len(pos_clips) >= n_pos:
            break
        clip, succ = _rollout_probe_clip(task, ew, int(s), rng, kind="expert", stop_step=None)
        if succ:
            pos_clips.append(clip)
        if i > 120 and len(pos_clips) >= n_pos:
            break

    neg_target_nearmiss = n_neg // 2
    for i, s in enumerate(cand_seeds):
        if len(neg_clips) >= n_neg:
            break
        if len(neg_clips) < neg_target_nearmiss:
            # Realistic near-miss: expert halted before completion or noisy expert
            stop_at = int(rng.integers(max(4, h // 3), max(5, h - 3)))
            clip, succ = _rollout_probe_clip(task, ew, int(s) + 1000, rng, kind="expert", stop_step=stop_at)
            if succ:
                clip, succ = _rollout_probe_clip(task, ew, int(s) + 2000, rng, kind="noisy_expert", stop_step=None)
        else:
            kind = "noisy_expert" if (i % 2 == 0) else "random"
            clip, succ = _rollout_probe_clip(task, ew, int(s) + 3000, rng, kind=kind, stop_step=None)
        if not succ:
            neg_clips.append(clip)

    if len(pos_clips) < n_pos or len(neg_clips) < n_neg:
        raise RuntimeError(f"Probe collection incomplete for {task} seed={seed}: pos={len(pos_clips)}, neg={len(neg_clips)}")

    all_clips = pos_clips[:n_pos] + neg_clips[:n_neg]
    truth = np.array([1] * n_pos + [0] * n_neg, dtype=np.int64)
    feats = np.stack([embed(c) for c in all_clips])
    scores = np.empty(len(all_clips), dtype=np.float64)
    z_diff = np.empty(len(all_clips), dtype=np.float64)
    with torch.random.fork_rng(devices=[]):
        for i, c in enumerate(all_clips):
            res = extract_vlm_logits(scorer, c, spec["instruction"])
            scores[i] = res["score"]
            z_diff[i] = res["z_diff"]
    return {"feats": feats, "scores": scores, "z_diff": z_diff, "truth": truth}


def eval_probe_set(
    arm: str,
    verifier: DualSpeedCoVeR | None,
    purifier: ConformalPurifier | None,
    risk_thr: float,
    raw_thr: float,
    probe: dict,
) -> dict:
    """Evaluate pure autonomous reward-model predictions on the fixed 40-clip probe set (pure CPU math)."""
    feats = probe["feats"]
    scores = probe["scores"]
    truth = probe["truth"].astype(bool)
    n = len(truth)
    preds = np.zeros(n, dtype=bool)
    cont_scores = np.empty(n, dtype=np.float64)

    if arm == "raw_vlm":
        preds[:] = scores > raw_thr
        cont_scores[:] = scores
    else:
        assert verifier is not None and purifier is not None
        head_ready = verifier.head.alphas is not None
        use_conformal = head_ready and verifier.n_neg >= 3
        q_conf = purifier.conformal_threshold() if use_conformal else 0.15
        nov_thr = verifier.effective_novelty_threshold()
        preserve_tp = arm == "cover_v3_preserve"
        for i in range(n):
            mean, std, nov = verifier.head.predict(feats[i])
            cont_scores[i] = mean if head_ready else scores[i]
            if arm == "ood_ppl_fused_dyn":
                if head_ready and verifier.n_neg >= verifier.min_neg:
                    preds[i] = bool(mean > 0.0)
                else:
                    preds[i] = bool(verifier.propose(feats[i], float(scores[i]), risk_thr)[0])
            elif use_conformal:
                strict_pos = (mean - verifier.lcb_beta * std) > q_conf and nov <= nov_thr
                if preserve_tp:
                    consensus_pos = (
                        (verifier.n_neg >= 5)
                        and (scores[i] > risk_thr)
                        and (mean > max(q_conf, 0.15))
                        and ((mean - 0.5 * std) > 0.0)
                        and (nov <= 1.35 * nov_thr)
                    )
                    preds[i] = bool(strict_pos or consensus_pos)
                else:
                    preds[i] = bool(strict_pos)
            else:
                preds[i] = bool(verifier.propose(feats[i], float(scores[i]), risk_thr)[0])

    tp = int(np.count_nonzero(preds & truth))
    fp = int(np.count_nonzero(preds & ~truth))
    fn = int(np.count_nonzero(~preds & truth))
    n_pos = int(truth.sum())
    n_neg = int((~truth).sum())
    acc = float((preds == truth).mean())
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-9, prec + rec) if tp > 0 else 0.0
    auroc = compute_auroc(cont_scores, truth)
    return {
        "probe_acc": acc,
        "probe_f1": float(f1),
        "probe_fp_rate": float(fp / n_neg) if n_neg > 0 else None,
        "probe_tp_recall": float(tp / n_pos) if n_pos > 0 else None,
        "probe_auroc": auroc,
    }


def _autonomous_online_pred(
    arm: str,
    verifier: DualSpeedCoVeR | None,
    purifier: ConformalPurifier | None,
    gate: OODPerplexityGate | None,
    feat: np.ndarray,
    score: float,
    z_diff: float,
    risk_thr: float,
    raw_thr: float,
    queries: int,
    max_queries: int,
    critic_high: bool,
) -> tuple[int, dict | None]:
    """Compute the reward model's pure pre-query prediction and optional gate/propose diagnostics."""
    if arm == "raw_vlm":
        return int(score > raw_thr), None
    assert verifier is not None and purifier is not None
    if arm == "ood_ppl_fused_dyn":
        assert gate is not None
        gres = gate.evaluate(verifier, feat, score, risk_thr, z_diff, critic_high=critic_high)
        return int(gres["prov"]), {"gres": gres}

    prov, prob, _ = verifier.propose(feat, score, risk_thr, critic_high=critic_high)
    preserve_tp = arm == "cover_v3_preserve"
    if preserve_tp and verifier.n_neg >= verifier.min_neg and prov == 0 and (score <= risk_thr) and (not critic_high):
        prob = 0.0

    if queries >= max_queries and verifier.head.alphas is not None and verifier.n_neg >= 3:
        mean, std, nov = verifier.head.predict(feat)
        q_conf = purifier.conformal_threshold()
        nov_thr = verifier.effective_novelty_threshold()
        strict_pos = (mean - verifier.lcb_beta * std) > q_conf and nov <= nov_thr
        if preserve_tp:
            consensus_pos = (
                (verifier.n_neg >= 5)
                and (score > risk_thr)
                and (mean > max(q_conf, 0.15))
                and ((mean - 0.5 * std) > 0.0)
                and (nov <= 1.35 * nov_thr)
            )
            auto_pred = int(strict_pos or consensus_pos)
        else:
            auto_pred = int(strict_pos)
    else:
        auto_pred = int(prov)
    return auto_pred, {"prov": prov, "prob": prob}


def _stage_stats(ep_logs: list[dict], start_ep: int, end_ep: int) -> dict:
    rows = [r for r in ep_logs if start_ep <= r["ep"] <= end_ep]
    if not rows:
        return {}
    preds = np.array([r["model_auto_pred"] for r in rows], dtype=bool)
    truths = np.array([r["truth"] for r in rows], dtype=bool)
    pos = truths
    neg = ~truths
    out = {
        "auto_acc": float((preds == truths).mean()),
        "auto_fp_rate": float(np.count_nonzero(preds & neg) / neg.sum()) if neg.any() else None,
        "auto_tp_recall": float(np.count_nonzero(preds & pos) / pos.sum()) if pos.any() else None,
    }
    for m in ("probe_acc", "probe_f1", "probe_fp_rate", "probe_auroc", "replay_fp_rate", "replay_acc"):
        vals = [float(r[m]) for r in rows if r.get(m) is not None]
        out[m] = float(np.mean(vals)) if vals else None
    return out


def run_single_arm(
    task: str,
    seed: int,
    arm: str,
    ew,
    evw,
    demos: list[tuple],
    anchor_scores: list[float],
    anchor_feats: np.ndarray,
    probe: dict,
    scorer: USBScorer,
    embed: DINOv2VideoFeatures,
    *,
    max_queries: int = 20,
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

    raw_thr = float(np.nextafter(min(anchor_scores), -np.inf))
    verifier = risk = purifier = gate = None
    if arm != "raw_vlm":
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
        risk = OnlineFalsePositiveRisk(raw_thr, target=0.05, step=0.1, audit_floor=0.10, fn_step=0.10)
        purifier = ConformalPurifier(
            verifier, replay_capacity=20000, alpha=0.05, unlearn_passes=2, unlearn_weight=1.0, seed=seed
        )
        batches = (
            purifier.sample_batch(replay, demo_buf, batch_size=64, obs_key=OBS_KEY, use_epistemic_weights=True)
            for _ in iter(int, 1)
        )
        if arm == "ood_ppl_fused_dyn":
            gate = OODPerplexityGate(
                ood_lambda=4.0,
                tau_init=1.65,
                target_rate=float(max_queries) / float(n_eps),
                use_ood=True,
                use_relevance_gate=True,
                fuse_head=True,
                dynamic_tau=True,
            )
    else:
        batches = make_rlpd_uniform_iter(demo_buf, replay, np.random.default_rng(seed), batch_size=64)

    audit_rng = random.Random(seed + 10_000)
    hist_cap = int(round(1.15 * max_queries))
    traj_end_indices, past_truth = [], []
    q_hist: list[float] = []
    queries = 0
    train_wall_s = 0.0
    eval_curve = {}

    probe0 = eval_probe_set(arm, verifier, purifier, risk.threshold if risk else raw_thr, raw_thr, probe)
    trajectory = [{
        "ep": 0,
        "train_wall_s": 0.0,
        "queries_cum": 0,
        "n_pos": verifier.n_pos if verifier else 0,
        "n_neg": verifier.n_neg if verifier else 0,
        "replay_fp_rate": None,
        "replay_acc": None,
        **probe0,
    }]

    for ep in range(1, n_eps + 1):
        t_ep0 = time.perf_counter()
        trans, info, video, _ = rollout_episode(
            task, ew, sched[ep - 1], policy, mode="stochastic", early_stop="oracle", embed=embed, verifier=verifier, capture=True
        )
        truth = int(info["is_success"])
        with torch.random.fork_rng(devices=[]):
            if arm == "ood_ppl_fused_dyn":
                vlm_res = extract_vlm_logits(scorer, video, spec["instruction"])
                score, z_diff = vlm_res["score"], vlm_res["z_diff"]
            else:
                score = score_task_video(scorer, video, spec["instruction"])
                z_diff = 0.0
            feat = embed(video)

        critic_high = False
        if arm in ("cover_v3_preserve", "ood_ppl_fused_dyn"):
            with torch.no_grad():
                q_term = float(learner._critic_forward(trans[-1][0], trans[-1][1], use_target=True).min(dim=0).values.item())
            critic_high = (len(q_hist) >= 10) and (q_term > max(0.35, float(np.quantile(q_hist, 0.80))))
            q_hist.append(q_term)

        thr_cur = risk.threshold if risk is not None else raw_thr
        auto_pred, aux = _autonomous_online_pred(
            arm,
            verifier,
            purifier,
            gate,
            feat,
            score,
            z_diff,
            thr_cur,
            raw_thr,
            queries,
            max_queries,
            critic_high,
        )

        queried = 0
        cur_label = hist_label = None
        if arm == "raw_vlm":
            issued = auto_pred
        elif arm == "ood_ppl_fused_dyn":
            gres = aux["gres"]
            prov = gres["prov"]
            if gres["want_query"]:
                cur_label = truth
                queries += 1
                queried = 1
                verifier.add_label(feat, cur_label, hard=(prov != cur_label))
            elif (ep - 1) % 8 == 0 and queries < hist_cap:
                rec = purifier.select_value_aware_history(replay, learner, obs_key=OBS_KEY)
                if rec is not None:
                    hist_label = past_truth[rec.ep_id - 1]
                    queries += 1
                    queried = 1
                    purifier.confirm_history_trajectory(rec, hist_label)
            gate.observe_step(bool(cur_label is not None or hist_label is not None))
            issued = cur_label if cur_label is not None else prov
            risk.observe(
                accepted=prov,
                probability=(1.0 if gres["want_query"] else 0.0),
                label=cur_label,
                issued=issued,
                vlm_positive=(score > thr_cur),
            )
            if cur_label is not None or hist_label is not None:
                purifier.purify_replay(replay, allow_soft_restore=False, queue_mode="reverse")
        else:
            prov = aux["prov"]
            prob = aux["prob"]
            live_cap = max(1, max_queries - (3 if ep <= 32 else 0))
            if queries < live_cap and audit_rng.random() < prob:
                cur_label = truth
                queries += 1
                queried = 1
                verifier.add_label(feat, cur_label, hard=(prov != cur_label))
            elif (ep - 1) % 8 == 0 and queries < max_queries:
                rec = purifier.select_value_aware_history(replay, learner, obs_key=OBS_KEY)
                if rec is not None:
                    hist_label = past_truth[rec.ep_id - 1]
                    queries += 1
                    queried = 1
                    purifier.confirm_history_trajectory(rec, hist_label)
            issued = cur_label if cur_label is not None else auto_pred
            risk.observe(accepted=prov, probability=prob, label=cur_label, issued=issued, vlm_positive=(score > thr_cur))
            if cur_label is not None or hist_label is not None:
                purifier.purify_replay(
                    replay,
                    allow_soft_restore=False,
                    queue_mode="reverse",
                    preserve_positive_consensus=(arm == "cover_v3_preserve"),
                )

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

        for _ in range(n_upd):
            if purifier is not None and purifier.reverse_stage_queue:
                learner.update_critic_only(batches)
            else:
                learner.update(batches)

        train_wall_s += time.perf_counter() - t_ep0

        # Excluded from train_wall_s: replay accuracy, fixed probe eval, held-out policy eval
        rep_rewards = np.array([float(replay.rewards[idx].item()) >= 0.5 for idx in traj_end_indices], dtype=bool)
        truth_arr = np.asarray(past_truth, dtype=bool)
        neg_arr = ~truth_arr
        replay_fp_rate = float(np.count_nonzero(rep_rewards & neg_arr) / neg_arr.sum()) if neg_arr.any() else None
        replay_acc = float((rep_rewards == truth_arr).mean())
        p_eval = eval_probe_set(arm, verifier, purifier, risk.threshold if risk else raw_thr, raw_thr, probe)

        trajectory.append({
            "ep": ep,
            "train_wall_s": float(train_wall_s),
            "truth": truth,
            "model_auto_pred": int(auto_pred),
            "issued": int(issued),
            "queried": int(queried),
            "queries_cum": int(queries),
            "n_pos": verifier.n_pos if verifier else 0,
            "n_neg": verifier.n_neg if verifier else 0,
            "replay_fp_rate": replay_fp_rate,
            "replay_acc": replay_acc,
            **p_eval,
        })

        if ep in (20, 40, n_eps):
            ev = eval_held_out_task(task, evw, policy)
            eval_curve[str(ep)] = ev

    b1, b2 = n_eps // 3, (2 * n_eps) // 3
    ep_rows = trajectory[1:]
    stages = {
        "early": _stage_stats(ep_rows, 1, b1),
        "mid": _stage_stats(ep_rows, b1 + 1, b2),
        "late": _stage_stats(ep_rows, b2 + 1, n_eps),
    }
    final_ev = eval_curve[str(n_eps)]
    return {
        "task": task,
        "seed": seed,
        "arm": arm,
        "episodes": n_eps,
        "final_eval": int(final_ev),
        "final_eval_rate": float(final_ev / 9.0),
        "eval_curve": eval_curve,
        "queries": int(queries),
        "total_train_wall_s": float(train_wall_s),
        "stages": stages,
        "trajectory": trajectory,
    }


def aggregate_sim_progression(tasks: list[str], seeds: list[int], all_records: dict) -> dict:
    seed_set = {str(s) for s in seeds}
    per_task = {}
    curve_metrics = ("train_wall_s", "queries_cum", "replay_fp_rate", "replay_acc", "probe_acc", "probe_f1", "probe_fp_rate", "probe_tp_recall", "probe_auroc")
    stage_metrics = ("auto_acc", "auto_fp_rate", "auto_tp_recall", "probe_acc", "probe_f1", "probe_fp_rate", "probe_auroc", "replay_fp_rate", "replay_acc")

    for task in tasks:
        n_eps = TASK_SPECS[task]["episodes"]
        per_task[task] = {}
        seed_map = all_records.get(task, {})
        for arm in ARMS:
            rows = [seed_map[s][arm] for s in sorted(seed_map, key=int) if s in seed_set and arm in seed_map[s]]
            if not rows:
                continue
            curve = []
            for ep_idx in range(n_eps + 1):
                pt = {"ep": ep_idx}
                for m in curve_metrics:
                    vals = [float(r["trajectory"][ep_idx][m]) for r in rows if r["trajectory"][ep_idx].get(m) is not None]
                    pt[f"{m}_mean"] = float(np.mean(vals)) if vals else None
                    pt[f"{m}_std"] = float(np.std(vals)) if vals else None
                curve.append(pt)

            stages = {}
            for st_name in ("early", "mid", "late"):
                sd = {}
                for m in stage_metrics:
                    vals = [float(r["stages"][st_name][m]) for r in rows if r["stages"][st_name].get(m) is not None]
                    sd[f"{m}_mean"] = float(np.mean(vals)) if vals else None
                    sd[f"{m}_std"] = float(np.std(vals)) if vals else None
                stages[st_name] = sd

            per_task[task][arm] = {
                "runs": len(rows),
                "final_eval_rate_mean": float(np.mean([r["final_eval_rate"] for r in rows])),
                "queries_mean": float(np.mean([r["queries"] for r in rows])),
                "total_train_wall_s_mean": float(np.mean([r["total_train_wall_s"] for r in rows])),
                "stages": stages,
                "curve": curve,
            }
    return per_task


def _fmt(v: float | None, scale: float = 1.0, fmt: str = ".1f") -> str:
    return "-" if v is None else format(v * scale, fmt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, default=RESULTS_DIR / "reward_model_progression", nargs="?")
    parser.add_argument("--tasks", nargs="+", default=DEFAULT_TASKS)
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--max-queries", type=int, default=20)
    parser.add_argument("--render-size", type=int, default=128)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    all_records: dict[str, dict] = {}
    for task in args.tasks:
        p = args.output / f"{task}_sim_progression.json"
        if args.resume and p.is_file():
            all_records[task] = json.loads(p.read_text())
        else:
            all_records[task] = {}

    gpu_needed = any(
        arm not in all_records[t].get(str(s), {})
        for t in args.tasks
        for s in args.seeds
        for arm in ARMS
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
                        need_arms = [a for a in ARMS if a not in all_records[task].get(s_key, {})]
                        if not need_arms:
                            continue
                        demos, pos_clips = generate_task_demos(task, ew, seed)
                        anchor_scores = [score_task_video(scorer, clip, instr) for clip in pos_clips]
                        anchor_feats = np.stack([embed(clip) for clip in pos_clips])
                        probe = build_balanced_probe_set(task, ew, scorer, embed, seed)
                        for arm in need_arms:
                            res = run_single_arm(
                                task,
                                seed,
                                arm,
                                ew,
                                evw,
                                demos,
                                anchor_scores,
                                anchor_feats,
                                probe,
                                scorer,
                                embed,
                                max_queries=args.max_queries,
                            )
                            all_records[task].setdefault(s_key, {})[arm] = res
                            (args.output / f"{task}_sim_progression.json").write_text(
                                json.dumps(all_records[task], indent=2) + "\n"
                            )
                            st = res["stages"]
                            p0, pend = res["trajectory"][0], res["trajectory"][-1]
                            print(
                                f"  [{arm:17s} {task:13s} seed={seed}] ({res['total_train_wall_s']:4.1f}s) | "
                                f"probeAcc: {_fmt(p0['probe_acc'],100)}->{_fmt(pend['probe_acc'],100)}% | "
                                f"autoAcc(E/M/L): {_fmt(st['early']['auto_acc'],100)}/{_fmt(st['mid']['auto_acc'],100)}/{_fmt(st['late']['auto_acc'],100)}% | "
                                f"task={res['final_eval']}/9 q={res['queries']:2d}",
                                flush=True,
                            )
        finally:
            del scorer, embed
            torch.cuda.empty_cache()

    per_task = aggregate_sim_progression(args.tasks, args.seeds, all_records)
    summary = {"tasks": args.tasks, "seeds": args.seeds, "arms": list(ARMS), "per_task": per_task}
    out_path = args.output / "sim_progression_summary.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print("\n=== Closed-Loop MuJoCo Reward-Model Progression (Early -> Mid -> Late) ===", flush=True)
    for task in args.tasks:
        print(f"\n[{task}]", flush=True)
        for arm in ARMS:
            d = per_task[task].get(arm)
            if not d:
                continue
            c0, cm, cend = d["curve"][0], d["curve"][len(d["curve"]) // 2], d["curve"][-1]
            st = d["stages"]
            print(
                f"  {arm:18s} | probeAcc(0/mid/end)={_fmt(c0['probe_acc_mean'],100)}/{_fmt(cm['probe_acc_mean'],100)}/{_fmt(cend['probe_acc_mean'],100)}% | "
                f"probeAUC(0/mid/end)={_fmt(c0['probe_auroc_mean'],1,'.3f')}/{_fmt(cm['probe_auroc_mean'],1,'.3f')}/{_fmt(cend['probe_auroc_mean'],1,'.3f')} | "
                f"autoAcc(E/M/L)={_fmt(st['early']['auto_acc_mean'],100)}/{_fmt(st['mid']['auto_acc_mean'],100)}/{_fmt(st['late']['auto_acc_mean'],100)}% | "
                f"repFPR(E/M/L)={_fmt(st['early']['replay_fp_rate_mean'],100)}/{_fmt(st['mid']['replay_fp_rate_mean'],100)}/{_fmt(st['late']['replay_fp_rate_mean'],100)}% | "
                f"task={_fmt(d['final_eval_rate_mean'],100)}% q={_fmt(d['queries_mean'])} t={_fmt(d['total_train_wall_s_mean'])}s",
                flush=True,
            )
    print(f"\nSaved {out_path}", flush=True)


if __name__ == "__main__":
    main()
