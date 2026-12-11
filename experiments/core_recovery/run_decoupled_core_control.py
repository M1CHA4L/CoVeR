"""Decoupled (terminated, truncated, reward) paired core recovery benchmark.

Runs the exact same Phase-1 poisoning, uniform delayed feedback batch (fixed K),
and paired Phase-2 arms (`future_only` vs. `relabel_uniform`) on both
`usb_insertion` and `place_in_bin`, keeping `terminated` and `truncated`
strictly decoupled from predicted or relabeled rewards.
"""

import argparse
from copy import deepcopy
import itertools
import json
import math
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
EXP_DIR = SCRIPT_DIR.parent
MULTITASK_DIR = EXP_DIR / "multitask_sim"
USB_DIR = EXP_DIR / "usb_insertion"
for d in (MULTITASK_DIR, USB_DIR):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))

from lerobot.rl.buffer import ReplayBuffer  # noqa: E402
from run_multitask_benchmark import (  # noqa: E402
    eval_held_out_task,
    make_schedule,
    score_task_video,
)
from study_reverse_propagation import (  # noqa: E402
    compute_retention_metrics,
    find_first_threshold,
)

from cover.conformal_purify import ConformalPurifier  # noqa: E402
from cover.envs import TASK_SPECS, make_task_env  # noqa: E402
from cover.envs.tabletop_envs import (  # noqa: E402
    expert_action,
    obs_vec_from_step,
    two_view_frame,
)
from cover.online_head_verify import DualSpeedCoVeR, vlm_prior_from_score  # noqa: E402
from cover.paths import MODEL_PATH as DEFAULT_MODEL, RESULTS_DIR  # noqa: E402
from cover.rl_sac import OBS_KEY, make_rlpd_uniform_iter, new_sac_learner  # noqa: E402
from cover.transitions import (  # noqa: E402
    assert_done_trunc_unchanged,
    record_decoupled_episode,
    summarize_replay_decoupling,
)
from cover.usb_perception import USBScorer  # noqa: E402
from cover.usb_rollouts import CAL_SEEDS, EVAL_SEEDS, TRAIN_SEEDS  # noqa: E402
from cover.visual_features import DINOv2VideoFeatures  # noqa: E402

DEFAULT_TASKS = ["usb_insertion", "place_in_bin"]
DEFAULT_SEEDS = [19, 23, 29, 31, 37, 41, 43, 47, 53, 59]
DEFAULT_ARMS = ["future_only", "relabel_uniform"]
FEATURE_BACKENDS = ("dinov2", "qwen_visual", "qwen_llm_hidden", "qwen_visual_llm")
ARM_VERIFIER_SPECS: dict[str, dict] = {
    "raw_vlm": {"purify": False},
    "confirmed_only": {"purify": False},
    "linear_full": {"purify": False},
    "future_only": {"purify": False, "kw": {}},
    "relabel_uniform": {"purify": True, "kw": {}},
    "relabel_guarded_insample": {
        "purify": True,
        "kw": {
            "do_no_harm_gate": True,
            "gate_use_ipw": True,
            "gate_allows_restore": True,
            "conformal_mode": "insample",
        },
    },
    "relabel_guarded_loo": {
        "purify": True,
        "kw": {
            "do_no_harm_gate": True,
            "gate_use_ipw": True,
            "gate_allows_restore": True,
            "conformal_mode": "loo",
        },
    },
    "relabel_guarded_loo_negprox": {
        "purify": True,
        "kw": {
            "do_no_harm_gate": True,
            "gate_use_ipw": True,
            "gate_allows_restore": True,
            "conformal_mode": "loo",
            "neg_proximity_revoke": True,
        },
    },
}
Q_LOG_REC_EPS = (0, 1, 5, 10, 20, 35, 55)


def _score_and_embed(
    scorer: USBScorer,
    embed: DINOv2VideoFeatures | None,
    video: np.ndarray,
    instruction: str,
    feature_backend: str,
) -> tuple[float, np.ndarray]:
    if feature_backend == "dinov2":
        if embed is None:
            raise RuntimeError("DINOv2 embedder is required when feature_backend='dinov2'")
        return float(score_task_video(scorer, video, instruction)), embed(video)
    if not feature_backend.startswith("qwen_"):
        raise ValueError(f"Unsupported feature_backend: {feature_backend}")
    mode = feature_backend.removeprefix("qwen_")
    sc, feat = scorer.score_and_feature(video, instruction=instruction, feature_mode=mode, two_view=True)
    return float(sc), feat


class SimpleLinearReward:
    """One fixed ridge head on unit embeddings with a regularized intercept."""

    def __init__(self, features, labels):
        x = np.asarray(features, dtype=np.float64)
        x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
        gram = x @ x.T + 1.0
        target = 2.0 * np.asarray(labels, dtype=np.float64) - 1.0
        dual = np.linalg.solve(gram + 0.05 * np.eye(len(x)), target)
        self.weights = dual @ x
        self.bias = float(dual.sum())

    def predict(self, feature) -> int:
        x = np.asarray(feature, dtype=np.float64)
        return int(self.weights @ x / max(np.linalg.norm(x), 1e-12) + self.bias > 0)


def repair_baseline_history(rewards, history, confirmed, head):
    """Only explicit labels may override the head. Never read evaluation truth."""
    for episode in history:
        idx = episode["end_idx"]
        if idx in confirmed:
            rewards[idx] = confirmed[idx]
        elif head is not None:
            rewards[idx] = head.predict(episode["feat"])


def _build_arm_verifier(
    radius: float,
    seed: int,
    spec_kw: dict,
    anchor_feats: np.ndarray,
    anchor_scores: list[float],
    raw_thr: float,
    poison_meta: list[dict],
    sel_positions: list[int],
) -> tuple[DualSpeedCoVeR, dict[int, int], float]:
    audit_prob = float(len(sel_positions) / max(1, len(poison_meta)))
    ver = DualSpeedCoVeR(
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
        **spec_kw,
    )
    for a_vec, a_sc in zip(anchor_feats, anchor_scores, strict=True):
        a_prior = vlm_prior_from_score(float(a_sc), raw_thr, scale=ver.prior_scale)
        ver.add_label(a_vec, 1, vlm_prior=a_prior, vlm_positive=True, is_anchor=True, audit_prob=1.0)
    for pm in poison_meta:
        p_prior = vlm_prior_from_score(float(pm["score"]), raw_thr, scale=ver.prior_scale)
        ver.remember(
            pm["end_idx"],
            pm["feat"],
            pm["raw_rew"] > 0,
            None,
            vlm_prior=p_prior,
            audit_prob=audit_prob,
        )
    confirmed_map: dict[int, int] = {}
    for pos in sel_positions:
        pm = poison_meta[pos]
        confirmed_map[pm["end_idx"]] = pm["truth"]
        p_prior = vlm_prior_from_score(float(pm["score"]), raw_thr, scale=ver.prior_scale)
        ver.terminals[pm["end_idx"]].confirmed_label = pm["truth"]
        ver.add_label(
            pm["feat"],
            pm["truth"],
            hard=(pm["raw_rew"] != pm["truth"]),
            vlm_prior=p_prior,
            vlm_positive=(pm["raw_rew"] > 0),
            is_anchor=False,
            audit_prob=audit_prob,
        )
    return ver, confirmed_map, audit_prob


def generate_decoupled_task_demos(
    task: str,
    env_w,
    seed: int,
    *,
    terminate_on_success: bool,
) -> tuple[list[tuple], list[np.ndarray]]:
    """Generate 15 expert demos and 5 positive anchor clips under decoupled rules."""
    spec = TASK_SPECS[task]
    h = int(spec["horizon"])
    rng = np.random.default_rng(seed)
    demo_seeds = (*CAL_SEEDS, *TRAIN_SEEDS, *TRAIN_SEEDS)
    demos: list[tuple] = []
    pos_clips: list[np.ndarray] = []

    for s in demo_seeds:
        obs, info = env_w.reset(seed=s)
        pa = np.zeros(spec["action_dim"], dtype=np.float32)
        st = {OBS_KEY: torch.as_tensor(obs_vec_from_step(task, obs, info, pa, 0, h)).reshape(1, -1)}
        frames = [two_view_frame(task, env_w)] if len(pos_clips) < 5 else None
        raw_steps: list[tuple] = []

        for t in range(1, h + 1):
            a = expert_action(task, info, t, rng)
            nobs, _, env_term, env_trunc, info = env_w.step(a)
            nst = {OBS_KEY: torch.as_tensor(obs_vec_from_step(task, nobs, info, a, t, h)).reshape(1, -1)}
            is_succ = bool(info["is_success"])
            stop_now = bool(env_term or env_trunc or (t == h) or (terminate_on_success and is_succ))
            if frames is not None and (t % 6 == 0 or t == h or stop_now):
                frames.append(two_view_frame(task, env_w))
            raw_steps.append((st, torch.as_tensor(a).reshape(1, -1), nst, t, bool(env_term), bool(env_trunc), is_succ))
            st, pa = nst, a
            if stop_now:
                break

        final_succ = bool(info["is_success"])
        if final_succ and frames is not None and len(pos_clips) < 5:
            pos_clips.append(np.stack(frames))
        demos.extend(
            record_decoupled_episode(
                raw_steps,
                episode_reward=float(final_succ),
                horizon=h,
                terminate_on_success=terminate_on_success,
            )
        )

    assert len(pos_clips) == 5, f"Expected 5 positive demo clips on {task}, got {len(pos_clips)}"
    return demos, pos_clips


@torch.no_grad()
def rollout_decoupled_episode(
    task: str,
    env_w,
    reset_seed: int,
    policy,
    *,
    mode: str,
    terminate_on_success: bool,
    capture: bool = True,
) -> tuple[list[tuple], dict, np.ndarray | None]:
    """Roll out one episode using only physical env termination / time-limit truncation."""
    spec = TASK_SPECS[task]
    h = int(spec["horizon"])
    obs, info = env_w.reset(seed=reset_seed)
    frames = [two_view_frame(task, env_w)] if capture else None
    pa = np.zeros(spec["action_dim"], dtype=np.float32)
    st = {OBS_KEY: torch.as_tensor(obs_vec_from_step(task, obs, info, pa, 0, h)).reshape(1, -1)}
    raw_steps: list[tuple] = []
    ever_success = False

    for t in range(1, h + 1):
        if mode == "deterministic":
            _, _, mean = policy.actor(st)
            act_t = mean.tanh()
        else:
            act_t = policy.select_action(st)
        act_np = act_t.squeeze(0).numpy()
        nobs, _, env_term, env_trunc, info = env_w.step(act_np)
        nst = {OBS_KEY: torch.as_tensor(obs_vec_from_step(task, nobs, info, act_np, t, h)).reshape(1, -1)}
        is_succ = bool(info["is_success"])
        ever_success = ever_success or is_succ

        if capture and (t % 6 == 0 or t == h):
            frames.append(two_view_frame(task, env_w))

        raw_steps.append((st, act_t, nst, t, bool(env_term), bool(env_trunc), is_succ))
        st, pa = nst, act_np
        stop_now = bool(env_term or env_trunc or (t == h) or (terminate_on_success and is_succ))
        if stop_now:
            if capture and t % 6 != 0 and t < h:
                frames.append(two_view_frame(task, env_w))
            break

    out_info = dict(info)
    out_info["ever_success"] = bool(ever_success)
    out_info["terminal_success"] = bool(info["is_success"])
    out_info["success_lost_before_end"] = bool(ever_success and not info["is_success"])
    out_info["ep_len"] = int(len(raw_steps))
    return raw_steps, out_info, (np.stack(frames) if capture else None)


def summarize_reward_ranking(before_policy, after_policy, *, gamma: float) -> dict:
    """Compare the two frozen policies on paired reset seeds under both rewards."""
    if not before_policy or [r["seed"] for r in before_policy] != [r["seed"] for r in after_policy]:
        raise ValueError("Reward ranking requires nonempty, paired evaluation seeds")

    def mean_return(rows, reward_key):
        return float(np.mean([gamma ** (r["episode_length"] - 1) * r[reward_key] for r in rows]))

    old_gap = mean_return(before_policy, "vlm_reward") - mean_return(after_policy, "vlm_reward")
    new_gap = mean_return(before_policy, "cover_reward") - mean_return(after_policy, "cover_reward")
    before_success = float(np.mean([r["true_success"] for r in before_policy]))
    after_success = float(np.mean([r["true_success"] for r in after_policy]))
    return {
        "gap_before": old_gap,
        "gap_after": new_gap,
        "before_policy_success_rate": before_success,
        "after_policy_success_rate": after_success,
        "strict_flip_toward_higher_success": old_gap > 0.0 and new_gap < 0.0 and after_success > before_success,
        "before_policy": before_policy,
        "after_policy": after_policy,
    }


@torch.no_grad()
def collect_reward_ranking_rollouts(task, env, policy, score_video, *, fork_devices):
    """Collect terminal videos across the full training horizon, without success early stop."""
    rows, clips = [], []
    horizon = int(TASK_SPECS[task]["horizon"])
    was_training = policy.training
    policy.eval()
    try:
        with torch.random.fork_rng(devices=fork_devices):
            for seed in EVAL_SEEDS:
                _, info, video = rollout_decoupled_episode(
                    task, env, seed, policy, mode="deterministic", terminate_on_success=False
                )
                if info["ep_len"] != horizon:
                    raise ValueError(f"{task} reset {seed} ended before the {horizon}-step ranking horizon")
                raw, cover = score_video(video)
                rows.append({
                    "seed": int(seed), "episode_length": horizon, "true_success": int(info["terminal_success"]),
                    "vlm_reward": raw, "cover_reward": cover,
                })
                clips.append(video)
    finally:
        policy.train(was_training)
    return rows, np.stack(clips)


@torch.no_grad()
def _measure_q_summary(learner, replay, traj_meta: list[dict], end_indices: list[int]) -> dict:
    """Measure Q magnitudes on revoked Phase-1 trajectories and overall replay ends."""
    vals = []
    if end_indices:
        s_all = {OBS_KEY: replay.states[OBS_KEY][end_indices]}
        a_all = replay.actions[end_indices]
        q_all = learner._critic_forward(s_all, a_all, use_target=False).min(dim=0).values
        max_abs_q = float(q_all.abs().max().item())
        vals.append(max_abs_q)
    else:
        max_abs_q = 0.0

    if not traj_meta:
        return {"q_end": 0.0, "q_mid": 0.0, "q_beg": 0.0, "max_abs_q": max_abs_q}

    e_idx = [m["end_idx"] for m in traj_meta]
    m_idx = [max(m["start_idx"], m["end_idx"] - 12) for m in traj_meta]
    b_idx = [m["start_idx"] for m in traj_meta]
    q_means = []
    for idxs in (e_idx, m_idx, b_idx):
        s_t = {OBS_KEY: replay.states[OBS_KEY][idxs]}
        a_t = replay.actions[idxs]
        q = learner._critic_forward(s_t, a_t, use_target=False).min(dim=0).values
        vals.append(float(q.abs().max().item()))
        q_means.append(float(q.mean().item()))
    return {
        "q_end": q_means[0],
        "q_mid": q_means[1],
        "q_beg": q_means[2],
        "max_abs_q": float(max(vals)) if vals else 0.0,
    }


def _seed_result_path(output_dir: Path, task: str, seed: int) -> Path:
    return output_dir / task / f"seed_{seed}.json"


def _write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def exact_sign_flip_pvalue(diffs: list[float]) -> float | None:
    """Exact two-sided paired sign-flip permutation p-value (exact for n <= 12)."""
    n = len(diffs)
    if n == 0:
        return None
    obs = abs(sum(diffs))
    if n <= 12:
        total = 1 << n
        ge = 0
        for signs in itertools.product((-1.0, 1.0), repeat=n):
            val = abs(sum(s * d for s, d in zip(signs, diffs, strict=True)))
            if val >= obs - 1e-12:
                ge += 1
        return float(ge / total)
    rng = np.random.default_rng(0)
    arr = np.asarray(diffs, dtype=np.float64)
    n_perm = 20000
    signs = rng.choice((-1.0, 1.0), size=(n_perm, n))
    perm_vals = np.abs(signs @ arr)
    return float(np.mean(perm_vals >= obs - 1e-12))


def _mean_std(vals: list[float | int | None]) -> tuple[float | None, float | None, int]:
    clean = [float(v) for v in vals if v is not None]
    if not clean:
        return None, None, 0
    return float(np.mean(clean)), float(np.std(clean)), len(clean)


def summarize_task_runs(seed_runs: list[dict], *, max_updates: int, recovery_episodes: int) -> dict:
    """Aggregate per-arm metrics and exact paired differences across seeds for one task."""
    arms = list(seed_runs[0]["arms"].keys())
    scalar_fields = (
        "pre_eval_rate",
        "last10_eval_mean",
        "last10_eval_rate",
        "final_eval",
        "final_eval_rate",
        "recovery_auc",
        "hist_revoked_fp",
        "hist_revoked_tp",
        "hist_restored_fp",
        "hist_restored_tp",
        "hist_retained_fp",
        "hist_retained_tp",
        "hist_tp_retention_rate",
        "new_train_success",
        "new_train_ever_success",
        "new_success_lost_before_end",
        "new_issued_fp",
        "new_issued_tp",
        "new_issued_fn",
        "new_tp_recall",
        "final_replay_fp",
        "final_replay_fp_from_phase1",
        "final_replay_fp_from_phase2",
        "final_replay_tp",
        "final_replay_fn",
        "final_replay_tp_recall",
        "max_abs_q",
        "q_conf",
        "gate_active",
        "gate_ess",
        "additional_confirmations",
        "revoked_p1_count",
        "p1_soft_keep_count",
        "p2_soft_keep_count",
        "critic_updates_total",
        "actor_updates_total",
        "train_wall_s",
    )
    retention_blocks = (
        ("first_8of9_retention", "post_first8"),
        ("stable_8of9_retention", "post_stable8"),
        ("first_7of9_retention", "post_first7"),
        ("stable_7of9_retention", "post_stable7"),
    )

    arm_summary: dict[str, dict] = {}
    for arm in arms:
        rows = [r["arms"][arm] for r in seed_runs]
        entry: dict = {"n_seeds": len(rows)}
        for key in scalar_fields:
            m, sd, nv = _mean_std([x.get(key) for x in rows])
            entry[f"{key}_mean"] = m
            entry[f"{key}_std"] = sd
            if nv != len(rows):
                entry[f"{key}_n_valid"] = nv

        for src_key, prefix in retention_blocks:
            for sub in ("post_mean_eval", "post_min_eval", "post_hold_rate", "post_drop_below7_count"):
                m, sd, nv = _mean_std([x[src_key][sub] for x in rows])
                entry[f"{prefix}_{sub}_mean"] = m
                entry[f"{prefix}_{sub}_std"] = sd
                entry[f"{prefix}_{sub}_n_valid"] = nv

        for tag in ("first_8of9", "stable_8of9", "first_7of9", "stable_7of9"):
            solved = [float(x[tag]["updates"]) for x in rows if x[tag] is not None]
            cens = [float(x[tag]["updates"]) if x[tag] is not None else float(max_updates) for x in rows]
            entry[f"solved_{tag}"] = len(solved)
            entry[f"solved_{tag}_rate"] = float(len(solved) / len(rows))
            entry[f"updates_to_{tag}_mean_solved"] = float(np.mean(solved)) if solved else None
            entry[f"updates_to_{tag}_median_censored"] = float(np.median(cens))

        # Decoupling invariants across all seeds
        d_checks = [x["decoupling_check"] for x in rows]
        entry["decoupling_summary"] = {
            "done_count_mean": float(np.mean([d["done_count"] for d in d_checks])),
            "truncated_count_mean": float(np.mean([d["truncated_count"] for d in d_checks])),
            "both_done_and_trunc_max": int(max(d["both_done_and_trunc_count"] for d in d_checks)),
            "neither_done_nor_trunc_max": int(max(d["neither_done_nor_trunc_count"] for d in d_checks)),
            "fp_with_done_max": int(max(d["fp_with_done_count"] for d in d_checks)),
            "all_done_trunc_unchanged_after_purify": all(bool(x["done_trunc_unchanged_after_purify"]) for x in rows),
        }

        # Recovery episode curves (1..recovery_episodes)
        curve = []
        n_sc = len(rows)
        for idx in range(recovery_episodes):
            rates = [float(x["eval_records"][idx]["eval_rate"]) for x in rows]
            m = float(np.mean(rates))
            sd = float(np.std(rates))
            se = float(sd / math.sqrt(n_sc))
            curve.append(
                {
                    "rec_ep": int(rows[0]["eval_records"][idx]["rec_ep"]),
                    "updates": int(rows[0]["eval_records"][idx]["updates"]),
                    "mean_rate": m,
                    "std_rate": sd,
                    "se_rate": se,
                }
            )
        entry["eval_curve"] = curve
        arm_summary[arm] = entry

    paired = None
    paired_metrics = (
        "last10_eval_rate",
        "final_eval_rate",
        "recovery_auc",
        "final_replay_fp",
        "new_issued_fp",
        "new_issued_fn",
    )

    def _paired_block(arm_a: str, arm_b: str) -> dict:
        blk = {}
        for metric in paired_metrics:
            diffs = [float(r["arms"][arm_a][metric]) - float(r["arms"][arm_b][metric]) for r in seed_runs]
            blk[metric] = {
                "n_seeds": len(diffs),
                "mean_diff": float(np.mean(diffs)),
                "std_diff": float(np.std(diffs)),
                "wins_pos": int(sum(1 for d in diffs if d > 1e-12)),
                "ties": int(sum(1 for d in diffs if abs(d) <= 1e-12)),
                "losses_neg": int(sum(1 for d in diffs if d < -1e-12)),
                "exact_sign_flip_p": exact_sign_flip_pvalue(diffs),
            }
        return blk

    if "future_only" in arms and "relabel_uniform" in arms:
        paired = _paired_block("relabel_uniform", "future_only")

    paired_comparisons: dict[str, dict] = {}
    if "future_only" in arms:
        for arm in arms:
            if arm != "future_only":
                paired_comparisons[f"{arm}_minus_future_only"] = _paired_block(arm, "future_only")
    if "relabel_uniform" in arms:
        for arm in arms:
            if arm not in ("future_only", "relabel_uniform"):
                paired_comparisons[f"{arm}_minus_relabel_uniform"] = _paired_block(arm, "relabel_uniform")

    for left, right in (
        ("confirmed_only", "raw_vlm"),
        ("linear_full", "confirmed_only"),
        ("relabel_guarded_insample", "linear_full"),
        ("relabel_guarded_insample", "raw_vlm"),
    ):
        if left in arms and right in arms:
            paired_comparisons[f"{left}_minus_{right}"] = _paired_block(left, right)

    return {"arms": arm_summary, "paired_relabel_minus_future": paired, "paired_comparisons": paired_comparisons}


def run_seed(
    task: str,
    seed: int,
    ew,
    evw,
    scorer: USBScorer,
    embed: DINOv2VideoFeatures | None,
    *,
    feature_backend: str = "dinov2",
    termination_mode: str,
    poison_episodes: int,
    recovery_episodes: int,
    fixed_k: int,
    arms: list[str],
    bootstrap_on_trunc: bool = True,
    ranking_clips_path: Path | None = None,
) -> dict:
    """Run shared Phase-1 poisoning, one delayed feedback batch, and paired Phase-2 arms."""
    spec = TASK_SPECS[task]
    n_upd = int(spec["updates"])
    h = int(spec["horizon"])
    terminate_on_success = termination_mode == "goal_terminated"
    total_episodes = poison_episodes + recovery_episodes
    sched = make_schedule(seed, total_episodes)
    fork_devices = ["cuda"] if torch.cuda.is_available() else []

    demos, pos_clips = generate_decoupled_task_demos(
        task, ew, seed, terminate_on_success=terminate_on_success
    )
    with torch.random.fork_rng(devices=fork_devices):
        pairs = [_score_and_embed(scorer, embed, clip, spec["instruction"], feature_backend) for clip in pos_clips]
    anchor_scores = [p[0] for p in pairs]
    anchor_feats = np.stack([p[1] for p in pairs])
    raw_thr = float(np.nextafter(min(anchor_scores), -np.inf))

    dmat = np.maximum(0.0, 1.0 - anchor_feats @ anchor_feats.T)
    np.fill_diagonal(dmat, np.inf)
    radius = float(np.median(dmat.min(axis=1)) / 2.0)

    demo_base = ReplayBuffer(capacity=len(demos) + 64, device="cpu", use_drq=False)
    replay_base = ReplayBuffer(capacity=20000, device="cpu", use_drq=False)
    for tr in demos:
        demo_base.add(*tr)
        replay_base.add(*tr)

    policy_base, learner_base = new_sac_learner(
        int(spec["state_dim"]),
        int(spec["action_dim"]),
        seed,
        discount=float(spec["discount"]),
        temperature_init=float(spec["temp_init"]),
        target_entropy=spec["target_entropy"],
        bootstrap_on_trunc=bootstrap_on_trunc,
    )
    base_batches = make_rlpd_uniform_iter(demo_base, replay_base, np.random.default_rng(seed), batch_size=64)

    # Shared Phase-1 poisoned training under decoupled physical termination/truncation
    poison_transitions: list[tuple] = []
    poison_meta: list[dict] = []
    past_truth_base: list[int] = []
    p1_fp = p1_tp = p1_fn = p1_tn = 0

    for ep in range(1, poison_episodes + 1):
        raw_steps, info, video = rollout_decoupled_episode(
            task, ew, sched[ep - 1], policy_base, mode="stochastic", terminate_on_success=terminate_on_success, capture=True
        )
        with torch.random.fork_rng(devices=fork_devices):
            score, feat = _score_and_embed(scorer, embed, video, spec["instruction"], feature_backend)
        truth = int(info["is_success"])
        raw_rew = int(score > raw_thr)
        p1_fp += int(raw_rew == 1 and truth == 0)
        p1_tp += int(raw_rew == 1 and truth == 1)
        p1_fn += int(raw_rew == 0 and truth == 1)
        p1_tn += int(raw_rew == 0 and truth == 0)

        ep_trs = record_decoupled_episode(
            raw_steps,
            episode_reward=float(raw_rew),
            horizon=h,
            terminate_on_success=terminate_on_success,
        )
        start_idx = replay_base.position
        for tr in ep_trs:
            replay_base.add(*tr)
            poison_transitions.append(tr)
        end_idx = replay_base.position - 1

        poison_meta.append(
            {
                "ep": ep,
                "start_idx": start_idx,
                "end_idx": end_idx,
                "feat": feat,
                "score": score,
                "raw_rew": raw_rew,
                "truth": truth,
            }
        )
        past_truth_base.append(truth)
        for _ in range(n_upd):
            learner_base.update(base_batches)

    pre_eval = eval_held_out_task(task, evw, policy_base)

    # Fixed task-agnostic uniform random subset of K delayed confirmations
    rng_fb = np.random.default_rng(seed + 777)
    k_sel = min(int(fixed_k), len(poison_meta))
    sel_positions = sorted(int(i) for i in rng_fb.choice(len(poison_meta), size=k_sel, replace=False))

    fixed_ver, confirmed_map, audit_prob = _build_arm_verifier(
        radius,
        seed,
        ARM_VERIFIER_SPECS["relabel_uniform"]["kw"],
        anchor_feats,
        anchor_scores,
        raw_thr,
        poison_meta,
        sel_positions,
    )
    selected_eps = [int(poison_meta[pos]["ep"]) for pos in sel_positions]
    conf_fp = sum(int(poison_meta[pos]["raw_rew"] == 1 and poison_meta[pos]["truth"] == 0) for pos in sel_positions)
    conf_tp = sum(int(poison_meta[pos]["raw_rew"] == 1 and poison_meta[pos]["truth"] == 1) for pos in sel_positions)
    conf_tn = sum(int(poison_meta[pos]["raw_rew"] == 0 and poison_meta[pos]["truth"] == 0) for pos in sel_positions)
    conf_fn = sum(int(poison_meta[pos]["raw_rew"] == 0 and poison_meta[pos]["truth"] == 1) for pos in sel_positions)

    probe_pur = ConformalPurifier(
        fixed_ver, replay_capacity=20000, alpha=0.05, unlearn_passes=0, unlearn_weight=1.0, seed=seed + 100
    )
    for pm in poison_meta:
        p_prior = vlm_prior_from_score(float(pm["score"]), raw_thr, scale=fixed_ver.prior_scale)
        probe_pur.remember_trajectory(
            pm["ep"],
            pm["start_idx"],
            pm["end_idx"],
            pm["feat"],
            pm["raw_rew"] > 0,
            confirmed_map.get(pm["end_idx"]),
            float(pm["raw_rew"]),
            vlm_prior=p_prior,
            audit_prob=audit_prob,
        )
    q_conf = float(probe_pur.conformal_threshold())
    nov_thr = float(fixed_ver.effective_novelty_threshold())

    probe_replay = ReplayBuffer(capacity=20000, device="cpu", use_drq=False)
    for tr in demos:
        probe_replay.add(*tr)
    for tr in poison_transitions:
        probe_replay.add(*tr)
    probe_pur.purify_replay(
        probe_replay, allow_soft_restore=False, queue_mode="uniform", preserve_positive_consensus=False
    )
    revoked_p1_meta = [pm for pm in poison_meta if pm["raw_rew"] >= 1 and float(probe_replay.rewards[pm["end_idx"]].item()) < 0.5]
    pre_q = _measure_q_summary(learner_base, replay_base, revoked_p1_meta, [pm["end_idx"] for pm in poison_meta])

    print(
        f"[{task} seed={seed} {feature_backend} {termination_mode}] pre={pre_eval}/9 | "
        f"P1 pos={p1_fp + p1_tp} (FP={p1_fp}, TP={p1_tp}) | K={k_sel} (FP_hit={conf_fp}, TP_hit={conf_tp}) | "
        f"probe_revoked={len(revoked_p1_meta)} | probe_q_conf={q_conf:.3f} nov_thr={nov_thr:.3f}",
        flush=True,
    )

    snap_py = random.getstate()
    snap_np = np.random.get_state()
    snap_torch = torch.random.get_rng_state()

    arm_results: dict[str, dict] = {}
    ranking = None
    p1_end_set = {pm["end_idx"] for pm in poison_meta}

    for arm in arms:
        if arm not in ARM_VERIFIER_SPECS:
            raise ValueError(f"Unsupported arm: {arm}")
        spec_arm = ARM_VERIFIER_SPECS[arm]
        random.setstate(snap_py)
        np.random.set_state(snap_np)
        torch.random.set_rng_state(snap_torch)

        arm_lrn = deepcopy(learner_base)
        assert arm_lrn.bootstrap_on_trunc == bootstrap_on_trunc, (
            f"bootstrap_on_trunc lost in deepcopy: {arm_lrn.bootstrap_on_trunc} != {bootstrap_on_trunc}"
        )
        arm_pol = arm_lrn.policy
        demo_buf = ReplayBuffer(capacity=len(demos) + 64, device="cpu", use_drq=False)
        replay = ReplayBuffer(capacity=20000, device="cpu", use_drq=False)
        for tr in demos:
            demo_buf.add(*tr)
            replay.add(*tr)
        for tr in poison_transitions:
            replay.add(*tr)

        ver_arm = linear_head = None
        arm_q_conf = arm_nov_thr = None
        arm_gate_active, arm_gate_info = False, {}
        if "kw" in spec_arm:
            ver_arm, _, arm_audit_prob = _build_arm_verifier(
                radius,
                seed,
                spec_arm["kw"],
                anchor_feats,
                anchor_scores,
                raw_thr,
                poison_meta,
                sel_positions,
            )
            arm_q_conf = float(ver_arm.conformal_threshold(alpha=0.05))
            arm_nov_thr = float(ver_arm.effective_novelty_threshold())
            arm_gate_active, arm_gate_info = ver_arm.is_override_active()
        elif arm == "linear_full":
            labeled = [poison_meta[pos] for pos in sel_positions]
            linear_head = SimpleLinearReward(
                [*anchor_feats, *(p["feat"] for p in labeled)],
                [1] * len(anchor_feats) + [confirmed_map[p["end_idx"]] for p in labeled],
            )
        done_trunc_ok = True
        revoked_p1_count = 0
        p1_soft_keep_count = 0

        if spec_arm["purify"]:
            pur_arm = ConformalPurifier(
                ver_arm, replay_capacity=20000, alpha=0.05, unlearn_passes=0, unlearn_weight=1.0, seed=seed + 100
            )
            for pm in poison_meta:
                p_prior = vlm_prior_from_score(float(pm["score"]), raw_thr, scale=ver_arm.prior_scale)
                pur_arm.remember_trajectory(
                    pm["ep"],
                    pm["start_idx"],
                    pm["end_idx"],
                    pm["feat"],
                    pm["raw_rew"] > 0,
                    confirmed_map.get(pm["end_idx"]),
                    float(pm["raw_rew"]),
                    vlm_prior=p_prior,
                    audit_prob=arm_audit_prob,
                )
            n_pre = replay.position
            saved_dones = replay.dones[:n_pre].clone()
            saved_truncateds = replay.truncateds[:n_pre].clone()
            saved_rewards = replay.rewards[:n_pre].clone()

            rev_c, _, queued_steps = pur_arm.purify_replay(
                replay, allow_soft_restore=False, queue_mode="uniform", preserve_positive_consensus=False
            )
            revoked_p1_count = int(rev_c)
            assert queued_steps == 0 and len(pur_arm.reverse_stage_queue) == 0
            if arm == "relabel_uniform":
                assert rev_c == len(revoked_p1_meta), f"Revoked mismatch: {rev_c} != {len(revoked_p1_meta)}"
            assert abs(pur_arm.conformal_threshold() - arm_q_conf) <= 1e-9
            assert abs(ver_arm.effective_novelty_threshold() - arm_nov_thr) <= 1e-9
            assert_done_trunc_unchanged(replay, saved_dones, saved_truncateds, n_pre)
            for idx in range(n_pre):
                if idx not in p1_end_set:
                    assert float(replay.rewards[idx].item()) == float(saved_rewards[idx].item()), (
                        f"Non-terminal reward mutated at idx={idx}"
                    )
            if ver_arm.uses_guarded_mode():
                for pm in poison_meta:
                    if confirmed_map.get(pm["end_idx"]) is None:
                        p_prior = vlm_prior_from_score(float(pm["score"]), raw_thr, scale=ver_arm.prior_scale)
                        _, _, p1_reason = ver_arm.predict_verified(
                            pm["feat"],
                            vlm_prior=p_prior,
                            vlm_positive=(pm["raw_rew"] > 0),
                            q_conf=arm_q_conf,
                            allow_restore=False,
                        )
                        if p1_reason == "ood_vlm_keep_soft":
                            p1_soft_keep_count += 1

        elif arm in ("confirmed_only", "linear_full"):
            repair_baseline_history(replay.rewards, poison_meta, confirmed_map, linear_head)
            revoked_p1_count = sum(
                pm["raw_rew"] == 1 and replay.rewards[pm["end_idx"]].item() < 0.5 for pm in poison_meta
            )

        # Phase-1 confusion counts after optional purification
        hist_rev_fp = hist_rev_tp = hist_res_fp = hist_res_tp = hist_ret_fp = hist_ret_tp = 0
        for pm in poison_meta:
            old_pos = pm["raw_rew"] >= 1
            new_pos = float(replay.rewards[pm["end_idx"]].item()) >= 0.5
            is_true = bool(pm["truth"])
            if old_pos and not new_pos:
                hist_rev_fp += int(not is_true)
                hist_rev_tp += int(is_true)
            elif (not old_pos) and new_pos:
                hist_res_fp += int(not is_true)
                hist_res_tp += int(is_true)
            if new_pos:
                hist_ret_fp += int(not is_true)
                hist_ret_tp += int(is_true)
        hist_tp_ret = float(hist_ret_tp / p1_tp) if p1_tp > 0 else None

        batches = make_rlpd_uniform_iter(demo_buf, replay, np.random.default_rng(seed + 100), batch_size=64)

        p1_end_indices = [pm["end_idx"] for pm in poison_meta]
        p2_end_indices: list[int] = []
        p2_truths: list[int] = []
        eval_records: list[dict] = []
        upd = critic_updates = actor_updates = 0
        train_wall_s = 0.0
        new_train_succ = new_train_ever = new_lost = 0
        new_iss_fp = new_iss_tp = new_iss_fn = 0
        p2_soft_keep_count = 0
        q_start = _measure_q_summary(arm_lrn, replay, revoked_p1_meta, p1_end_indices)
        max_abs_q = float(q_start["max_abs_q"])

        for rec_ep in range(1, recovery_episodes + 1):
            ep = poison_episodes + rec_ep
            t_ep0 = time.perf_counter()
            raw_steps, info, video = rollout_decoupled_episode(
                task,
                ew,
                sched[ep - 1],
                arm_pol,
                mode="stochastic",
                terminate_on_success=terminate_on_success,
                capture=True,
            )
            truth = int(info["is_success"])
            new_train_succ += truth
            new_train_ever += int(info["ever_success"])
            new_lost += int(info["success_lost_before_end"])

            with torch.random.fork_rng(devices=fork_devices):
                score, feat = _score_and_embed(scorer, embed, video, spec["instruction"], feature_backend)

            if linear_head is not None:
                issued = linear_head.predict(feat)
            elif ver_arm is None:
                issued = int(score > raw_thr)
            elif ver_arm.uses_guarded_mode():
                issued, _, p2_reason = ver_arm.predict_verified(
                    feat, score, raw_thr, q_conf=arm_q_conf, allow_restore=None
                )
                if p2_reason == "ood_vlm_keep_soft":
                    p2_soft_keep_count += 1
            elif ver_arm.head.alphas is not None:
                mean, std, nov = ver_arm.head.predict(feat)
                pess = mean - ver_arm.lcb_beta * std
                issued = int(pess > arm_q_conf and nov <= arm_nov_thr)
            else:
                issued = int(score > raw_thr)

            new_iss_fp += int(issued == 1 and truth == 0)
            new_iss_tp += int(issued == 1 and truth == 1)
            new_iss_fn += int(issued == 0 and truth == 1)

            ep_trs = record_decoupled_episode(
                raw_steps,
                episode_reward=float(issued),
                horizon=h,
                terminate_on_success=terminate_on_success,
            )
            for tr in ep_trs:
                replay.add(*tr)
            p2_end_indices.append(replay.position - 1)
            p2_truths.append(truth)

            for _ in range(n_upd):
                arm_lrn.update(batches)
                upd += 1
                critic_updates += 1
                actor_updates += 1

            train_wall_s += time.perf_counter() - t_ep0

            if rec_ep in Q_LOG_REC_EPS:
                q_snap = _measure_q_summary(arm_lrn, replay, revoked_p1_meta, p1_end_indices + p2_end_indices)
                assert math.isfinite(q_snap["max_abs_q"]), f"Non-finite Q at rec_ep={rec_ep}"
                max_abs_q = max(max_abs_q, float(q_snap["max_abs_q"]))

            ev = eval_held_out_task(task, evw, arm_pol)
            eval_records.append(
                {
                    "episode": ep,
                    "rec_ep": rec_ep,
                    "updates": upd,
                    "train_wall_s": float(train_wall_s),
                    "eval": int(ev),
                    "eval_rate": float(ev / 9.0),
                }
            )

        q_final = _measure_q_summary(arm_lrn, replay, revoked_p1_meta, p1_end_indices + p2_end_indices)
        assert math.isfinite(q_final["max_abs_q"])
        max_abs_q = max(max_abs_q, float(q_final["max_abs_q"]))

        all_end_indices = p1_end_indices + p2_end_indices
        all_truths = past_truth_base + p2_truths
        decoupling_check = summarize_replay_decoupling(replay, all_end_indices, all_truths)

        p1_rfp = sum(
            1
            for idx, tr_val in zip(p1_end_indices, past_truth_base, strict=True)
            if float(replay.rewards[idx].item()) >= 0.5 and tr_val == 0
        )
        p2_rfp = sum(
            1
            for idx, tr_val in zip(p2_end_indices, p2_truths, strict=True)
            if float(replay.rewards[idx].item()) >= 0.5 and tr_val == 0
        )
        final_rtp = sum(
            1
            for idx, tr_val in zip(all_end_indices, all_truths, strict=True)
            if float(replay.rewards[idx].item()) >= 0.5 and tr_val == 1
        )
        final_rfn = sum(
            1
            for idx, tr_val in zip(all_end_indices, all_truths, strict=True)
            if float(replay.rewards[idx].item()) < 0.5 and tr_val == 1
        )
        tot_true = sum(all_truths)

        f8 = find_first_threshold(eval_records, 8, streak=1)
        s8 = find_first_threshold(eval_records, 8, streak=3)
        f7 = find_first_threshold(eval_records, 7, streak=1)
        s7 = find_first_threshold(eval_records, 7, streak=3)
        last10_mean = float(np.mean([r["eval"] for r in eval_records[-10:]]))

        arm_results[arm] = {
            "pre_eval": int(pre_eval),
            "pre_eval_rate": float(pre_eval / 9.0),
            "last10_eval_mean": last10_mean,
            "last10_eval_rate": float(last10_mean / 9.0),
            "final_eval": int(eval_records[-1]["eval"]),
            "final_eval_rate": float(eval_records[-1]["eval_rate"]),
            "recovery_auc": float(np.mean([r["eval_rate"] for r in eval_records])),
            "first_8of9": f8,
            "stable_8of9": s8,
            "first_7of9": f7,
            "stable_7of9": s7,
            "first_8of9_retention": compute_retention_metrics(eval_records, f8, target=8),
            "stable_8of9_retention": compute_retention_metrics(eval_records, s8, target=8),
            "first_7of9_retention": compute_retention_metrics(eval_records, f7, target=7),
            "stable_7of9_retention": compute_retention_metrics(eval_records, s7, target=7),
            "hist_revoked_fp": hist_rev_fp,
            "hist_revoked_tp": hist_rev_tp,
            "hist_restored_fp": hist_res_fp,
            "hist_restored_tp": hist_res_tp,
            "hist_retained_fp": hist_ret_fp,
            "hist_retained_tp": hist_ret_tp,
            "hist_tp_retention_rate": hist_tp_ret,
            "new_train_success": new_train_succ,
            "new_train_ever_success": new_train_ever,
            "new_success_lost_before_end": new_lost,
            "new_issued_fp": new_iss_fp,
            "new_issued_tp": new_iss_tp,
            "new_issued_fn": new_iss_fn,
            "new_tp_recall": float(new_iss_tp / new_train_succ) if new_train_succ > 0 else None,
            "final_replay_fp": int(p1_rfp + p2_rfp),
            "final_replay_fp_from_phase1": int(p1_rfp),
            "final_replay_fp_from_phase2": int(p2_rfp),
            "final_replay_tp": int(final_rtp),
            "final_replay_fn": int(final_rfn),
            "final_replay_tp_recall": float(final_rtp / tot_true) if tot_true > 0 else None,
            "decoupling_check": decoupling_check,
            "done_trunc_unchanged_after_purify": done_trunc_ok,
            "poison_q_start": q_start,
            "poison_q_final": q_final,
            "max_abs_q": float(max_abs_q),
            "q_conf": arm_q_conf,
            "nov_thr": arm_nov_thr,
            "feedback_episodes_used": [] if arm == "raw_vlm" else selected_eps,
            "additional_confirmations": 0 if arm == "raw_vlm" else k_sel,
            "human_minutes": None,
            "gate_active": 1.0 if arm_gate_active else 0.0,
            "gate_ess": float(arm_gate_info.get("ess", 0.0)),
            "gate_vlm_acc": arm_gate_info.get("vlm_acc"),
            "gate_head_loo_acc": arm_gate_info.get("head_loo_acc"),
            "revoked_p1_count": int(revoked_p1_count),
            "p1_soft_keep_count": int(p1_soft_keep_count),
            "p2_soft_keep_count": int(p2_soft_keep_count),
            "critic_updates_total": int(critic_updates),
            "actor_updates_total": int(actor_updates),
            "train_wall_s": float(train_wall_s),
            "eval_records": eval_records,
        }

        if ranking_clips_path is not None and arm == "relabel_uniform":
            def score_ranking_clip(video):
                score, feature = _score_and_embed(scorer, embed, video, spec["instruction"], feature_backend)
                raw = int(score > raw_thr)
                if ver_arm.head.alphas is None:
                    return raw, raw
                mean, std, novelty = ver_arm.head.predict(feature)
                cover = int(mean - ver_arm.lcb_beta * std > arm_q_conf and novelty <= arm_nov_thr)
                return raw, cover

            before_rows, before_clips = collect_reward_ranking_rollouts(
                task, evw, policy_base, score_ranking_clip, fork_devices=fork_devices,
            )
            after_rows, after_clips = collect_reward_ranking_rollouts(
                task, evw, arm_pol, score_ranking_clip, fork_devices=fork_devices,
            )
            ranking = summarize_reward_ranking(before_rows, after_rows, gamma=float(spec["discount"]))
            ranking_clips_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = ranking_clips_path.with_suffix(".tmp")
            with tmp.open("wb") as fh:
                np.savez_compressed(fh, before=before_clips, after=after_clips)
            tmp.replace(ranking_clips_path)
            ranking["clips_file"] = ranking_clips_path.name

        s8_s = f"u{s8['updates']}" if s8 else "-"
        s7_s = f"u{s7['updates']}" if s7 else "-"
        print(
            f"  [{arm:26s}] last10={last10_mean:.2f}/9 final={eval_records[-1]['eval']}/9 "
            f"s8={s8_s:5s} s7={s7_s:5s} | rFP={p1_rfp + p2_rfp:2d} (P1={p1_rfp:2d},P2={p2_rfp:2d}) "
            f"newFP={new_iss_fp:2d} newFN={new_iss_fn:2d} | q={arm_q_conf} g={int(arm_gate_active)} | max|Q|={max_abs_q:.3f}",
            flush=True,
        )

    c_counts = {r["critic_updates_total"] for r in arm_results.values()}
    a_counts = {r["actor_updates_total"] for r in arm_results.values()}
    assert len(c_counts) == 1 and len(a_counts) == 1, f"Update mismatch: C={c_counts}, A={a_counts}"

    return {
        "task": task,
        "seed": seed,
        "feature_backend": feature_backend,
        "dinov2_loaded": embed is not None,
        "termination_mode": termination_mode,
        "bootstrap_on_trunc": bool(bootstrap_on_trunc),
        "poison_episodes": poison_episodes,
        "recovery_episodes": recovery_episodes,
        "updates_per_episode": n_upd,
        "pre_eval": int(pre_eval),
        "pre_eval_rate": float(pre_eval / 9.0),
        "expert_demo_episodes": sum(bool(tr[4] or tr[5]) for tr in demos),
        "positive_anchors_from_demos": len(anchor_feats),
        "feedback_source": "simulator_episode_outcome",
        **({"reward_ranking": ranking} if ranking is not None else {}),
        "poison_stats": {
            "fp": p1_fp,
            "tp": p1_tp,
            "fn": p1_fn,
            "tn": p1_tn,
            "raw_pos": p1_fp + p1_tp,
        },
        "feedback": {
            "k": k_sel,
            "selected_eps": selected_eps,
            "confirmed_fp": conf_fp,
            "confirmed_tp": conf_tp,
            "confirmed_tn": conf_tn,
            "confirmed_fn": conf_fn,
            "n_neg_labels": int(fixed_ver.n_neg),
            "q_conf": q_conf,
            "nov_thr": nov_thr,
            "revoked_p1_count": len(revoked_p1_meta),
            "pre_q": pre_q,
        },
        "arms": arm_results,
    }


def _merge_completed_summaries(output_dir: Path, config_base: dict) -> dict:
    per_task = {}
    for task_dir in sorted(output_dir.iterdir()):
        if not task_dir.is_dir():
            continue
        seed_files = sorted(task_dir.glob("seed_*.json"), key=lambda p: int(p.stem.split("_")[1]))
        if not seed_files:
            continue
        runs = [json.loads(p.read_text(encoding="utf-8")) for p in seed_files]
        max_upd = int(runs[0]["recovery_episodes"]) * int(runs[0]["updates_per_episode"])
        task_sum = summarize_task_runs(
            runs, max_updates=max_upd, recovery_episodes=int(runs[0]["recovery_episodes"])
        )
        task_out = {
            "task": task_dir.name,
            "seeds": [int(r["seed"]) for r in runs],
            "termination_mode": runs[0]["termination_mode"],
            "bootstrap_on_trunc": bool(runs[0].get("bootstrap_on_trunc", True)),
            "poison_episodes": runs[0]["poison_episodes"],
            "recovery_episodes": runs[0]["recovery_episodes"],
            "updates_per_episode": runs[0]["updates_per_episode"],
            "summary": task_sum,
        }
        _write_json_atomic(task_dir / "summary.json", task_out)
        per_task[task_dir.name] = task_sum

    merged = {
        "config": config_base,
        "tasks": list(per_task.keys()),
        "per_task": per_task,
    }
    _write_json_atomic(output_dir / "summary.json", merged)
    return merged


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RESULTS_DIR / "decoupled_core_control")
    parser.add_argument("--tasks", nargs="+", default=list(DEFAULT_TASKS), choices=tuple(TASK_SPECS.keys()))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    parser.add_argument("--arms", nargs="+", default=list(DEFAULT_ARMS), choices=tuple(ARM_VERIFIER_SPECS.keys()))
    parser.add_argument("--feature-backend", choices=FEATURE_BACKENDS, default="dinov2")
    parser.add_argument("--termination-mode", choices=("env_horizon", "goal_terminated"), default="env_horizon")
    parser.add_argument("--no-bootstrap-on-trunc", action="store_true")
    parser.add_argument("--poison-episodes", type=int, default=25)
    parser.add_argument("--recovery-episodes", type=int, default=55)
    parser.add_argument("--fixed-k", type=int, default=8)
    parser.add_argument("--reward-ranking", action="store_true", help="Save paired fixed-horizon VLM/CoVeR scores and videos")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--merge-only", action="store_true")
    args = parser.parse_args()
    if args.reward_ranking and ("relabel_uniform" not in args.arms or args.termination_mode != "env_horizon"):
        parser.error("--reward-ranking requires the relabel_uniform arm and env_horizon")

    bootstrap_on_trunc = not args.no_bootstrap_on_trunc
    args.output.mkdir(parents=True, exist_ok=True)
    config_base = {
        "tasks": list(args.tasks),
        "seeds": [int(s) for s in args.seeds],
        "arms": list(args.arms),
        "feature_backend": args.feature_backend,
        "dinov2_loaded": bool(args.feature_backend == "dinov2"),
        "termination_mode": args.termination_mode,
        "bootstrap_on_trunc": bool(bootstrap_on_trunc),
        "poison_episodes": int(args.poison_episodes),
        "recovery_episodes": int(args.recovery_episodes),
        "fixed_k": int(args.fixed_k),
        "feedback_selection": "uniform_random_all_phase1",
        "sampling": "uniform_rlpd_50_50",
        **({"reward_ranking": True} if args.reward_ranking else {}),
    }

    if args.merge_only:
        merged = _merge_completed_summaries(args.output, config_base)
        print(f"Merged summaries for tasks={merged['tasks']} into {args.output / 'summary.json'}")
        return

    torch.set_num_threads(2)
    scorer = USBScorer(DEFAULT_MODEL, torch.device("cuda"))
    embed = DINOv2VideoFeatures(device="cuda", pool_mode="spatial") if args.feature_backend == "dinov2" else None

    for task in args.tasks:
        pending = [
            seed
            for seed in args.seeds
            if not (
                args.resume
                and _seed_result_path(args.output, task, seed).is_file()
                and (not args.reward_ranking or (args.output / task / f"reward_ranking_{seed}.npz").is_file())
            )
        ]
        if not pending:
            print(f"All requested seeds already finished for {task}; merging.", flush=True)
            continue
        with make_task_env(task, render_size=128) as ew, make_task_env(task, render_size=128) as evw:
            for seed in pending:
                res = run_seed(
                    task,
                    seed,
                    ew,
                    evw,
                    scorer,
                    embed,
                    feature_backend=args.feature_backend,
                    termination_mode=args.termination_mode,
                    poison_episodes=args.poison_episodes,
                    recovery_episodes=args.recovery_episodes,
                    fixed_k=args.fixed_k,
                    arms=list(args.arms),
                    bootstrap_on_trunc=bootstrap_on_trunc,
                    ranking_clips_path=(
                        args.output / task / f"reward_ranking_{seed}.npz" if args.reward_ranking else None
                    ),
                )
                _write_json_atomic(_seed_result_path(args.output, task, seed), res)
                _merge_completed_summaries(args.output, config_base)

    merged = _merge_completed_summaries(args.output, config_base)
    print("\n=== Decoupled Core Recovery Summary ===", flush=True)
    for task, t_sum in merged["per_task"].items():
        print(f"Task: {task}", flush=True)
        for arm, v in t_sum["arms"].items():
            print(
                f"  {arm:15s} | pre={v['pre_eval_rate_mean']*100:5.1f}% | "
                f"last10={v['last10_eval_rate_mean']*100:5.1f}% | final={v['final_eval_rate_mean']*100:5.1f}% | "
                f"s8={v['solved_stable_8of9']}/{v['n_seeds']} s7={v['solved_stable_7of9']}/{v['n_seeds']} | "
                f"rFP={v['final_replay_fp_mean']:.1f} (P1={v['final_replay_fp_from_phase1_mean']:.1f},"
                f"P2={v['final_replay_fp_from_phase2_mean']:.1f}) | "
                f"newFP={v['new_issued_fp_mean']:.1f} newFN={v['new_issued_fn_mean']:.1f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
