"""Study SAC policy & replay recovery after reward misjudgments and delayed feedback."""

import argparse
from copy import deepcopy
import json
import random
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

from gym_hil import GymRenderingSpec
from lerobot.rl.buffer import ReplayBuffer

USB_DIR = Path(__file__).resolve().parent
if str(USB_DIR) not in sys.path:
    sys.path.insert(0, str(USB_DIR))

import cover.envs  # noqa: F401
from cover.online_head_verify import DualSpeedCoVeR  # noqa: E402
from cover.paths import MODEL_PATH as DEFAULT_MODEL, RESULTS_DIR, USB_DATASET_PATH as DEFAULT_DATASET  # noqa: E402
from cover.policy_study import calibrate, load_dataset  # noqa: E402
from cover.risk_verify import OnlineFalsePositiveRisk  # noqa: E402
from cover.usb_perception import USBScorer  # noqa: E402
from cover.usb_rollouts import EVAL_SEEDS  # noqa: E402
from cover.visual_features import DINOv2VideoFeatures  # noqa: E402
from live_sac import DECISIONS, audit_episode, new_learner, rollout, training_schedule  # noqa: E402


def eval_held_out(env, policy) -> int:
    was_training = policy.training
    policy.eval()
    solved = 0
    try:
        with torch.random.fork_rng(devices=[]):
            for reset_seed in EVAL_SEEDS:
                _, row, _ = rollout(env, reset_seed, policy, mode="deterministic", capture=False)
                solved += int(row["full"])
    finally:
        policy.train(was_training)
    return solved


def replay_fp_count(replay: ReplayBuffer, past_truth: list[int]) -> int:
    if not past_truth:
        return 0
    pos = replay.rewards[DECISIONS - 1 : replay.size : DECISIONS].numpy()
    return int(pos @ (1 - np.asarray(past_truth)))


def reset_critic_and_consolidate(learner, batches, updates: int = 32):
    learner._init_critics(1)
    learner._init_temperature(1)
    learner.make_optimizers_and_scheduler()
    for _ in range(updates):
        learner.update(batches)


def new_cover(calibration, seed: int):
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
        seed=seed,
    )
    for anchor in calibration.features:
        verifier.add_label(anchor, 1)
    risk = OnlineFalsePositiveRisk(calibration.threshold, target=0.05, step=0.1, audit_floor=0.10, fn_step=0.10)
    return verifier, risk


def run_scenario_a(env, eval_env, scorer, embed, calibration, seed: int, poison_eps: int = 30, total_eps: int = 100):
    """Poison ep 1..poison_eps with raw VLM, then test 3 paired recovery branches."""
    schedule = training_schedule(seed, total_eps)
    return _run_scenario_a_clean(env, eval_env, scorer, embed, calibration, seed, schedule, poison_eps, total_eps)


def _run_scenario_a_clean(env, eval_env, scorer, embed, calibration, seed: int, schedule, poison_eps: int, total_eps: int):
    policy, learner = new_learner(seed)
    base_replay = ReplayBuffer(capacity=total_eps * DECISIONS, device="cpu", use_drq=False)
    base_batches = base_replay.get_iterator(batch_size=64, async_prefetch=False, queue_size=1)
    transition_log = []
    terminal_log = []
    past_truth_base = []
    poison_issued_fp = 0
    poison_train_full = 0

    for ep in range(1, poison_eps + 1):
        fixture = schedule[ep - 1]
        mode = "warmup" if ep <= 12 else "stochastic"
        trans, out, video = rollout(env, fixture, policy, mode=mode, capture=True)
        with torch.random.fork_rng(devices=[]):
            score = float(scorer(video))
            feat = embed(video)
        raw_rew = int(score > calibration.threshold)
        truth = int(out["full"])
        poison_train_full += truth
        poison_issued_fp += int(raw_rew and not truth)
        term_idx = base_replay.position + DECISIONS - 1
        for t, (obs, act, next_obs) in enumerate(trans):
            done = t == DECISIONS - 1
            rew = float(raw_rew if done else 0)
            base_replay.add(obs, act, rew, next_obs, done, False)
            transition_log.append((obs, act, rew, next_obs, done))
        terminal_log.append((term_idx, feat, raw_rew > 0))
        past_truth_base.append(truth)
        if ep > 12:
            for _ in range(8):
                learner.update(base_batches)

    pre_eval = eval_held_out(eval_env, policy)
    pre_replay_fp = replay_fp_count(base_replay, past_truth_base)
    snap_torch_rng = torch.random.get_rng_state()
    snap_np_rng = np.random.get_state()

    arm_results = {}
    checkpoints = (40, 50, 60, 80, 100)
    for arm in ("fix_future_only", "cover_relabel", "cover_relabel_reset"):
        torch.random.set_rng_state(snap_torch_rng)
        np.random.set_state(snap_np_rng)
        arm_learner = deepcopy(learner)
        arm_policy = arm_learner.policy
        arm_replay = ReplayBuffer(capacity=total_eps * DECISIONS, device="cpu", use_drq=False)
        for tr in transition_log:
            arm_replay.add(*tr, False)
        arm_batches = arm_replay.get_iterator(batch_size=64, async_prefetch=False, queue_size=1)
        past_truth = list(past_truth_base)

        verifier, risk = new_cover(calibration, seed)
        if arm != "fix_future_only":
            for t_idx, f_vec, v_pos in terminal_log:
                verifier.remember(t_idx, f_vec, v_pos, None)
        audit_rng = random.Random(seed + 20_000)

        eval_curve = {poison_eps: pre_eval}
        peak_replay_fp = pre_replay_fp
        revoked_total = 0
        restored_total = 0
        queries = 0
        new_issued_fp = 0
        reset_ep = None
        first_8of9 = poison_eps if pre_eval >= 8 else None
        first_9of9 = poison_eps if pre_eval >= 9 else None

        for ep in range(poison_eps + 1, total_eps + 1):
            fixture = schedule[ep - 1]
            trans, out, video = rollout(env, fixture, arm_policy, mode="stochastic", capture=True)
            with torch.random.fork_rng(devices=[]):
                score = float(scorer(video))
                feat = embed(video)
            truth = int(out["full"])
            with torch.no_grad():
                q_term = float(arm_learner._critic_forward(trans[-1][0], trans[-1][1], use_target=True).mean().item())
            critic_high = q_term >= 0.40

            issued, threshold, audit = audit_episode(
                verifier, risk, arm_replay, feat, score, ep, truth, past_truth, audit_rng, 10, critic_high=critic_high
            )
            if audit.get("current_label") is not None or audit.get("historical_label") is not None:
                queries += 1
            rev = int(audit.get("revoked", 0))
            res = int(audit.get("restored", 0))
            revoked_total += rev
            restored_total += res
            new_issued_fp += int(issued and not truth)

            term_idx = arm_replay.position + DECISIONS - 1
            for t, (obs, act, next_obs) in enumerate(trans):
                done = t == DECISIONS - 1
                arm_replay.add(obs, act, float(issued if done else 0), next_obs, done, False)
            verifier.remember(term_idx, feat, score > threshold, audit["current_label"])
            past_truth.append(truth)

            if arm == "cover_relabel_reset" and reset_ep is None and rev >= 5:
                reset_critic_and_consolidate(arm_learner, arm_batches, updates=32)
                reset_ep = ep

            for _ in range(8):
                arm_learner.update(arm_batches)

            cur_rfp = replay_fp_count(arm_replay, past_truth)
            peak_replay_fp = max(peak_replay_fp, cur_rfp)

            if ep in checkpoints or ep % 5 == 0:
                if ep in checkpoints:
                    ev = eval_held_out(eval_env, arm_policy)
                    eval_curve[ep] = ev
                    if first_8of9 is None and ev >= 8:
                        first_8of9 = ep
                    if first_9of9 is None and ev >= 9:
                        first_9of9 = ep

        arm_results[arm] = {
            "pre_eval": pre_eval,
            "pre_replay_fp": pre_replay_fp,
            "poison_issued_fp": poison_issued_fp,
            "poison_train_full": poison_train_full,
            "peak_replay_fp": peak_replay_fp,
            "final_replay_fp": replay_fp_count(arm_replay, past_truth),
            "revoked_total": revoked_total,
            "restored_total": restored_total,
            "recovery_queries": queries,
            "new_issued_fp": new_issued_fp,
            "reset_episode": reset_ep,
            "first_8of9_ep": first_8of9,
            "first_9of9_ep": first_9of9,
            "eval_curve": {str(k): v for k, v in eval_curve.items()},
        }
        print(
            f"[ScenarioA seed={seed} {arm:20s}] pre={pre_eval}/9 (rfp={pre_replay_fp}) -> "
            f"ep40={eval_curve[40]} ep50={eval_curve[50]} ep60={eval_curve[60]} ep80={eval_curve[80]} ep100={eval_curve[100]} | "
            f"rev={revoked_total} final_rfp={arm_results[arm]['final_replay_fp']} q={queries} reset@{reset_ep}",
            flush=True,
        )
    return arm_results


def run_scenario_b(env, eval_env, scorer, embed, calibration, seed: int, delay: int = 15, total_eps: int = 100):
    """Continuous delayed async feedback (delay episodes): provisional enters replay before confirmation."""
    schedule = training_schedule(seed, total_eps)
    checkpoints = (20, 40, 60, 80, 100)
    results = {}

    for arm in ("delayed_relabel", "delayed_relabel_reset"):
        policy, learner = new_learner(seed)
        replay = ReplayBuffer(capacity=total_eps * DECISIONS, device="cpu", use_drq=False)
        batches = replay.get_iterator(batch_size=64, async_prefetch=False, queue_size=1)
        verifier, risk = new_cover(calibration, seed)
        audit_rng = random.Random(seed + 30_000)

        pending = []  # (deliver_ep, term_idx, feat, prov, prob, truth, score, thr, is_history)
        pending_indices = set()
        past_truth = []
        eval_curve = {0: eval_held_out(eval_env, policy)}
        peak_replay_fp = 0
        revoked_total = restored_total = queries = issued_fp = 0
        reset_episodes = []
        last_reset_ep = -100

        for ep in range(1, total_eps + 1):
            # 1. Deliver async feedback whose delay has elapsed
            due = [item for item in pending if item[0] <= ep]
            pending = [item for item in pending if item[0] > ep]
            batch_revoked = 0
            if due:
                for _, t_idx, f_vec, prov, prob, truth, sc, thr, is_hist in due:
                    pending_indices.discard(t_idx)
                    rec = verifier.terminals[t_idx]
                    rec.confirmed_label = truth
                    if is_hist:
                        verifier.confirm_history(rec, truth)
                    else:
                        verifier.add_label(f_vec, truth, hard=(prov != truth))
                        risk.observe(accepted=prov, probability=prob, label=truth, issued=prov, vlm_positive=(sc > thr))
                    queries += 1
                rev, res = verifier.relabel(replay)
                revoked_total += rev
                restored_total += res
                batch_revoked += rev
                if arm == "delayed_relabel_reset" and batch_revoked >= 5 and (ep - last_reset_ep) >= 20:
                    reset_critic_and_consolidate(learner, batches, updates=32)
                    reset_episodes.append(ep)
                    last_reset_ep = ep

            fixture = schedule[ep - 1]
            mode = "warmup" if ep <= 12 else "stochastic"
            trans, out, video = rollout(env, fixture, policy, mode=mode, capture=True)
            with torch.random.fork_rng(devices=[]):
                score = float(scorer(video))
                feat = embed(video)
            truth = int(out["full"])

            critic_high = False
            if ep > 20:
                with torch.no_grad():
                    q_term = float(learner._critic_forward(trans[-1][0], trans[-1][1], use_target=True).mean().item())
                critic_high = q_term >= 0.40

            thr = risk.threshold
            prov, prob, _ = verifier.propose(feat, score, thr, critic_high=critic_high)
            term_idx = replay.position + DECISIONS - 1

            # Issue provisional reward immediately (simulating async delay before feedback arrives)
            for t, (obs, act, next_obs) in enumerate(trans):
                done = t == DECISIONS - 1
                replay.add(obs, act, float(prov if done else 0), next_obs, done, False)
            verifier.remember(term_idx, feat, score > thr, None)
            past_truth.append(truth)
            issued_fp += int(prov and not truth)

            if audit_rng.random() < prob:
                pending.append((ep + delay, term_idx, feat, prov, prob, truth, score, thr, False))
                pending_indices.add(term_idx)
            else:
                # Observe unaudited decision for risk bound
                risk.observe(accepted=prov, probability=prob, label=None, issued=prov, vlm_positive=(score > thr))
                if (ep - 1) % 10 == 0:
                    cand = verifier.history_candidate(replay)
                    if cand is not None and cand.index not in pending_indices:
                        h_ep = cand.index // DECISIONS
                        pending.append((ep + delay, cand.index, cand.feature, 1, 1.0, past_truth[h_ep], 0.0, thr, True))
                        pending_indices.add(cand.index)

            if ep > 12:
                for _ in range(8):
                    learner.update(batches)

            peak_replay_fp = max(peak_replay_fp, replay_fp_count(replay, past_truth))
            if ep in checkpoints:
                eval_curve[ep] = eval_held_out(eval_env, policy)

        results[arm] = {
            "delay": delay,
            "peak_replay_fp": peak_replay_fp,
            "final_replay_fp": replay_fp_count(replay, past_truth),
            "issued_fp": issued_fp,
            "revoked_total": revoked_total,
            "restored_total": restored_total,
            "queries": queries,
            "reset_episodes": reset_episodes,
            "eval_curve": {str(k): v for k, v in eval_curve.items()},
        }
        print(
            f"[ScenarioB seed={seed} {arm:21s}] ep20/40/60/80/100={eval_curve[20]}/{eval_curve[40]}/{eval_curve[60]}/{eval_curve[80]}/{eval_curve[100]} | "
            f"peak_rfp={peak_replay_fp} -> final_rfp={results[arm]['final_replay_fp']} rev={revoked_total} q={queries} resets={reset_episodes}",
            flush=True,
        )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RESULTS_DIR / "usb_insertion" / "rl_recovery_study")
    parser.add_argument("--seeds", nargs="+", type=int, default=[29, 31, 37])
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)

    calibration = calibrate(load_dataset(DEFAULT_DATASET))
    scorer = USBScorer(DEFAULT_MODEL, torch.device("cuda"))
    embed = DINOv2VideoFeatures(device="cuda", pool_mode="spatial")

    spec = GymRenderingSpec(width=192, height=192)
    kwargs = {"render_spec": spec, "image_obs": False}
    all_a, all_b = {}, {}
    with gym.make("cover/PandaUSBInsertion-v0", **kwargs) as env_w, gym.make("cover/PandaUSBInsertion-v0", **kwargs) as eval_w:
        env, eval_env = env_w.unwrapped, eval_w.unwrapped
        for e in (env, eval_env):
            e.model.vis.quality.offsamples = 0
            if e._viewer is not None:
                e._viewer.close()
                e._viewer = None
        for seed in args.seeds:
            all_a[str(seed)] = run_scenario_a(env, eval_env, scorer, embed, calibration, seed)
            all_b[str(seed)] = run_scenario_b(env, eval_env, scorer, embed, calibration, seed)

    out = {"seeds": args.seeds, "scenario_a_early_poison": all_a, "scenario_b_delayed_15": all_b}
    out_file = args.output / "summary.json"
    out_file.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {out_file}", flush=True)


if __name__ == "__main__":
    main()
