"""25-step 3-DoF continuous PandaUSBInsertion-v0 SAC + CoVeR 2.0 / 3.0 purification benchmark."""

import argparse
from copy import deepcopy
import json
import random
import sys
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import torch.nn.functional as F

from gym_hil import GymRenderingSpec
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.gaussian_actor.configuration_gaussian_actor import GaussianActorConfig
from lerobot.policies.gaussian_actor.modeling_gaussian_actor import GaussianActorPolicy
from lerobot.rl.algorithms.sac.configuration_sac import SACAlgorithmConfig
from lerobot.rl.algorithms.sac.sac_algorithm import SACAlgorithm
from lerobot.rl.buffer import ReplayBuffer

USB_DIR = Path(__file__).resolve().parent
if str(USB_DIR) not in sys.path:
    sys.path.insert(0, str(USB_DIR))

from cover.conformal_purify import ConformalPurifier  # noqa: E402
import cover.envs  # noqa: F401, E402
from cover.lighting_utils import apply_lighting, capture_base_lighting  # noqa: E402
from cover.online_head_verify import DualSpeedCoVeR  # noqa: E402
from cover.paths import MODEL_PATH as DEFAULT_MODEL, USB_DATASET_PATH as DEFAULT_DATASET  # noqa: E402
from cover.policy_study import calibrate, load_dataset  # noqa: E402
from cover.risk_verify import OnlineFalsePositiveRisk  # noqa: E402
from cover.rl_sac import MultiStepSAC  # noqa: F401, E402
from cover.usb_perception import USBScorer  # noqa: E402
from cover.usb_rollouts import CAL_SEEDS, EVAL_SEEDS, TRAIN_SEEDS, camera_clip_frame  # noqa: E402
from cover.visual_features import DINOv2VideoFeatures  # noqa: E402

H = 25
OBS_KEY = "observation.state"
TIP_OFF = np.array([0.0, 0.0, 0.021], dtype=np.float32)


def make_obs(raw_obs, prev_act: np.ndarray, step: int) -> dict:
    sock = np.asarray(raw_obs["environment_state"], dtype=np.float32)
    ap = np.asarray(raw_obs["agent_pos"], dtype=np.float32)
    rel = (ap[-3:] - TIP_OFF - sock) * 100.0
    qvel = np.clip(ap[7:14], -2.0, 2.0)
    vec = np.r_[rel, qvel, prev_act, step / H].astype(np.float32)
    return {OBS_KEY: torch.as_tensor(vec).reshape(1, -1)}


class MultiStepSAC(SACAlgorithm):
    """LeRobot SAC subclass supporting epistemic per-sample TD weighting and fresh Bellman targets."""

    def _init_critics(self, action_dim):
        super()._init_critics(action_dim)
        self.critic_target.encoder = deepcopy(self.critic_ensemble.encoder)

    def _prepare_forward_batch(self, batch, *, include_complementary_info: bool = True):
        forward_batch = super()._prepare_forward_batch(
            batch, include_complementary_info=include_complementary_info
        )
        for key in ("td_weight", "fresh_target_mask"):
            if key in batch:
                forward_batch[key] = batch[key]
        return forward_batch

    def _compute_loss_critic(self, batch):
        observations = batch["state"]
        actions = batch["action"]
        observation_features = batch.get("observation_feature")
        rewards = batch["reward"]
        next_observations = batch["next_state"]
        done = batch["done"]
        next_observation_features = batch.get("next_observation_feature")

        with torch.no_grad():
            next_action_preds, next_log_probs, _ = self.policy.actor(next_observations, next_observation_features)
            q_targets = self._critic_forward(
                observations=next_observations,
                actions=next_action_preds,
                use_target=True,
                observation_features=next_observation_features,
            )
            min_q, _ = q_targets.min(dim=0)
            fresh_mask = batch.get("fresh_target_mask")
            if fresh_mask is not None and bool(fresh_mask.any()):
                q_online_next = self._critic_forward(
                    observations=next_observations,
                    actions=next_action_preds,
                    use_target=False,
                    observation_features=next_observation_features,
                )
                min_q_online, _ = q_online_next.min(dim=0)
                refreshed = torch.minimum(min_q, min_q_online.clamp_min(0.0))
                min_q = torch.where(fresh_mask.to(min_q.device) > 0.5, refreshed, min_q)
            if self.config.use_backup_entropy:
                min_q = min_q - (self.temperature * next_log_probs)
            td_target = rewards + (1 - done) * self.config.discount * min_q

        q_preds = self._critic_forward(
            observations=observations,
            actions=actions,
            use_target=False,
            observation_features=observation_features,
        )
        td_target_duplicate = td_target.unsqueeze(0).expand_as(q_preds)
        per_critic = F.mse_loss(input=q_preds, target=td_target_duplicate, reduction="none")
        w = batch.get("td_weight")
        if w is not None:
            w = w.to(per_critic.device).unsqueeze(0)
            return ((per_critic * w).sum(dim=1) / w.sum().clamp_min(1e-6)).sum()
        return per_critic.mean(dim=1).sum()

    def update_critic_only(self, batch_iterator):
        """Step only the critic & target EMA while Actor/temperature stay frozen during reverse sweeps."""
        batch = next(batch_iterator)
        fb = self._prepare_forward_batch(batch, include_complementary_info=True)
        loss_critic = self._compute_loss_critic(fb)
        self.optimizers["critic"].zero_grad()
        loss_critic.backward()
        torch.nn.utils.clip_grad_norm_(self.critic_ensemble.parameters(), max_norm=self.config.grad_clip_norm)
        self.optimizers["critic"].step()
        self._update_target_networks()
        self._optimization_step += 1
        return loss_critic.item()


def new_multistep_learner(seed: int):
    torch.manual_seed(seed)
    cfg = GaussianActorConfig(
        input_features={OBS_KEY: PolicyFeature(FeatureType.STATE, (14,))},
        output_features={"action": PolicyFeature(FeatureType.ACTION, (3,))},
        device="cpu",
        latent_dim=128,
    )
    policy = GaussianActorPolicy(cfg)
    sac = SACAlgorithmConfig.from_policy_config(cfg)
    sac.discount = 0.96
    sac.critic_lr = 1e-3
    sac.actor_lr = 3e-4
    sac.critic_target_update_weight = 0.02
    sac.temperature_init = 0.02
    sac.use_backup_entropy = False
    learner = MultiStepSAC(policy, sac)
    learner.make_optimizers_and_scheduler()
    return policy, learner


def expert_action(info, rng: np.random.Generator) -> np.ndarray:
    off = info["offset_mm"]
    dep = info["depth_mm"]
    if np.linalg.norm(off) > 0.35 and dep < 1.0:
        d = np.array([-off[0], -off[1], -3.0 - dep])
    else:
        d = np.array([-off[0], -off[1], 12.5 - dep])
    d = d + rng.normal(0.0, 0.25, size=3)
    return np.clip(d / 2.0, -1.0, 1.0).astype(np.float32)


def generate_demos(env, seed: int) -> list[tuple]:
    rng = np.random.default_rng(seed)
    demos = []
    for s in (*CAL_SEEDS, *TRAIN_SEEDS, *TRAIN_SEEDS):
        obs, info = env.reset(seed=s)
        pa = np.zeros(3, dtype=np.float32)
        st = make_obs(obs, pa, 0)
        for t in range(1, H + 1):
            a = expert_action(info, rng)
            nobs, _, _, _, info = env.step(a)
            nst = make_obs(nobs, a, t)
            succ = bool(info["is_success"])
            trunc = bool(t == H and not succ)
            demos.append((st, torch.as_tensor(a).reshape(1, 3), float(succ), nst, succ, trunc))
            st, pa = nst, a
            if succ or trunc:
                break
    return demos


def populate_buffer(buf: ReplayBuffer, transitions: list[tuple]):
    for tr in transitions:
        buf.add(*tr)


def sample_rlpd_uniform(demo_buf: ReplayBuffer, replay: ReplayBuffer, batch_size: int = 64):
    d_b = demo_buf.sample(batch_size // 2)
    o_b = replay.sample(batch_size // 2)
    return {
        "state": {OBS_KEY: torch.cat([d_b["state"][OBS_KEY], o_b["state"][OBS_KEY]], dim=0)},
        "action": torch.cat([d_b["action"], o_b["action"]], dim=0),
        "reward": torch.cat([d_b["reward"], o_b["reward"]], dim=0),
        "next_state": {OBS_KEY: torch.cat([d_b["next_state"][OBS_KEY], o_b["next_state"][OBS_KEY]], dim=0)},
        "done": torch.cat([d_b["done"], o_b["done"]], dim=0),
        "truncated": torch.cat([d_b["truncated"], o_b["truncated"]], dim=0),
    }


def make_rlpd_iter(demo_buf: ReplayBuffer, replay: ReplayBuffer, purifier: ConformalPurifier | None = None):
    while True:
        if purifier is not None:
            yield purifier.sample_batch(replay, demo_buf, batch_size=64, obs_key=OBS_KEY)
        else:
            yield sample_rlpd_uniform(demo_buf, replay, batch_size=64)


@torch.no_grad()
def continuous_rollout(
    env,
    reset_seed: int,
    policy,
    *,
    mode: str,
    early_stop: str = "horizon",
    embed=None,
    verifier: DualSpeedCoVeR | None = None,
    capture: bool = True,
):
    obs, info = env.reset(seed=reset_seed)
    frames = [camera_clip_frame(env)] if capture else None
    pa = np.zeros(3, dtype=np.float32)
    st = make_obs(obs, pa, 0)
    transitions = []
    fg_times_ms = []

    for t in range(1, H + 1):
        if mode == "deterministic":
            _, _, mean = policy.actor(st)
            act_t = mean.tanh()
        else:
            act_t = policy.select_action(st)
        act_np = act_t.squeeze(0).numpy()
        nobs, _, _, _, info = env.step(act_np)
        nst = make_obs(nobs, act_np, t)

        need_frame = capture and (t % 2 == 0 or t == H)
        if need_frame:
            frame = camera_clip_frame(env)
            frames.append(frame)

        stop_now = t == H
        if early_stop == "oracle" and info["is_success"]:
            stop_now = True
        elif (
            early_stop == "fast_head"
            and t >= 10
            and t % 2 == 0
            and t < H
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
        if stop_now:
            if capture and t % 2 != 0 and t < H:
                frames.append(camera_clip_frame(env))
            break

    return transitions, env.metrics(), (np.stack(frames) if capture else None), fg_times_ms


def eval_held_out(eval_env, policy) -> tuple[int, float]:
    was = policy.training
    policy.eval()
    solved = 0
    depths = []
    try:
        with torch.random.fork_rng(devices=[]):
            for s in EVAL_SEEDS:
                _, metrics, _, _ = continuous_rollout(
                    eval_env, s, policy, mode="deterministic", early_stop="oracle", capture=False
                )
                solved += int(metrics["is_success"])
                depths.append(float(metrics["depth_mm"]))
    finally:
        policy.train(was)
    return solved, float(np.mean(depths))


def schedule_seeds(seed: int, episodes: int) -> list[int]:
    rng = random.Random(seed)
    out = []
    while len(out) < episodes:
        block = list(TRAIN_SEEDS)
        rng.shuffle(block)
        out.extend(block)
    return out[:episodes]


def init_cover(calibration, seed: int):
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


def replay_traj_fp(replay: ReplayBuffer, traj_indices: list[int], past_truth: list[int]) -> int:
    if not traj_indices:
        return 0
    rewards = np.array([float(replay.rewards[idx].item()) for idx in traj_indices])
    neg = 1.0 - np.asarray(past_truth, dtype=np.float64)
    return int((rewards >= 0.5) @ neg)


def run_online(args, env, eval_env, scorer, embed, calibration, seed: int, arm: str):
    demos = generate_demos(env, seed)
    demo_buf = ReplayBuffer(capacity=len(demos) + 64, device="cpu", use_drq=False)
    replay = ReplayBuffer(capacity=20000, device="cpu", use_drq=False)
    populate_buffer(demo_buf, demos)
    populate_buffer(replay, demos)

    policy, learner = new_multistep_learner(seed)
    verifier = risk = purifier = None
    if arm in ("cover_v2", "cover_v3"):
        verifier, risk = init_cover(calibration, seed)
        if arm == "cover_v3":
            purifier = ConformalPurifier(
                verifier, replay_capacity=20000, alpha=0.05, unlearn_passes=2, unlearn_weight=1.0, seed=seed
            )

    batches = make_rlpd_iter(demo_buf, replay, purifier=purifier)
    audit_rng = random.Random(seed + 10_000)
    base_light = capture_base_lighting(env.model)
    eval_base_light = capture_base_lighting(eval_env.model)
    apply_lighting(env.model, base_light, "normal")
    apply_lighting(eval_env.model, eval_base_light, "normal")

    checkpoints = (20, 40, 60, 80, 100)
    eval_curve = {"0": eval_held_out(eval_env, policy)[0]}
    traj_end_indices, past_truth = [], []
    issued_fp = issued_pos = queries = revoked_tot = restored_tot = 0
    fg_ms_all = []

    for ep, fixture in enumerate(schedule_seeds(seed, args.episodes), 1):
        cur_light = args.lighting_shift if ep > args.lighting_shift_episode else "normal"
        apply_lighting(env.model, base_light, cur_light)
        apply_lighting(eval_env.model, eval_base_light, cur_light)

        early = "oracle" if arm == "oracle" else ("fast_head" if verifier is not None else "horizon")
        trans, metrics, video, fg_ms = continuous_rollout(
            env, fixture, policy, mode="stochastic", early_stop=early, embed=embed, verifier=verifier, capture=(arm != "oracle")
        )
        fg_ms_all.extend(fg_ms)
        truth = int(metrics["is_success"])

        if arm == "oracle":
            issued = truth
        else:
            with torch.random.fork_rng(devices=[]):
                score = float(scorer(video))
                feat = embed(video)
            if arm == "raw_vlm":
                issued = int(score > calibration.threshold)
            else:
                thr = risk.threshold
                prov, prob, _ = verifier.propose(feat, score, thr, critic_high=False)
                cur_label = hist_label = None
                if audit_rng.random() < prob:
                    cur_label = truth
                    queries += 1
                    verifier.add_label(feat, cur_label, hard=(prov != cur_label))
                elif (ep - 1) % 10 == 0:
                    if purifier is not None:
                        rec = purifier.select_value_aware_history(replay, learner, obs_key=OBS_KEY)
                        if rec is not None:
                            hist_label = past_truth[rec.ep_id - 1]
                            queries += 1
                            purifier.confirm_history_trajectory(rec, hist_label)
                    else:
                        rec = verifier.history_candidate(replay)
                        if rec is not None:
                            h_idx = traj_end_indices.index(rec.index)
                            hist_label = past_truth[h_idx]
                            queries += 1
                            verifier.confirm_history(rec, hist_label)

                issued = prov if cur_label is None else cur_label
                risk.observe(accepted=prov, probability=prob, label=cur_label, issued=issued, vlm_positive=(score > thr))
                if cur_label is not None or hist_label is not None:
                    if purifier is not None:
                        rev, res, _ = purifier.purify_replay(replay)
                    else:
                        rev, res = verifier.relabel(replay)
                    revoked_tot += rev
                    restored_tot += res

        start_idx = replay.position
        for i, (st, act_t, nst, _, _) in enumerate(trans):
            last = i == len(trans) - 1
            rew = float(issued if last else 0.0)
            done = bool(last and issued >= 0.5)
            trunc = bool(last and not done)
            replay.add(st, act_t, rew, nst, done, trunc)
        end_idx = replay.position - 1

        if purifier is not None:
            purifier.remember_trajectory(ep, start_idx, end_idx, feat, score > risk.threshold, cur_label, issued)
        elif verifier is not None:
            verifier.remember(end_idx, feat, score > risk.threshold, cur_label)

        traj_end_indices.append(end_idx)
        past_truth.append(truth)
        issued_pos += int(issued)
        issued_fp += int(issued and not truth)

        for _ in range(args.updates):
            if purifier is not None and purifier.reverse_stage_queue:
                learner.update_critic_only(batches)
            else:
                learner.update(batches)

        if ep in checkpoints or ep == args.episodes:
            ev, mean_d = eval_held_out(eval_env, policy)
            eval_curve[str(ep)] = ev
            rfp = replay_traj_fp(replay, traj_end_indices, past_truth)
            print(
                f"[Online {arm:8s} seed={seed} ep={ep:3d} {cur_light:14s}] eval={ev}/9 (d={mean_d:4.1f}mm) | "
                f"full={sum(past_truth)} iss_fp={issued_fp} rfp={rfp} rev={revoked_tot} q={queries}",
                flush=True,
            )

    return {
        "arm": arm,
        "seed": seed,
        "train_full": sum(past_truth),
        "issued_positive": issued_pos,
        "issued_fp": issued_fp,
        "final_replay_fp": replay_traj_fp(replay, traj_end_indices, past_truth),
        "revoked_total": revoked_tot,
        "restored_total": restored_tot,
        "queries": queries,
        "fg_step_check_mean_ms": float(np.mean(fg_ms_all)) if fg_ms_all else None,
        "eval_curve": eval_curve,
    }


def run_poison_recovery(args, env, eval_env, scorer, embed, calibration, seed: int):
    """Poison multi-step continuous SAC for ep 1..poison_eps, then branch into 4 paired recovery arms."""
    demos = generate_demos(env, seed)
    schedule = schedule_seeds(seed, args.episodes)

    demo_buf_base = ReplayBuffer(capacity=len(demos) + 64, device="cpu", use_drq=False)
    replay_base = ReplayBuffer(capacity=20000, device="cpu", use_drq=False)
    populate_buffer(demo_buf_base, demos)
    populate_buffer(replay_base, demos)

    policy_base, learner_base = new_multistep_learner(seed)
    base_batches = make_rlpd_iter(demo_buf_base, replay_base)

    poison_transitions = []
    poison_trajs = []  # (ep, start_idx, end_idx, feat, vlm_pos, raw_rew)
    past_truth_base = []
    poison_fp = 0

    for ep in range(1, args.poison_episodes + 1):
        fixture = schedule[ep - 1]
        trans, metrics, video, _ = continuous_rollout(
            env, fixture, policy_base, mode="stochastic", early_stop="horizon", capture=True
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

        poison_trajs.append((ep, start_idx, end_idx, feat, raw_rew > 0, float(raw_rew)))
        past_truth_base.append(truth)
        for _ in range(args.updates):
            learner_base.update(base_batches)

    pre_eval, pre_d = eval_held_out(eval_env, policy_base)
    pre_rfp = replay_traj_fp(replay_base, [x[2] for x in poison_trajs], past_truth_base)
    snap_torch_rng = torch.random.get_rng_state()
    snap_np_rng = np.random.get_state()

    arm_results = {}
    checkpoints = (40, 55, 70, 85, 100)
    for arm in ("fix_future_only", "cover_v2_naive", "cover_v2_reset", "cover_v3_purify"):
        torch.random.set_rng_state(snap_torch_rng)
        np.random.set_state(snap_np_rng)

        arm_learner = deepcopy(learner_base)
        arm_policy = arm_learner.policy
        demo_buf = ReplayBuffer(capacity=len(demos) + 64, device="cpu", use_drq=False)
        replay = ReplayBuffer(capacity=20000, device="cpu", use_drq=False)
        populate_buffer(demo_buf, demos)
        populate_buffer(replay, demos)
        populate_buffer(replay, poison_transitions)

        verifier, risk = init_cover(calibration, seed)
        purifier = None
        if arm == "cover_v3_purify":
            purifier = ConformalPurifier(
                verifier, replay_capacity=20000, alpha=0.05, unlearn_passes=2, unlearn_weight=1.0, seed=seed
            )
            for ep_p, s_i, e_i, f_p, v_p, r_p in poison_trajs:
                purifier.remember_trajectory(ep_p, s_i, e_i, f_p, v_p, None, r_p)
        elif arm in ("cover_v2_naive", "cover_v2_reset"):
            for _, _, e_i, f_p, v_p, _ in poison_trajs:
                verifier.remember(e_i, f_p, v_p, None)

        batches = make_rlpd_iter(demo_buf, replay, purifier=purifier)
        audit_rng = random.Random(seed + 20_000)
        traj_end_indices = [x[2] for x in poison_trajs]
        past_truth = list(past_truth_base)
        eval_curve = {str(args.poison_episodes): pre_eval}
        revoked_tot = restored_tot = queries = new_fp = queued_tot = 0
        reset_ep = None
        first_8of9 = args.poison_episodes if pre_eval >= 8 else None
        first_9of9 = args.poison_episodes if pre_eval >= 9 else None

        for ep in range(args.poison_episodes + 1, args.episodes + 1):
            fixture = schedule[ep - 1]
            trans, metrics, video, _ = continuous_rollout(
                env,
                fixture,
                arm_policy,
                mode="stochastic",
                early_stop="fast_head",
                embed=embed,
                verifier=verifier,
                capture=True,
            )
            with torch.random.fork_rng(devices=[]):
                score = float(scorer(video))
                feat = embed(video)
            truth = int(metrics["is_success"])

            thr = risk.threshold
            prov, prob, _ = verifier.propose(feat, score, thr, critic_high=False)
            cur_label = hist_label = None
            if audit_rng.random() < prob:
                cur_label = truth
                queries += 1
                verifier.add_label(feat, cur_label, hard=(prov != cur_label))
            elif (ep - 1) % 10 == 0:
                if purifier is not None:
                    rec = purifier.select_value_aware_history(replay, arm_learner, obs_key=OBS_KEY)
                    if rec is not None:
                        hist_label = past_truth[rec.ep_id - 1]
                        queries += 1
                        purifier.confirm_history_trajectory(rec, hist_label)
                else:
                    rec = verifier.history_candidate(replay)
                    if rec is not None:
                        h_idx = traj_end_indices.index(rec.index)
                        hist_label = past_truth[h_idx]
                        queries += 1
                        verifier.confirm_history(rec, hist_label)

            issued = prov if cur_label is None else cur_label
            risk.observe(accepted=prov, probability=prob, label=cur_label, issued=issued, vlm_positive=(score > thr))

            start_idx = replay.position
            for i, (st, act_t, nst, _, _) in enumerate(trans):
                last = i == len(trans) - 1
                rew = float(issued if last else 0.0)
                done = bool(last and issued >= 0.5)
                trunc = bool(last and not done)
                replay.add(st, act_t, rew, nst, done, trunc)
            end_idx = replay.position - 1

            if purifier is not None:
                purifier.remember_trajectory(ep, start_idx, end_idx, feat, score > thr, cur_label, issued)
            else:
                verifier.remember(end_idx, feat, score > thr, cur_label)
            traj_end_indices.append(end_idx)
            past_truth.append(truth)
            new_fp += int(issued and not truth)

            if cur_label is not None or hist_label is not None:
                if purifier is not None:
                    rev, res, q_steps = purifier.purify_replay(replay)
                    queued_tot += q_steps
                else:
                    rev, res = verifier.relabel(replay)
                revoked_tot += rev
                restored_tot += res
                if arm == "cover_v2_reset" and reset_ep is None and rev >= 5:
                    arm_learner._init_critics(3)
                    arm_learner._init_temperature(3)
                    arm_learner.make_optimizers_and_scheduler()
                    reset_ep = ep
                    for _ in range(args.updates * 2):
                        arm_learner.update(batches)

            for _ in range(args.updates):
                if purifier is not None and purifier.reverse_stage_queue:
                    arm_learner.update_critic_only(batches)
                else:
                    arm_learner.update(batches)

            if ep in checkpoints or ep == args.episodes:
                ev, _ = eval_held_out(eval_env, arm_policy)
                eval_curve[str(ep)] = ev
                if first_8of9 is None and ev >= 8:
                    first_8of9 = ep
                if first_9of9 is None and ev >= 9:
                    first_9of9 = ep

        arm_results[arm] = {
            "pre_eval": pre_eval,
            "pre_replay_fp": pre_rfp,
            "poison_train_full": sum(past_truth_base),
            "final_train_full": sum(past_truth),
            "final_replay_fp": replay_traj_fp(replay, traj_end_indices, past_truth),
            "revoked_total": revoked_tot,
            "restored_total": restored_tot,
            "unlearning_queued_steps": queued_tot,
            "recovery_queries": queries,
            "new_issued_fp": new_fp,
            "reset_episode": reset_ep,
            "first_8of9_ep": first_8of9,
            "first_9of9_ep": first_9of9,
            "eval_curve": eval_curve,
        }
        print(
            f"[MultiStepPoison seed={seed} {arm:16s}] pre={pre_eval}/9 (d={pre_d:4.1f}mm rfp={pre_rfp}) -> "
            f"ep40={eval_curve['40']} ep55={eval_curve['55']} ep70={eval_curve['70']} ep85={eval_curve['85']} ep100={eval_curve['100']} | "
            f"rev={revoked_tot} q_steps={queued_tot} final_rfp={arm_results[arm]['final_replay_fp']} q={queries}",
            flush=True,
        )
    return arm_results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mode", choices=("online", "poison_recovery"), default="online")
    parser.add_argument("--arms", nargs="+", choices=("oracle", "raw_vlm", "cover_v2", "cover_v3"), default=["oracle", "raw_vlm", "cover_v3"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[29])
    parser.add_argument("--episodes", type=int, default=80)
    parser.add_argument("--poison-episodes", type=int, default=25)
    parser.add_argument("--updates", type=int, default=40)
    parser.add_argument("--lighting-shift", choices=("none", "dim_cool", "bright_warm", "side_shadow", "specular_glare", "jitter"), default="none")
    parser.add_argument("--lighting-shift-episode", type=int, default=40)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)

    calibration = calibrate(load_dataset(DEFAULT_DATASET))
    scorer = USBScorer(DEFAULT_MODEL, torch.device("cuda"))
    embed = DINOv2VideoFeatures(device="cuda", pool_mode="spatial")

    spec = GymRenderingSpec(width=192, height=192)
    kwargs = {"render_spec": spec, "image_obs": False}
    results = {"mode": args.mode, "horizon": H, "seeds": args.seeds, "updates_per_episode": args.updates, "runs": {}}
    with gym.make("cover/PandaUSBInsertion-v0", **kwargs) as ew, gym.make("cover/PandaUSBInsertion-v0", **kwargs) as evw:
        env, eval_env = ew.unwrapped, evw.unwrapped
        for e in (env, eval_env):
            e.model.vis.quality.offsamples = 0
            if e._viewer is not None:
                e._viewer.close()
                e._viewer = None
        for seed in args.seeds:
            if args.mode == "online":
                results["runs"][str(seed)] = {
                    arm: run_online(args, env, eval_env, scorer, embed, calibration, seed, arm) for arm in args.arms
                }
            else:
                results["runs"][str(seed)] = run_poison_recovery(args, env, eval_env, scorer, embed, calibration, seed)

    out_path = args.output / "summary.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
