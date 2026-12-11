"""Train continuous-action LeRobot SAC from live Panda USB insertion episodes."""

import argparse
import csv
import json
import random
import sys
import time
from copy import deepcopy
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

from gym_hil import GymRenderingSpec
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.gaussian_actor.configuration_gaussian_actor import GaussianActorConfig
from lerobot.policies.gaussian_actor.modeling_gaussian_actor import GaussianActorPolicy
from lerobot.rl.algorithms.sac.configuration_sac import SACAlgorithmConfig
from lerobot.rl.algorithms.sac.sac_algorithm import SACAlgorithm
from lerobot.rl.buffer import ReplayBuffer

import cover.envs  # noqa: F401
from cover.usb_rollouts import (
    ALIGN_TICKS,
    CLEARANCE_MM,
    EVAL_SEEDS,
    INSERT_TICKS,
    TRAIN_SEEDS,
    camera_clip_frame,
    drive_phase,
)

OBS_KEY = "observation.state"
DECISIONS = 2
LATERAL_MM = 2.0
DEPTH_MIN_MM, DEPTH_MAX_MM = -2.0, 14.0
OUTCOME_FIELDS = ["outcome", "full", "shallow", "depth_mm", "command_x_mm", "command_depth_mm"]
QUERY_FIELDS = [
    "provisional_reward", "query_probability", "query_kind", "current_label",
    "historical_episode", "historical_label", "revoked", "restored", "risk_upper",
]
LATENCY_FIELDS = ["classify_vlm_ms", "classify_verifier_ms", "classify_total_ms", "policy_step_ms"]


class PilotSAC(SACAlgorithm):
    """Match the published pilot's independent target observation encoder."""

    def _init_critics(self, action_dim):
        super()._init_critics(action_dim)
        self.critic_target.encoder = deepcopy(self.critic_ensemble.encoder)


def new_learner(seed):
    torch.manual_seed(seed)
    config = GaussianActorConfig(
        input_features={OBS_KEY: PolicyFeature(FeatureType.STATE, (8,))},
        output_features={"action": PolicyFeature(FeatureType.ACTION, (1,))},
        device="cpu",
        latent_dim=32,
    )
    policy = GaussianActorPolicy(config)
    with torch.no_grad():
        policy.actor.mean_layer.weight.zero_()
        policy.actor.mean_layer.bias.zero_()
    sac = SACAlgorithmConfig.from_policy_config(config)
    sac.discount = 0.95
    sac.temperature_init = 0.01
    sac.use_backup_entropy = False
    learner = PilotSAC(policy, sac)
    learner.make_optimizers_and_scheduler()
    return policy, learner


def state(obs, phase, previous_lateral):
    # Fixture coordinates, wrist proprioception and the preceding command are
    # available to the policy. The plug-tip depth and outcome are evaluator-only.
    fixture = np.asarray(obs["environment_state"])
    pinch = np.asarray(obs["agent_pos"])[-3:]
    vector = np.r_[phase, previous_lateral, (pinch - fixture) * 20, fixture]
    return {OBS_KEY: torch.as_tensor(vector, dtype=torch.float32).reshape(1, 8)}


@torch.no_grad()
def rollout(env, reset_seed, policy, *, mode, capture):
    obs, _ = env.reset(seed=reset_seed)
    frames = [camera_clip_frame(env)] if capture else None
    transitions = []
    lateral = 0.0
    observation = state(obs, 0, lateral)
    policy_times_ms = []
    for phase in range(DECISIONS):
        t0 = time.perf_counter()
        if mode == "warmup":
            action = torch.rand(1, 1) * 2 - 1
        elif mode == "deterministic":
            _, _, mean = policy.actor(observation)
            action = mean.tanh()
        else:
            action = policy.select_action(observation)
        policy_times_ms.append((time.perf_counter() - t0) * 1000.0)
        if phase == 0:
            lateral = action.item()
            depth = CLEARANCE_MM
            ticks = ALIGN_TICKS
        else:
            depth = DEPTH_MIN_MM + 0.5 * (action.item() + 1) * (DEPTH_MAX_MM - DEPTH_MIN_MM)
            ticks = INSERT_TICKS
        offset = (lateral * LATERAL_MM, 0.0)
        obs = drive_phase(env, offset, depth, ticks, frames)
        next_observation = state(obs, phase + 1, lateral)
        transitions.append((observation, action, next_observation))
        observation = next_observation
    metrics = env.metrics()
    result = {
        "outcome": metrics["outcome"], "full": int(metrics["is_success"]),
        "shallow": int(metrics["outcome"] == "shallow"), "depth_mm": float(metrics["depth_mm"]),
        "command_x_mm": offset[0], "command_depth_mm": depth,
        "policy_step_ms": float(np.mean(policy_times_ms)) if policy_times_ms else 0.0,
    }
    return transitions, result, np.stack(frames) if capture else None


def training_schedule(seed, episodes):
    rng = random.Random(seed)
    schedule = []
    while len(schedule) < episodes:
        fixtures = list(TRAIN_SEEDS)
        rng.shuffle(fixtures)
        schedule.extend(fixtures)
    return schedule[:episodes]


def evaluate(env, policy, seed, arm, episode, writer):
    # The upstream actor samples even when obtaining its mean. Preserve the
    # training generator and training/eval module mode across each checkpoint.
    was_training = policy.training
    policy.eval()
    counts = {"full": 0, "shallow": 0}
    try:
        with torch.random.fork_rng(devices=[]):
            for reset_seed in EVAL_SEEDS:
                _, row, _ = rollout(env, reset_seed, policy, mode="deterministic", capture=False)
                eval_row = {k: row[k] for k in OUTCOME_FIELDS}
                writer.writerow({"seed": seed, "arm": arm, "episode": episode, "reset_seed": reset_seed, **eval_row})
                for outcome in counts:
                    counts[outcome] += eval_row[outcome]
    finally:
        policy.train(was_training)
    return {"episode": episode, "n": len(EVAL_SEEDS), **counts}


def audit_episode(verifier, risk, replay, feature, score, episode, truth, past_truth, rng, interval, *, critic_high=False):
    threshold = risk.threshold
    provisional, probability, kind = verifier.propose(feature, score, threshold, critic_high=critic_high)
    current_label = historical_episode = historical_label = None
    query_kind = ""
    if rng.random() < probability:
        current_label = truth
        query_kind = kind
        if hasattr(verifier, "hard_negatives"):
            verifier.add_label(feature, current_label, hard=(provisional != current_label))
        else:
            verifier.add_label(feature, current_label)
    elif (episode - 1) % interval == 0:
        record = verifier.history_candidate(replay)
        if record is not None:
            past_idx = record.index // DECISIONS
            historical_episode = past_idx + 1
            historical_label = past_truth[past_idx]
            query_kind = "history"
            verifier.confirm_history(record, historical_label)

    issued = provisional if current_label is None else current_label
    vlm_pos_arg = (score > threshold) if hasattr(verifier, "hard_negatives") else None
    risk.observe(
        accepted=provisional,
        probability=probability,
        label=current_label,
        issued=issued,
        vlm_positive=vlm_pos_arg,
    )
    revoked = restored = 0
    if current_label is not None or historical_label is not None:
        revoked, restored = verifier.relabel(replay)
    return issued, threshold, {
        "provisional_reward": provisional, "query_probability": probability, "query_kind": query_kind,
        "current_label": current_label, "historical_episode": historical_episode,
        "historical_label": historical_label, "revoked": revoked, "restored": restored,
        "risk_upper": risk.issued_upper(),
    }


def train(args, env, eval_env, scorer, embed, calibration, seed, arm):
    policy, learner = new_learner(seed)
    replay = ReplayBuffer(capacity=args.episodes * DECISIONS, device="cpu", use_drq=False)
    batches = replay.get_iterator(batch_size=64, async_prefetch=False, queue_size=1)
    audit_rng = random.Random(seed + 10_000)
    risk = verifier = None
    if arm == "cover":
        from risk_verify import OnlineFalsePositiveRisk, RiskAwareRewards

        verifier = RiskAwareRewards(
            calibration.radius, args.audit_floor, gray_width=args.gray_width, gray_probability=args.gray_prob,
        )
        for anchor in calibration.features:
            verifier.add_label(anchor, 1)
        risk = OnlineFalsePositiveRisk(
            calibration.threshold, target=0.05, step=0.1, audit_floor=args.audit_floor, fn_step=args.fn_step,
        )
    elif arm == "cover_head":
        from online_head_verify import DualSpeedCoVeR
        from risk_verify import OnlineFalsePositiveRisk

        verifier = DualSpeedCoVeR(
            calibration.radius,
            args.audit_floor,
            gray_width=args.gray_width,
            gray_probability=args.gray_prob,
            pos_margin=args.head_margin,
            neg_margin=args.head_margin,
            lcb_beta=args.head_beta,
            novelty_threshold=args.novelty_threshold,
            hard_weight=args.hard_weight,
            seed=seed,
        )
        for anchor in calibration.features:
            verifier.add_label(anchor, 1)
        risk = OnlineFalsePositiveRisk(
            calibration.threshold, target=0.05, step=0.1, audit_floor=args.audit_floor, fn_step=args.fn_step,
        )

    base_lighting = None
    light_rng = np.random.default_rng(seed + 50_000)
    if args.lighting_shift != "none":
        from lighting_utils import apply_lighting, capture_base_lighting

        base_lighting = capture_base_lighting(env.model)
        apply_lighting(env.model, base_lighting, "jitter" if args.lighting_shift == "jitter" else "normal", rng=light_rng)
        if eval_env is not None:
            eval_base_lighting = capture_base_lighting(eval_env.model)
            apply_lighting(eval_env.model, eval_base_lighting, "normal")

    folder = args.output / f"{arm}_{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    past_truth, evaluations = [], []
    latency_samples = {k: [] for k in LATENCY_FIELDS}
    counts = dict.fromkeys([
        "issued_positive", "issued_fp", "current_yes", "current_no", "historical_yes",
        "historical_no", "shallow", "revoked", "restored",
    ], 0)
    train_fields = [
        "seed", "arm", "episode", "reset_seed", *OUTCOME_FIELDS, "vlm_score", "raw_reward",
        "threshold", "issued_reward", "issued_false_positive", "replay_positive", "replay_fp",
        *QUERY_FIELDS, *LATENCY_FIELDS,
    ]
    eval_fields = ["seed", "arm", "episode", "reset_seed", *OUTCOME_FIELDS]
    with (folder / "train.csv").open("x", newline="") as train_file, (folder / "eval.csv").open("x", newline="") as eval_file:
        writer = csv.DictWriter(train_file, fieldnames=train_fields)
        writer.writeheader()
        eval_writer = csv.DictWriter(eval_file, fieldnames=eval_fields)
        eval_writer.writeheader()
        evaluations.append(evaluate(eval_env, policy, seed, arm, 0, eval_writer))
        eval_file.flush()
        for episode, fixture in enumerate(training_schedule(seed, args.episodes), 1):
            if base_lighting is not None:
                from lighting_utils import apply_lighting

                if args.lighting_shift == "jitter":
                    apply_lighting(env.model, base_lighting, "jitter", rng=light_rng)
                elif episode > args.lighting_shift_episode:
                    apply_lighting(env.model, base_lighting, args.lighting_shift)
                else:
                    apply_lighting(env.model, base_lighting, "normal")
            mode = "warmup" if episode <= args.warmup else "stochastic"
            transitions, outcomes, video = rollout(env, fixture, policy, mode=mode, capture=arm != "oracle")
            policy_step_ms = float(outcomes.pop("policy_step_ms", 0.0))
            truth = outcomes["full"]
            score = raw = threshold = None
            audit = {}
            classify_vlm_ms = 0.0
            classify_verifier_ms = 0.0
            if arm == "oracle":
                issued = truth
            else:
                with torch.random.fork_rng(devices=[]):
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    t_vlm0 = time.perf_counter()
                    if verifier is not None and args.feature_backbone == "qwen_vl":
                        score, feature = scorer.score_and_feature(video)
                    else:
                        score = float(scorer(video))
                        feature = embed(video) if verifier is not None else None
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    classify_vlm_ms = (time.perf_counter() - t_vlm0) * 1000.0
                threshold = calibration.threshold
                raw = int(score > threshold)
                issued = raw
                if verifier is not None:
                    t_ver0 = time.perf_counter()
                    critic_high = False
                    if args.fn_step > 0.0 and episode > args.warmup + 8:
                        with torch.no_grad():
                            q_term = float(
                                learner._critic_forward(transitions[-1][0], transitions[-1][1], use_target=True)
                                .mean()
                                .item()
                            )
                        critic_high = q_term >= 0.40
                    issued, threshold, audit = audit_episode(
                        verifier, risk, replay, feature, score, episode, truth, past_truth,
                        audit_rng, args.history_interval, critic_high=critic_high,
                    )
                    classify_verifier_ms = (time.perf_counter() - t_ver0) * 1000.0
            classify_total_ms = classify_vlm_ms + classify_verifier_ms
            latency_samples["classify_vlm_ms"].append(classify_vlm_ms)
            latency_samples["classify_verifier_ms"].append(classify_verifier_ms)
            latency_samples["classify_total_ms"].append(classify_total_ms)
            latency_samples["policy_step_ms"].append(policy_step_ms)
            terminal_idx = replay.position + DECISIONS - 1
            for t, (obs, action, next_obs) in enumerate(transitions):
                done = t == DECISIONS - 1
                replay.add(obs, action, float(issued if done else 0), next_obs, done, False)
            if verifier is not None:
                verifier.remember(terminal_idx, feature, score > threshold, audit["current_label"])
            if episode > args.warmup:
                for _ in range(args.updates):
                    learner.update(batches)

            past_truth.append(truth)
            positive = replay.rewards[DECISIONS - 1 : replay.size : DECISIONS].numpy()
            replay_fp = int(positive @ (1 - np.asarray(past_truth)))
            issued_fp = int(issued and not truth)
            counts["issued_positive"] += issued
            counts["issued_fp"] += issued_fp
            counts["shallow"] += outcomes["shallow"]
            counts["revoked"] += audit.get("revoked", 0)
            counts["restored"] += audit.get("restored", 0)
            for when in ("current", "historical"):
                if (label := audit.get(f"{when}_label")) is not None:
                    counts[f"{when}_{'yes' if label else 'no'}"] += 1
            writer.writerow({
                "seed": seed, "arm": arm, "episode": episode, "reset_seed": fixture, **outcomes,
                "vlm_score": score, "raw_reward": raw, "threshold": threshold,
                "issued_reward": issued, "issued_false_positive": issued_fp,
                "replay_positive": int(positive.sum()), "replay_fp": replay_fp, **audit,
                "classify_vlm_ms": round(classify_vlm_ms, 3),
                "classify_verifier_ms": round(classify_verifier_ms, 3),
                "classify_total_ms": round(classify_total_ms, 3),
                "policy_step_ms": round(policy_step_ms, 3),
            })
            train_file.flush()
            if episode % args.eval_every == 0 or episode == args.episodes:
                if base_lighting is not None and eval_env is not None:
                    from lighting_utils import apply_lighting

                    if args.lighting_shift == "jitter":
                        apply_lighting(eval_env.model, eval_base_lighting, "jitter", rng=light_rng)
                    elif episode > args.lighting_shift_episode:
                        apply_lighting(eval_env.model, eval_base_lighting, args.lighting_shift)
                    else:
                        apply_lighting(eval_env.model, eval_base_lighting, "normal")
                evaluations.append(evaluate(eval_env, policy, seed, arm, episode, eval_writer))
                eval_file.flush()
                print(f"{arm} seed={seed} ep={episode} eval={evaluations[-1]} issued_fp={counts['issued_fp']}", flush=True)
    summary = {
        "arm": arm, "seed": seed, "episodes": args.episodes, "warmup": args.warmup,
        "updates_per_episode": args.updates, "train_reset_seeds": TRAIN_SEEDS,
        "eval_reset_seeds": EVAL_SEEDS, "lateral_range_mm": [-LATERAL_MM, LATERAL_MM],
        "depth_range_mm": [DEPTH_MIN_MM, DEPTH_MAX_MM], "full": sum(past_truth), **counts,
        "replay_positive": int(positive.sum()), "replay_fp": replay_fp, "held_out": evaluations,
        "initial_threshold": calibration.threshold if arm != "oracle" else None,
        "anchor_radius": calibration.radius if verifier is not None else None,
        "positive_anchors": len(calibration.features) if verifier is not None else 0,
        "audit_floor": args.audit_floor if verifier is not None else None,
        "history_interval": args.history_interval if verifier is not None else None,
        "gray_width": args.gray_width if verifier is not None else None,
        "gray_prob": args.gray_prob if verifier is not None else None,
        "fn_step": args.fn_step if verifier is not None else None,
        "total_queries": counts["current_yes"] + counts["current_no"] + counts["historical_yes"] + counts["historical_no"],
        "hard_negatives": verifier.hard_negatives if hasattr(verifier, "hard_negatives") else None,
        "hard_positives": verifier.hard_positives if hasattr(verifier, "hard_positives") else None,
        "timing_ms": {
            k: {
                "mean": float(np.mean(v)),
                "p95": float(np.percentile(v, 95)),
                "max": float(np.max(v)),
            }
            for k, v in latency_samples.items() if v
        },
    }
    (folder / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--arms", nargs="+", choices=("raw", "cover", "cover_head", "oracle"), default=["raw", "cover", "oracle"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[29, 31, 37])
    parser.add_argument("--episodes", type=int, default=80)
    parser.add_argument("--eval-every", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=12)
    parser.add_argument("--updates", type=int, default=8)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--audit-floor", type=float, default=0.10)
    parser.add_argument("--history-interval", type=int, default=10)
    parser.add_argument("--dataset", type=Path, help="Scored scripted dataset used only for positive calibration anchors.")
    parser.add_argument("--model-path", type=Path, help="Qwen3-VL-2B-Instruct checkpoint.")
    parser.add_argument("--cover-source", type=Path, help="Published directory containing risk_verify.py and visual_features.py.")
    parser.add_argument("--feature-backbone", choices=("resnet10", "qwen_vl", "dinov2", "clip"), default="resnet10")
    parser.add_argument("--disable-msaa", action="store_true")
    parser.add_argument("--gray-width", type=float, default=0.25)
    parser.add_argument("--gray-prob", type=float, default=1.0)
    parser.add_argument("--fn-step", type=float, default=0.0)
    parser.add_argument("--head-margin", type=float, default=0.30)
    parser.add_argument("--head-beta", type=float, default=1.5)
    parser.add_argument("--novelty-threshold", type=float, default=0.12)
    parser.add_argument("--hard-weight", type=float, default=2.0)
    parser.add_argument("--lighting-shift", choices=("none", "dim_cool", "bright_warm", "side_shadow", "specular_glare", "jitter"), default="none")
    parser.add_argument("--lighting-shift-episode", type=int, default=40)
    args = parser.parse_args()
    if min(args.episodes, args.eval_every, args.updates, args.threads, args.history_interval) < 1 or args.warmup < 0:
        parser.error("episode, update, checkpoint, thread and audit intervals must be positive; warmup must be nonnegative")
    if not 0 < args.audit_floor <= 1:
        parser.error("audit floor must be positive and at most 1")
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.arms)) != len(args.arms):
        parser.error("specify unique seeds and arms")
    torch.set_num_threads(args.threads)
    scorer = embed = calibration = None
    if any(arm != "oracle" for arm in args.arms):
        from policy_study import calibrate, load_dataset
        from usb_perception import USBScorer

        if args.dataset is None or args.model_path is None:
            parser.error("raw and cover arms require --dataset and --model-path")
        calibration = calibrate(load_dataset(args.dataset))
        scorer = USBScorer(args.model_path, torch.device("cuda"))
    if "cover" in args.arms or "cover_head" in args.arms:
        if not args.cover_source or not (args.cover_source / "risk_verify.py").is_file():
            parser.error("cover requires --cover-source pointing to the published CoVeR modules")
        sys.path.insert(0, str(args.cover_source.resolve()))
        if args.feature_backbone != "qwen_vl":
            from visual_features import build_feature_backbone

            embed = build_feature_backbone(args.feature_backbone, device="cuda")
    spec = GymRenderingSpec(width=192, height=192)
    kwargs = {"render_spec": spec, "image_obs": False}
    with gym.make("cover/PandaUSBInsertion-v0", **kwargs) as env, gym.make("cover/PandaUSBInsertion-v0", **kwargs) as eval_env:
        if args.disable_msaa:
            for e in (env.unwrapped, eval_env.unwrapped):
                e.model.vis.quality.offsamples = 0
                if e._viewer is not None:
                    e._viewer.close()
                    e._viewer = None
        for seed in args.seeds:
            for arm in args.arms:
                train(args, env.unwrapped, eval_env.unwrapped, scorer, embed, calibration, seed, arm)


if __name__ == "__main__":
    main()
